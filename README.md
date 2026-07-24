# Phase 2 - Sea Ice Concentration from Sentinel-2

In phase 2, we present a sea ice concentration prediction pipeline (0–100%), with images located near McMurdo Sound, Antarctica, from Sentinel-2 satellite imagery.

A ResNet18 looks at a small 256×256 pixel patch of a satellite image and outputs a single number: how much of that patch is covered by sea ice.

## Pipeline overview

```
    download.py           → downloads raw data (Sentinel-2, AMSR2, coastline)
        ↓
  preprocessing.py        → cuts satellite images into labeled 256×256 patches
        ↓
dataset.py + split.py     → loads patches, normalises them, splits into train/val/test
        ↓
      augment.py          → randomly flips/rotates training patches only for data augmentation
        ↓
  model/resnet.py         → the model itself (ResNet18, adapted for regression)
        ↓
      main.py             → runs training end to end
```

## Data sources

| Source | What it gives us | Where |
|---|---|---|
| Sentinel-2 L2A | 10 spectral bands + SCL per scene | `data/sentinel2/` |
| AMSR2 (AU_SI12) | Daily sea ice concentration, 12.5km resolution (this is our label) | `data/amsr2/` |
| Natural Earth | Land + ice shelf outlines, used to build a land/ocean mask | `data/coastline/` |

Run `scripts/download.py` to fetch all three. Needs a `.env` file with CDSE and Earthdata credentials (see `.env.example`). Covers Oct-Dec (spring/early-summer melt onset) and Jan-Mar (peak melt season through early freeze-up) — Apr-Sep is skipped (polar night, no usable Sentinel-2 imagery).

## Preprocessing (`preprocessing.py`)

For every Sentinel-2 scene:

1. **Load 10 bands** - 4 at native 10m (B02, B03, B04, B08), 6 at 20m
   upsampled to match (B05, B06, B07, B8A, B11, B12). Result: a
   `(10, H, W)` array. We ignore the remaining 3 60m bands as they don't offer valuable information.
2. **Load the SCL** (Scene Classification Layer) - tells us per-pixel
   whether it's water, ice, cloud, land, etc.
3. **Build a land mask** from Natural Earth polygons - SCL alone can't tell
   sea ice from land ice, so this fills that gap.

   ![Land mask verification](docs/images/land_mask_example.png)
   *Red contour = the computed `land_mask`, overlaid on the real imagery. It
   should trace the actual coastline. See `scripts/verify_masks.py`.*
4. **Load the AMSR2 grid** for the same date.
5. **Slide a 256×256 window** across the scene. For each window:
   - Skip if too cloudy (`>20%` cloud/shadow pixels)
   - Skip if not enough usable ocean (`<50%` water/ice pixels)
   - Skip if too much no-data/broken pixels (`>5%`)
   - Skip if it looks like a sensor artifact (see [below](#the-artifact-filter))
   - Look up the nearest AMSR2 cell for the label; skip if that cell is a
     fill value (land/missing)
   - Save the patch as a `.npy` file, add a row to `data/manifest.csv`

### The artifact filter

Some patches contain sensor striping/noise, not real terrain. We flag this
by comparing each band's pixel-to-pixel "roughness" (how much neighbouring
pixels differ) against that band's own standard deviation. Natural surfaces
- even textured ones - score well under 1. Striping artifacts score much
higher, because the noise is concentrated at the finest spatial scale
instead of being spread across large gradual features like a real
coastline. See `artifact_score()` in `preprocessing.py`.

![Artifact example](docs/images/artifact_example.png)

*Left: a normal, accepted patch. Right: an actual rejected patch showing
sensor striping. Regenerate with `scripts/make_doc_images.py`.*

**Limitation**: this score doesn't cleanly separate striping from real ice
texture in every case - sharp ice-crack patterns can score similarly to
mild striping, so the two end up interleaved rather than neatly divided by
a single threshold. When a whole scene has striping spread broadly enough
that patch-level filtering can't reliably clean it up, exclude the scene
entirely instead - see `BLOCKLISTED_SCENES` below.

### Scene blocklist

`BLOCKLISTED_SCENES` is a list of filename
substrings for scenes excluded entirely, skipped before any patch cutting
happens. Use this when a scene's problem is pervasive enough that no
per-patch threshold can cleanly separate good patches from bad ones -
confirmed by checking whether corrupted-looking patches and clean patches
have overlapping `artifact_score` values (if they don't overlap, tightening
the threshold is the better fix; if they do, blocklist the scene).

### Key thresholds

| Constant | Value | Meaning |
|---|---|---|
| `PATCH_SIZE` | 256 | patch is 256×256 px = 2.56km × 2.56km at 10m resolution |
| `CLOUD_MAX_FRACTION` | 0.20 | discard if >20% cloud/shadow |
| `OCEAN_MIN_FRACTION` | 0.50 | discard if <50% usable ocean |
| `INVALID_MAX_FRACTION` | 0.05 | discard if >5% no-data/saturated pixels |
| `ARTIFACT_SCORE_MAX` | 1.0 | discard if sensor-noise score exceeds this |

## Dataset (`dataset.py`)

`SeaIceDataset` reads `manifest.csv` (normalised data), and for each patch:
- Loads the raw `.npy` array
- Normalises it per-channel (mean/std computed once over the whole
  training set, cached at `data/cache/stats.npz`)
- Returns `(patch_tensor, label)` - label is the concentration scaled from
  0–100% to 0–1 (keeps it near unit scale for training stability)

## Split (`split.py`)

80/10/10 train/val/test, split by **scene**, not by patch.

Patches from the same scene are spatially/temporally correlated - splitting by patch would
let train and test see near-identical ice conditions, making test
performance look artificially good. Scenes are stratified by their mean
concentration so all three splits see a similar range of ice conditions.

## Augmentation (`augment.py`)

`AugmentedSubset` wraps the training split only (never val/test) and applies
a random flip/90° rotation to each patch on every access. Safe for satellite
imagery specifically because there's no canonical "up" direction - sea ice
concentration is a scalar describing the whole patch, so it's unaffected by
any spatial transform. Only geometric transforms are used, not brightness/
contrast jitter, since band values carry real physical (reflectance)
meaning that random photometric jitter would distort.

## Model (`model/resnet.py`)

`ResNet18MS` - a standard ResNet18 with two changes:
- First conv layer accepts 10 channels instead of 3
- Final layer outputs 1 value (regression) instead of class logits

Trained with `MSELoss`, Adam (`weight_decay=1e-4` for regularisation), and
a `ReduceLROnPlateau` scheduler that halves the learning rate if validation
loss stalls for 5 epochs.

**Checkpointing**: every epoch is saved (`data/checkpoints/checkpoints/epoch_N.pth`),
and the epoch with the best validation MAE is saved separately as
`data/checkpoints/checkpoints/best.pth`. Always load `best.pth` before running
`test()` - the last epoch is not necessarily the best one.

## Running training

```powershell
python main.py 2>&1 | Tee-Object -FilePath training_run.log
```

Watch the `Val - MAE` line each epoch - that's the average error in
percentage points (e.g. `MAE: 4.2%` means predictions are off by ~4
percentage points on average).

## Results

![Training curve](docs/images/training_curve.png)
*Validation MAE per epoch, with the best checkpoint marked. Regenerate with
`scripts/plot_training_curve.py` after any new training run.*

Current best run, trained on the combined Oct-Dec + Jan-Mar dataset (5,215
patches, 56 scenes - 47 train / 5 val / 4 test scenes, 4,150 / 567 / 498
patches), with inverse-frequency loss reweighting to counter the label
imbalance described in Known limitations:

| | MAE | RMSE | R² |
|---|---|---|---|
| Validation (best checkpoint) | 14.06% | 24.87% | 0.14 |
| Test | 15.14% | 22.20% | 0.43 |

R² is measured against a naive baseline that always predicts the mean
concentration - the test set's 0.43 means the model explains ~43% of the
variance in true concentration beyond that baseline. Validation's R² is
much weaker (0.14), almost entirely because of one hard scene dominating
that split - see below.

**Per-scene breakdown**:

| Split | Scene true concentration | N patches | Pred. mean | MAE |
|---|---|---|---|---|
| Val | 59.7% | 154 | 43.3% | 35.87% |
| Val | 75.7% | 58 | 83.7% | 13.87% |
| Val | 95.4% | 131 | 90.7% | 8.60% |
| Val | 98.4% | 141 | 96.0% | 2.67% |
| Val | 98.3% | 83 | 98.3% | 1.67% |
| Test | 43.1% | 187 | 65.9% | 25.60% |
| Test | 72.5% | 4 | 92.8% | 23.34% |
| Test | 84.6% | 191 | 80.3% | 11.01% |
| Test | 99.1% | 116 | 94.4% | 4.77% |

As before, scenes above ~95% true concentration are consistently accurate
(1.7–8.6% MAE) across both splits. The genuinely hard cases are the
low/mixed-concentration scenes (43–76% true), where MAE climbs to 14–36%.

The validation set's worst scene (59.7% true, 154 patches - 27% of all
validation patches) is worth calling out specifically: its predicted mean
(43.3%) is only 16.4 points from the true value, but its MAE is 35.87% -
far higher than that gap. This means per-patch predictions for this scene
aren't clustered near the mean, they vary widely from patch to patch, so
errors partly cancel in the mean but not in MAE. That single scene, being
over a quarter of the validation set, is largely responsible for
validation's weaker MAE and R² compared to test - not a sign of broader
model weakness across the split.

![Prediction showcase](docs/images/prediction_showcase.png)
*Real predictions on held-out imagery, spanning the full concentration
range, plus the honest hard case from the table above - shown rather than
hidden. Error grows visibly as concentration mixes with water, mirroring
the per-scene breakdown. An animated version loops the same examples:
`docs/images/prediction_montage.gif`. Regenerate both with
`prediction_showcase.py` then `scripts/make_prediction_gif.py`.*

## Diagnostic scripts

| Script | What it does |
|---|---|
| `test_breakdown.py` | Per-scene MAE table for val/test - finds which specific scenes the model struggles with |
| `visualize_predictions.py` | Scatter plot (true vs predicted, by scene) + a grid of the worst-error patches from a chosen scene |
| `scripts/verify_masks.py` | Visually checks the land mask against real imagery (overlays it as a contour) |
| `scripts/compare_dates.py` | Compares the same location across multiple dates - useful for telling land-ice apart from sea ice/icebergs |
| `scripts/explore_safe.py` | Inspects one scene's band/SCL structure |
| `scripts/plot_training_curve.py` | Val MAE per epoch from a training log, with the best checkpoint annotated |
| `prediction_showcase.py` | Curated real predictions (5 accurate + 1 honest hard case); also writes `data/prediction_examples.json` for the GIF script |
| `scripts/make_prediction_gif.py` | Turns the same curated examples into a looping animated GIF (reads the JSON above, no model needed) |
| `scripts/make_preprocessing_showcase.py` | Regenerates the 4-panel pipeline graphic used earlier in this README |
| `scripts/plot_label_distribution.py` | Histogram of AMSR2 labels across the current manifest - checks whether the dataset is actually balanced, not just bigger |
| `scripts/plot_patch_nesting.py` | Static diagram of how one AMSR2 cell's label maps onto many Sentinel-2 patches |

Outputs from the verify/compare scripts are saved to `data/verification/`.

## Known limitations

- **Only 56 of 96 scenes** actually contribute patches (rest are too cloudy,
  land-heavy, or blocklisted - see Scene blocklist above). Val/test sets have
  only 4 scenes each - don't over-trust small differences in MAE between runs.
- **Label imbalance**: with Oct-Dec data alone, most
  patches sat at 90-100% concentration (deep sea ice season near McMurdo),
  and the model did poorly on genuinely mixed ice/water scenes as a result.
  Adding Jan-Mar (melt season) data substantially improved this - the
  90-100% band went from dominating almost the entire dataset to 68% of it,
  with every decile band below that now having real representation (see
  `scripts/plot_label_distribution.py`):

  ![Label distribution](docs/images/label_distribution.png)

  The retrained model still struggles most on the low/mixed-concentration
  scenes (see Results below), but loss reweighting - scaling training loss
  inversely to each concentration bin's frequency - was added on top of the
  extra data specifically to counter this; see `loss_weights.py`.
- **Label resolution mismatch**: one AMSR2 cell (12.5km) covers roughly a
  5×5 grid of patches (2.56km each). A patch's label is the *whole cell's*
  average, so a specific patch near an ice edge can look very different
  from its assigned label - this is a structural limit of the labeling
  approach, not a bug.

  ![One AMSR2 label, many Sentinel-2 patches](docs/images/patch_nesting.png)
  *`get_patch_label()` looks up the nearest AMSR2 cell to each patch's
  centre - roughly two dozen 2.56km patches end up sharing the same
  12.5km cell's single concentration value as their training label.
  Regenerate with `scripts/plot_patch_nesting.py`.*
- **No AMSR2 data for Oct–Dec 2025** - those scenes get skipped
  automatically.
- **Reported MAE is an upper bound, not an exact measure of model error.**
  Since each label is shared by roughly two dozen patches drawn from a
  single coarse AMSR2 cell, the label itself is only accurate as a
  cell-wide average - it is not necessarily correct for any individual
  patch. Any genuine sub-cell error the model makes is therefore
  indistinguishable, in the MAE, from disagreement caused by label
  coarseness. True patch-level accuracy may be somewhat better than the
  reported figures suggest, but this cannot be confirmed without a
  higher-resolution reference for validation.

## Future goals

Beyond this pipeline, the plan is to turn this project into a small
website:

- **Explainer/methodology site**: this README's content (pipeline
  overview, the AMSR2/Sentinel-2 label relationship, the label-imbalance
  story, known limitations) reworked as a scrollable narrative page rather
  than a static doc.
- **Interactive prediction gallery**: extend the curated selection in
  `prediction_showcase.py` to the full held-out set (~1,000 val/test
  patches), precompute true/predicted/error for each, and serve it as a
  static, filterable gallery (by concentration range, by error) embedded
  in the explainer site - no live model backend needed, since everything
  is precomputed once from the existing pipeline outputs.
- **Longer-term stretch goal**: a map-based timeline of predicted sea ice
  concentration around Antarctica over time. This needs the model run
  across many more scenes to build per-date spatial mosaics plus real map
  tile-serving infrastructure - a substantially bigger effort than the two
  items above, out of scope for now but the natural next step after this
  phase.
