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

Run `scripts/download.py` to fetch all three. Needs a `.env` file with CDSE and Earthdata credentials (see `.env.example`).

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

**Checkpointing**: every epoch is saved (`checkpoints/epoch_N.pth`), and the
epoch with the best validation MAE is saved separately as
`checkpoints/best.pth`. Always load `best.pth` before running `test()` -
the last epoch is not necessarily the best one.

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

Best run so far (100 epochs, 24 train / 4 val / 4 test scenes, 1,944 / 510 /
238 patches):

| | MAE |
|---|---|
| Validation (best checkpoint) | 7.19% |
| Test | 3.59% |

**Per-scene breakdown**:

| Split | Scene true concentration | N patches | MAE |
|---|---|---|---|
| Val | 81.5% | 166 | 14.84% |
| Val | 96.4% | 93 | 4.31% |
| Val | 98.3% | 142 | 3.81% |
| Val | 99.8% | 109 | 2.41% |
| Test | 72.5% | 4 | 22.42% |
| Test | 98.8% | 13 | 5.21% |
| Test | 97.7% | 80 | 4.38% |
| Test | 98.4% | 141 | 2.45% |

We see that on scenes above ~95% true concentration, MAE is
consistently low (2.4–5.2%) across both splits - this reflects the
preprocessing fixes (artifact filtering, scene blocklist) actually working
as opposed to our first runs, which yielded +7-9% MAE.

On scenes with lower/mixed concentration (72–82%), MAE is much worse
(15–22%) - this is a label imbalance limitation: the model has
seen very few examples in that range.

The test MAE (3.59%) looks better than validation (7.19%) mostly because of
how the error is *weighted*, not because the model generalises better to
test. Both splits have one hard, lower-concentration scene with similarly
large per-scene error (~15–22%) - but validation's hard scene has 166
patches (a third of val), so it pulls the average up a lot, while test's
hard scene has only 4 patches (under 2% of test), so it barely moves the
average. Same underlying weakness, very different visibility depending on
how many patches happen to represent it in a given split.

![Prediction showcase](docs/images/prediction_showcase.png)
*Real predictions on held-out imagery - 5 accurate cases plus the honest
hard case from the table above, shown rather than hidden. An animated
version loops the same examples: `docs/images/prediction_montage.gif`.
Regenerate both with `prediction_showcase.py` then
`scripts/make_prediction_gif.py`.*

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

Outputs from the verify/compare scripts are saved to `data/verification/`.

## Known limitations

- **Only 32 of 63 scenes** actually contribute patches (rest are too cloudy,
  land-heavy, or blocklisted - see Scene blocklist above). Val/test sets have
  only 4 scenes each - don't over-trust small differences in MAE between runs.
- **Label imbalance**: most patches sit at 90–100% concentration (Oct–Dec
  is deep sea ice season near McMurdo). The model has seen very few
  low/mid-concentration examples, so it does poorly on genuinely mixed
  ice/water scenes.
- **Label resolution mismatch**: one AMSR2 cell (12.5km) covers roughly a
  5×5 grid of patches (2.56km each). A patch's label is the *whole cell's*
  average, so a specific patch near an ice edge can look very different
  from its assigned label - this is a structural limit of the labeling
  approach, not a bug.
- **No AMSR2 data for Oct–Dec 2025** - those scenes get skipped
  automatically.
