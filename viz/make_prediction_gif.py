"""
Build an animated GIF montage from the curated prediction examples selected
by prediction_showcase.py — same predictions spanning the concentration
range + 1 honest hard case, as a looping slideshow instead of a static grid.

Reads data/prediction_examples.json (written by prediction_showcase.py).
No torch/model needed here — just re-renders the same examples as frames.

Run prediction_showcase.py first, then:
Run: python scripts/make_prediction_gif.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.raster_utils import patch_to_rgb
from viz.viz_theme import SUB_FS, THEMES, TITLE_FS

ROOT = Path(__file__).parent.parent
PATCHES_DIR = ROOT / "data" / "patches"
EXAMPLES_PATH = ROOT / "data" / "prediction_examples.json"
DOCS_IMG_DIR = ROOT / "docs" / "images"
DOCS_IMG_DIR.mkdir(parents=True, exist_ok=True)

FRAME_SIZE_IN = 4.5  # inches, square canvas
DPI = 130
HOLD_MS_GOOD = 1400
HOLD_MS_HARD = 2200  # held longer so "Known limitation" has time to read
FADE_FRAMES = 4
FADE_MS = 70


def render_slide(example, theme, is_hard):
    """Render one example as an RGB frame, returned as a PIL Image."""
    patch = np.load(PATCHES_DIR / example["filename"])
    rgb = patch_to_rgb(patch)

    fig = plt.figure(
        figsize=(FRAME_SIZE_IN, FRAME_SIZE_IN), dpi=DPI, facecolor=theme["bg"]
    )
    ax = fig.add_axes([0.06, 0.14, 0.88, 0.62])
    ax.imshow(rgb)
    ax.set_xticks([])
    ax.set_yticks([])

    border_color = theme["hard_color"] if is_hard else theme["good_color"]
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(border_color)
        spine.set_linewidth(4)

    fig.text(
        0.5,
        0.90,
        "Model predictions on",
        fontsize=13,
        fontweight="bold",
        ha="center",
        color=theme["title_color"],
    )
    fig.text(
        0.5,
        0.86,
        "real, unseen imagery",
        fontsize=13,
        fontweight="bold",
        ha="center",
        color=theme["title_color"],
    )

    if is_hard:
        header, header_color, weight = (
            "Known limitation — mixed ice/water",
            theme["hard_color"],
            "bold",
        )
    else:
        header, header_color, weight = (
            f"Off by {example['error']:.1f} points",
            theme["caption_color"],
            "normal",
        )
    fig.text(
        0.5,
        0.80,
        header,
        fontsize=SUB_FS + 1,
        fontweight=weight,
        ha="center",
        color=header_color,
    )

    caption = f"True: {example['true']:.0f}%      Predicted: {example['pred']:.0f}%"
    fig.text(
        0.5,
        0.08,
        caption,
        fontsize=TITLE_FS - 1,
        fontweight="bold",
        ha="center",
        color=theme["title_color"],
    )

    fig.canvas.draw()
    # np.array (not asarray) forces a real copy — buffer_rgba() can otherwise
    # return a view into matplotlib's internal buffer that gets overwritten
    # by the next figure, silently corrupting earlier "frozen" frames.
    buf = np.array(fig.canvas.buffer_rgba())
    img = Image.fromarray(buf).convert("RGB")
    plt.close(fig)
    return img


def make_gif(theme_name, examples, hard_obj):
    theme = THEMES[theme_name]
    slides = [render_slide(ex, theme, ex is hard_obj) for ex in examples]

    frames, durations = [], []
    for i, slide in enumerate(slides):
        frames.append(slide)
        durations.append(HOLD_MS_HARD if examples[i] is hard_obj else HOLD_MS_GOOD)

        nxt = slides[(i + 1) % len(slides)]
        for f in range(1, FADE_FRAMES + 1):
            alpha = f / (FADE_FRAMES + 1)
            frames.append(Image.blend(slide, nxt, alpha))
            durations.append(FADE_MS)

    # Quantize every frame to its own adaptive palette — sharing one global
    # palette (the default under optimize=True) was the actual cause of the
    # ghosting: colors unique to later frames got mapped onto pixels used by
    # earlier frames' text, and disposal=2 alone didn't fix it.
    quantized = [f.quantize(colors=255, method=Image.MEDIANCUT) for f in frames]

    out = DOCS_IMG_DIR / f"prediction_montage{theme['suffix']}.gif"
    quantized[0].save(
        out,
        save_all=True,
        append_images=quantized[1:],
        duration=durations,
        loop=0,
        disposal=[2] * len(quantized),
    )
    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"Saved -> {out} ({len(frames)} frames, {size_mb:.1f} MB)")


def main():
    if not EXAMPLES_PATH.exists():
        raise SystemExit(
            f"{EXAMPLES_PATH} not found — run `python prediction_showcase.py` first "
            "to generate the example selection (needs torch + the trained model)."
        )
    with open(EXAMPLES_PATH) as f:
        data = json.load(f)

    hard_obj = data["hard"]
    examples = data["good"] + [hard_obj]

    for theme_name in THEMES:
        make_gif(theme_name, examples, hard_obj)


if __name__ == "__main__":
    main()
