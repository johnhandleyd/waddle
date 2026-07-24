"""
Plot validation MAE per epoch from a training log, annotating the best
checkpoint. No torch needed — pure log parsing + matplotlib.

Note: LR-scheduler step events aren't logged by model/resnet.py yet, so
they can't be marked on historical runs — only on runs made after that
logging was added. See train_loop() for the added log line.

Run: python scripts/plot_training_curve.py [path/to/training_run.log]
Defaults to the most recently modified log in logs/.
"""

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))
from viz.viz_theme import SUB_FS, THEMES, TITLE_FS

ROOT = Path(__file__).parent.parent
LOGS_DIR = ROOT / "logs"
DOCS_IMG_DIR = ROOT / "docs" / "images"
DOCS_IMG_DIR.mkdir(parents=True, exist_ok=True)

VAL_RE = re.compile(r"Val - MAE: ([\d.]+)%, Avg loss: ([\d.]+)")
BEST_RE = re.compile(r"New best checkpoint \(MAE: ([\d.]+)%\)")
TEST_RE = re.compile(r"Test - MAE: ([\d.]+)%, Avg loss: ([\d.]+)")
LR_RE = re.compile(r"Learning rate reduced")


def parse_log(path: Path):
    val_mae, val_loss, best_epochs, lr_drop_epochs = [], [], [], []
    test_mae = None

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    val_line_idx = []  # file line index of each Val - MAE line, for windowing

    for i, line in enumerate(lines):
        m = VAL_RE.search(line)
        if m:
            val_mae.append(float(m.group(1)))
            val_loss.append(float(m.group(2)))
            val_line_idx.append(i)
            continue
        m = TEST_RE.search(line)
        if m:
            test_mae = float(m.group(1))

    # For each epoch, scan the window of lines up to the next Val line (or EOF)
    # for a "New best checkpoint" / LR-drop event belonging to that epoch.
    for epoch_idx, start in enumerate(val_line_idx, start=1):
        end = val_line_idx[epoch_idx] if epoch_idx < len(val_line_idx) else len(lines)
        window = lines[start:end]
        if any(BEST_RE.search(l) for l in window):
            best_epochs.append(epoch_idx)
        if any(LR_RE.search(l) for l in window):
            lr_drop_epochs.append(epoch_idx)

    return val_mae, val_loss, best_epochs, lr_drop_epochs, test_mae


def build(theme_name, val_mae, best_epochs, lr_drop_epochs, test_mae, log_name):
    theme = THEMES[theme_name]
    epochs = list(range(1, len(val_mae) + 1))
    best_epoch = best_epochs[-1] if best_epochs else None
    best_mae = val_mae[best_epoch - 1] if best_epoch else None

    fig, ax = plt.subplots(figsize=(11, 5.5), facecolor=theme["bg"])
    ax.set_facecolor(theme["bg"])

    ax.plot(epochs, val_mae, color=theme["good_color"], linewidth=1.6, zorder=2)
    ax.scatter(
        best_epochs,
        [val_mae[e - 1] for e in best_epochs],
        color=theme["good_color"],
        s=22,
        zorder=3,
        label="New best checkpoint",
    )

    for e in lr_drop_epochs:
        ax.axvline(e, color=theme["hard_color"], linestyle=":", linewidth=1, alpha=0.6)

    if best_epoch:
        ax.axvline(
            best_epoch,
            color=theme["title_color"],
            linestyle="--",
            linewidth=1,
            alpha=0.5,
        )
        ax.annotate(
            f"Best checkpoint\nepoch {best_epoch}, MAE {best_mae:.2f}%",
            xy=(best_epoch, best_mae),
            xytext=(best_epoch + len(epochs) * 0.04, best_mae + max(val_mae) * 0.15),
            fontsize=SUB_FS,
            color=theme["title_color"],
            arrowprops=dict(arrowstyle="->", color=theme["title_color"], alpha=0.7),
        )

    if test_mae is not None:
        ax.text(
            0.98,
            0.95,
            f"Test MAE (best checkpoint): {test_mae:.2f}%",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=SUB_FS,
            color=theme["caption_color"],
            bbox=dict(
                boxstyle="round,pad=0.4",
                facecolor=theme["legend_face"],
                edgecolor="none",
            ),
        )

    ax.set_xlabel("Epoch", fontsize=SUB_FS, color=theme["caption_color"])
    ax.set_ylabel("Validation MAE (%)", fontsize=SUB_FS, color=theme["caption_color"])
    ax.tick_params(colors=theme["caption_color"], labelsize=SUB_FS - 1)
    for spine in ax.spines.values():
        spine.set_color(theme["caption_color"])
        spine.set_alpha(0.3)

    fig.text(
        0.06,
        0.95,
        "Training progress",
        fontsize=TITLE_FS,
        fontweight="bold",
        color=theme["title_color"],
    )
    fig.text(
        0.06,
        0.905,
        "Validation MAE per epoch",
        fontsize=SUB_FS,
        color=theme["caption_color"],
    )

    fig.tight_layout(rect=(0, 0, 1, 0.88))
    out = DOCS_IMG_DIR / f"training_curve{theme['suffix']}.png"
    plt.savefig(out, dpi=150, facecolor=theme["bg"])
    plt.close(fig)
    print(f"Saved -> {out}")


def main():
    if len(sys.argv) > 1:
        log_path = Path(sys.argv[1])
    else:
        candidates = sorted(
            LOGS_DIR.glob("training_run*.log"), key=lambda p: p.stat().st_mtime
        )
        if not candidates:
            raise SystemExit(f"No training_run*.log found in {LOGS_DIR}")
        log_path = candidates[-1]

    print(f"Parsing: {log_path}")
    val_mae, val_loss, best_epochs, lr_drop_epochs, test_mae = parse_log(log_path)
    print(
        f"{len(val_mae)} epochs, {len(best_epochs)} best-checkpoint events, "
        f"{len(lr_drop_epochs)} LR-drop events logged, test_mae={test_mae}"
    )

    if not lr_drop_epochs:
        print(
            "Note: no LR-drop events found in this log — that logging didn't exist yet "
            "when this run was made. Future runs will show it."
        )

    for theme_name in THEMES:
        build(theme_name, val_mae, best_epochs, lr_drop_epochs, test_mae, log_path.name)


if __name__ == "__main__":
    main()
