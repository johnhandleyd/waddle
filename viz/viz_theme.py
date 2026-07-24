"""Shared light/dark theme system for portfolio showcase graphics.

Used by scripts/make_preprocessing_showcase.py and prediction_showcase.py
so both stay visually consistent as a pair.
"""

TITLE_FS = 15
SUB_FS = 10.5

THEMES = {
    "light": dict(
        suffix="",
        bg="white",
        title_color="#111111",
        caption_color="#444444",
        badge_bg="#1d3557",
        badge_text="white",
        legend_face="white",
        legend_text="black",
        good_color="#2a9d8f",
        hard_color="#e63946",
    ),
    "dark": dict(
        suffix="_dark",
        bg="#0d1117",
        title_color="#f5f5f5",
        caption_color="#aab2bd",
        badge_bg="#4cc9f0",
        badge_text="#0d1117",
        legend_face="#161b22",
        legend_text="#f5f5f5",
        good_color="#4cc9f0",
        hard_color="#ff6b6b",
    ),
}


def step_badge(ax, n, theme):
    ax.text(
        0.0,
        1.12,
        f"{n}",
        transform=ax.transAxes,
        fontsize=15,
        fontweight="bold",
        color=theme["badge_text"],
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="circle,pad=0.35", facecolor=theme["badge_bg"], edgecolor="none"
        ),
    )


def title_and_caption(ax, title, caption, theme):
    ax.set_title(
        title,
        fontsize=TITLE_FS,
        fontweight="bold",
        loc="left",
        pad=14,
        color=theme["title_color"],
    )
    ax.text(
        0,
        -0.05,
        caption,
        transform=ax.transAxes,
        fontsize=SUB_FS,
        va="top",
        color=theme["caption_color"],
    )
