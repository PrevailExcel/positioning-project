"""
src/visualisation/plot_utils.py
────────────────────────────────
Shared matplotlib style configuration and helper functions
used across all dataset analysis modules.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config as cfg


def apply_dark_style():
    """Apply the project-wide dark theme to matplotlib."""
    plt.rcParams.update({
        'figure.facecolor':  cfg.DARK_BG,
        'axes.facecolor':    cfg.PANEL_BG,
        'axes.edgecolor':    cfg.GRID_COLOR,
        'axes.labelcolor':   cfg.TEXT_COLOR,
        'axes.titlecolor':   cfg.TEXT_COLOR,
        'axes.titlesize':    12,
        'axes.labelsize':    10,
        'xtick.color':       cfg.MUTED,
        'ytick.color':       cfg.MUTED,
        'xtick.labelsize':   8,
        'ytick.labelsize':   8,
        'grid.color':        cfg.GRID_COLOR,
        'grid.linewidth':    0.6,
        'text.color':        cfg.TEXT_COLOR,
        'legend.facecolor':  cfg.PANEL_BG,
        'legend.edgecolor':  cfg.GRID_COLOR,
        'legend.labelcolor': cfg.TEXT_COLOR,
        'font.family':       'DejaVu Sans',
        'figure.dpi':        cfg.PLOT_DPI,
    })


def save_figure(fig, filename, tight=True):
    """Save figure to the outputs directory."""
    path = os.path.join(cfg.OUTPUT_DIR, filename)
    if tight:
        fig.savefig(path, dpi=cfg.PLOT_DPI, bbox_inches='tight')
    else:
        fig.savefig(path, dpi=cfg.PLOT_DPI)
    plt.close(fig)
    print(f"  Saved: {filename}")
    return path


def env_shade(ax, transitions, alpha=0.10):
    """
    Shade axis background by environment type.

    Parameters
    ----------
    ax : matplotlib Axes
    transitions : list of (t_start, t_end, env_type, description)
        env_type in {'indoor', 'transition', 'outdoor'}
    alpha : float
    """
    color_map = {
        'indoor':     cfg.ACCENT1,
        'transition': cfg.ACCENT3,
        'outdoor':    cfg.ACCENT2,
    }
    for ts, te, etype, _ in transitions:
        ax.axvspan(ts, te, alpha=alpha, color=color_map.get(etype, cfg.MUTED), zorder=0)


def env_legend_patches():
    """Return legend patches for indoor/transition/outdoor shading."""
    return [
        mpatches.Patch(color=cfg.ACCENT1, alpha=0.5, label='Indoor'),
        mpatches.Patch(color=cfg.ACCENT3, alpha=0.5, label='Transition'),
        mpatches.Patch(color=cfg.ACCENT2, alpha=0.5, label='Outdoor'),
    ]


def rssi_colormap():
    """Gradient colormap for RSSI visualisation (weak→strong)."""
    return LinearSegmentedColormap.from_list(
        'rssi', [cfg.ACCENT3, cfg.ACCENT1, cfg.ACCENT2], N=256
    )


def error_colormap():
    """Red–yellow–green colormap for position error (high→low)."""
    return 'RdYlGn_r'


def annotate_box(ax, text, x, y, transform=None):
    """Add a text box annotation in the project style."""
    kw = dict(transform=transform) if transform else {}
    ax.text(
        x, y, text,
        fontsize=9, color=cfg.TEXT_COLOR,
        bbox=dict(
            boxstyle='round,pad=0.5',
            facecolor=cfg.PANEL_BG,
            edgecolor=cfg.GRID_COLOR,
            alpha=0.92,
        ),
        **kw,
    )
