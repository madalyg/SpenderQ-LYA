"""Figure style, spectral line markers, and saving for every plot."""

import matplotlib as mpl
import matplotlib.pyplot as plt

from spenderq.spectral_lines import ANCHOR_WINDOWS_REST, EMISSION_LINES, ION_LINES, LYA

mpl.rcParams.update({"axes.labelsize": 14, "axes.titlesize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11, "figure.titlesize": 14})


def _window_list(anchor_window):
    """One (lo, hi) pair, a sequence of them, or none.
    """
    if anchor_window is None:
        return []
    if len(anchor_window) == 2 and isinstance(anchor_window[0], (int, float)):
        return [tuple(anchor_window)]
    windows = []
    for window in anchor_window:
        windows.extend(_window_list(window))
    return windows


def _same_window(a, b):
    return abs(a[0] - b[0]) < 0.5 and abs(a[1] - b[1]) < 0.5


def mark_lines(ax, z_qso=0.0, labeled=tuple(ION_LINES), label_y=None, anchor_window=None, anchor_windows=None):
    """Draw Lya, the ION_LINES doublets, the other emission lines, and the anchor windows.

    N V, Si IV, and C IV stay red. The remaining emission lines are grey.
    Pass z_qso=0 for a rest-frame axis. 
    Windows that entered the scale factor are green. The other candidate windows are light grey.
    """
    scale = 1.0 + z_qso
    ax.axvline(LYA * scale, color="tab:purple", ls="--", lw=0.9, label="Ly-alpha")
    for waves in ION_LINES.values():
        for wave in waves:
            ax.axvline(wave * scale, color="tab:red", ls=":", lw=0.9)
    y = ax.get_ylim()[1] if label_y is None else label_y
    x_lo, x_hi = ax.get_xlim()
    for ion in labeled:
        x_ion = ION_LINES[ion][0] * scale
        if x_lo < x_ion < x_hi:
            ax.text(x_ion, y, ion, color="tab:red", fontsize=14, va="top")
    for name, center in EMISSION_LINES:
        if name == "Lyα" or name in ION_LINES:
            continue
        x_line = center * scale
        if not (x_lo < x_line < x_hi):
            continue
        ax.axvline(x_line, color="0.45", ls=":", lw=0.9)
        ax.text(x_line, y, name, color="0.45", fontsize=12, va="top")
    used = _window_list(anchor_window)
    # Candidate windows are grey. Every window included in the scale factor is green.
    spans = _window_list(anchor_windows) or list(ANCHOR_WINDOWS_REST)
    for lo, hi in spans:
        # Above the axes background (zorder 1) and below the spectra (zorder 2).
        chosen = any(_same_window((lo, hi), window) for window in used)
        ax.axvspan(
            lo * scale, hi * scale,
            color="lime" if chosen else "#d9d9d9",
            alpha=0.45 if chosen else 0.85,
            zorder=1, lw=0,
        )


def finish_figure(fig, outpath, show=False):
    """Save fig at 200 dpi, then show it or close it."""
    fig.savefig(outpath, dpi=200, bbox_inches="tight", pad_inches=0.15)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return outpath
