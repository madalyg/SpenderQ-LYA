"""Success criteria for SpenderQ continuum reconstructions.

Cntinuum stability check returns one row per continuum_regions band with the median
and 16–84% percentiles. 
The emission line check scores the raw spectrum against its reconstruction at every emission line.
Both checks must pass for a spectrum to pass. 

@author: Madaly
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from spenderq.continuum_regions import REGIONS
from spenderq.spectral_lines import EMISSION_LINES

RATIO_LO, RATIO_HI = 0.0, 5.0
MIN_PIX = 5
# A band is 90% identical when the  continuum is at least 90% of the spectrum.
SIMILAR = 0.9
PASSED_SUBDIR = "passed-success-criteria"
RECON_STABILITY_CHECK = "recon stability"
EMISSION_LINE_CHECK = "emission lines"

# Speed of light, km/s
C_KMS = 2.998e5
# Half width of the window on each side of a line, in km/s.
LINE_HALF_WIDTH_KMS = 2500
# A side matches when its brighter pixels sit within line_tol % of the recon.
LINE_TOL = 0.10
# Read the flux/recon list here so absorbed pixels do not set the score.
LINE_PERCENTILE = 75
# A spectrum passes when the matched count reaches this fraction of the lines it
# has, rounded down to a whole line. 
LINE_FRACTION = 0.9
# One side needs this many good pixels before the line is scored.
LINE_MIN_SIDE_PIX = 5


def safe_ratio(num, den):
    """num / den, NaN where either is non-finite or den is zero."""
    return np.divide(
        num, den,
        out=np.full_like(num, np.nan, dtype=float),
        where=np.isfinite(num) & np.isfinite(den) & (den != 0),
    )


def region_ratio_stats(wave_obs, ratio, z):
    """Median, 16th and 84th percentile of a ratio spectrum in each band of REGIONS."""
    wave_rest = wave_obs / (1.0 + z)
    good = np.isfinite(ratio) & (ratio > RATIO_LO) & (ratio < RATIO_HI)
    rows = []
    for region in REGIONS:
        mask = region.mask_fn(wave_rest, wave_obs, good)
        if mask.sum() < MIN_PIX:
            continue
        r = ratio[mask]
        rows.append({
            "region_id": region.region_id,
            "region": region.label,
            "n_pix": int(mask.sum()),
            "median": float(np.median(r)),
            "p16": float(np.percentile(r, 16)),
            "p84": float(np.percentile(r, 84)),
            "min": float(r.min()),
            "max": float(r.max()),
        })
    return rows


def epoch_continuum_stability(wave_obs, cont_a, cont_b, z):
    """Ratio of two epochs' independent reconstructions. a median near 1 means
    the model identified the same underlying continuum for both epochs."""
    return region_ratio_stats(wave_obs, safe_ratio(cont_a, cont_b), z)


def _identical(median):
    """Fraction shared by the two continua: 1 when the ratio is 1, 0.9 when it is 0.9 or 1/0.9."""
    if not np.isfinite(median) or median <= 0:
        return 0.0
    return min(median, 1.0 / median)


def reconstructions_similar(rows, minimum=SIMILAR):
    """True when every checked band except Full is at least `minimum` identical.

    A band with too few pixels is skipped, not failed.
    """
    checked = [row for row in rows if row["region_id"] != "full"]
    return bool(checked) and all(_identical(row["median"]) >= minimum for row in checked)


def score_emission_lines(wave_rest, ratio, tolerance=LINE_TOL, percentile=LINE_PERCENTILE, fraction=LINE_FRACTION):
    """Score each emission line from a rest-frame flux/continuum ratio.

    A line matches when at least one side does. A line with both sides outside
    the spectrum is not counted. A line with one side outside is scored on the
    side that is present. Pixels where `ratio` is not finite are ignored.

    The matched count must be >= `fraction` of the lines in range, rounded down
    to a whole line, so 8 of 9 passes and 7 of 9 does not. No lines in range is
    a failure.
    """
    usable = np.isfinite(wave_rest) & np.isfinite(ratio)
    lines = []
    for name, center in EMISSION_LINES:
        half = center * LINE_HALF_WIDTH_KMS / C_KMS
        window = usable & (wave_rest > center - half) & (wave_rest < center + half)
        sides = {}
        for side, mask in (
            ("blue", window & (wave_rest < center)),
            ("red", window & (wave_rest >= center)),
        ):
            values = ratio[mask]
            if values.size < LINE_MIN_SIDE_PIX:
                sides[side] = None
            else:
                sides[side] = float(np.percentile(values, percentile))
        present = [value for value in sides.values() if value is not None]
        if not present:
            matched = None
        else:
            matched = any(abs(value - 1.0) < tolerance for value in present)
        lines.append({
            "name": name,
            "center": center,
            "blue": sides["blue"],
            "red": sides["red"],
            "matched": matched,
        })

    tested = [line for line in lines if line["matched"] is not None]
    n_matched = sum(bool(line["matched"]) for line in tested)
    n_tested = len(tested)
    passed = (
        n_tested > 0
        and n_matched > 0
        and n_matched >= int(np.floor(fraction * n_tested)) # np.floor rounds down to the nearest int
    )
    return {
        "passed": passed,
        "fraction": n_matched / n_tested if n_tested else 0.0,
        "n_matched": n_matched,
        "n_tested": n_tested,
        "lines": lines,
    }


def emission_line_check(epoch, tolerance=LINE_TOL, percentile=LINE_PERCENTILE, fraction=LINE_FRACTION):
    """Score each emission line against this epoch's reconstruction. Either side can match."""
    return score_emission_lines(
        epoch.wave / (1.0 + epoch.z_qso),
        epoch.recon_norm,
        tolerance=tolerance,
        percentile=percentile,
        fraction=fraction,
    )


def format_emission_line_check(check, spectrum_name):
    """Text report per line. Side values are the 75th percentile of flux/recon."""
    rows = [f"  {spectrum_name}: {check['n_matched']}/{check['n_tested']} emission lines matched"]
    for line in check["lines"]:
        if line["matched"] is None:
            rows.append(f"    {line['name']}: not in spectrum")
            continue
        status = "match" if line["matched"] else "off"
        blue = "out" if line["blue"] is None else f"{line['blue']:.2f}"
        red = "out" if line["red"] is None else f"{line['red']:.2f}"
        rows.append(f"    {line['name']}: blue {blue}, red {red} — {status}")
    return "\n".join(rows)


def passes_success_criteria(rows, line_checks):
    """Whether a pair's ratio files go in passed-success-criteria.

    The two continua must agree, and each epoch's raw emission lines must match
    its own reconstruction. `line_checks` holds one emission_line_check result per epoch.
    """
    return reconstructions_similar(rows) and all(check["passed"] for check in line_checks)


def pair_failure_mode(rows, line_checks):
    """Check names that kept a pair out of the passed folder, or "" when it passed.

    The same string applies to both epochs: the pair is saved together.
    """
    failed = []
    if not reconstructions_similar(rows):
        failed.append(RECON_STABILITY_CHECK)
    if not all(check["passed"] for check in line_checks):
        failed.append(EMISSION_LINE_CHECK)
    return ", ".join(failed)


def _region_label(label):
    """Break a band name before its wavelength range so the table cell shows both lines."""
    if " (" in label:
        name, rest = label.split(" (", 1)
        return f"{name}\n({rest}"
    return label


def save_stats_pdf(rows, title, outpath):
    """Write one success criteria table to a PDF in the quasar analysis folder.

    Returns whether the two reconstructions are similar.
    """
    outpath = Path(outpath)
    columns = ["Region", "n", "median", "16%", "84%"]
    if rows:
        cells = [
            [
                _region_label(row["region"]),
                f"{row['n_pix']}",
                f"{row['median']:.3f}",
                f"{row['p16']:.3f}",
                f"{row['p84']:.3f}",
            ]
            for row in rows
        ]
    else:
        cells = [["no band with\nenough pixels", "—", "—", "—", "—"]]

    n_rows = len(cells) + 1
    fig_h = 0.52 * n_rows + 0.7
    fig = plt.figure(figsize=(8.5, max(3.2, fig_h)))
    ax = fig.add_axes([0.05, 0.16, 0.90, 0.74])
    ax.axis("off")
    fig.suptitle(title, fontsize=11, x=0.05, ha="left")
    table = ax.table(
        cellText=cells,
        colLabels=columns,
        loc="upper center",
        cellLoc="center",
        colWidths=[0.46, 0.12, 0.14, 0.14, 0.14],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    # Matplotlib sizes rows for one line and ignores breaks inside a cell.
    row_height = table._approx_text_height() * 2.6
    for (r, c), cell in table.get_celld().items():
        cell.set_height(row_height)
        text = cell.get_text()
        if c == 0:
            text.set_ha("left")
        if r == 0:
            cell.set_facecolor("#e6e6e6")
            text.set_weight("bold")
    similar = reconstructions_similar(rows)
    similar_or_not = (
        "Reconstructions are similar across the 2 observations (>= 90% identical in every band except Full)."
        if similar else
        "Reconstructions are not similar across the 2 observations."
    )
    fig.text(
        0.05,
        0.04,
        similar_or_not + "\n"
        "n is the number of wavelength pixels in the band.\n"
        "16% and 84% are the 16th and 84th percentiles of the continuum ratio.",
        fontsize=9,
        ha="left",
        va="bottom",
    )
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return similar
