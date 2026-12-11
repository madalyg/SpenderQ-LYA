"""Every multi-epoch output for one pair of observations.
@author: Madaly
"""

from spenderq.multi_epoch.plots import (
    plot_continuum_ratio_panels,
    # plot_recon_norm_difference,
    plot_recon_norm_ratio,
)
from spenderq.multi_epoch.ratios import (
    continuum_ratios,
    # recon_norm_differences,
    recon_norm_ratios,
    save_continuum_ratio_txt,
    save_recon_norm_ratio_txt,
)
from spenderq.multi_epoch.success_criteria import (
    PASSED_SUBDIR,
    emission_line_check,
    epoch_continuum_stability,
    format_emission_line_check,
    pair_failure_mode,
    passes_success_criteria,
    save_stats_pdf,
)
from spenderq.reconstruction.spectrum_io import plate_mjd_fiber


def compare_epochs(a, b, analysis_dir, ratios_dir, show=False, rest_frame=False, summary=None, quasar_name=""):
    """Write success criteria checks and (flux/recon) ratio outputs for epochs a and b.

    Plots and *_ratio_norm.txt go to analysis_dir. Ratio files for a pair that passes
    every check go in ratios_dir/passed-success-criteria. The rest go to ratios_dir.
    Returns the ratio txt paths and the failure mode string (empty when the pair passed).
    """
    cont_ab, cont_ba = continuum_ratios(a, b)
    for path in save_continuum_ratio_txt(a, b, cont_ab, cont_ba, analysis_dir):
        print(f"Saved {path}")

    stability_pdf = analysis_dir / f"{a.path.stem}_vs_{b.path.stem}_epoch_continuum_stability.pdf"
    rows = epoch_continuum_stability(a.wave, a.continuum, b.continuum, a.z_qso)
    save_stats_pdf(rows, f"Epoch continuum stability ({a.path.stem} / {b.path.stem})", stability_pdf)
    line_checks = []
    for epoch in (a, b):
        check = emission_line_check(epoch)
        line_checks.append(check)
        print(format_emission_line_check(check, epoch.path.name))
    passed = passes_success_criteria(rows, line_checks)
    failure = pair_failure_mode(rows, line_checks)
    if summary is not None:
        for epoch in (a, b):
            summary.write(plate_mjd_fiber(epoch.path), quasar_name, passed, failure)
    print(f"Saved {stability_pdf}")
    print("  passed" if passed else "  did not pass")
    print(f"Saved {plot_continuum_ratio_panels(a, b, cont_ab, cont_ba, analysis_dir, show)}")

    ratio_ab, ratio_ba = recon_norm_ratios(a, b)
    print(f"Saved {plot_recon_norm_ratio(a, b, ratio_ab, ratio_ba, analysis_dir, show)}")
    # Ignoring difference plots for now.
    # diff_ab, diff_ba = recon_norm_differences(a, b)
    # print(f"Saved {plot_recon_norm_difference(a, b, diff_ab, diff_ba, analysis_dir, show)}")

    # Write once. Passing files go in the subfolder, everyone else goes in ratios_dir.
    out_dir = ratios_dir / PASSED_SUBDIR if passed else ratios_dir
    other_dir = ratios_dir if passed else ratios_dir / PASSED_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    ratio_txts = save_recon_norm_ratio_txt(a, b, ratio_ab, ratio_ba, out_dir, rest_frame)
    for path in ratio_txts:
        stale = other_dir / path.name
        if stale.exists():
            stale.unlink()
        print(f"Saved {path}")
    return ratio_txts, failure
