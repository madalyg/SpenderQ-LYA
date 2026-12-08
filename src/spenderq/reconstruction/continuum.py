"""SpenderQ continuum reconstruction of one epoch on SpenderQ's observed wavelength grid."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from spenderq import util as U
from spenderq.desi_qso import DESI
from spenderq.reconstruction.spectrum_io import load_sdss_like_spectrum
from spenderq.spectral_lines import EMISSION_LINES

from scipy.ndimage import median_filter


@dataclass
class EpochReconstruction:
    """One spectrum and its SpenderQ continuum, all on SpenderQ's observed grid."""

    path: Path
    z_qso: float
    norm: float                  # flux scale divided out before reconstruction
    wave: np.ndarray             # observed wavelength [Å]
    flux: np.ndarray
    ivar: np.ndarray
    continuum: np.ndarray
    recon_norm: np.ndarray       # flux / continuum
    recon_norm_err: np.ndarray
    weight_clipped: np.ndarray   # ivar after SpenderQ zeroed Lyα-forest pixels
    anchor_window: tuple         # rest-frame windows that entered the scale, or None
    anchor_windows: tuple        # candidate windows, in the order they are tried


def normalize_spectrum(wave_obs, flux, ivar, z_qso):
    """Normalize near a clean continuum window (free of absorption). Divides the entire dereddended spectrum by
    the median flux in the normalization window.
    
    #1445-1455 chosen as the normalization window because it is in the main anchor band (1450 Å) and is not affected by Lya absorption.
    #1700-1705 chosen as the backup normalization window because it is used by SpenderQ's high-z training spectra, where it's noted 
    that CIII absorption there is small.
    """
    
    wave_rest = wave_obs / (1.0 + z_qso)
    # Anchor bands in mostly line-free continuum (1450 A main, 1700 A backup)
   # windows = [(1445.0, 1455.0), (1700.0, 1705.0)]
    windows = [(1445.0, 1455.0), (1701.0, 1725.0), (1677.0, 1701.0), (1280, 1284)] # Regions A, B, C used in Rodríguez Hidalgo et al. (2020)




    norm = np.nan
    for lo, hi in windows:
        use = (wave_rest > lo) & (wave_rest < hi) & np.isfinite(flux) & (ivar > 0)
        if np.count_nonzero(use) > 5:
            norm = np.nanmedian(flux[use])
            break

    if not np.isfinite(norm) or norm == 0:
        use = np.isfinite(flux) & (ivar > 0)
        norm = np.nanmedian(flux[use])

    # Dividing flux by norm scales ivar by 1/(norm)^2 so S/N is unchanged.
    return flux / norm, ivar * norm**2, norm


def resample_to_spenderq_grid(wave_obs, flux, ivar):
    """Interpolate a single spectrum onto SpenderQ's DESI wavelength grid."""
    # SpenderQ was trained on fixed observed wavelength bins (DESI). SDSS must land on the same grid
    wave_grid = np.asarray(DESI._wave_obs, dtype=float)
    good = np.isfinite(wave_obs) & np.isfinite(flux) & np.isfinite(ivar)
    good &= ivar > 0 # Check values are finite and that ivar > 0

    order = np.argsort(wave_obs[good])
    wave_in = wave_obs[good][order]
    flux_in = flux[good][order]
    ivar_in = ivar[good][order]

    flux_grid = np.interp(wave_grid, wave_in, flux_in, left=np.nan, right=np.nan)
    ivar_grid = np.interp(wave_grid, wave_in, ivar_in, left=0.0, right=0.0)

    # Outside SDSS coverage, flux/weight = 0 so SpenderQ ignores those pixels.
    bad = ~np.isfinite(flux_grid)
    flux_grid[bad] = 0.0
    ivar_grid[bad] = 0.0

    return wave_grid, flux_grid.astype(np.float32), ivar_grid.astype(np.float32)


# 1275–1289 is 1280–1284 widened by 5 Å. 1445–1455 is the 1450 Å anchor.
# Each is dropped when its flux is absorbed. 1677–1701 and 1701–1725 always stay.
_BLUE_ANCHOR = (1275.0, 1289.0)
_RED_ANCHOR = (1445.0, 1455.0)
_RED_WING_ANCHORS = ((1677.0, 1701.0), (1701.0, 1725.0))
# Pixels immediately outside the window on each side, compared with the interior.
_ANCHOR_SIDE_PIXELS = 20
# Interior median below this fraction of the side median counts as absorption.
_ANCHOR_ABSORPTION = 0.90
# A side band stops before this line. The 1275–1289 window's red side is the one that walks toward it.
_OI_REST = dict(EMISSION_LINES)["O I"]


def _side_indices(wave, edge, direction, n, oi=_OI_REST):
    """Nearest `n` pixels outside `edge` that do not cross the O I line.

    Returns None when the spectrum does not have `n` pixels on that side.
    A side that reaches O I first uses the pixels that fit short of the line.
    """
    if direction == "right":
        blocked = edge < oi
        limit = oi if blocked else np.inf
        chosen = np.flatnonzero((wave >= edge) & (wave < limit))[:n]
    else:
        blocked = edge > oi
        limit = oi if blocked else -np.inf
        chosen = np.flatnonzero((wave <= edge) & (wave > limit))[-n:]
    if chosen.size == 0 or (not blocked and chosen.size < n):
        return None
    return chosen


def anchor_is_absorbed(wave_rest, flux, ivar, lo, hi, side_pixels=_ANCHOR_SIDE_PIXELS, floor=_ANCHOR_ABSORPTION):
    """True when the median flux inside (lo, hi) is below `floor` times the sides.

    Each side is the nearest `side_pixels` good pixels, stopping before the O I
    line at 1304.35 Å. A window without enough pixels to test is not called absorbed.
    """
    good = np.isfinite(wave_rest) & np.isfinite(flux) & (ivar > 0)
    order = np.flatnonzero(good)
    if order.size == 0:
        return False
    wave = wave_rest[order]
    values = flux[order]
    rank = np.argsort(wave)
    wave = wave[rank]
    values = values[rank]
    inside = (wave > lo) & (wave < hi)
    left = _side_indices(wave, lo, "left", side_pixels)
    right = _side_indices(wave, hi, "right", side_pixels)
    if inside.sum() <= 5 or left is None or right is None:
        return False
    side = np.concatenate([values[left], values[right]])
    side_median = np.median(side)
    if not np.isfinite(side_median) or side_median <= 0:
        return False
    return np.median(values[inside]) < floor * side_median


def rescale_continuum_to_flux(wave_obs, flux, continuum, ivar, z_qso):
    """Rescale continuum by the average scale of the valid continuum windows.

    Each valid window (more than 5 good pixels) contributes
    median(flux) / median(continuum). The scale factor is the mean of those
    ratios, so the continuum-normalized spectrum sits near 1 across the windows
    that entered the average.

    1275–1289 and 1445–1455 are checked for absorption against the 20 pixels on
    either side, stopping short of the O I line. A window whose median flux is
    under 90% of those sides is left out. If both are absorbed, only 1677–1701
    and 1701–1725 are used. Those two always enter the average.

    Based on regions A, B, and C used in:
    Rodríguez Hidalgo, P., Khatri, A. M., Hall, P. B., Haas, S., Quintero, C., Khatu, V., Kowash, G., & Murray, N. (2020).
    Survey of extremely high-velocity outflows in Sloan Digital Sky Survey quasars. The Astrophysical Journal, 896(2), 151. https://doi.org/10.3847/1538-4357/ab9198
    """
    wave_rest = wave_obs / (1.0 + z_qso)
    candidates = (_BLUE_ANCHOR, _RED_ANCHOR, *_RED_WING_ANCHORS)
    windows = [
        window for window in (_BLUE_ANCHOR, _RED_ANCHOR)
        if not anchor_is_absorbed(wave_rest, flux, ivar, *window)
    ]
    windows.extend(_RED_WING_ANCHORS)

    scales = []
    used = []
    for lo, hi in windows:
        m = (wave_rest > lo) & (wave_rest < hi) & np.isfinite(flux) & np.isfinite(continuum) & (ivar > 0) & (continuum > 0)
        if m.sum() <= 5:
            continue
        window_scale = np.nanmedian(flux[m]) / np.nanmedian(continuum[m])
        if np.isfinite(window_scale) and window_scale != 0:
            scales.append(float(window_scale))
            used.append((float(lo), float(hi)))
    if scales:
        scale = float(np.mean(scales))
        used = tuple(used)
    else:
        scale = 1.0
        used = None
    return continuum * scale, scale, used, candidates


def rebin_reconstruction_to_observed(wave_rest_model, recon_rest, wave_obs, z_qso):
    # Model output is in restframe. Shift to this spectrum's observed wavelengths before comparing to data
    wave_model_obs = wave_rest_model * (1.0 + z_qso)
    try:
        return U.trapz_rebin(wave_model_obs, recon_rest, xnew=wave_obs)
    except ValueError:
        return np.interp(wave_obs, wave_model_obs, recon_rest, left=np.nan, right=np.nan)


def run_spenderq(model, wave_obs, flux, ivar, z_qso):
    """Return the observed-frame continuum and the ivar left after Lyα clipping."""
    spec = torch.from_numpy(flux[None, :])
    weight = torch.from_numpy(ivar[None, :])
    z = torch.tensor([z_qso], dtype=torch.float32)

    weight_after_lya_clip = weight.clone()
    # eval() iteratively zeroes weights on Lya forest pixels so the recon fits the continuum
    _, recon = model.eval(spec, weight_after_lya_clip, z)

    continuum = rebin_reconstruction_to_observed(
        model.wave_recon(), np.asarray(recon[0]), wave_obs, z_qso
    )
    continuum, _, anchor_window, anchor_windows = rescale_continuum_to_flux(
        wave_obs, flux, continuum, ivar, z_qso
    )
    return continuum, np.asarray(weight_after_lya_clip[0]), anchor_window, anchor_windows



def mask_spikes(flux, err, width=20, nsig=3.0): # Width 20 to catch spikes without spikes domimnating median
    med = median_filter(flux, size=width)
    mad = median_filter(np.abs(flux - med), size = width, mode = "nearest") # Local median (median distance from the median)
    #bad = np.abs(flux - med) > nsig * 1.4826 * mad # Mask bad pixels above or below
    #bad = flux < med - nsig * mad
    #bad |= ~np.isfinite(flux) | ~(err > 0)
    scale = 1.4826 * mad  # MAD converted to a standard deviation
    bad = (flux > med + 5.0 * scale) | (flux < med - 2.0 * scale)
    bad |= ~np.isfinite(flux) | ~(err > 0)
    return bad, med


def reconstruct_epoch(path, z_qso, model):
    """Load one FITS spectrum, reconstruct its continuum with model (a SpenderQ reconstruction model),
    and divide the flux by that continuum."""
    wave_obs, flux, ivar = load_sdss_like_spectrum(path, z_qso)
   
    err = 1.0 / np.sqrt(ivar) # Error = 1 / sqrt(ivar)
    bad, med = mask_spikes(flux, err) # Mask bad pixels
    flux[bad] = med[bad] # Replace bad pixels with median
    ivar[bad] = 0 # Set ivar to 0 for bad pixels

    flux, ivar, norm = normalize_spectrum(wave_obs, flux, ivar, z_qso)
    wave, flux, ivar = resample_to_spenderq_grid(wave_obs, flux, ivar)
    continuum, weight_clipped, anchor_window, anchor_windows = run_spenderq(
        model, wave, flux, ivar, z_qso
    )

    good = np.isfinite(continuum) & (continuum != 0) & (ivar > 0)
    recon_norm = np.full_like(flux, np.nan, dtype=float)
    recon_norm_err = np.full_like(flux, np.nan, dtype=float)
    recon_norm[good] = flux[good] / continuum[good]
    recon_norm_err[good] = 1.0 / np.sqrt(ivar[good]) / np.abs(continuum[good])

    return EpochReconstruction(
        path=Path(path),
        z_qso=z_qso,
        norm=norm,
        wave=wave,
        flux=flux,
        ivar=ivar,
        continuum=continuum,
        recon_norm=recon_norm,
        recon_norm_err=recon_norm_err,
        weight_clipped=weight_clipped,
        anchor_window=anchor_window,
        anchor_windows=anchor_windows,
    )
