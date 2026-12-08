"""Rest-frame line wavelengths and plot windows shared by the individual-epoch and
multi-epoch analyses."""

LYA = 1215.67
LYB = 1026.00
ION_LINES = {
    "N V": (1238.82, 1242.80),
    "Si IV": (1393.755, 1402.770),
    "C IV": (1548.1950, 1550.770),
}

def _midpoint(pair):
    return 0.5 * (pair[0] + pair[1])


# Strong rest-frame emission lines. Blends use the doublet midpoint.
# Neighbors are more than 5000 km/s apart, so a ±2500 km/s window on one line
# does not include pixels from the next line. One miss still passes, including
# when Mg II is outside the spectrum and only 9 lines are scored.
EMISSION_LINES = (
    ("Lyα", LYA),
    ("N V", _midpoint(ION_LINES["N V"])),
    ("O I", 1304.35),
    ("C II", 1335.30),
    ("Si IV", _midpoint(ION_LINES["Si IV"])),
    ("C IV", _midpoint(ION_LINES["C IV"])),
    ("He II", 1640.42),
    ("Al III", 1857.40),
    ("C III]", 1908.73),
    ("Mg II", 2798.75),
)
# Upper edge sits past 1725 Å so the 1701–1725 anchor and its tick are inside the axes.
RECON_PLOT_XLIM_REST = (1000.0, 1800.0)

# Continuum anchors, rest frame. 1275–1289 and 1445–1455 are checked for
# absorption before they rescale the continuum. 1677–1701 and 1701–1725 always enter.
ANCHOR_WINDOWS_REST = (
    (1275.0, 1289.0),
    (1445.0, 1455.0),
    (1677.0, 1701.0),
    (1701.0, 1725.0),
)


def lya_region_observed(z_qso):
    """Return observed-frame bounds for the Lyα forest region (Lyβ–Lyα rest)."""
    return LYB * (1.0 + z_qso), LYA * (1.0 + z_qso)
