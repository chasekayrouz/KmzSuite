"""Native DAD cell geometry and display-only absorbance mapping."""
import math
import numpy as np


L_LOW_END = 98
L_HIGH_END = 20
L_ANCHOR_MAX = 65


def cell_edges(centres):
    half = np.diff(centres) / 2
    return np.r_[centres[0] - half[0], centres[:-1] + half, centres[-1] + half[-1]]


def nearest_cell(edges, position):
    if not edges[0] <= position <= edges[-1]:
        return None
    # At a midpoint, prefer the earlier acquired sample.
    return int(edges[1:-1].searchsorted(position))


def overlapping_cells(edges, window):
    """Half-open slice of native cells with positive width in the view."""
    start = int(edges[1:].searchsorted(window[0], side='right'))
    stop = int(edges[:-1].searchsorted(window[1]))
    return start, stop


def reduce_rows(values, edges, pixel_edges):
    """Mean native mAU across each physical wavelength bin, independently per scan.

    Split bins at acquired edges; each resulting interval has constant absorbance.
    Input pixel edges are increasing and clipped to the acquired extent.
    """
    inner = edges[edges.searchsorted(pixel_edges[0], side='right'):edges.searchsorted(pixel_edges[-1])]
    cuts = np.union1d(pixel_edges, inner)
    cells = edges[1:].searchsorted(cuts[:-1], side='right')
    weighted = values[:, cells] * np.diff(cuts)
    return np.add.reduceat(weighted, cuts.searchsorted(pixel_edges[:-1]), axis=1) / np.diff(pixel_edges)


def color_limits(windows):
    """Exact pooled percentiles: None without a finite value; v ± 1 when they coincide."""
    if not windows:
        return None
    values = np.concatenate(windows, axis=None)
    if not np.isfinite(values).all():
        values = values[np.isfinite(values)]
    if not values.size:
        return None
    low, high = np.percentile(values, (.5, 99.5), overwrite_input=True)
    return (low - 1, high + 1) if low == high else (low, high)


def format_limits(limits):
    low, high = (v + 0.0 for v in limits)
    labels = tuple(f'{v:.0f}' if abs(v) >= 100 else f'{v:.3g}' for v in (low, high))
    for digits in (4, 5, 6):
        if labels[0] != labels[1]:
            break
        labels = tuple(f'{v:.{digits}g}' for v in (low, high))
    return labels


def physical_rows(lo, hi, scale, offset):
    """Device-aligned wavelength bins intersecting the acquired view (Y increases upward)."""
    top = math.floor(hi * scale + offset)
    bottom = math.ceil(lo * scale + offset)
    step = -1 / scale
    start = (bottom - offset) / scale
    rows = bottom - top
    # Roundoff at an integer device edge can add a completely empty outer bin.
    if rows > 1 and start + step <= lo:
        start += step
        rows -= 1
    if rows > 1 and start + (rows - 1) * step >= hi:
        rows -= 1
    return start, step, rows


def color_ramp(color: str) -> np.ndarray:
    """Source-color tints and shades with the same CIE lightness scale for every hue."""
    rgb = np.array(list(bytes.fromhex(color.removeprefix('#')))) / 255
    source = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    luminance = source @ [.2126, .7152, .0722]
    cap = ((L_ANCHOR_MAX + 16) / 116) ** 3
    if luminance > cap:
        source *= cap / luminance
        luminance = cap
    lightness = np.linspace(L_LOW_END, L_HIGH_END, 256)[:, None]
    target = ((lightness + 16) / 116) ** 3
    tints = source + (1 - source) * (target - luminance) / (1 - luminance)
    # Black uses only the tint branch.
    shades = source * target / max(luminance, 1e-12)
    linear = np.where(target >= luminance, tints, shades)
    srgb = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - .055)
    return np.rint(255 * srgb).astype(np.uint8)
