"""AND filters over indexed MS2 scans. Blank fields are ignored.

Listed fragments and neutral losses share one tolerance, unit and minimum share
of the base peak, and a scan needs all of them or any of them. A neutral loss L
is a peak at the stored precursor m/z − L. That is a difference of stored m/z
values and is never scaled by charge.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kmz2viewer.model import Ms2Scan

MAX_ION_RULES = 16


@dataclass
class ScanFilter:
    precursor_mz: float | None = None
    precursor_tolerance: float = 20.0
    precursor_unit: str = "ppm"
    fragment_mz: tuple[float, ...] = ()
    neutral_loss: tuple[float, ...] = ()
    match_any: bool = False
    fragment_tolerance: float = 20.0
    fragment_unit: str = "ppm"
    fragment_min_percent: float = 0.0
    rt_min: float | None = None
    rt_max: float | None = None


def mass_window(center: float, tolerance: float, unit: str) -> tuple[float, float]:
    if tolerance < 0:
        raise ValueError("Tolerance cannot be negative.")
    if unit == "ppm":
        delta = tolerance * 1e-6
        return center * (1.0 - delta), center * (1.0 + delta)
    if unit == "Da":
        return center - tolerance, center + tolerance
    raise ValueError(f"Unknown tolerance unit: {unit}")


def scan_matches(scan: Ms2Scan, spec: ScanFilter) -> bool:
    if spec.precursor_mz is not None:
        if scan.precursor_mz is None or not np.isfinite(scan.precursor_mz):
            return False
        lower, upper = mass_window(spec.precursor_mz, spec.precursor_tolerance, spec.precursor_unit)
        if not (lower <= scan.precursor_mz <= upper):
            return False
    if spec.rt_min is not None:
        if not np.isfinite(scan.rt_min) or scan.rt_min < spec.rt_min:
            return False
    if spec.rt_max is not None:
        if not np.isfinite(scan.rt_min) or scan.rt_min > spec.rt_max:
            return False
    if spec.fragment_mz or spec.neutral_loss:
        found = _ions_found(scan, spec)
        return any(found) if spec.match_any else all(found)
    return True


def _ions_found(scan: Ms2Scan, spec: ScanFilter) -> list[bool]:
    """One answer per listed fragment, then per neutral loss. One peak may satisfy several."""
    precursor = scan.precursor_mz
    stated = precursor is not None and np.isfinite(precursor)
    centers = [*spec.fragment_mz, *(precursor - loss if stated else None for loss in spec.neutral_loss)]
    # A loss is false without a stored precursor, or when it leaves no positive m/z.
    usable = [
        index for index, center in enumerate(centers)
        if center is not None and (index < len(spec.fragment_mz) or center > 0)
    ]
    windows = [mass_window(centers[index], spec.fragment_tolerance, spec.fragment_unit) for index in usable]
    found = [False] * len(centers)
    for index, observed in zip(usable, _window_maxima(scan.mz, scan.intensity, windows)):
        if observed <= 0:
            continue
        if spec.fragment_min_percent > 0:
            if scan.base_peak_intensity <= 0:
                continue
            # Scaled products, so that exactly 7% of the base peak passes a 7% minimum.
            if observed * 100.0 < scan.base_peak_intensity * spec.fragment_min_percent:
                continue
        found[index] = True
    return found


def _window_maxima(mz: np.ndarray, intensity: np.ndarray, windows: list[tuple[float, float]]) -> list[float]:
    """The highest finite intensity in each inclusive window, or 0."""
    if not windows:
        return []
    if mz.size > 1 and not np.all(np.diff(mz) >= 0):
        # Unsorted, or a value that is not a number, which would mislead the binary search.
        finite = np.isfinite(mz)
        mz, intensity = mz[finite], intensity[finite]
        order = np.argsort(mz, kind="mergesort")
        mz, intensity = mz[order], intensity[order]
    maxima = []
    for lower, upper in windows:
        observed = 0.0
        if mz.size and not upper < lower:
            left = int(np.searchsorted(mz, lower, side="left"))
            right = int(np.searchsorted(mz, upper, side="right"))
            chunk = intensity[left:right]
            finite = chunk[np.isfinite(chunk)]
            if finite.size:
                observed = float(np.max(finite))
        maxima.append(observed)
    return maxima


def apply_filter(scans: list[Ms2Scan], spec: ScanFilter) -> list[Ms2Scan]:
    return [scan for scan in scans if scan_matches(scan, spec)]
