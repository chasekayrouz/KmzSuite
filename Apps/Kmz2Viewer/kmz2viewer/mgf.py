"""MS/MS export as Mascot generic format (MGF) text.

Stored m/z and intensity values are written unchanged, as shortest round-trip
text. Nothing is normalised, rounded, thresholded, merged or limited, and no
value is guessed: a field the file does not state is left out.
"""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np

from kmz2viewer.model import Ms2Scan
from kmz2viewer.peaks import peak_table
from kmzcore.cancel import Cancelled
from kmzcore.version import __version__

# Line breaks and control characters would end a field or start a false one.
_UNSAFE = re.compile("[\x00-\x1f\x7f-\x9f\u2028\u2029]+")
# No "=" in these lines: some readers take KEY=VALUE before the first spectrum as a global field.
_HEADER = f"""\
# Kmz2Viewer {__version__} MS/MS export. m/z and intensity are the stored values, unchanged.
# PEAKS centroid: every stored peak.
# PEAKS profile apex: the local maxima of a profile scan. Their m/z are stored apex samples, not centroids.
# PEAKS all stored points: the file does not say centroid or profile, so nothing is left out.
# PEPMASS is the stored selected-ion m/z, or the stored isolation target when no selected ion is given.
# SCANS counts the spectra of this export. NATIVEID is the scan's identifier in FILENAME.
# Not written: scans without a precursor m/z or without such peaks, and any charge, collision energy,
# polarity or retention time the file does not state. Isolation width, adduct, name and instrument are omitted.

"""


@dataclass
class ExportSummary:
    written: int = 0
    no_precursor: int = 0
    no_peaks: int = 0

    def message(self, name: str) -> str:
        skipped = [
            f"{count} without {reason}"
            for count, reason in ((self.no_precursor, "a precursor m/z"), (self.no_peaks, "peaks to export"))
            if count
        ]
        omitted = f" Not written: {', '.join(skipped)}." if skipped else ""
        if not self.written:
            return f"Nothing was exported and no file was created.{omitted}"
        noun = "spectrum" if self.written == 1 else "spectra"
        return f"Exported {self.written} MS/MS {noun} to {name}.{omitted}"


def _field(text: str) -> str:
    return _UNSAFE.sub(" ", text).strip()


def _peaks(scan: Ms2Scan) -> tuple[np.ndarray, np.ndarray, str]:
    """The points to write and what they are. Only a stated profile scan is reduced to its local maxima."""
    if scan.representation == "profile":
        return *peak_table(scan.mz, scan.intensity, False), "profile apex"
    keep = np.isfinite(scan.mz) & np.isfinite(scan.intensity)
    return scan.mz[keep], scan.intensity[keep], "centroid" if scan.centroid else "all stored points"


def _spectra(scans: Iterable[Ms2Scan], summary: ExportSummary, on_progress, is_cancelled) -> Iterator[str]:
    titles = set()
    for done, scan in enumerate(scans, start=1):
        if is_cancelled is not None and is_cancelled():
            raise Cancelled()
        if on_progress is not None and done % 50 == 0:
            on_progress(done)
        if scan.precursor_mz is None or not np.isfinite(scan.precursor_mz):
            summary.no_precursor += 1
            continue
        mz, intensity, peaks = _peaks(scan)
        if not np.any(intensity > 0):
            summary.no_peaks += 1
            continue
        summary.written += 1
        name, native = _field(scan.file_name), _field(scan.scan_id)
        title = f"{name} {native}"
        if title in titles:  # Files of one name; readers that index by title keep only one of each.
            title += f" #{summary.written}"
        titles.add(title)
        lines = [
            "BEGIN IONS",
            f"TITLE={title}",
            f"FILENAME={name}",
            f"NATIVEID={native}",
            f"SCANS={summary.written}",
            f"PEPMASS={float(scan.precursor_mz)!r}",
        ]
        if np.isfinite(scan.rt_min):
            # Never in exponent form, which some readers refuse here.
            lines.append(f"RTINSECONDS={np.format_float_positional(scan.rt_min * 60.0, trim='0')}")
        lines.append("MSLEVEL=2")
        sign = {1: "+", -1: "-"}.get(scan.polarity, "")
        if sign:
            lines.append(f"IONMODE={'positive' if sign == '+' else 'negative'}")
        if scan.charge:
            # A stored negative charge keeps its sign; otherwise the sign is the stored polarity.
            lines.append(f"CHARGE={abs(scan.charge)}{'-' if scan.charge < 0 else sign}")
        if scan.collision_energy is not None and np.isfinite(scan.collision_energy):
            lines.append(f"COLLISION_ENERGY={float(scan.collision_energy)!r}")
        lines.append(f"PEAKS={peaks}")
        lines.extend(map("%r %r".__mod__, zip(mz.tolist(), intensity.tolist())))
        lines.append("END IONS\n\n")
        yield "\n".join(lines)


def write_mgf(
    path: str | Path,
    scans: Iterable[Ms2Scan],
    *,
    on_progress: Callable[[int], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> ExportSummary:
    """Write the scans in the given order. The file appears complete or not at all."""
    path = Path(path)
    summary = ExportSummary()
    spectra = _spectra(scans, summary, on_progress, is_cancelled)
    first = next(spectra, None)
    if first is None:
        return summary
    descriptor, temporary = tempfile.mkstemp(prefix=".kmz2viewer-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(_HEADER)
            stream.write(first)
            for block in spectra:
                stream.write(block)
            stream.flush()
            os.fsync(stream.fileno())
        if is_cancelled is not None and is_cancelled():
            raise Cancelled()
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return summary
