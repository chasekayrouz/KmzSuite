"""MS/MS export as MGF, read back with pyteomics and compared value by value."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pyteomics import mgf
from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

import kmz2viewer.gui.app as app_module
import kmz2viewer.mgf as export
from kmz2viewer.gui.app import MainWindow
from kmz2viewer.index import index_ms2
from kmz2viewer.mgf import ExportSummary, write_mgf
from kmzcore.cancel import Cancelled
from kmzcore.version import __version__
from Tests.Viewer.mzml_factory import write_mzml
from Tests.Viewer.test_ms1_comparison import close, wait_for


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _write_run(path, scale):
    """Both test files use the same scan identifiers."""
    path.parent.mkdir(exist_ok=True)
    write_mzml(path, [
        dict(id="scan=1", ms_level=2, centroid=True, rt=1.2345678901234567, precursor_mz=300.123456789012 * scale,
             charge=2, collision_energy=27.5, polarity=-1,
             mz=[100.1, 0.1 + 0.2, 250.0, np.nan, 260.0], intensity=[1e-7 * scale, 10 / 3, 0.0, 5.0, np.inf]),
        dict(id="scan=2", ms_level=2, centroid=False, rt=90, rt_unit="second", precursor_mz=250.5, polarity=1,
             mz=[99.9, 100.0, 100.1, 100.2, 100.3], intensity=[1.0, 5.0 * scale, 2.0, 7.0, 1.0]),
        dict(id="scan=3", ms_level=2, centroid=True, rt=3.0, mz=[50.0], intensity=[5.0]),
        dict(id="scan=4", ms_level=2, centroid=True, rt=3.5, precursor_mz=100.0, mz=[50.0], intensity=[0.0]),
        dict(id="scan=5", ms_level=2, centroid=True, rt=4.0, precursor_mz=150.25, polarity=0,
             mz=[75.5, 60.25], intensity=[1e16, 2.5]),
    ])
    return path


def _read(path):
    with mgf.read(str(path), encoding="utf-8", use_index=False, convert_arrays=1, read_charges=False) as reader:
        spectra = list(reader)
        assert reader.header == {}  # The comment lines add no field of their own.
    return spectra


def test_export_reads_back_exactly_from_two_files_with_the_same_scan_ids(tmp_path):
    one = _write_run(tmp_path / "Run Ω one.mzML", 1.0)
    two = _write_run(tmp_path / "private folder" / "Run two.mzML", 3.0)
    scans = index_ms2(one) + index_ms2(two)
    target = tmp_path / "out.mgf"
    summary = write_mgf(target, scans)
    assert summary == ExportSummary(written=6, no_precursor=2, no_peaks=2)
    assert summary.message("out.mgf") == (
        "Exported 6 MS/MS spectra to out.mgf. Not written: 2 without a precursor m/z, 2 without peaks to export.")
    text = target.read_text(encoding="utf-8")
    assert text.startswith(f"# Kmz2Viewer {__version__} MS/MS export.")
    comments = text[:text.index("BEGIN IONS")]
    assert "stored apex samples, not centroids" in comments and "Not written:" in comments
    assert all(line.startswith("#") for line in comments.splitlines() if line)
    assert str(tmp_path) not in text and "private folder" not in text
    assert sorted(path.name for path in tmp_path.iterdir()) == ["Run Ω one.mzML", "out.mgf", "private folder"]

    spectra = _read(target)
    written = [scan for scan in scans if scan.scan_id in ("scan=1", "scan=2", "scan=5")]
    assert len(spectra) == len(written) == 6
    for number, (scan, spectrum) in enumerate(zip(written, spectra), start=1):
        scale = 1.0 if scan.file_name == "Run Ω one.mzML" else 3.0
        params = dict(spectrum["params"])
        assert params.pop("title") == f"{scan.file_name} {scan.scan_id}"
        assert params.pop("filename") == scan.file_name and params.pop("nativeid") == scan.scan_id
        assert params.pop("scans") == str(number) and params.pop("mslevel") == "2"
        assert params.pop("pepmass") == (scan.precursor_mz, None)
        if scan.scan_id == "scan=1":
            assert scan.precursor_mz == 300.123456789012 * scale
            assert params.pop("rtinseconds") == 1.2345678901234567 * 60.0
            assert params.pop("ionmode") == "negative" and params.pop("charge") == [-2]
            assert float(params.pop("collision_energy")) == 27.5 and params.pop("peaks") == "centroid"
            pairs = [(100.1, 1e-7 * scale), (0.30000000000000004, 3.3333333333333335), (250.0, 0.0)]
        elif scan.scan_id == "scan=2":
            assert params.pop("rtinseconds") == 90.0 and params.pop("ionmode") == "positive"
            assert params.pop("peaks") == "profile apex"
            pairs = [(100.0, 5.0 * scale), (100.2, 7.0)]
        else:
            assert params.pop("rtinseconds") == 240.0 and params.pop("peaks") == "centroid"
            pairs = [(75.5, 1e16), (60.25, 2.5)]  # Stored order, unsorted.
        # Nothing is left: no CHARGE, COLLISION_ENERGY or IONMODE where the file states none.
        assert params == {}
        assert list(zip(spectrum["m/z array"].tolist(), spectrum["intensity array"].tolist())) == pairs
        assert spectrum["m/z array"].dtype == spectrum["intensity array"].dtype == np.float64


def test_representation_names_and_missing_values_are_stated_not_guessed(tmp_path):
    scan = index_ms2(_write_run(tmp_path / "run.mzML", 1.0))[1]
    scans = [
        replace(scan, representation="unknown", polarity=0, charge=3, rt_min=float("nan"),
                file_name="bad\tname\x85.mzML", scan_id="evil\nEND IONS\r\nBEGIN IONS\x00\u2028x=1"),
        replace(scan, charge=0, collision_energy=float("nan"), precursor_mz=float("inf")),
        replace(scan, charge=-1, polarity=1, mz=scan.mz[::-1].copy(), intensity=scan.intensity[::-1].copy()),
    ]
    target = tmp_path / "names.mgf"
    assert write_mgf(target, scans) == ExportSummary(written=2, no_precursor=1)
    first, second = _read(target)
    assert first["params"] == {
        "title": "bad name .mzML evil END IONS BEGIN IONS x=1", "filename": "bad name .mzML",
        "nativeid": "evil END IONS BEGIN IONS x=1", "scans": "1", "pepmass": (250.5, None), "mslevel": "2",
        "charge": [3], "peaks": "all stored points"}
    # Unstated data may be centroids, so none is dropped as not being a local maximum.
    assert first["m/z array"].tolist() == scan.mz.tolist() and first["intensity array"].tolist() == scan.intensity.tolist()
    assert "CHARGE=3\n" in target.read_text(encoding="utf-8")  # No sign without a stored polarity.
    assert second["params"]["charge"] == [-1] and second["params"]["ionmode"] == "positive"
    assert second["m/z array"].tolist() == [100.2, 100.0] and second["intensity array"].tolist() == [7.0, 5.0]


def test_nothing_exportable_or_a_failure_leaves_no_new_or_partial_file(tmp_path, monkeypatch):
    scans = index_ms2(_write_run(tmp_path / "run.mzML", 1.0))
    target = tmp_path / "kept.mgf"
    summary = write_mgf(target, [scan for scan in scans if scan.scan_id in ("scan=3", "scan=4")])
    assert summary == ExportSummary(no_precursor=1, no_peaks=1) and not target.exists()
    assert summary.message("kept.mgf") == ("Nothing was exported and no file was created. "
                                           "Not written: 1 without a precursor m/z, 1 without peaks to export.")
    assert write_mgf(target, []).message("kept.mgf") == "Nothing was exported and no file was created."
    target.write_text("earlier export")
    seen = []
    with pytest.raises(Cancelled):
        write_mgf(target, scans, is_cancelled=lambda: seen.append(1) or len(seen) > 2)
    monkeypatch.setattr(export.os, "replace", lambda *_: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        write_mgf(target, scans)
    assert target.read_text() == "earlier export"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["kept.mgf", "run.mzML"]


def test_equal_file_names_keep_every_spectrum_for_readers_that_index_titles(tmp_path):
    scans = index_ms2(_write_run(tmp_path / "a" / "run.mzML", 1.0)) + index_ms2(_write_run(tmp_path / "b" / "run.mzML", 3.0))
    target = tmp_path / "out.mgf"
    assert write_mgf(target, scans).written == 6
    with mgf.read(str(target)) as reader:  # Indexed by title.
        spectra = list(reader)
    assert len(spectra) == 6 and [s["params"]["scans"] for s in spectra] == list("123456")
    assert spectra[0]["params"]["title"] == "run.mzML scan=1" and spectra[3]["params"]["title"] == "run.mzML scan=1 #4"


def test_cancelling_during_the_final_write_keeps_the_earlier_file(tmp_path, monkeypatch):
    scans = index_ms2(_write_run(tmp_path / "run.mzML", 1.0))
    target = tmp_path / "kept.mgf"
    target.write_text("earlier export")
    cancelled = []
    monkeypatch.setattr(export.os, "fsync", lambda _: cancelled.append(True))
    with pytest.raises(Cancelled):
        write_mgf(target, scans, is_cancelled=lambda: bool(cancelled))
    assert target.read_text() == "earlier export" and len(list(tmp_path.iterdir())) == 2


def test_retention_time_has_no_exponent(tmp_path):
    scan = replace(index_ms2(_write_run(tmp_path / "run.mzML", 1.0))[1], rt_min=1e-7)
    write_mgf(tmp_path / "out.mgf", [scan])
    line, = [x for x in (tmp_path / "out.mgf").read_text().splitlines() if x.startswith("RTINSECONDS=")]
    assert "e" not in line.split("=")[1] and float(line.split("=")[1]) == 1e-7 * 60.0


def test_save_panel_name_without_suffix_and_files_arriving_meanwhile(qapp, tmp_path, monkeypatch):
    run = _write_run(tmp_path / "run.mzML", 1.0)
    target = tmp_path / "picked.mgf"
    target.write_text("earlier export")
    asked, told = [], []
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(tmp_path / "picked"), ""))
    monkeypatch.setattr(QMessageBox, "question", lambda _p, _t, text, *_: asked.append(text) or QMessageBox.StandardButton.No)
    monkeypatch.setattr(QMessageBox, "information", lambda _p, _t, text: told.append(text))
    window = MainWindow()
    window.show()
    try:
        assert window.load_paths_sync([str(run)]) == []
        window.export_shown_action.trigger()
        assert asked == ["“picked.mgf” already exists. Do you want to replace it?"]
        assert window.runtime.job is None and target.read_text() == "earlier export"

        def file_arrives(*_):
            window.runtime.start(app_module.LoadWorker([str(run)]), window._on_loaded)
            return str(tmp_path / "new.mgf"), ""
        monkeypatch.setattr(QFileDialog, "getSaveFileName", file_arrives)
        window.export_shown_action.trigger()
        assert len(told) == 1 and "still loading" in told[0] and window.cancel_action.text() == "Cancel loading"
        wait_for(lambda: window.runtime.job is None and not window._busy)
        assert not (tmp_path / "new.mgf").exists()
    finally:
        close(window)


def test_sorting_and_clearing_leave_no_stale_spectrum_state(qapp, tmp_path):
    window = MainWindow()
    window.show()
    try:
        assert window.load_paths_sync([str(_write_run(tmp_path / "run.mzML", 1.0))]) == []
        window.proxy.sort(2, Qt.SortOrder.AscendingOrder)
        window.table.setCurrentIndex(window.proxy.index(0, 0))
        window.open_selected()
        assert not window.spectrum.previous_button.isEnabled() and window.spectrum.next_button.isEnabled()
        window.proxy.sort(2, Qt.SortOrder.DescendingOrder)
        assert window.spectrum.previous_button.isEnabled() and not window.spectrum.next_button.isEnabled()
        window.clear_files()
        window.spectrum.reset_range()
        assert not window.spectrum.label_texts() and not window.spectrum.plot.listDataItems()
    finally:
        close(window)


def test_menu_exports_selected_or_all_shown_rows_in_displayed_order(qapp, tmp_path, monkeypatch):
    one = _write_run(tmp_path / "A.mzML", 1.0)
    two = _write_run(tmp_path / "B.mzML", 3.0)
    asked, told = [], []
    chosen = tmp_path / "exports" / "picked"
    chosen.parent.mkdir()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda _parent, title, start, _filter: (
        asked.append((title, Path(start).name)) or str(chosen), ""))
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)  # Replace the earlier export.
    monkeypatch.setattr(QMessageBox, "information", lambda _parent, _title, message: told.append(message))
    window = MainWindow()
    window.show()
    try:
        chosen_only, everything = window.export_selected_action, window.export_shown_action
        assert not chosen_only.isEnabled() and not everything.isEnabled()
        assert {chosen_only, everything} <= set(window.menuBar().actions()[0].menu().actions())
        assert window.load_paths_sync([str(one), str(two)]) == []
        assert everything.isEnabled() and not chosen_only.isEnabled()

        def export(action):
            action.trigger()
            wait_for(lambda: window.runtime.job is None and not window._busy)
            return [(s["params"]["filename"], s["params"]["nativeid"]) for s in _read(chosen.with_suffix(".mgf"))]

        # Every shown row, in the order the table displays.
        window.proxy.sort(3, Qt.SortOrder.DescendingOrder)  # Precursor m/z
        shown = [window.model.scan_at(window.proxy.mapToSource(window.proxy.index(row, 0)).row()) for row in range(10)]
        stated = [scan.precursor_mz for scan in shown if scan.precursor_mz is not None]
        assert stated == sorted(stated, reverse=True) and stated[:2] == [300.123456789012 * 3.0, 300.123456789012]
        assert shown != window.library.scans
        writable = [row for row, scan in enumerate(shown) if scan.scan_id in ("scan=1", "scan=2", "scan=5")]
        assert export(everything) == [(shown[row].file_name, shown[row].scan_id) for row in writable]
        assert asked[-1] == ("Export all 10 shown MS/MS spectra as MGF", "MS2 spectra.mgf")
        assert told[-1] == window.statusBar().currentMessage() == (
            "Exported 6 MS/MS spectra to picked.mgf. Not written: 2 without a precursor m/z, 2 without peaks to export.")

        # Selected rows only, still in displayed order whatever the order of selection.
        selection = window.table.selectionModel()
        flags = QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows
        for row in (writable[4], writable[0]):
            selection.select(window.proxy.index(row, 0), flags)
        assert export(chosen_only) == [(shown[row].file_name, shown[row].scan_id) for row in (writable[0], writable[4])]
        assert asked[-1][0] == "Export 2 selected MS/MS spectra as MGF" and len(told) == 1
        assert window.statusBar().currentMessage() == "Exported 2 MS/MS spectra to picked.mgf."

        # Filtered rows; one file gives the suggested name; a single row is named as such.
        window.precursor.setText("250.5")
        window._apply_filters()
        assert [name for name, _native in export(everything)] == ["A.mzML", "B.mzML"]
        assert asked[-1][0] == "Export all 2 shown MS/MS spectra as MGF"
        window.table.setCurrentIndex(window.proxy.index(1, 0))
        assert export(chosen_only) == [("B.mzML", "scan=2")]
        assert asked[-1] == ("Export 1 selected MS/MS spectrum as MGF", "B.mgf")
        assert len(export(everything)) == 2  # A row selected by opening its scan never narrows this one.

        # Rows that cannot be written leave the earlier file alone and say so.
        before = chosen.with_suffix(".mgf").read_bytes()
        window.precursor.setText("100")
        window._apply_filters()
        everything.trigger()
        wait_for(lambda: window.runtime.job is None and not window._busy)
        assert told[-1] == "Nothing was exported and no file was created. Not written: 2 without peaks to export."
        assert chosen.with_suffix(".mgf").read_bytes() == before
        assert sorted(path.name for path in chosen.parent.iterdir()) == ["picked.mgf"]

        window.precursor.setText("999")
        window._apply_filters()
        assert not everything.isEnabled() and not chosen_only.isEnabled() and not window.export_scans(selected=False)
    finally:
        close(window)
