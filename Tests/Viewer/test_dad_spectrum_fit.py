"""Signed wavelength-spectrum fits, title clearance and detector-specific labels."""
import numpy as np
import pytest
from PySide6.QtCore import QPointF
from PySide6.QtGui import QFontMetricsF
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QDockWidget

from kmzviewer import export_svg
from kmzviewer.comparison import SpectrumFrame
from kmzviewer.display_scale import display_bounds
from kmzviewer.gui import ms1_spectra
from kmzviewer.gui.ms1_spectra import SpectrumPanel


@pytest.mark.parametrize("values, relative, expected", [
    ([40, 60], False, (39, 61)),
    ([-202, -200], False, (-202.1, -199.9)),
    ([], False, (-1, 1)),
    ([np.nan, np.inf], False, (-1, 1)),
    ([0, 0], False, (-1, 1)),
    ([12, np.nan, 12], False, (11.4, 12.6)),
    ([-10], False, (-10.5, -9.5)),
    ([20, 100], True, (-5, 105)),
    ([-100, -10], True, (-105, 5)),
    ([-100, 50], True, (-107.5, 57.5)),
    ([], True, (-5, 105)),
    ([np.nan], True, (-5, 105)),
    ([0, np.nan, 0], True, (-5, 105)),
])
def test_display_bounds(values, relative, expected):
    assert display_bounds(values, relative=relative) == pytest.approx(expected)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def dad(qapp):
    panel = SpectrumPanel(optical=True)
    panel.resize(700, 320)
    panel.show()
    yield panel
    panel.close()
    panel.deleteLater()
    qapp.processEvents()


def frame(fid, values, *, optical=True):
    wavelengths = np.arange(len(values), dtype=float) + 250
    return SpectrumFrame(fid, f"Run {fid}", "#0072b2", f"Spectrum {fid}",
                         wavelengths, np.array(values, dtype=float), optical=optical)


def title_bottom(panel, fid):
    view = panel._plots_by_file[fid].getViewBox()
    name = panel._names[fid]
    assert name.isVisible()
    return view.mapFromScene(name.textItem.sceneBoundingRect().bottomLeft()).y()


def peak_depth(view, x, y):
    return view.mapFromScene(view.mapViewToScene(QPointF(x, y))).y()


def test_offset_profile_follows_interpolated_window_and_dock_resize(dad):
    dad.show_frames([frame(1, [-200, -208, -210])], "Offset")
    QTest.qWait(20)
    view = dad.plot.getViewBox()

    def check_limits(minimum, maximum, x):
        lo, hi = view.viewRange()[1]
        assert lo == pytest.approx(minimum - .05 * (maximum - minimum))
        bottom = title_bottom(dad, 1)
        depth = peak_depth(view, x, maximum)
        assert depth >= bottom
        fraction = depth / view.height()
        assert fraction == pytest.approx(max(0.05 / 1.1, (bottom + 3) / view.height()))
        assert hi < 0
        return fraction

    check_limits(-210, -200, 250)
    dad.plot.setXRange(250.25, 250.75, padding=0)
    short_fraction = check_limits(-206, -202, 250.25)
    dad.resize(700, 650)
    QTest.qWait(20)
    assert check_limits(-206, -202, 250.25) < short_fraction

    resized = QSignalSpy(view.sigResized)
    limits = view.viewRange()[1]
    dad._update_labels()
    QTest.qWait(20)
    assert view.viewRange()[1] == limits
    assert resized.count() == 0 and not dad._resize_timer.isActive()


def test_multiple_overlay_titles_cap_peak_depth_at_one_third(dad):
    dad.set_mode("overlay")
    dad.match_y.setChecked(True)
    dad.show_frames([frame(i, [-200, -210]) for i in range(12)], "Overlay")
    QTest.qWait(20)
    view = dad.plot.getViewBox()
    assert title_bottom(dad, 11) + 3 > view.height() / 3
    assert peak_depth(view, 250, -200) / view.height() == pytest.approx(1 / 3)


def test_pane_too_short_for_title_has_only_numeric_padding(dad):
    dad.resize(700, 150)
    dad.show_frames([frame(i, [-202, -200]) for i in range(8)], "Short panes")
    QTest.qWait(20)
    hidden = [fid for fid, name in dad._names.items() if not name.isVisible()]
    assert hidden
    for fid in hidden:
        assert dad._plots_by_file[fid].viewRange()[1] == pytest.approx((-202.1, -199.9))


def test_matched_stack_pools_before_padding_and_clears_each_title(dad):
    dad.show_frames([frame(1, [-202, -200]), frame(2, [-102, -100]), frame(3, [])], "Matched")
    QTest.qWait(20)
    assert dad._plots_by_file[1].viewRange()[1][0] == pytest.approx(-202.1)
    assert dad._plots_by_file[2].viewRange()[1][0] == pytest.approx(-102.1)
    assert dad._plots_by_file[3].viewRange()[1] == [-1, 1]
    dad.match_y.setChecked(True)
    QTest.qWait(20)
    limits = dad.plot.viewRange()[1]
    assert limits[0] == pytest.approx(-207.1)
    assert len({p.getViewBox().height() for p in dad._plots()}) > 1
    fractions = []
    for fid, plot in dad._plots_by_file.items():
        assert plot.viewRange()[1] == limits
        view = plot.getViewBox()
        bottom = title_bottom(dad, fid)
        assert peak_depth(view, 251, -100) >= bottom
        fractions.append(min((bottom + 3) / view.height(), 1 / 3))
    assert (limits[1] + 100) / (limits[1] - limits[0]) == pytest.approx(max(fractions))


def test_relative_overlay_empty_peer_preserves_negative_reference(dad):
    dad.set_mode("overlay")
    dad.show_frames([frame(1, [-2, -10]), frame(2, [])], "Relative")
    QTest.qWait(20)
    assert dad._references[1] == 10
    assert dad.plot.viewRange()[1] == pytest.approx((-105, 5))
    for empty in ([], [0, 0]):
        dad.show_frames([frame(1, empty), frame(2, [])], "Relative")
        assert dad.plot.viewRange()[1] == pytest.approx((-5, 105))
    axis = dad.plot.getAxis("left")
    assert axis.labelText == "Relative intensity (%)"
    dad.match_y.setChecked(True)
    assert axis.labelText == "mAU" and axis.label.isVisible()


def test_hidden_dock_refits_after_resize_and_zoom(qapp):
    dock = QDockWidget()
    panel = SpectrumPanel(optical=True)
    dock.setWidget(panel)
    try:
        dock.resize(700, 600)
        dock.show()
        panel.show_frames([frame(1, [-200, -208, -210])], "Offset")
        QTest.qWait(20)
        dock.hide()
        dock.resize(700, 235)
        panel.plot.setXRange(250.25, 250.75, padding=0)
        dock.show()
        QTest.qWait(20)
        view = panel.plot.getViewBox()
        assert view.viewRange()[0] == pytest.approx((250.25, 250.75))
        assert view.viewRange()[1][0] == pytest.approx(-206.2)
        assert peak_depth(view, 250.25, -202) == pytest.approx(title_bottom(panel, 1) + 3)
    finally:
        dock.close()
        dock.deleteLater()
        qapp.processEvents()


def reject_picker(*args, **kwargs):
    pytest.fail("Optical spectra must bypass peak selection")


def test_only_ms1_selects_labels_and_fits_their_headroom(dad, qapp, monkeypatch):
    values = [20, 100, 40]
    with monkeypatch.context() as patch:
        patch.setattr(ms1_spectra, "select_peak_labels", reject_picker)
        dad.show_frames([frame(1, values)], "Wavelength")
        for mode in ("overlay", "stacked"):
            dad.set_mode(mode)
            QTest.qWait(20)
            assert dad._label_items == [] and dad._label_pools == {}
            assert dad._names[1].isVisible() and dad._names[1].toolTip() == "Spectrum 1"

    panel = SpectrumPanel()
    try:
        panel.resize(dad.size())
        panel.show()
        panel.show_frames([frame(1, values, optical=False)], "Mass")
        QTest.qWait(20)
        item, = panel._label_items
        assert item.msms_target == (1, 251)
        band = QFontMetricsF(panel._label_font).height() + 5 + 1.15 * item.textItem.boundingRect().height() + 3
        height = panel.plot.getViewBox().height()
        top = max(105., (100 * height + 5 * band) / (height - band))
        assert panel.plot.viewRange()[1] == pytest.approx((-5, top))
        axis = panel.plot.getAxis("left")
        assert axis.tickStrings([-312.5, 1487.2], 1, .2) == ["-3.1e+02", "1.5e+03"]
    finally:
        panel.close()
        panel.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize("start, step", [(-312.5, .5), (1487., .2)])
def test_optical_ticks_are_distinct_in_offset_windows(dad, start, step):
    axis = dad.plot.getAxis("left")
    assert axis.width() == 57 and not axis.style["autoExpandTextSpace"]
    values = start + np.arange(10) * step
    strings = axis.tickStrings(values, 1, step)
    assert len(set(strings)) == len(values)
    assert all("e" not in s.lower() for s in strings)
    assert [float(s) for s in strings] == pytest.approx(values)


@pytest.mark.parametrize("layout", ["stacked", "overlay"])
def test_only_counts_spectrum_exports_pick_and_draw_peaks(monkeypatch, layout):
    trace = export_svg.ExportTrace("Run", "Spectrum", "#0072b2", np.arange(5.),
                                   np.array([0., 20., 0., 100., 0.]), unit="mAU")
    opts = export_svg.ExportOptions(spectrum=True, layout=layout, xmin=0., xmax=4., fill=False)
    with monkeypatch.context() as patch:
        patch.setattr(export_svg, "select_peak_labels", reject_picker)
        assert b"data-peak" not in export_svg.render_chromatograms([trace], opts)
    trace.unit = "counts"
    assert b"data-peak" in export_svg.render_chromatograms([trace], opts)
