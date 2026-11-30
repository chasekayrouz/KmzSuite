"""Native-cell semantics, linked map panes, and the cost of an effective gesture."""
from types import SimpleNamespace

import numpy as np
import pytest
from pyqtgraph import Point
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication

from kmzcore.theme import PAPER
from kmzcore.trace_style import chromatogram_palette
from kmzviewer.gui.isoabsorbance import MapWalkLine
from kmzviewer.gui.plots import ChromatogramPanel
from kmzviewer.isoabsorbance import (L_ANCHOR_MAX, L_HIGH_END, L_LOW_END, cell_edges, color_limits, color_ramp,
                                     format_limits, nearest_cell, overlapping_cells, physical_rows, reduce_rows)
from kmzviewer.model import AbsorbanceGrid
from Tests.Viewer.test_paint_settle import Paints, settle


def test_edges_overlap_and_probe_use_native_cells():
    e = cell_edges(np.array([1., 2., 5.]))
    np.testing.assert_equal(e, [.5, 1.5, 3.5, 6.5])
    assert [nearest_cell(e, x) for x in [.4, .5, 1.5, 1.51, 3.5, 6.5, 6.51]] == [None, 0, 0, 1, 1, 2, None]
    assert overlapping_cells(e, (2.6, 3.4)) == (1, 2)
    assert overlapping_cells(e, (1.5, 3.5)) == (1, 2)
    assert overlapping_cells(e, (-2, .5)) == (0, 0)


def test_fractional_wavelength_reduction_conserves_each_signed_impulse():
    edges = cell_edges(np.array([200., 203., 212., 213., 219.]))
    native = np.vstack((np.eye(5), -np.eye(5), np.full(5, -7.)))
    for bins in (edges, np.linspace(edges[0], edges[-1], 3), np.r_[edges[0], 201.8, 215.4, edges[-1]]):
        reduced = reduce_rows(native, edges, bins)
        np.testing.assert_allclose(reduced @ np.diff(bins), native @ np.diff(edges))
        np.testing.assert_allclose(reduced[-1], -7.)
        if bins is edges:
            np.testing.assert_equal(reduced, native)
    np.testing.assert_allclose(reduce_rows(native, edges, [202., 202.1, 202.9]), native[:, [1, 1]])
    assert not np.array_equal(reduce_rows(native, edges, [200., 203.]), reduce_rows(native, edges, [200.5, 203.5]))


def test_limits_finite_pooled_flat_empty_and_formatting():
    a, b = np.arange(13.), np.array([np.nan, np.inf, -2., 100., 2.])
    assert color_limits([a, b]) == pytest.approx(np.percentile(np.r_[a, b[2:]], [.5, 99.5]))
    assert color_limits([np.r_[np.zeros(1000), 1.]]) == (-1, 1)
    assert color_limits([a[:0], b[:2]]) is None and color_limits([]) is None
    assert format_limits((-0., 99.96)) == ('0', '100')
    assert format_limits((250.2, 250.4)) == ('250.2', '250.4')
    assert format_limits((250.002, 250.004)) == ('250.002', '250.004')


def test_device_roundoff_never_adds_empty_outer_bins():
    lo, hi = 218., 340.
    scale = -36 / (hi - lo)
    start, step, rows = physical_rows(lo, hi, scale, 31 - hi * scale)
    edges = np.clip(start + step * np.arange(rows + 1), lo, hi)
    assert rows == 36 and np.all(np.diff(edges) > 0)
    assert edges[[0, -1]] == pytest.approx([lo, hi])


def lightness(rgb):
    srgb = rgb / 255.
    linear = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
    y = linear @ [.2126, .7152, .0722]
    return np.where(y > (6/29)**3, 116 * np.cbrt(y) - 16, (29/3)**3 * y)


@pytest.mark.parametrize('color', ['#000000', '#ffffff', '#999999', '#ffff00', '#fff166', *chromatogram_palette()])
def test_source_ramps_share_lightness_and_retain_source_hue(color):
    lut = color_ramp(color)
    assert lut.dtype == np.uint8 and lut.shape == (256, 3)
    measured = lightness(lut)
    profile = np.linspace(L_LOW_END, L_HIGH_END, len(lut))
    assert np.all(np.diff(measured) <= 0)
    # Rounding linear-light mixes to 8-bit sRGB perturbs their common L* profile.
    np.testing.assert_allclose(measured, profile, rtol=0, atol=.25)
    source = np.frombuffer(bytes.fromhex(color[1:]), dtype=np.uint8)
    nearest = np.abs(profile - lightness(source)).argmin()
    if L_HIGH_END < lightness(source) <= L_ANCHOR_MAX:
        # The source can lie between two samples on the discrete lightness ramp.
        assert np.all(np.min(lut[max(0, nearest-1):nearest+2], axis=0) <= source)
        assert np.all(np.max(lut[max(0, nearest-1):nearest+2], axis=0) >= source)
        assert np.min(np.max(np.abs(lut.astype(int) - source), axis=1)) <= 1
    if color in ('#ffff00', '#fff166'):
        assert min(lut[0]) >= 240 and not np.any(np.all(lut == source, axis=1))
    np.testing.assert_allclose(measured, lightness(color_ramp('#0072b2')), rtol=0, atol=.4)
    if color in ('#000000', '#ffffff', '#999999'):
        assert np.array_equal(lut[:, 0], lut[:, 1]) and np.array_equal(lut[:, 1], lut[:, 2])
        np.testing.assert_equal(lut, color_ramp('#000000'))


def test_anchor_cap_preserves_all_default_palette_tables(monkeypatch):
    palette = chromatogram_palette()
    capped = [color_ramp(color) for color in palette]
    monkeypatch.setattr('kmzviewer.isoabsorbance.L_ANCHOR_MAX', 100)
    for color, table in zip(palette, capped):
        np.testing.assert_array_equal(table, color_ramp(color))


@pytest.fixture
def panel():
    app = QApplication.instance() or QApplication([])
    p = ChromatogramPanel(normalize_overlay=True)
    p.resize(900, 820)
    p.show()
    yield p
    p.close()
    p.deleteLater()
    app.processEvents()


def sample_rows(n=7):
    rt = np.linspace(0, 6, n)
    # Nonuniform wavelength spacing and different extents exercise native-edge drawing and picking.
    wave = np.array([220., 224., 240., 250., 300.])
    values = np.arange(n * len(wave), dtype=float).reshape(n, -1) - n
    return [(1, 'first    Isoabsorbance', '#cc3333', rt, AbsorbanceGrid(wave, values)),
            (2, 'curve', '#336699', rt, rt**2),
            (3, 'second    Isoabsorbance', '#00aa44', rt, AbsorbanceGrid(wave + 15, values + n * 4)),
            (4, 'TWC', '#007700', rt, rt - 3)]


def ranges(p):
    return np.array([v.viewRange() for v in p._plots()])


def test_only_map_walk_lines_have_paper_casing(panel):
    panel.set_traces(sample_rows())
    for mode in ('stacked', 'overlay'):
        panel.set_mode(mode)
        panel.set_walk_rt(2)
        for plot, walk, hover in zip(panel._plots(), panel._walk_lines, panel._hover_lines):
            assert walk.value() == 2 and walk.isVisible() and walk.pen.widthF() == 1.6
            assert not isinstance(hover, MapWalkLine)
            is_map = plot.getViewBox().map_item is not None
            assert isinstance(walk, MapWalkLine) == is_map
            if is_map:
                assert walk.hoverPen.color().name() == PAPER.lower()
                assert walk.hoverPen.widthF() == 3.6 and walk.hoverPen.isCosmetic()
        panel.set_walk_rt(None)
        assert all(not line.isVisible() for line in panel._walk_lines)


def test_mixed_geometry_reuse_and_hybrid_gutters(panel):
    p = panel
    rows = sample_rows()
    units = {1: 'mAU', 3: 'mAU', 4: 'mAU'}
    p.set_traces(rows, units=units)
    settle(QApplication.instance(), p)
    p.set_x_range(1., 3.)
    p._trace_view(3).setYRange(240., 270., padding=0)
    assert set(p._series) == {2, 4} and set(p._maps) == {1, 3}
    assert p._trace_view(1).viewRange()[1] == pytest.approx((240, 270))
    original = p._maps[1]
    filtered = [*rows]
    filtered[1] = (*rows[1][:4], rows[1][4] * 2.)
    p.set_traces(filtered, units=units)
    assert p._maps[1] is original
    p.update_colors({1: '#ff0000'})
    filtered[0] = (*rows[0][:2], '#ff0000', *rows[0][3:])
    p.set_traces(filtered[::-1], units=units)
    assert p.view.ci.getItem(0, 0) is p._plot_for_trace[4]
    retired = p._plot_for_trace[3]
    p.set_traces(filtered[:2], units=units)
    assert retired.scene() is None and p._maps[1] is original
    p.set_traces(filtered, units=units)
    for subset in (filtered, filtered[2:], [rows[2], rows[0]]):
        p.set_traces(subset, units=units)
        for mode in ('overlay', 'stacked'):
            p.set_mode(mode)
            for match in (True, False):
                p.set_match_y(match)
                settle(QApplication.instance(), p)
                pane_ids = list(dict.fromkeys(p._plot_for_trace[row[0]] for row in subset if row[0] in p._maps))
                if mode == 'overlay':
                    assert p._plots() == ([p._overlay_plot] if p._series else []) + pane_ids
                    assert bool(p._right_view) == (match and 4 in p._series)
                rects = [plot.getViewBox().sceneBoundingRect() for plot in p._plots()]
                assert all(r.left() == pytest.approx(rects[0].left()) and r.right() == pytest.approx(rects[0].right()) for r in rects)
                assert np.allclose(ranges(p)[:, 0], [1., 3.])
                for i, plot in enumerate(p._plots()):
                    map_item = plot.getViewBox().map_item
                    assert p.view.ci.layout.rowStretchFactor(i) == (2 if map_item else 1)
                    if map_item:
                        assert plot.viewRange()[1] == pytest.approx([240., 270.])
                        assert plot.getAxis('left').labelText == 'Wavelength (nm)'
    p.reset_view()
    assert p._wave_range == (218., 340.) and p.current_x_range()[0] < rows[0][3][0] - .5


def test_frozen_scales_fit_on_first_show_match_and_full_view(panel):
    p, rows = panel, sample_rows()
    p.set_autoscale_y(False)
    p.set_traces(rows[:2])
    original = p._maps[1].levels
    assert original == pytest.approx(color_limits([rows[0][4].absorbance_mau]))
    p.set_x_range(1.6, 2.4)
    p._trace_view(1).setYRange(240., 241., padding=0)
    assert p._maps[1].levels == original
    p.set_traces(rows)
    p.set_mode('overlay')
    assert p._maps[1].levels == original
    assert p._maps[3].levels == pytest.approx(color_limits([rows[2][4].absorbance_mau[2:3, 1:2]]))
    p.set_match_y(True)
    pooled = p._maps[1].levels
    assert pooled == p._maps[3].levels and pooled != original
    p.set_x_range(4., 5.)
    p.set_traces(rows[:2]); p.set_traces(rows)
    assert all(m.levels == pooled for m in p._maps.values())
    p.set_match_y(False)
    assert p._maps[1].levels != pooled
    p.reset_view()
    assert p._maps[1].levels == original
    p.set_x_range(-10., -9.)
    assert not p._maps[1].bar.isVisible() and p._maps[1].levels == original
    p.set_x_range(2., 3.)
    assert p._maps[1].bar.isVisible()
    p.set_autoscale_y(True)
    assert p._maps[1].levels != original
    assert p._maps[1].bar.labels == format_limits(p._maps[1].levels)


def gesture(view, scene_pos):
    pos = Point(view.mapFromScene(scene_pos))
    return SimpleNamespace(scenePos=lambda: scene_pos, pos=lambda: pos, lastPos=lambda: pos - Point(10, 9),
                           buttonDownScenePos=lambda: scene_pos, button=lambda: Qt.MouseButton.LeftButton,
                           delta=lambda: 120, accept=lambda: None, isStart=lambda: True, isFinish=lambda: True,
                           double=lambda: False)


def test_body_and_axis_wheel_pan_box_and_native_walk(panel):
    p, rows = panel, sample_rows()
    p.set_traces(rows)
    p.set_mode('overlay')
    settle(QApplication.instance(), p)
    plot = p._plot_for_trace[3]
    view = plot.getViewBox()
    view.setYRange(230, 312, padding=0)
    body = gesture(view, view.sceneBoundingRect().center())
    axis = plot.getAxis('left')
    at_axis = gesture(view, axis.mapToScene(axis.rect().center()))
    for action, moving in [(lambda: view.wheelEvent(body), 0), (lambda: view.mouseDragEvent(body), 0),
                           (lambda: axis.wheelEvent(at_axis), 1), (lambda: axis.mouseDragEvent(at_axis), 1)]:
        before = np.array(view.viewRange())
        action()
        after = np.array(view.viewRange())
        assert not np.allclose(before[moving], after[moving])
        assert np.allclose(before[1-moving], after[1-moving])
        assert np.allclose(after, p._trace_view(1).viewRange())
    p.set_mouse_mode('zoom')
    rect = gesture(view, view.mapToScene(view.rect().center()))
    rect.buttonDownPos = lambda button: rect.pos() - QPointF(100, 25)
    before = np.array(view.viewRange())
    view.mouseDragEvent(rect)
    assert all(not np.allclose(a, b) for a, b in zip(before, view.viewRange()))
    p.reset_view()
    p.set_x_range(-2, 8)
    # The values come from the earlier native time cell and the nearest acquired wavelength.
    item = p._maps[3]
    pt = view.mapViewToScene(QPointF(2.4, 256.))
    event = gesture(view, pt)
    text, scans, added, active = [], [], [], []
    p.readout.connect(text.append)
    p.scan_requested.connect(lambda *args: scans.append(args))
    p.spectrum_added.connect(lambda *args: added.append(args))
    p.trace_activated.connect(active.append)
    p._moved(pt)
    assert text[-1] == 'RT 2.0000 min    255 nm    33 mAU    second    Isoabsorbance'
    assert item.horizontal.value() == 255 and item.horizontal.isVisible()
    p.set_mouse_mode('walk')
    p.set_walk_clicks(True)
    p._clicked(event)
    event.double = lambda: True
    p._clicked(event)
    view.mouseDragEvent(event)
    assert active == [3, 3] and scans == [(3, 2.)]*3 and added == [(3, 2.)]
    outside = gesture(view, view.mapViewToScene(QPointF(-1.5, 256.)))
    p._moved(outside.scenePos())
    p._clicked(outside)
    view.mouseDragEvent(outside)
    assert text[-1] == '' and not item.horizontal.isVisible()
    assert not any(l.isVisible() for l in p._hover_lines)
    assert len(scans) == 3 and len(active) == 2


def test_dense_maps_paint_once_and_reuse_frozen_image(panel, monkeypatch):
    p = panel
    rows = sample_rows(2400)
    # Irregular times large enough to require individual native-time strips.
    rows[0] = (*rows[0][:3], rows[0][3]**1.2, rows[0][4])
    p.set_traces(rows)
    p.set_autoscale_y(False)
    app = QApplication.instance()
    settle(app, p)
    source = p._trace_view(3)
    paints = Paints(p.view.viewport())
    rebuilt = []
    for tid, item in p._maps.items():
        original = item._raster
        monkeypatch.setattr(item, '_raster', lambda *args, original=original, tid=tid: rebuilt.append(tid) or original(*args))
    readout = []
    p.readout.connect(readout.append)
    for action, ids in [(lambda: source.scaleBy(x=.9), []), (lambda: source.translateBy(x=.12), []),
                        (lambda: source.setYRange(247., 299., padding=0), [1, 3]),
                        (lambda: p._moved(source.mapViewToScene(QPointF(rows[2][3][801], 255.))), [])]:
        rebuilt.clear()
        before = paints.count
        action()
        assert not any(plot.getViewBox()._matrixNeedsUpdate for plot in p._plots())
        for _ in range(4):
            app.processEvents()
        assert paints.count == before + 1 and sorted(rebuilt) == ids
    value = rows[2][4].absorbance_mau[801, 2]
    assert readout[-1] == f'RT {rows[2][3][801]:.4f} min    255 nm    {value:.6g} mAU    second    Isoabsorbance'


def test_same_id_replacement_and_map_only_retirement(panel):
    p, rows = panel, sample_rows()
    p.set_traces(rows[:1])
    p.set_autoscale_y(False)
    p.set_x_range(1., 2.)
    p._trace_view(1).setYRange(239., 270., padding=0)
    original = p._maps[1]
    grid = rows[0][4]
    updated = AbsorbanceGrid(grid.wavelength_nm, grid.absorbance_mau + 100.)
    p.set_traces([(*rows[0][:4], updated)])
    replacement = p._maps[1]
    assert replacement is not original and replacement.levels[0] > original.levels[1]
    assert p._wave_range == (239., 270.) and p.current_x_range() == (1., 2.)
    p.set_traces([])
    assert not p._plots()
    p.set_traces(rows[:1])
    assert p._trace_view(1).viewRange()[1] == pytest.approx([218., 325.])


@pytest.mark.parametrize('match', [False, True])
def test_hidden_map_keeps_its_wavelength_window_and_frozen_scale(panel, match):
    p, rows = panel, sample_rows()
    p.set_traces(rows[:2])
    p.set_match_y(match)
    p.set_autoscale_y(False)
    p._trace_view(1).setYRange(239., 270., padding=0)
    frozen = p._maps[1].levels
    p.set_traces(rows[1:2])
    p.set_x_range(2.5, 4.5)
    p.set_traces(rows[:2])
    assert p._trace_view(1).viewRange()[1] == pytest.approx([239., 270.])
    assert p._maps[1].levels == frozen


def test_full_view_fits_each_map_once_and_match_links_stay_within_maps(panel, monkeypatch):
    p, rows = panel, sample_rows()
    p.set_traces(rows)
    p.set_x_range(2., 3.)
    p._trace_view(1).setYRange(239., 270., padding=0)
    fits = []
    monkeypatch.setattr('kmzviewer.gui.plots.color_limits', lambda windows: fits.append(len(windows)) or color_limits(windows))
    p.reset_view()
    assert fits == [1] * len(p._maps)
    p.set_autoscale_y(False)
    p.set_match_y(True)
    for item in p._maps.values():
        view = item.getViewBox()
        assert view.viewRange()[1] == pytest.approx([218., 340.])
        assert view.linkedView(1) is None or view.linkedView(1).map_item is not None
    assert all(plot.getViewBox().linkedView(1) is None or plot.getViewBox().linkedView(1).map_item is None
               for plot in p._curve_plots())

def test_trace_color_repalettes_one_image_and_bar_without_refitting(panel, monkeypatch):
    p, rows = panel, sample_rows()
    p.set_traces(rows)
    settle(QApplication.instance(), p)
    item, other = p._maps.values()
    before, untouched = item.image.colorTable(), other.image.colorTable()
    samples = bytes(item.image.constBits())
    limits = item.levels
    changes = []
    apply = item.image.setColorTable
    monkeypatch.setattr(item.image, 'setColorTable', lambda table: changes.append(table) or apply(table))
    monkeypatch.setattr(item, '_raster', lambda *args: pytest.fail('Rebuilt sampled mAU during recolor'))
    monkeypatch.setattr(p, '_fit_maps', lambda *args: pytest.fail('Refit limits during recolor'))
    p.update_colors({1: '#d55e00'})
    p.update_colors({1: '#d55e00'})
    settle(QApplication.instance(), p)
    assert len(changes) == 1 and changes[0] != before
    assert item.image.colorTable() == item.bar.ramp.colorTable() == changes[0]
    assert other.image.colorTable() == untouched and item.levels == limits
    assert bytes(item.image.constBits()) == samples
