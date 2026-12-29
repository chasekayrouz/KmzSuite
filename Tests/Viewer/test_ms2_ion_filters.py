"""Several fragment ions and neutral losses in the Kmz2Viewer filters."""

from fractions import Fraction

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from kmz2viewer.filter import MAX_ION_RULES, ScanFilter, _window_maxima, apply_filter, mass_window, scan_matches
from kmz2viewer.gui.app import MainWindow, _read_filter
from kmz2viewer.index import index_ms2
from kmz2viewer.model import Ms2Scan
from kmz2viewer.differences import analyze_spectrum
from kmz2viewer.formula import FormulaIndex, FormulaSettings
from kmz2viewer.peaks import base_peak
from Tests.Viewer.mzml_factory import write_mzml
from Tests.Viewer.test_ms1_comparison import close


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _scan(mz, intensity, precursor=None, charge=None, name="scan"):
    mz, intensity = np.asarray(mz, dtype=float), np.asarray(intensity, dtype=float)
    return Ms2Scan("run.mzML", "run.mzML", 0, name, 1.0, precursor, charge, None, None, True, mz, intensity,
                   *base_peak(mz, intensity), 0.0, int(mz.size))


def _highest(scan, lower, upper):
    """The highest finite point of an inclusive window, one stored point at a time."""
    heights = [y for m, y in zip(scan.mz.tolist(), scan.intensity.tolist()) if lower <= m <= upper and np.isfinite(y)]
    return max(heights, default=0.0)


def _single_fragment_rule(scan, center, tolerance, unit, percent):
    """The rule for one value in exact arithmetic."""
    observed = _highest(scan, *mass_window(center, tolerance, unit))
    if observed <= 0:
        return False
    if percent > 0:
        base = scan.base_peak_intensity
        return base > 0 and Fraction(observed) * 100 >= Fraction(base) * Fraction(percent)
    return True


def test_one_fragment_gives_the_single_value_result():
    rng = np.random.default_rng(7)
    scans = [
        _scan([100.0, 132.076, 180.0], [5.0, 50.0, 100.0]),
        _scan([180.0, 132.076, 100.0], [100.0, 50.0, 5.0]),  # stored out of m/z order
        _scan([132.076 * (1 - 20e-6), 132.076 * (1 + 20e-6)], [1.0, 2.0]),  # exactly on both ppm edges
        _scan([132.066, 132.086], [3.0, 4.0]),  # exactly on both 0.01 Da edges
        _scan([132.076, 132.076, 200.0], [np.nan, np.inf, 9.0]),  # no finite height in the window
        _scan([np.nan, 132.076, 150.0], [7.0, -1.0, 0.0]),  # base peak not above zero
        _scan([], []),
        _scan([100.0, np.nan, 132.076, 150.0], [4.0, 5.0, 6.0, 7.0]),  # an m/z that is not a number
        _scan([150.0, 132.076, np.inf], [6.0, 7.0, 9.0]),
    ]
    for _ in range(40):
        mz = np.round(rng.uniform(100, 200, int(rng.integers(1, 30))), 3)
        intensity = rng.uniform(-5, 100, mz.size)
        intensity[rng.random(mz.size) < 0.1] = np.nan
        scans.append(_scan(mz if rng.random() < 0.5 else np.sort(mz), intensity))
    checked = 0
    for scan in scans:
        centers = [132.076, 132.066, 150.0, 0.0, -5.0, np.nan, *scan.mz[np.isfinite(scan.mz)][:5].tolist()]
        for center in centers:
            for tolerance, unit in ((20.0, "ppm"), (0.0, "ppm"), (0.01, "Da"), (0.0, "Da"), (25.0, "Da")):
                window = mass_window(center, tolerance, unit)
                assert _window_maxima(scan.mz, scan.intensity, [window, window]) == [
                    _highest(scan, *window)] * 2
                for percent in (0.0, 30.0, 50.0, 100.0):
                    spec = ScanFilter(fragment_mz=(center,), fragment_tolerance=tolerance, fragment_unit=unit,
                                      fragment_min_percent=percent)
                    assert scan_matches(scan, spec) == _single_fragment_rule(scan, center, tolerance, unit, percent)
                    assert scan_matches(scan, ScanFilter(**{**vars(spec), "match_any": True})) == scan_matches(scan, spec)
                    checked += 1
    assert checked > 5000
    # The inclusive edges and the base-peak rule, stated outright.
    edges = ScanFilter(fragment_mz=(132.076,))
    assert scan_matches(scans[2], edges) and scan_matches(scans[3], ScanFilter(fragment_mz=(132.076,), fragment_tolerance=0.01, fragment_unit="Da"))
    assert not scan_matches(scans[3], ScanFilter(fragment_mz=(132.076,), fragment_tolerance=0.0099, fragment_unit="Da"))
    assert scan_matches(scans[0], ScanFilter(fragment_mz=(132.076,), fragment_min_percent=50))
    assert not scan_matches(scans[0], ScanFilter(fragment_mz=(132.076,), fragment_min_percent=50.01))


def test_all_or_any_over_fragments_and_losses():
    water = 18.010565
    first = _scan([85.029, 200.0], [10.0, 100.0], precursor=300.0, name="first")
    second = _scan([132.076, 200.0], [10.0, 100.0], precursor=300.0, name="second")
    both = _scan([85.029, 132.076], [10.0, 100.0], precursor=300.0, name="both")
    # A stated charge of 2: the loss is still the stored precursor m/z minus the value, never halved.
    charged = _scan([300.0 - water, 300.0 - water / 2], [50.0, 60.0], precursor=300.0, charge=2, name="charged")
    unknown = _scan([300.0 - water], [50.0], precursor=None, name="no precursor")
    absent = _scan([300.0 - water], [50.0], precursor=float("nan"), name="nan precursor")
    low = _scan([1.0, 0.0], [50.0, 60.0], precursor=10.0, name="low precursor")
    scans = [first, second, both, charged, unknown, absent, low]

    def names(**settings):
        return [scan.scan_id for scan in apply_filter(scans, ScanFilter(**settings))]

    # Two scans that each hold one of the two ions do not satisfy "all" together.
    assert names(fragment_mz=(85.029, 132.076)) == ["both"]
    assert names(fragment_mz=(85.029, 132.076), match_any=True) == ["first", "second", "both"]
    assert names(neutral_loss=(water,)) == ["charged"]
    assert names(neutral_loss=(water / 2,)) == ["charged"]  # A peak at precursor − 9.005 is itself a difference of m/z.
    assert names(neutral_loss=(water,), fragment_tolerance=1.0, fragment_unit="Da") == ["charged"]
    assert names(fragment_mz=(85.029,), neutral_loss=(water,), match_any=True) == ["first", "both", "charged"]
    assert names(fragment_mz=(85.029,), neutral_loss=(water,)) == []
    # Fragment tolerance is applied around the expected fragment m/z, here 300 − 100 = 200 ± 20 ppm.
    assert names(neutral_loss=(100.0 - 200 * 19e-6,)) == ["first", "second"]
    assert names(neutral_loss=(100.0 - 200 * 21e-6,)) == []
    # One peak may answer a fragment rule and a loss rule; the base-peak share applies to each.
    assert names(fragment_mz=(200.0,), neutral_loss=(100.0,)) == ["first", "second"]
    assert names(fragment_mz=(85.029,), neutral_loss=(100.0,), fragment_min_percent=10) == ["first"]
    assert names(fragment_mz=(85.029,), neutral_loss=(100.0,), fragment_min_percent=11) == []
    # An expected m/z of zero or below is false even where a peak sits at m/z 0.
    def low_has(loss, tolerance):
        return scan_matches(low, ScanFilter(neutral_loss=(loss,), fragment_tolerance=tolerance, fragment_unit="Da"))

    assert low_has(9.0, 0.5) and not low_has(10.0, 0.5) and not low_has(11.0, 2.0)
    # Precursor and RT filters stay AND, whichever way the ions combine.
    assert names(fragment_mz=(85.029, 132.076), match_any=True, precursor_mz=10.0) == []
    assert names(fragment_mz=(85.029, 132.076), match_any=True, rt_min=2.0) == []


def test_filter_fields_notes_and_clear(qapp, tmp_path):
    path = tmp_path / "ions.mzML"
    write_mzml(path, [
        dict(id="a", ms_level=2, centroid=True, rt=1.0, precursor_mz=300.0, charge=1, mz=[85.029, 132.076, 200.0], intensity=[10.0, 20.0, 100.0]),
        dict(id="b", ms_level=2, centroid=True, rt=2.0, precursor_mz=300.0, charge=2, mz=[132.076, 200.0], intensity=[20.0, 100.0]),
        dict(id="c", ms_level=2, centroid=True, rt=3.0, precursor_mz=300.0, charge=-3, mz=[85.029, 200.0], intensity=[20.0, 100.0]),
        dict(id="d", ms_level=2, centroid=True, rt=4.0, precursor_mz=300.0, mz=[150.0], intensity=[5.0]),
    ])
    window = MainWindow()
    window.show()
    try:
        assert window.load_paths_sync([str(path)]) == []

        def shown(fragment="", loss="", match_any=False):
            window.fragment.setText(fragment)
            window.neutral_loss.setText(loss)
            window.ion_match.setCurrentIndex(int(match_any))
            window._apply_filters()
            return "".join(scan.scan_id for scan in window._matches), window.filter_note.text()

        assert _read_filter(window) == (ScanFilter(), "")
        assert shown("132.076") == ("ab", "")
        assert shown(" 85.029 ,132.076") == ("a", "")
        assert _read_filter(window)[0] == ScanFilter(fragment_mz=(85.029, 132.076))
        assert shown("85.029, 132.076", match_any=True) == ("abc", "")
        assert shown(loss="100") == ("abc", "2 shown scans state a charge above 1; there the m/z difference is not a neutral mass.")
        assert shown("132.076", "100") == ("ab", "1 shown scan states a charge above 1; there the m/z difference is not a neutral mass.")
        assert shown("85.029, 132.076", "100") == ("a", "")
        assert _read_filter(window)[0] == ScanFilter(fragment_mz=(85.029, 132.076), neutral_loss=(100.0,))

        # An unreadable field is ignored, as an unreadable single value always was.
        assert shown("132.076, x") == ("abcd", "Fragment m/z: could not read 'x'. Use commas between values.")
        assert shown("132.076,") == ("abcd", "Fragment m/z: there is an empty entry. Use commas between values.")
        assert shown("132.076", "100, 0") == ("ab", "Neutral loss: values must be greater than 0.")
        assert shown(loss="-18")[1] == "Neutral loss: values must be greater than 0."
        assert shown("x", "y")[1] == ("Fragment m/z: could not read 'x'. Use commas between values. "
                                      "Neutral loss: could not read 'y'. Use commas between values.")
        many = ", ".join(["132.076"] * (MAX_ION_RULES - 1))
        assert shown(many, "100")[0] == "ab"
        assert shown(many, "100, 100") == ("abcd", "Fragment m/z and Neutral loss: use at most 16 values together.")

        window.fragment_percent.setValue(25.0)
        assert shown("132.076", match_any=True)[0] == ""
        window.clear_filters()
        assert (window.fragment.text(), window.neutral_loss.text(), window.ion_match.currentText()) == ("", "", "Match all")
        assert _read_filter(window) == (ScanFilter(), "") and len(window._matches) == 4 and window.filter_note.text() == ""

        order = [window.precursor]
        while order[-1] is not window.rt_max:
            order.append(order[-1].nextInFocusChain())
        fields = [window.precursor, window.precursor_tol, window.precursor_unit, window.fragment, window.fragment_tol,
                  window.fragment_unit, window.neutral_loss, window.ion_match, window.fragment_percent, window.rt_min, window.rt_max]
        assert [widget for widget in order if widget in fields] == fields
        assert window.neutral_loss.accessibleName() == "Neutral loss" and "not scaled by charge" in window.neutral_loss.toolTip()
        assert window.ion_match.accessibleName() and [window.ion_match.itemText(i) for i in range(2)] == ["Match all", "Match any"]
    finally:
        close(window)


def test_listed_ions_filter_a_few_thousand_scans_quickly(tmp_path):
    import time
    rng = np.random.default_rng(11)
    scans = []
    for index in range(4000):
        mz = np.sort(rng.uniform(50, 900, 300))
        scans.append(_scan(mz, rng.uniform(1, 1000, mz.size), precursor=float(rng.uniform(300, 900)), name=str(index)))
    spec = ScanFilter(fragment_mz=tuple(rng.uniform(50, 900, 4)), neutral_loss=(18.0106, 162.0528), match_any=True,
                      fragment_tolerance=0.01, fragment_unit="Da")
    started = time.perf_counter()
    matches = apply_filter(scans, spec)
    seconds = time.perf_counter() - started
    assert 0 < len(matches) < len(scans)
    assert seconds < 1.0, seconds


def test_exact_minimum_height_and_unusable_masses():
    scan = _scan([100.0, np.nan, 200.0], [7.0, 1.0, 100.0], precursor=300.0)
    assert scan_matches(scan, ScanFilter(fragment_mz=(100.0,), fragment_min_percent=7.0))
    assert not scan_matches(scan, ScanFilter(fragment_mz=(100.0,), fragment_min_percent=7.1))
    assert scan_matches(scan, ScanFilter(fragment_mz=(200.0,), neutral_loss=(100.0, 200.0)))


@pytest.mark.parametrize("charge, assigned", [(None, True), (1, True), (-1, True), (2, False), (-2, False)])
def test_spectrum_losses_from_a_multiply_charged_precursor_are_not_assigned(charge, assigned):
    settings = FormulaSettings()
    analysis = analyze_spectrum(np.array([200.0]), np.array([100.0]), centroid=True, precursor_mz=218.010565,
                                charge=charge, formulas=FormulaIndex(), settings=settings)
    assert bool(analysis.assigned_pairs) == assigned
