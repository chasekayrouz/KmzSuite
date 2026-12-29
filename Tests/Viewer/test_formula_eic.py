"""EIC from a formula and adduct: masses, parsing, traces equal to typed numbers, and the dialog."""

import numpy as np
import pytest
from pyteomics import mass as pyteomics_mass
from PySide6.QtWidgets import QApplication

from kmz2viewer import formula as ms2_formula
from kmzcore.masses import ADDUCTS, ELECTRON_MASS, MONOISOTOPIC, adduct_mz, adduct_named, parse_formula
from kmzviewer.export_svg import ExportOptions
from kmzviewer.extract import MassList, describe_targets, extract_eics, parse_targets, trace_plan
from kmzviewer.gui.app import MainWindow
from kmzviewer.gui.dialogs import ExtractDialog
from kmzviewer.gui.manage_chromatograms import ManageChromatogramsDialog
from kmzviewer.mzml_index import index_ms1
from Tests.Viewer.mzml_factory import write_mzml
from Tests.Viewer.test_ms1_comparison import close
from Tests.Viewer.test_mz_filter import wait_idle

GLUCOSE = 180.06338810  # PubChem monoisotopic mass of C6H12O6, CID 5793
PROTON = 1.007276  # Huang et al., J Am Soc Mass Spectrom 1999, 10, 1166, as tabulated by the Fiehn laboratory
# (formula, adduct, published m/z, tolerance). PubChemLite lists the m/z of each adduct of glucose.
# Its [M+H−H2O]+ column leaves the electron in (cholesterol 369.35212), so the literature value
# for cholesterol stands in. Where no compound value was found, the published monoisotopic
# mass and the published adduct rule give the expectation.
PUBLISHED = [
    ("C6H12O6", "[M+H]+", 181.070666, 5e-6),
    ("C6H12O6", "[M+NH4]+", 198.097213, 5e-6),
    ("C6H12O6", "[M+Na]+", 203.052608, 5e-6),
    ("C6H12O6", "[M+K]+", 219.026548, 5e-6),
    ("C27H46O", "[M+H−H2O]+", 369.3516, 5e-5),
    ("C6H12O6", "[M]+", 180.06284142, 5e-6),
    ("C50H71N13O12", "[M+2H]2+", 1045.5345 / 2 + PROTON, 5e-5),  # angiotensin II, PubChem mass; 523.7745
    ("C2H6OS", "[2M+H]+", 157.035148, 5e-6),  # dimethyl sulfoxide, Keller et al. 2008 background-ion list
    ("C6H12O6", "[M−H]−", 179.056114, 5e-6),
    ("C6H12O6", "[M+Cl]−", 215.03279, 5e-6),  # eLife 2024, 96892, supplementary ion table
    ("C6H12O6", "[M+HCOO]−", 225.061591, 5e-6),
    ("C6H12O6", "[M+CH3COO]−", 239.077241, 5e-6),
    ("C6H12O6", "[M]−", 180.06393858, 5e-6),
    ("C6H12O6", "[M−2H]2−", GLUCOSE / 2 - PROTON, 5e-6),
    ("C6H12O6", "[2M−H]−", 2 * GLUCOSE - PROTON, 5e-6),
]


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_one_mass_table_and_a_published_mass_for_every_adduct():
    assert [MONOISOTOPIC[symbol] for symbol in "CHNOS"] == [
        12.0, 1.00782503224, 14.00307400443, 15.99491461957, 31.9720711744]
    assert (ms2_formula.MASS_C, ms2_formula.MASS_H, ms2_formula.MASS_N, ms2_formula.MASS_O, ms2_formula.MASS_S) == tuple(
        MONOISOTOPIC[symbol] for symbol in "CHNOS")
    assert list(MONOISOTOPIC) == ["C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Si", "Na", "K"]
    for symbol, value in MONOISOTOPIC.items():
        # An independent, older NIST table: catches a wrong isotope or a mistyped digit.
        assert value == pytest.approx(pyteomics_mass.nist_mass[symbol][0][0], abs=2e-6)
    assert ELECTRON_MASS == 0.000548579909065
    assert [name for _formula, name, _mz, _tolerance in PUBLISHED] == [adduct.name for adduct in ADDUCTS]
    for formula, name, published, tolerance in PUBLISHED:
        assert adduct_mz(formula, adduct_named(name)) == pytest.approx(published, abs=tolerance), (formula, name)
    # The electron leaves a cation and joins an anion.
    neutral = 6 * 12.0 + 12 * MONOISOTOPIC["H"] + 6 * MONOISOTOPIC["O"]
    assert adduct_mz("C6H12O6", adduct_named("[M]+")) == pytest.approx(neutral - ELECTRON_MASS, abs=1e-12)
    assert adduct_mz("C6H12O6", adduct_named("[M]−")) == pytest.approx(neutral + ELECTRON_MASS, abs=1e-12)
    assert [adduct.polarity for adduct in ADDUCTS] == ["positive"] * 8 + ["negative"] * 7


@pytest.mark.parametrize("text,message", [
    ("C6H12O6·H2O", "Could not read '·H2O'"), ("(CH3)2CO", "Could not read"), ("C6H12O6+", "Could not read '+'"),
    ("Co2", "Co is not a supported element"), ("D2O", "D is not a supported element"),
    ("C6h12", "Could not read 'h12'"), ("C0H4", "must be 1 or more"), ("C1001", "more than 1000 C"),
    ("C999C2", "more than 1000 C"), ("C" + "9" * 5000, "more than 1000 C"),
])
def test_formula_rules_refuse_what_they_cannot_read(text, message):
    with pytest.raises(ValueError, match=message.replace("(", r"\(").replace("+", r"\+")):
        parse_formula(text)


def test_formulas_adducts_and_entries():
    assert parse_formula("CH3COOH") == parse_formula("C2H4O2") == {"C": 2, "H": 4, "O": 2}
    assert parse_formula("NaCl") == {"Na": 1, "Cl": 1} and parse_formula("SiO2") == {"Si": 1, "O": 2}
    assert parse_formula("CHBr3") == {"C": 1, "H": 1, "Br": 3} and parse_formula("C1000")["C"] == 1000
    for formula, name, message in [
        ("C6F6", "[M−H]−", "C6F6 has no H to lose for [M−H]−."),
        ("C6HF5", "[M−2H]2−", "C6HF5 has only 1 H to lose for [M−2H]2−."),
        ("C6H6", "[M+H−H2O]+", "C6H6 has no O to lose for [M+H−H2O]+."),
        ("H", "[M−H]−", "[M−H]− leaves no atoms of H."),
    ]:
        with pytest.raises(ValueError) as error:
            adduct_mz(formula, adduct_named(name))
        assert str(error.value) == message
    assert adduct_mz("C6HF5", adduct_named("[2M−H]−")) > 0  # Two molecules hold the one H that is lost.

    target = parse_targets(" C15H10O5 , CH3COOH ", 10, "[M+H]+")
    assert target.formulas == (("C15H10O5", "[M+H]+"), ("CH3COOH", "[M+H]+"))
    assert target.masses == (adduct_mz("C15H10O5", adduct_named("[M+H]+")), adduct_mz("C2H4O2", adduct_named("[M+H]+")))
    assert describe_targets(parse_targets("C15H10O5", 10, "[M+H]+"), "positive", False, 1).startswith(
        "C15H10O5 [M+H]+ → m/z 271.0601 (calculated, monoisotopic). ")
    for text, adduct, message in [
        ("C15H10O5, 271.06", "[M+H]+", "formulas or m/z values, not both"), ("271.06, C15H10O5", "[M+H]+", "not both"),
        ("C15H10O5,", "[M+H]+", "empty entry"), ("C15H10O5", None, "Choose an adduct"),
        ("C15H10O5-C15H10O6", "[M+H]+", "Could not read '-C15H10O6'"), ("c15h10o5", "[M+H]+", "Could not read 'c15h10o5'"),
        ("C15H10O5", "[M+Li]+", "Unknown adduct"),
    ]:
        with pytest.raises(ValueError, match=message):
            parse_targets(text, 10, adduct)


def test_numeric_entries_keep_their_labels_details_and_keys(tmp_path):
    assert parse_targets("273.1559, 301.1412", 10) == MassList((273.1559, 301.1412), 10)
    assert parse_targets("273.1559", 10, "[M+H]+") == MassList((273.1559,), 10)  # An adduct never touches a number.
    assert trace_plan(parse_targets("273.1559", 10), "all", False) == [(
        "EIC 273.1559 ±10 ppm",
        "MS1, all polarities, 273.1559 ±10 ppm, inclusive m/z 273.153168441 to 273.158631559.",
        [(273.153168441, 273.158631559)])]
    assert trace_plan(parse_targets("301.1412, 273.1559", 5.5), "negative", True) == [(
        "EIC 301.1412 + 273.1559 ±5.5 ppm",
        "MS1, negative, merged ±5.5 ppm windows: 301.1412 [301.1395437234, 301.1428562766]; "
        "273.1559 [273.1543976425, 273.1574023574]. A point that falls in two windows is counted in both.",
        [(301.13954372340004, 301.14285627660007), (273.15439764254995, 273.15740235745)])]
    assert trace_plan(parse_targets("100,200,300,400,500", 10), "all", True)[0][0] == "EIC 5 masses ±10 ppm"
    assert trace_plan(parse_targets("250-300", 10), "all", False) == [(
        "EIC 250-300", "MS1, all polarities, m/z 250 through 300 inclusive. ppm is not applied.", [(250.0, 300.0)])]
    assert describe_targets(parse_targets("273.1559, 301.1412", 10), "positive", False, 2) == (
        "2 file(s). 2 MS1 chromatograms per file, ±10 ppm, positive scans.")
    path = tmp_path / "numbers.mzML"
    write_mzml(path, [dict(mz=[100.0, 200.0], intensity=[3.0, 4.0], rt=1.0, polarity=1)])
    scans = index_ms1(path)
    single, = extract_eics(str(path), scans, parse_targets("200", 10), "all", False, [1], ["#0072b2"])
    merged, = extract_eics(str(path), scans, parse_targets("200, 100", 10), "positive", True, [2], ["#0072b2"])
    ranged, = extract_eics(str(path), scans, parse_targets("100-200", 10), "all", False, [3], ["#0072b2"])
    assert single.extraction_key == ("eic", "all", "masses", (200.0,), 10.0) and single.y.tolist() == [4.0]
    assert merged.extraction_key == ("eic", "positive", "masses", (100.0, 200.0), 10.0) and merged.y.tolist() == [7.0]
    assert ranged.extraction_key == ("eic", "all", "range", 100.0, 200.0) and ranged.y.tolist() == [7.0]
    assert single.group_label == "EIC 200 ±10 ppm · all polarities"


def _glucose_run(path):
    positive = adduct_mz("C6H12O6", adduct_named("[M+H]+"))
    negative = adduct_mz("C6H12O6", adduct_named("[M−H]−"))
    inside, outside = 1 + 9e-6, 1 + 11e-6
    write_mzml(path, [
        dict(id="pos-1", mz=[positive, positive * inside, positive * outside], intensity=[5.0, 7.0, 100.0], rt=1.0, polarity=1),
        dict(id="neg-1", mz=[negative / inside, negative, positive], intensity=[11.0, 13.0, 1000.0], rt=1.1, polarity=-1),
        dict(id="pos-2", mz=[negative, positive], intensity=[2000.0, 17.0], rt=1.2, polarity=1),
    ])
    return positive, negative


def test_formula_traces_equal_the_same_number_typed_by_hand(qapp, tmp_path):
    path = tmp_path / "glucose.mzML"
    positive, negative = _glucose_run(path)
    assert positive == pytest.approx(181.070666, abs=5e-6) and negative == pytest.approx(179.056114, abs=5e-6)
    window = MainWindow()
    window.show()
    try:
        assert window.load_paths_sync([str(path)]) == []
        loaded = next(iter(window.session.files.values()))
        dialog = ExtractDialog([(loaded.file_id, loaded.name)], window)
        expected = {"[M+H]+": ("positive", positive, [12.0, 17.0], [0, 2]),
                    "[M−H]−": ("negative", negative, [24.0], [1])}
        for name, (polarity, mz, heights, rows) in expected.items():
            dialog.mz_edit.setText("C6H12O6")
            dialog.adduct.setCurrentIndex(dialog.adduct.findData(name))
            dialog.accept()
            request = dialog.request()
            assert (request["polarity"], request["adduct"]) == (polarity, name)
            window.extract_sync(request["text"], request["ppm"], request["polarity"], request["merge"],
                                request["file_ids"], adduct=request["adduct"])
            window.extract_sync(repr(mz), request["ppm"], polarity, False, request["file_ids"])
            calculated, typed = loaded.traces[-2:]
            assert calculated.y.tolist() == typed.y.tolist() == heights
            assert calculated.row.tolist() == typed.row.tolist() == rows
            np.testing.assert_array_equal(calculated.rt, typed.rt)
            assert calculated.mz_windows == typed.mz_windows
            assert typed.extraction_key == ("eic", polarity, "masses", (mz,), 10.0)
            assert calculated.extraction_key == typed.extraction_key + ((("C6H12O6", name),),)
            assert calculated.group_key != typed.group_key
        hydrogen = loaded.traces[1]
        assert hydrogen.label == "EIC C6H12O6 [M+H]+ 181.0707 ±10 ppm"
        assert hydrogen.group_label == "EIC C6H12O6 [M+H]+ 181.0707 ±10 ppm · +"
        assert "C6H12O6 [M+H]+, calculated monoisotopic m/z 181.0706645566 ±10 ppm" in hydrogen.detail

        # Formula and adduct stay with the trace through the m/z filter, SVG text and the manage dialog.
        window.apply_mz_filter(181.0, 181.1)
        wait_idle(window, qapp)
        shown = window._display_trace(hydrogen)
        assert shown.label == "EIC C6H12O6 [M+H]+ 181.0707 ±10 ppm [m/z 181–181.1]" and shown.y.tolist() == [12.0, 17.0]
        assert shown.extraction_key == hydrogen.extraction_key and "calculated" in shown.detail
        svg = tmp_path / "formula.svg"
        window.export_trace_ids([hydrogen.trace_id], str(svg), ExportOptions(xmin=0.9, xmax=1.3))
        assert "EIC C6H12O6 [M+H]+ 181.0707 [m/z 181–181.1]" in svg.read_text(encoding="utf-8")
        window.clear_mz_filter()
        manage = ManageChromatogramsDialog(window.session)
        groups = {item.text(0): item.toolTip(0) for family in (manage.tree.topLevelItem(i) for i in range(manage.tree.topLevelItemCount()))
                  for item in (family.child(j) for j in range(family.childCount()))}
        assert groups["EIC C6H12O6 [M+H]+ 181.0707 ±10 ppm · +"] == (
            f"MS1, positive polarity; m/z {positive!r} calculated for C6H12O6 [M+H]+; ±10.0 ppm.")
        assert groups["EIC 181.0706645566 ±10 ppm · +"] == f"MS1, positive polarity; m/z {positive!r}; ±10.0 ppm."
        manage.close()

        # A merged trace names every formula once, with the shared adduct.
        window.extract_sync("C6H12O6, C5H10O5", 10, "negative", True, [loaded.file_id], adduct="[M−H]−")
        merged = loaded.traces[-1]
        pentose = adduct_mz("C5H10O5", adduct_named("[M−H]−"))
        assert merged.label == "EIC C6H12O6 + C5H10O5 [M−H]− ±10 ppm" and merged.y.tolist() == [24.0]
        assert merged.extraction_key == ("eic", "negative", "masses", (pentose, negative), 10.0,
                                         (("C5H10O5", "[M−H]−"), ("C6H12O6", "[M−H]−")))
        assert f"C5H10O5 {pentose:.10f}".rstrip("0") in merged.detail and "calculated monoisotopic m/z of [M−H]−" in merged.detail
    finally:
        close(window)


def test_an_unreadable_entry_never_keeps_the_calculated_mass(qapp):
    dialog = ExtractDialog([(1, "A.mzML")])
    try:
        for entry in ("c6H12O6", "181.07x", "C6H12O6X", ""):
            dialog.mz_edit.setText("C6H12O6")
            assert "181.0707" in dialog.note.text()
            dialog.mz_edit.setText(entry)
            assert "181.0707" not in dialog.note.text()
    finally:
        dialog.close()


@pytest.mark.parametrize("formula", ["C\uff10H4", "C\uff10\uff10\uff11H4", "C\u0662H4"])
def test_only_plain_digits_are_counts(formula):
    with pytest.raises(ValueError, match="Could not read"):
        parse_formula(formula)


def test_dialog_adduct_follows_polarity_and_formula_sets_it(qapp):
    dialog = ExtractDialog([(1, "A.mzML"), (2, "B.mzML")])
    try:
        assert not dialog.adduct.isEnabled() and dialog.polarity.isEnabled()
        assert [dialog.adduct.itemText(i) for i in range(dialog.adduct.count()) if dialog.adduct.itemText(i)] == [
            adduct.name for adduct in ADDUCTS]
        assert dialog.adduct.currentText() == "[M+H]+" and dialog.polarity.currentData() == "all"
        # The default adduct follows the user's polarity before any formula is typed.
        dialog.polarity.setCurrentIndex(dialog.polarity.findData("negative"))
        assert dialog.adduct.currentText() == "[M−H]−"
        dialog.polarity.setCurrentIndex(dialog.polarity.findData("positive"))
        assert dialog.adduct.currentText() == "[M+H]+"
        dialog.polarity.setCurrentIndex(dialog.polarity.findData("all"))

        dialog.mz_edit.setText("C15H10O5")
        assert dialog.adduct.isEnabled() and not dialog.polarity.isEnabled()
        assert dialog.polarity.currentData() == "positive"
        assert dialog.note.text() == ("C15H10O5 [M+H]+ → m/z 271.0601 (calculated, monoisotopic). "
                                      "2 file(s). 1 MS1 chromatogram per file, ±10 ppm, positive scans.")
        dialog.adduct.setCurrentIndex(dialog.adduct.findData("[M+Cl]−"))
        assert dialog.polarity.currentData() == "negative" and "[M+Cl]− → m/z 305.0222" in dialog.note.text()
        dialog.mz_edit.setText("C15H10O5, C6H12O6")
        assert dialog.merge.isEnabled() and dialog.adduct.currentText() == "[M+Cl]−"

        # An adduct the formula cannot form is explained at once and cannot be accepted.
        dialog.mz_edit.setText("C6F6")
        dialog.adduct.setCurrentIndex(dialog.adduct.findData("[M−H]−"))
        assert dialog.error.text() == "C6F6 has no H to lose for [M−H]−." and "→" not in dialog.note.text()
        dialog.accept()
        assert dialog.result() == 0 and dialog.error.text() == "C6F6 has no H to lose for [M−H]−."

        # Clearing the formula returns the polarity the user had chosen.
        dialog.mz_edit.setText("")
        assert dialog.polarity.currentData() == "all" and dialog.polarity.isEnabled()
        assert not dialog.adduct.isEnabled() and dialog.error.text() == ""
        dialog.mz_edit.setText("273.1559")
        assert not dialog.adduct.isEnabled() and dialog.polarity.currentData() == "all"
        dialog.accept()
        assert dialog.request() == {"text": "273.1559", "ppm": 10.0, "polarity": "all", "merge": False,
                                    "file_ids": [1, 2], "adduct": None}
        order = [dialog.mz_edit]
        while order[-1] is not dialog.polarity:
            order.append(order[-1].nextInFocusChain())
        assert [widget for widget in order if widget in (dialog.mz_edit, dialog.adduct, dialog.ppm, dialog.polarity)] == [
            dialog.mz_edit, dialog.adduct, dialog.ppm, dialog.polarity]
        assert (dialog.mz_edit.accessibleName(), dialog.adduct.accessibleName()) == ("m/z or formula", "Adduct")
    finally:
        dialog.close()
