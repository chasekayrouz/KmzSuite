"""Extract and SVG export dialogs."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

from kmzcore.masses import ADDUCTS, adduct_named
from kmzviewer.extract import MzRange, describe_targets, is_formula_entry, parse_targets
from kmzviewer.dad import IsoabsorbanceExtraction, WavelengthBand, WavelengthExtraction


class Ms2FilesDialog(QDialog):
    """Choose source files independently of chromatogram/spectrum visibility."""
    def __init__(self, files, parent=None, *, selected_file_ids=()):
        super().__init__(parent)
        self.setWindowTitle("Open current files in Kmz2Viewer")
        self.resize(560, 340)
        self.file_list = QListWidget()
        selected = set(selected_file_ids)
        for loaded in files:
            item = QListWidgetItem(loaded.path)
            item.setData(Qt.ItemDataRole.UserRole, loaded.file_id)
            item.setToolTip(loaded.path)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if not selected or loaded.file_id in selected
                               else Qt.CheckState.Unchecked)
            self.file_list.addItem(item)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Open | QDialogButtonBox.StandardButton.Cancel)
        self.open_button = buttons.button(QDialogButtonBox.StandardButton.Open)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.file_list.itemChanged.connect(lambda _: self._sync_open())
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Choose one or more files. The new MS/MS session starts with no filters."))
        layout.addWidget(self.file_list)
        layout.addWidget(buttons)
        self._sync_open()

    def checked_file_ids(self):
        return [self.file_list.item(i).data(Qt.ItemDataRole.UserRole)
                for i in range(self.file_list.count())
                if self.file_list.item(i).checkState() == Qt.CheckState.Checked]

    def _sync_open(self):
        self.open_button.setEnabled(bool(self.checked_file_ids()))

    def accept(self):
        if self.checked_file_ids():
            super().accept()


_EXTRACT_HELP = (
    "ppm applies to one m/z, a comma-separated list, or the m/z calculated from formulas such as "
    "C15H10O5 for the chosen adduct. An explicit range such as 250-300 sums that interval and does "
    "not use ppm. MS level is MS1."
)


class ExtractDialog(QDialog):
    def __init__(self, files: list[tuple[int, str]], parent=None, *, selected_file_ids=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Extract EIC")
        self.setMinimumWidth(460)
        self._target = None

        self.mz_edit = QLineEdit()
        self.mz_edit.setPlaceholderText("273.1559, 301.1412    250-300    C15H10O5")
        self.mz_edit.setAccessibleName("m/z or formula")
        self.adduct = QComboBox()
        self.adduct.setAccessibleName("Adduct")
        self.adduct.setToolTip("The ion whose monoisotopic m/z is calculated from each formula.")
        for adduct in ADDUCTS:
            self.adduct.addItem(adduct.name, adduct.name)
        self.adduct.insertSeparator(sum(adduct.charge > 0 for adduct in ADDUCTS))
        self.adduct.setEnabled(False)
        self.ppm = QDoubleSpinBox()
        self.ppm.setRange(0.0, 1_000_000.0)
        self.ppm.setDecimals(4)
        self.ppm.setValue(10.0)
        self.ppm.setSuffix(" ppm")
        self.polarity = QComboBox()
        self.polarity.addItem("All", "all")
        self.polarity.addItem("Positive", "positive")
        self.polarity.addItem("Negative", "negative")
        self.merge = QCheckBox("Merge multiple masses into one chromatogram")
        self.file_list = QListWidget()
        for file_id, name in files:
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, file_id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            selected = selected_file_ids is None or file_id in selected_file_ids
            item.setCheckState(Qt.CheckState.Checked if selected else Qt.CheckState.Unchecked)
            self.file_list.addItem(item)

        all_button = QPushButton("All files")
        none_button = QPushButton("No files")
        all_button.clicked.connect(lambda: self._check_files(Qt.CheckState.Checked))
        none_button.clicked.connect(lambda: self._check_files(Qt.CheckState.Unchecked))
        file_buttons = QHBoxLayout()
        file_buttons.addWidget(all_button)
        file_buttons.addWidget(none_button)
        file_buttons.addStretch(1)

        self.note = QLabel(_EXTRACT_HELP)
        self.note.setWordWrap(True)
        self.error = QLabel("")
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color: #9b2c2c;")
        # Reserved lines keep the controls still while the entry is typed.
        for label, lines in ((self.note, 3), (self.error, 2)):
            label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            label.setMinimumHeight(lines * label.fontMetrics().lineSpacing())

        form = QFormLayout()
        form.addRow("m/z or formula", self.mz_edit)
        form.addRow("Adduct", self.adduct)
        form.addRow("Tolerance", self.ppm)
        form.addRow("Polarity", self.polarity)
        form.addRow("MS level", QLabel("MS1"))
        form.addRow("", self.merge)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.mz_edit.returnPressed.connect(self.accept)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(QLabel("Files"))
        layout.addWidget(self.file_list)
        layout.addLayout(file_buttons)
        layout.addWidget(self.note)
        layout.addWidget(self.error)
        layout.addWidget(buttons)

        self._formula = False
        self._user_polarity = self.polarity.currentIndex()
        self.mz_edit.textChanged.connect(self._refresh_note)
        self.adduct.currentIndexChanged.connect(self._refresh_note)
        self.ppm.valueChanged.connect(self._refresh_note)
        self.polarity.currentIndexChanged.connect(self._refresh_note)
        self.merge.toggled.connect(self._refresh_note)
        self.file_list.itemChanged.connect(lambda _item: self._refresh_note())
        self._refresh_note()

    def _check_files(self, state: Qt.CheckState) -> None:
        for index in range(self.file_list.count()):
            self.file_list.item(index).setCheckState(state)

    def checked_file_ids(self) -> list[int]:
        chosen = []
        for index in range(self.file_list.count()):
            item = self.file_list.item(index)
            if item.checkState() == Qt.CheckState.Checked:
                chosen.append(int(item.data(Qt.ItemDataRole.UserRole)))
        return chosen

    def _sync_adduct(self, formula: bool) -> None:
        """A formula's adduct decides the polarity; otherwise the polarity decides the default adduct."""
        with QSignalBlocker(self.polarity), QSignalBlocker(self.adduct):
            if formula != self._formula:
                self._formula = formula
                if formula:
                    self._user_polarity = self.polarity.currentIndex()
                else:
                    self.polarity.setCurrentIndex(self._user_polarity)
                self.adduct.setEnabled(formula)
                self.polarity.setEnabled(not formula)
            wanted = self.polarity.currentData()
            chosen = adduct_named(self.adduct.currentData()).polarity
            if formula:
                self.polarity.setCurrentIndex(self.polarity.findData(chosen))
            elif wanted not in ("all", chosen):
                default = next(adduct.name for adduct in ADDUCTS if adduct.polarity == wanted)
                self.adduct.setCurrentIndex(self.adduct.findData(default))

    def _refresh_note(self) -> None:
        text = self.mz_edit.text().strip()
        self.error.setText("")
        formula = is_formula_entry(text)
        self._sync_adduct(formula)
        if not text:
            self.ppm.setEnabled(True)
            self.merge.setEnabled(False)
            self.note.setText(_EXTRACT_HELP)
            return
        try:
            target = parse_targets(text, float(self.ppm.value()), self.adduct.currentData())
        except ValueError as exc:
            self.ppm.setEnabled(True)
            self.merge.setEnabled(False)
            self.note.setText(_EXTRACT_HELP)
            if formula:
                # A calculated m/z is shown before extraction, so its absence is explained too.
                self.error.setText(str(exc))
            return
        if isinstance(target, MzRange):
            self.ppm.setEnabled(False)
            self.merge.setEnabled(False)
            self.merge.setChecked(False)
        else:
            self.ppm.setEnabled(True)
            self.merge.setEnabled(len(target.masses) > 1)
            if len(target.masses) < 2 and self.merge.isChecked():
                self.merge.setChecked(False)
        self.note.setText(
            describe_targets(
                target,
                self.polarity.currentData(),
                self.merge.isChecked(),
                len(self.checked_file_ids()),
            )
        )

    def accept(self) -> None:
        try:
            self._target = parse_targets(self.mz_edit.text(), float(self.ppm.value()), self.adduct.currentData())
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        if not self.checked_file_ids():
            self.error.setText("Choose at least one file.")
            return
        super().accept()

    def request(self) -> dict:
        assert self._target is not None
        return {
            "text": self.mz_edit.text(),
            "ppm": float(self.ppm.value()),
            "polarity": self.polarity.currentData(),
            "merge": self.merge.isChecked() and not isinstance(self._target, MzRange),
            "file_ids": self.checked_file_ids(),
            "adduct": self.adduct.currentData() if self._formula else None,
        }


class BpcDialog(QDialog):
    def __init__(self, files, parent=None, *, selected_file_ids=None):
        super().__init__(parent)
        self.setWindowTitle("Extract BPC")
        self.setMinimumWidth(460)
        self.polarity = QComboBox()
        for label, value in (("All", "all"), ("Positive", "positive"), ("Negative", "negative")):
            self.polarity.addItem(label, value)
        self.file_list = QListWidget()
        for file_id, name in files:
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, file_id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if selected_file_ids is None or file_id in selected_file_ids
                               else Qt.CheckState.Unchecked)
            self.file_list.addItem(item)
        file_buttons = QHBoxLayout()
        for label, state in (("All files", Qt.CheckState.Checked), ("No files", Qt.CheckState.Unchecked)):
            button = QPushButton(label)
            button.clicked.connect(lambda _checked=False, state=state: self._check_files(state))
            file_buttons.addWidget(button)
        file_buttons.addStretch(1)
        form = QFormLayout()
        form.addRow("Polarity", self.polarity)
        form.addRow("MS level", QLabel("MS1"))
        note = QLabel("One BPC per file: the highest native ion intensity in each selected MS1 scan. "
                      "Empty scans contribute zero. No centroiding or smoothing is applied.")
        note.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.file_list.itemChanged.connect(lambda _: self.ok_button.setEnabled(bool(self.checked_file_ids())))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(QLabel("Files"))
        layout.addWidget(self.file_list)
        layout.addLayout(file_buttons)
        layout.addWidget(note)
        layout.addWidget(buttons)
        self.ok_button.setEnabled(bool(self.checked_file_ids()))

    checked_file_ids = ExtractDialog.checked_file_ids
    _check_files = ExtractDialog._check_files

    def accept(self):
        if self.checked_file_ids():
            super().accept()


class WavelengthDialog(QDialog):
    def __init__(self, files, parent=None, *, mode="ewc", selected_file_ids=None):
        super().__init__(parent)
        self.mode = mode
        self.setWindowTitle({'twc': 'Extract TWC', 'ewc': 'Extract EWC', 'iso': 'Extract isoabsorbance plot'}[mode])
        self.setMinimumWidth(460)
        self.wavelength = QLineEdit('254')
        self.wavelength.setPlaceholderText('254, 280')
        def spin(value):
            control = QDoubleSpinBox()
            control.setDecimals(3)
            control.setRange(0, 100000)
            control.setValue(value)
            control.setSuffix(' nm')
            return control
        self.bandwidth = spin(4)
        self.reference = QCheckBox('Subtract reference band')
        self.reference_wavelength = spin(360)
        self.reference_bandwidth = spin(100)
        self.reference_wavelength.setEnabled(False)
        self.reference_bandwidth.setEnabled(False)
        self.reference.toggled.connect(self.reference_wavelength.setEnabled)
        self.reference.toggled.connect(self.reference_bandwidth.setEnabled)
        form = QFormLayout()
        if mode == 'ewc':
            form.addRow('Wavelength(s)', self.wavelength)
            form.addRow('Full bandwidth', self.bandwidth)
        if mode != 'twc':
            form.addRow(self.reference)
            form.addRow('Reference wavelength', self.reference_wavelength)
            form.addRow('Reference full bandwidth', self.reference_bandwidth)
        self.file_list = QListWidget()
        for file_id, name in files:
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, file_id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if selected_file_ids is None or file_id in selected_file_ids else Qt.CheckState.Unchecked)
            self.file_list.addItem(item)
        all_button, none_button = QPushButton('All files'), QPushButton('No files')
        all_button.clicked.connect(lambda: self._check_files(Qt.CheckState.Checked))
        none_button.clicked.connect(lambda: self._check_files(Qt.CheckState.Unchecked))
        file_buttons = QHBoxLayout()
        file_buttons.addWidget(all_button)
        file_buttons.addWidget(none_button)
        file_buttons.addStretch()
        note = QLabel('Sum absorbance over all acquired wavelengths.' if mode == 'twc' else
                      "Absorbance at every acquired wavelength and time, one map per file, in signed native mAU. "
                      "The optional reference subtracts each scan's mean absorbance in the reference band from all its "
                      "wavelengths. Band edges are inclusive; no interpolation, smoothing or baseline correction."
                      if mode == 'iso' else
                      'Mean absorbance within wavelength ± half bandwidth, minus the optional reference mean. '
                      'Separate wavelengths with commas. Band edges are inclusive; no interpolation. '
                      'Zero bandwidth requires an exact acquired wavelength.')
        note.setWordWrap(True)
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet('color: #9b2c2c;')
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(QLabel('Files'))
        layout.addWidget(self.file_list)
        layout.addLayout(file_buttons)
        layout.addWidget(note)
        layout.addWidget(self.error)
        layout.addWidget(buttons)

    checked_file_ids = ExtractDialog.checked_file_ids
    _check_files = ExtractDialog._check_files

    def settings(self):
        if self.mode == 'twc':
            return [WavelengthExtraction()]
        reference = WavelengthBand(self.reference_wavelength.value(), self.reference_bandwidth.value()) if self.reference.isChecked() else None
        if self.mode == 'iso':
            return [IsoabsorbanceExtraction(reference)]
        try:
            wavelengths = list(dict.fromkeys(float(x.strip()) for x in self.wavelength.text().split(',')))
        except ValueError:
            raise ValueError('Enter one or more numeric wavelengths separated by commas.') from None
        return [WavelengthExtraction(WavelengthBand(x, self.bandwidth.value()), reference) for x in wavelengths]

    def accept(self):
        try:
            self.settings()
            if not self.checked_file_ids():
                raise ValueError('Choose at least one file.')
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        super().accept()


# Re-export for callers of the original dialogs module.
from kmzviewer.gui.svg_preview import ExportDialog
