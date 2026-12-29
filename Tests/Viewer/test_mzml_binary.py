"""Cross-reader mzML binary declarations and payload integrity."""
import base64
from compression import zstd
import re
import xml.etree.ElementTree as ET
import zlib

import numpy as np
import pytest

from kmz2viewer.index import index_ms2
from kmzcomet import reader as comet
from kmzconvert_core.reference import iter_records
from kmzcore import psi_ms
from kmzcore.mzml_binary import ArrayError, NONE, SHUFFLED, ZLIB, ZSTD
from kmzviewer.mzml_index import load_ms1
from kmzviewer.spectra import SpectrumReader
from scripts.benchmarks.ms1_mzml import filter_profile_mzml
from Tests.Viewer.mzml_factory import write_mzml

# OpenMS 3.6.0 MzMLFile.store, setCompression(True), setZstdCompression(True),
# setMz32Bit(False), setIntensity32Bit(True). Synthetic sorted uniform m/z and
# integer signal from NumPy default_rng(7). Copied verbatim, no suite encoder.
MZ = [441.50155439528123, 630.9925237095492, 644.5506284468662, 834.7042934371681, 980.8730959700995]
SIGNAL = [9011., 26742., 38279., 32829., 40587.]
OPENMS = ["KLUv/SAoQQEAXiZNZcbOSBz7buZF45i9XbCvZBkG8Gei/Ji3JBWme4OEio5AQEBAQA==",
          "KLUv/SAUoQAAAAAAAADM7Ic9iwzQFQAeRkZHR0c="]
TERMS = {t.id: t.name for t in psi_ms.vocabulary()["MS:1000572"].children}
ADVICE = "Export the file again with zlib compression or none."


def fixture(tmp_path, codec, *, group=False, accession_only=False, wrap=False, extra=None,
            label=None, damage=None, only_level=None):
    path = tmp_path / "arrays.mzML"
    write_mzml(path, [dict(id=f"scan={level}", mz=MZ, intensity=SIGNAL, rt=level,
                           tic=sum(SIGNAL), ms_level=level) for level in (1, 2)])
    text = path.read_text()
    original = '<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression" value=""/>'
    name = label or TERMS.get(codec, "unlisted encoding")
    display = "" if accession_only else f' name="{name}"'
    term = f'<cvParam cvRef="MS" accession="{codec}"{display}/>' if codec else ""
    if group:
        if group != "missing":
            groups = ('<referenceableParamGroupList count="1"><referenceableParamGroup id="codec">'
                      f'{term}</referenceableParamGroup></referenceableParamGroupList>')
            text = text.replace("<run ", groups + "<run ")
        term = '<referenceableParamGroupRef ref="codec"/>'
    if extra:
        term += f'<cvParam accession="{extra}"/>'
    blocks = text.split('<spectrum index=')
    for level in (1, 2):
        if only_level and level != only_level:
            continue
        block = blocks[level].replace(original, term)
        mz, signal = block.split("</binaryDataArray>", 1)
        signal = signal.replace('MS:1000523" name="64-bit float', 'MS:1000521" name="32-bit float')
        encoded = []
        for i, (values, dtype) in enumerate(((MZ, "<f8"), (SIGNAL, "<f4"))):
            raw = np.array(values, dtype).tobytes()
            if codec == ZLIB:
                raw = zlib.compress(raw)
            elif codec == ZSTD:
                raw = zstd.compress(raw)
            elif codec == SHUFFLED:
                raw = base64.b64decode(OPENMS[i])
            if damage and i == 0:
                raw = damage(raw)
            payload = base64.b64encode(raw).decode()
            if wrap:
                payload = "\n  " + payload[:9] + "\r\n  " + payload[9:] + "\n "
            encoded.append(payload)
        blocks[level] = re.sub(r"<binary>.*?</binary>", lambda _: f"<binary>{encoded.pop(0)}</binary>",
                               mz + "</binaryDataArray>" + signal)
    path.write_text("<spectrum index=".join(blocks))
    return path


def arrays(path, reader):
    if reader == "ms1":
        table = load_ms1(path, chunk_size=23)
        with SpectrumReader(path) as handle:
            return handle.read(table.spectrum_index[0])
    if reader == "ms2":
        scan, = index_ms2(path, chunk_size=17)
    else:
        scan, = comet.iter_scans(path)
    return scan.mz, scan.intensity


@pytest.mark.parametrize("reader", ["ms1", "ms2", "comet"])
@pytest.mark.parametrize("codec", sorted(TERMS))
def test_every_bundled_compression_term(tmp_path, reader, codec):
    path = fixture(tmp_path, codec, accession_only=True)
    if codec in (ZLIB, NONE, ZSTD, SHUFFLED):
        mz, intensity = arrays(path, reader)
        assert mz.tobytes() == np.array(MZ).tobytes()
        assert intensity.tobytes() == np.array(SIGNAL).tobytes()
    else:
        with pytest.raises(ArrayError) as error:
            arrays(path, reader)
        assert str(error.value) == (f"The m/z array of scan=1 uses {TERMS[codec]} ({codec}), "
                                    f"which KmzSuite cannot read. {ADVICE}")


@pytest.mark.parametrize("reader", ["ms1", "ms2", "comet"])
@pytest.mark.parametrize("codec", [None, NONE, ZLIB, ZSTD, SHUFFLED])
def test_wrapped_and_inherited_arrays(tmp_path, reader, codec):
    path = fixture(tmp_path, codec, group=True, wrap=True, extra=codec)
    mz, signal = arrays(path, reader)
    np.testing.assert_array_equal(mz, MZ)
    np.testing.assert_array_equal(signal, SIGNAL)


@pytest.mark.parametrize("reader", ["ms1", "ms2", "comet"])
@pytest.mark.parametrize("codec, options, reason", [
    (ZLIB, dict(group=True, extra=NONE), "conflicting compression"),
    (ZSTD, dict(group="missing"), "parameter group"),
    (NONE, dict(label="zlib compression"), "conflicting accession"),
    ("MS:9999999", {}, "unknown term"),
    ("MS:1002312", dict(group=True), "MS-Numpress"),
    (ZLIB, dict(damage=lambda b: b[:-1]), "damaged"),
    (ZLIB, dict(damage=lambda b: b + b"x"), "damaged"),
    (ZSTD, dict(damage=lambda b: b[:-1]), "damaged"),
    (ZSTD, dict(damage=lambda b: b + zstd.compress(b"")), "damaged"),
    (SHUFFLED, dict(damage=lambda b: b + b"trailing"), "damaged"),
    (SHUFFLED, dict(damage=lambda b: b"x" * 40), "damaged"),
    (ZSTD, dict(damage=lambda b: zstd.compress(bytes(1000000))), "damaged"),
    (ZLIB, dict(damage=lambda b: zlib.compress(bytes(1000000))), "damaged"),
    (NONE, dict(damage=lambda b: b + b"x"), "damaged"),
    (NONE, dict(damage=lambda b: b""), "damaged"),
    (None, dict(damage=lambda b: b[:-8]), "does not specify compression"),
])
def test_unreadable_arrays(tmp_path, reader, codec, options, reason):
    path = fixture(tmp_path, codec, **options)
    with pytest.raises(ArrayError, match=reason):
        arrays(path, reader)


@pytest.mark.parametrize("index, skipped", [(load_ms1, 2), (index_ms2, 1)])
def test_unsupported_skipped_arrays_detected_at_open_without_inflating(tmp_path, index, skipped):
    index(fixture(tmp_path, ZLIB, only_level=skipped, damage=lambda b: b"junk"))
    with pytest.raises(ArrayError, match=rf"scan={skipped} uses MS-Numpress"):
        index(fixture(tmp_path, "MS:1002312", group=True, only_level=skipped))


@pytest.mark.parametrize("comment", ["", "<!-- whole-document check -->"])
@pytest.mark.parametrize("reader", ["ms1", "ms2", "comet"])
def test_an_unread_chromatogram_never_blocks_the_spectra(tmp_path, reader, comment):
    path = fixture(tmp_path, ZLIB)
    chromatogram = ('<chromatogramList count="1"><chromatogram index="0" id="TIC" defaultArrayLength="1">'
                    '<binaryDataArrayList count="1"><binaryDataArray encodedLength="4">'
                    '<cvParam cvRef="MS" accession="MS:1002312"/><cvParam cvRef="MS" accession="MS:1000595"/>'
                    '<binary>AAAA</binary></binaryDataArray></binaryDataArrayList></chromatogram></chromatogramList>')
    text = path.read_text()
    assert text.count("</spectrumList>") == 1
    path.write_text(text.replace("</spectrumList>", "</spectrumList>" + comment + chromatogram))
    mz, signal = arrays(path, reader)
    np.testing.assert_array_equal(mz, MZ)
    np.testing.assert_array_equal(signal, SIGNAL)


def test_fallback_sees_contradictions_before_pyteomics_flattens_groups(tmp_path):
    from kmz2viewer.index import _fill_with_pyteomics
    from types import SimpleNamespace
    path = fixture(tmp_path, ZLIB, group=True, extra=NONE)
    with SpectrumReader(path) as handle, pytest.raises(ArrayError, match="conflicting compression"):
        handle._direct = False
        handle.read(0)
    with pytest.raises(ArrayError, match="conflicting compression"):
        _fill_with_pyteomics(path, [SimpleNamespace(spectrum_index=1)])


def test_deferred_damage_precedes_later_unsupported_declaration(tmp_path, monkeypatch):
    monkeypatch.setattr(comet, "DEFER_CHARS", 0)
    path = fixture(tmp_path, "MS:1002312", only_level=2)
    path.write_text(re.sub(r"<binary>.*?</binary>", "<binary>AAAA</binary>", path.read_text(), count=1))
    with pytest.raises(ArrayError, match="m/z array of scan=1 is damaged"):
        list(comet.iter_scans(path))


@pytest.mark.parametrize("codec", [ZSTD, SHUFFLED])
def test_benchmark_rewrite_preserves_codec_precision_and_values(tmp_path, codec):
    path = fixture(tmp_path, codec, group=True)
    copy = filter_profile_mzml(path, tmp_path / "filtered.mzML", 1)
    record = next(iter_records(copy))
    assert record["arrays"]["mz"].tobytes() == np.array(MZ, "<f8").tobytes()
    assert record["arrays"]["intensity"].tobytes() == np.array(SIGNAL, "<f4").tobytes()
    assert ET.parse(copy).find(f'.//{{*}}cvParam[@accession="{codec}"]') is not None


@pytest.mark.parametrize("chunk", [19, 4096])
def test_spectrum_metadata_in_a_parameter_group_is_read_by_both_viewers(tmp_path, chunk):
    """MS level, polarity and representation may be stated once for many spectra."""
    path = tmp_path / "grouped.mzML"
    write_mzml(path, [dict(id=f"scan={n}", mz=[100., 101., 102.], intensity=[5., 9., 7.], rt=n, tic=21., centroid=True,
                           polarity=-1, ms_level=level, **({"precursor_mz": 300.} if level == 2 else {}))
                      for n, level in enumerate((1, 2), start=1)])
    text, groups = path.read_text(), []
    for level in (1, 2):
        start = text.index(f'id="scan={level}"')
        moved = [re.search(rf'<cvParam[^>]*accession="{a}"[^>]*/>', text[start:])[0]
                 for a in ("MS:1000511", "MS:1000127", "MS:1000129")]
        for param in moved:
            text = text[:start] + text[start:].replace(param, "", 1)
        at = text.index(">", start) + 1
        text = text[:at] + f'<referenceableParamGroupRef ref="G&amp;{level}"/>' + text[at:]
        groups.append(f'<referenceableParamGroup id="G&amp;{level}">{"".join(moved)}</referenceableParamGroup>')
    path.write_text(text.replace("<run ", '<referenceableParamGroupList count="2">' + "".join(groups)
                                 + "</referenceableParamGroupList><run ", 1))
    table = load_ms1(path, chunk_size=chunk)
    assert table.scan_id == ["scan=1"] and table.polarity.tolist() == [-1] and table.centroid.tolist() == [1]
    scan, = index_ms2(path, chunk_size=chunk)
    assert (scan.scan_id, scan.polarity, scan.representation, scan.n_peaks) == ("scan=2", -1, "centroid", 3)


def test_charge_and_intensity_belong_to_the_selected_ion_that_gives_the_mass(tmp_path):
    path = tmp_path / "ions.mzML"
    write_mzml(path, [dict(id="scan=1", mz=[100.], intensity=[5.], rt=1, ms_level=2, precursor_mz=300.)])
    second = ('<selectedIon><cvParam cvRef="MS" accession="MS:1000744" name="selected ion m/z" value="500"/>'
              '<cvParam cvRef="MS" accession="MS:1000041" name="charge state" value="3"/>'
              '<cvParam cvRef="MS" accession="MS:1000042" name="peak intensity" value="9"/></selectedIon>')
    text = path.read_text()
    path.write_text(text.replace("</selectedIonList>", second + "</selectedIonList>"))
    scan, = index_ms2(path)
    assert (scan.precursor_mz, scan.charge, scan.precursor_intensity) == (300., None, None)
    path.write_text(text.replace("<selectedIon>", second + "<selectedIon>"))
    scan, = index_ms2(path)
    assert (scan.precursor_mz, scan.charge, scan.precursor_intensity) == (500., 3, 9.)


def beside(path, *extra):
    """Add arrays to every spectrum, as other programs do."""
    text = path.read_text()
    path.write_text(text.replace("</binaryDataArrayList>", "".join(extra) + "</binaryDataArrayList>"))
    return path


def extra_array(kind, payload, codec=NONE, dtype="MS:1000523", length=""):
    return (f'<binaryDataArray{length} encodedLength="{len(payload)}"><cvParam accession="{kind}"/>'
            f'<cvParam accession="{dtype}"/><cvParam accession="{codec}"/><binary>{payload}</binary></binaryDataArray>')


@pytest.mark.parametrize("reader", ["ms1", "ms2", "comet"])
@pytest.mark.parametrize("extra", [
    # OpenMS states the number of strings, not bytes, for NUL-terminated ion names.
    extra_array("MS:1000786", base64.b64encode(b"y1\0b2++\0").decode(), dtype="MS:1001479", length=' arrayLength="2"'),
    # ThermoRawFileParser noise arrays have their own length but do not state it.
    extra_array("MS:1002744", base64.b64encode(np.arange(3.).tobytes()).decode()),
    extra_array("MS:1002893", "AAAA", codec="MS:1002312"),
    extra_array("MS:9999999", "AAAA"),
])
def test_arrays_no_app_reads_never_block_the_spectrum(tmp_path, reader, extra):
    mz, signal = arrays(beside(fixture(tmp_path, ZLIB), extra), reader)
    np.testing.assert_array_equal(mz, MZ)
    np.testing.assert_array_equal(signal, SIGNAL)


def test_tic_is_computed_when_a_scan_needs_the_whole_document(tmp_path):
    path = tmp_path / "latin1.mzML"
    write_mzml(path, [dict(id="scan=1", mz=MZ, intensity=SIGNAL, rt=1, ms_level=2, precursor_mz=300.)])
    text = path.read_text().replace('encoding="utf-8"', 'encoding="ISO-8859-1"')
    text = re.sub(r'<cvParam[^>]*MS:1000285[^>]*/>', "", text)
    path.write_bytes(text.replace("<scanList", '<userParam name="step \u00b5m"/><scanList', 1).encode("latin-1"))
    scan, = index_ms2(path)
    np.testing.assert_array_equal(scan.mz, MZ)
    assert scan.tic == sum(SIGNAL)


@pytest.mark.parametrize("index", [load_ms1, index_ms2])
def test_a_comment_does_not_make_a_truncated_file_unreadable(tmp_path, index):
    path = fixture(tmp_path, ZLIB)
    text = path.read_text().replace("<run ", "<!-- note --><run ")
    path.write_text(text[:text.index("</spectrumList>")] + "<chrom")
    assert len(index(path)) == 1


def test_the_fast_ms2_decoder_equals_the_xml_parser(tmp_path):
    from kmz2viewer.index import _parsed_arrays, _plain_arrays
    from kmzcore.mzml_binary import read_groups
    for codec in (None, NONE, ZLIB, ZSTD, SHUFFLED):
        for group in (False, True):
            path = fixture(tmp_path, codec, group=group)
            block = re.search(rb"<spectrum index=.1.*?</spectrum>", path.read_bytes(), re.S)[0]
            fast, slow = (f(block, read_groups(path), *rest) for f, rest in ((_plain_arrays, ({}, "x")), (_parsed_arrays, ())))
            assert [a.tobytes() for a in fast] == [a.tobytes() for a in slow] == [np.array(v).tobytes() for v in (MZ, SIGNAL)]
            assert _plain_arrays(block.replace(b"<binary>", b"<!-- x --><binary>"), read_groups(path), {}, "x") is None
