"""Validate mzML against a local official XSD and PSI-MS controlled vocabulary."""
import base64
import json
import hashlib
from pathlib import Path
import re
import sys
import zlib

from lxml import etree


def check_index(path):
    """Independently verify each indexed byte offset and the specified SHA-1."""
    with Path(path).open('rb') as f:
        header = f.read(4096)
        if b'<indexedmzML' not in header:
            return {'indexed': False}
        f.seek(max(0, Path(path).stat().st_size-4096))
        tail_start = f.tell()
        tail = f.read()
        offset_match = re.search(rb'<indexListOffset>([0-9]+)</indexListOffset>', tail)
        checksum_match = re.search(rb'<fileChecksum>([0-9a-f]{40})</fileChecksum>', tail)
        if offset_match is None or checksum_match is None:
            raise ValueError('Missing indexed mzML footer')
        index_offset = int(offset_match[1])
        f.seek(index_offset)
        # The index is small metadata, not the spectral payload.
        data = f.read(tail_start + offset_match.start() - index_offset)
        if not data.startswith(b'<indexList '):
            raise ValueError('indexListOffset does not point to indexList')
        indices = etree.fromstring(data)
        assert int(indices.get('count')) == len(indices)
        counts = {}
        seen = set()
        for index in indices:
            kind = index.get('name')
            assert kind in ('spectrum', 'chromatogram') and kind not in counts
            counts[kind] = len(index)
            previous = -1
            for item in index:
                offset, ident = int(item.text), item.get('idRef')
                assert previous < offset < index_offset and (kind, ident) not in seen
                previous = offset
                seen.add((kind, ident))
                f.seek(offset)
                opening = f.read(4096).split(b'>', 1)[0] + b'/>'
                element = etree.fromstring(opening)
                assert element.tag == kind and element.get('id') == ident, 'Indexed ID/offset mismatch'
        end = tail_start + checksum_match.start(1)
        f.seek(0)
        digest = hashlib.sha1()
        remaining = end
        while remaining:
            chunk = f.read(min(1024*1024, remaining))
            if not chunk:
                raise ValueError('Truncated indexed mzML')
            digest.update(chunk)
            remaining -= len(chunk)
        assert digest.hexdigest() == checksum_match[1].decode(), 'mzML checksum mismatch'
        return {'indexed': True, 'offsets_verified': counts, 'checksum_valid': True}


def decoded_record(data):
    """Compare writer records as literal XML plus ordered, independently inflated bytes.

    The production writer emits one spectrum/chromatogram per line. Preserve
    whitespace, numeric spelling, dtype, units and every other metadata byte.
    Check encodedLength itself before removing its digits from the comparison.
    """
    fields = []
    at = 0
    for binary in re.finditer(rb'<(?:\w+:)?binary>([^<]*)</(?:\w+:)?binary>', data):
        prefix = data[at:binary.start(1)]
        if not fields:
            count = int(re.search(rb' defaultArrayLength="([0-9]+)"', prefix)[1])
        length = re.search(rb'<(?:\w+:)?binaryDataArray encodedLength="([0-9]+)"', prefix)
        payload = binary[1]
        assert length and int(length[1]) == len(payload), 'Incorrect encodedLength'
        assert b'MS:1000574' in prefix[length.end():], 'Expected a zlib stream'
        inflater = zlib.decompressobj()
        raw = inflater.decompress(base64.b64decode(payload, validate=True), 8 * count + 1)
        assert inflater.eof and not inflater.unused_data, 'Invalid zlib stream'
        assert len(raw) == 8 * count, 'Incorrect array length for a converter record'
        fields.extend((prefix[:length.start(1)] + prefix[length.end(1):], raw))
        at = binary.end(1)
    return (*fields, data[at:])


def assert_same_mzml(first, second):
    """Check the two complete indexed writer outputs, allowing only codec-dependent changes."""
    left, right = check_index(first), check_index(second)
    assert left == right and left['indexed'], 'Different or absent indexed mzML records'
    counts = {'spectrum': 0, 'chromatogram': 0}

    def record(line):
        if line.startswith((b'<spectrum ', b'<chromatogram ')):
            return decoded_record(line)
        if line.lstrip().startswith(b'<offset '):
            return re.sub(rb'(?<=>)[0-9]+(?=</offset>)', b'', line)
        if line.startswith(b'<indexListOffset>'):
            return re.sub(rb'(?<=<indexListOffset>)[0-9]+(?=</indexListOffset>)', b'', line)
        if line.startswith(b'<fileChecksum>'):
            return re.sub(rb'(?<=<fileChecksum>)[a-f0-9]{40}(?=</fileChecksum>)', b'', line)
        return line

    with Path(first).open('rb') as a, Path(second).open('rb') as b:
        for line_no, (x, y) in enumerate(zip(a, b, strict=True), 1):
            assert record(x) == record(y), f'mzML metadata or decoded bytes differ at line {line_no}'
            for kind in counts:
                counts[kind] += x.startswith(f'<{kind} '.encode())
    assert counts == left['offsets_verified'], 'Incomplete index'


def check(path, schema_path, obo_path):
    terms = {}
    for block in Path(obo_path).read_text().split("[Term]"):
        ident = re.search(r"^id: (\S+)$", block, re.M)
        name = re.search(r"^name: (.+)$", block, re.M)
        if ident and name:
            terms[ident[1]] = name[1]
    schema = etree.XMLSchema(etree.parse(str(schema_path)))
    problems, seen = set(), set()
    for _, element in etree.iterparse(str(path), events=("end",), schema=schema, huge_tree=True):
        if etree.QName(element).localname == "cvParam":
            accession, name = element.get("accession"), element.get("name")
            seen.add(accession)
            if accession.startswith("MS:") and terms.get(accession) != name:
                problems.add((accession, name, terms.get(accession)))
            unit = element.get("unitAccession")
            if unit and unit.startswith("MS:") and terms.get(unit) != element.get("unitName"):
                problems.add((unit, element.get("unitName"), terms.get(unit)))
        if etree.QName(element).localname in ("spectrum", "chromatogram"):
            element.clear()
    return {"xsd_valid": True, "psi_ms_names_valid": not problems, 'index': check_index(path),
            "unique_cv_terms": sorted(seen), "cv_problems": sorted(problems),
            "scope": "Official mzML 1.1.0 XSD plus PSI-MS accessions/names; not the complete PSI semantic mapping validator."}


if __name__ == "__main__":
    result = check(*sys.argv[1:4])
    Path(sys.argv[4]).write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["psi_ms_names_valid"] else 1)
