"""Accession-based mzML array declarations and bounded decoding, before XML flattening."""
from __future__ import annotations

import binascii
from compression import zstd
from dataclasses import dataclass
from functools import cache
import re
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape, unescape
import zlib

import numpy as np

from . import psi_ms
from .cancel import Cancelled

ZLIB, NONE, ZSTD, SHUFFLED = "MS:1000574", "MS:1000576", "MS:1003780", "MS:1003781"
_CODECS = {ZLIB: "zlib compression", NONE: "no compression", ZSTD: "zstd compression",
           SHUFFLED: "byte-shuffled zstd compression"}
_DTYPES = {"MS:1000521": "<f4", "MS:1000523": "<f8", "MS:1000519": "<i4",
           "MS:1000522": "<i8", "MS:1001479": "u1"}
_KINDS = {"MS:1000514": "m/z array", "MS:1000515": "intensity array",
          "MS:1000595": "time array", "MS:1000617": "wavelength array"}
_NAMES = {**_CODECS, **_KINDS, "MS:1000786": "non-standard data array",
          "MS:1000521": "32-bit float", "MS:1000523": "64-bit float", "MS:1000519": "32-bit integer",
          "MS:1000522": "64-bit integer", "MS:1001479": "null-terminated ASCII string"}
READ = frozenset({"m/z array", "intensity array", "wavelength array"})
_ADVICE = "Export the file again with zlib compression or none."


@cache
def _terms():
    """Keep ordinary files independent of psims startup. Consult the pinned CV for other terms."""
    cv = psi_ms.vocabulary()
    codecs = {term.id: term.name for term in cv["MS:1000572"].children}
    names = {**_NAMES, **codecs}
    return codecs, {name.casefold(): key for key, name in names.items()}


def _tag(node):
    return node.tag.rpartition("}")[2] if isinstance(node.tag, str) else ""


def read_groups(path):
    """Read only the pre-run definitions. Keep the original elements, including duplicates."""
    groups = {}
    with open(path, "rb") as handle:
        for event, node in ET.iterparse(handle, events=("start", "end")):
            tag = _tag(node)
            if event == "start" and tag in {"run", "spectrumList", "chromatogramList"}:
                break
            if event == "end" and tag == "referenceableParamGroup":
                key = node.get("id")
                groups[key] = node if key not in groups else None
    return groups


_GROUP_REF = re.compile(rb'<referenceableParamGroupRef\b[^>]*?\bref="([^"]*)"[^>]*>')


def inline_groups(header, groups):
    """A spectrum header with its referenced cvParams in place, for the viewers' text scanners."""
    if b"<referenceableParamGroupRef" not in header:
        return header

    def params(match):
        group = groups.get(unescape(match[1].decode("utf-8", "replace"), {"&quot;": '"'}))
        if group is None:
            return match[0]
        return "".join("<cvParam" + "".join(f' {key}="{escape(value, {chr(34): "&quot;"})}"'
                                            for key, value in param.attrib.items()) + "/>"
                       for param in group if _tag(param) == "cvParam").encode()
    return _GROUP_REF.sub(params, header)


class ArrayError(ValueError):
    """An unreadable array, safe to report directly at the file open or read boundary."""


@dataclass(frozen=True, slots=True)
class ArraySpec:
    name: str
    dtype: np.dtype
    codec: str | None
    attrs: dict

    def decode(self, text, length, ident):
        try:
            count = int(length)
            if count < 0:
                raise ValueError
        except (TypeError, ValueError):
            raise ArrayError(f"The {self.name} of {ident} has no valid array length. {_ADVICE}") from None
        expected = count * self.dtype.itemsize
        try:
            if isinstance(text, str):
                text = text.encode("ascii")
            if text is None:
                raise ValueError
            data = binascii.a2b_base64(b"".join(text.split()), strict_mode=True)
            if not data and not expected:
                return np.empty(0, dtype=self.dtype)
            if self.codec in (ZLIB, ZSTD, SHUFFLED):
                stream = zlib.decompressobj() if self.codec == ZLIB else zstd.ZstdDecompressor()
                # One extra byte distinguishes excess output, even for a declared zero.
                # For zlib a limit of zero would request unlimited output.
                data = stream.decompress(data, expected + 1)
                if not stream.eof or stream.unused_data:
                    raise ValueError
            if len(data) != expected:
                raise ValueError
        except (ValueError, OverflowError, zlib.error, zstd.ZstdError) as exc:
            reason = ("does not specify compression and does not match its declared length"
                      if self.codec is None else "is damaged or does not match its declared length")
            raise ArrayError(f"The {self.name} of {ident} {reason}. {_ADVICE}") from exc
        if self.codec == SHUFFLED:
            data = np.frombuffer(data, np.uint8).reshape(self.dtype.itemsize, count).T.tobytes()
        return np.frombuffer(bytearray(data), self.dtype)


def resolve(array, groups, ident, *, read_only=False):
    """Resolve the array's own cvParams and referenced cvParams without collapsing keys.

    With ``read_only``, an array no app reads gives None, whatever it declares: ion names,
    noise or mobility values must not block the masses and intensities beside them.
    """
    params = []
    missing = []

    def collect(node, active):
        for child in node:
            tag = _tag(child)
            if tag == "cvParam":
                params.append(child.attrib)
            elif tag == "referenceableParamGroupRef":
                key = child.get("ref")
                group = groups.get(key)
                if not key or group is None or key in active:
                    missing.append(key)
                else:
                    collect(group, active | {key})

    collect(array, set())
    name, attrs, dtype = "binary array", {}, None
    codecs = {}
    problem = None
    for param in params:
        key, label = param.get("accession", ""), param.get("name", "").strip()
        if key in _KINDS:
            name, attrs = _KINDS[key], param
        elif key == "MS:1000786":
            name, attrs = param.get("value") or "non-standard data array", param
        elif key in _DTYPES:
            dtype = np.dtype(_DTYPES[key])
        elif key in _CODECS:
            codecs[key] = _CODECS[key]
        else:
            known, _ = _terms()
            if key in known:
                codecs[key] = known[key]
            elif key not in psi_ms.vocabulary().terms or key == "MS:1000572":
                problem = f"uses an unknown term ({key or label or 'missing accession'})"
            elif psi_ms.vocabulary()[key].name.endswith(" array"):
                name, attrs = psi_ms.vocabulary()[key].name, param
        # An absent or noncanonical display label cannot override an accession.
        if label and label != _NAMES.get(key):
            _, by_name = _terms()
            named = by_name.get(label.casefold())
            if named and named != key:
                problem = f"lists {label} with a conflicting accession ({key or 'missing'})"
    if read_only and name not in READ and not missing:
        return None
    subject = f"The {name} of {ident}"
    if missing:
        problem = f"refers to a missing or invalid parameter group ({missing[0] or 'missing ID'})"
    if len(codecs) > 1:
        problem = "lists conflicting compression terms " + " and ".join(
            f"{label} ({key})" for key, label in codecs.items())
    if problem:
        raise ArrayError(f"{subject} {problem}. {_ADVICE}")
    codec = next(iter(codecs), None)
    if codec is not None and codec not in _CODECS:
        raise ArrayError(f"{subject} uses {codecs[codec]} ({codec}), which KmzSuite cannot read. {_ADVICE}")
    if dtype is None:
        raise ArrayError(f"{subject} has no supported data type. {_ADVICE}")
    return ArraySpec(name, dtype, codec, dict(attrs))


class BinaryArrays:
    """Mixin for pyteomics MzML. Inspect the element before names and groups are flattened.

    The decode hook takes only detached values so KmzCoMet can queue work while
    pyteomics releases XML elements on the parsing thread.
    """
    _array_groups = None

    def _array_units(self, spec):
        if spec.name in {"intensity array", "wavelength array"}:
            return {spec.name + " unit": self._param_unit_info(spec.attrs)}
        return {}

    def _get_info_smart(self, element, **kw):
        if _tag(element) != "binaryDataArray":
            return super()._get_info_smart(element, **kw)
        owner = element.getparent().getparent()
        ident = owner.get("id", "unknown scan")
        if self._array_groups is None:
            self._array_groups = read_groups(self._source.name)
        spec = resolve(element, self._array_groups, ident, read_only=True)
        if spec is None:
            return {}
        length = element.get("arrayLength", owner.get("defaultArrayLength"))
        text = element.findtext("{*}binary")
        values = self.decode_data_array(text, (spec, length, ident), spec.dtype)
        return {spec.name: self._convert_array(spec.name, values), **self._array_units(spec)}

    def decode_data_array(self, source, compression_type, dtype):
        spec, length, ident = compression_type
        return spec.decode(source, length, ident)


class ArrayHeaders:
    """Check declarations even on skipped scans, without retaining or inflating peak data.

    Chromatograms and other arrays that no app reads are left alone.
    The viewers already stream the file in chunks. Remove ordinary base64 text
    before scanning the metadata. Keep split tags and the active array declaration
    across calls. Repeated declarations differ only in the array opening tag.
    """
    def __init__(self, path, is_cancelled=None):
        self.path = path
        self.is_cancelled = is_cancelled
        self.groups = read_groups(path)
        self._checked = False
        self._seen = set()
        self._owner = b""
        self._partial = b""
        self._body = None
        self._skipping = False
        self._tail = b""

    def feed(self, data, find, final=False):
        parts = []
        at = 0
        if self._tail:
            data = self._tail + data
            self._tail = b""
        while True:
            if self._skipping:
                at = data.find(b"<", at)
                if at < 0:
                    break
                self._skipping = False
            start = find(data, b"<binary>", at)
            if start < 0:
                # A split <binary> must still start skipping at its closing angle.
                last = data.rfind(b"<", max(at, len(data) - 7))
                if not final and last >= 0 and b"<binary>".startswith(data[last:]):
                    self._tail = data[last:]
                    data = data[:last]
                parts.append(data[at:])
                break
            parts.append(data[at:start + 8])
            at = start + 8
            self._skipping = True
        markup = b"".join(parts)
        if not self._checked:
            try:
                self._check(markup)
            except ET.ParseError:
                # Namespace prefixes/entities may be declared outside the fragment.
                self._check_document()
        return markup

    _markers = re.compile(rb"<(?:!|(?:[\w.-]+:)?(spectrum|chromatogram|binaryDataArray|binary)(?=[ />\t\r\n]))")

    def _check(self, markup):
        data = self._partial + markup
        self._partial = b""
        start = 0
        for match in self._markers.finditer(data):
            if match[1] is None:  # A comment or CDATA can imitate array tags.
                self._check_document()
                return
            end = data.find(b">", match.end())
            if end < 0:
                break
            local = match[1]
            if local in (b"spectrum", b"chromatogram"):
                self._owner = data[match.start():end] if local == b"spectrum" else b""
            elif local == b"binaryDataArray" and self._owner:
                self._body = b""
                start = end + 1
            elif self._body is not None:
                self._validate(self._body + data[start:match.start()])
                self._body = None
            start = end + 1
        last = data.rfind(b"<", start)
        if last >= 0 and data.find(b">", last) < 0:
            self._partial = data[last:]
            data = data[:last]
        if self._body is not None:
            self._body += data[start:]

    def _validate(self, header):
        if header in self._seen:
            return
        array = ET.fromstring(b"<array>" + header + b"</array>")
        owner = ET.fromstring(self._owner + b"/>")
        resolve(array, self.groups, owner.get("id", "unknown scan"), read_only=True)
        if len(self._seen) < 1024:
            self._seen.add(header)

    def _check_document(self):
        self._checked = True
        ident = None
        try:
            for event, node in ET.iterparse(self.path, events=("start", "end")):
                tag = _tag(node)
                if event == "start" and tag in {"spectrum", "chromatogram"}:
                    ident = node.get("id", "unknown scan") if tag == "spectrum" else None
                if event == "end" and tag == "binaryDataArray":
                    if ident is not None:
                        resolve(node, self.groups, ident, read_only=True)
                    node.clear()
                if event == "end" and tag in {"spectrum", "chromatogram"}:
                    if self.is_cancelled and self.is_cancelled():
                        raise Cancelled()
                    node.clear()
        except ET.ParseError:
            pass  # A truncated or malformed file: the index decides what can still be read.
