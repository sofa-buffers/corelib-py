"""Shared fixlen (IEEE-754) pack/unpack helpers — part of the hot path.

Little-endian via ``struct`` with ``<``; this is correct on big-endian hosts
too (struct handles the byte order), matching the explicit LE handling in the
other core libs.

``NaN`` is one value with one encoding (CORELIB_PLAN §4.6): the ``pack``
helpers write every NaN, whatever its sign, kind or payload, as the canonical
one, and every other value with its exact bits. The ``unpack`` helpers accept
every NaN pattern and deliver a NaN (§6.5).

An fp32 is carried through a Python ``float`` (a C ``double``). A *hardware*
fp32->fp64 widening quiets a signaling NaN, so the ``unpack`` helpers widen a NaN
by hand and deliver the received bits; every other value takes the plain
``struct`` path, whose conversion is exact.
"""

from __future__ import annotations

import struct
import sys
from array import array as _array
from codecs import utf_8_decode as _utf8_decode
from typing import Any, Callable

# ``text(view, "utf-8")``: the strict decode of a string payload. ``str`` itself on
# CPython, which reads the buffer without a copy. PyPy's ``str(view, "utf-8")``
# lets lone surrogates through (its ``codecs`` does not), and a string carrying
# one has to be refused (MESSAGE_SPEC §8).
text: Callable[[Any, str], str] = str
if sys.implementation.name == "pypy":

    def _pypy_text(view: Any, _encoding: str) -> str:
        return _utf8_decode(view, "strict", True)[0]

    text = _pypy_text

_F32 = struct.Struct("<f")
_F64 = struct.Struct("<d")
_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")

# The canonical NaN (§4.6), as wire bytes and as the value that packs to them.
_F32_NAN = b"\x00\x00\xc0\x7f"
_F64_NAN = b"\x00\x00\x00\x00\x00\x00\xf8\x7f"
_NAN: float = _F64.unpack(_F64_NAN)[0]

# fp32 field masks.
_F32_EXP = 0x7F800000  # all exponent bits (NaN/inf when set)
_F32_MANT = 0x007FFFFF  # 23-bit mantissa (nonzero => NaN, zero => inf)


def _unpack_f32_bits(bits: int) -> float:
    """Widen a raw little-endian fp32 bit pattern to a Python float.

    A NaN keeps the received bits (see module docstring); every other value goes
    through ``struct`` where the fp32->fp64 conversion is exact.
    """
    if (bits & _F32_EXP) == _F32_EXP and (bits & _F32_MANT):
        # NaN: build the fp64 bit pattern directly. The 23-bit fp32 mantissa
        # (top bit = is-quiet) maps to the top 23 bits of the 52-bit fp64
        # mantissa (<< 29), so the signaling bit and payload survive.
        dbits = ((bits >> 31) << 63) | (0x7FF << 52) | ((bits & _F32_MANT) << 29)
        wide: float = _F64.unpack(_U64.pack(dbits))[0]
        return wide
    value: float = _F32.unpack(_U32.pack(bits))[0]
    return value


# A NaN is found with ``v != v`` rather than by testing its bits: CPython and PyPy
# evaluate the comparison as IEEE 754 defines it (there is no fast-math to remove
# it), while reaching the bits costs two ``struct`` calls per value.


def pack_f32(value: float) -> bytes:
    """Pack a single fp32 value to 4 little-endian bytes, a NaN as the canonical one.

    A magnitude too large for fp32 **overflows to ±inf**, which is the IEEE-754
    fp64->fp32 narrowing every native-``fp32`` corelib performs (a C ``(float)``
    cast, Rust ``as f32``, Java ``(float)``) and what the native accelerator's
    ``_pack_f32`` does. ``struct`` reports that overflow as ``OverflowError``
    instead of producing the bytes, and it does so *exactly* at the rounding
    boundary — a value between ``FLT_MAX`` and the tie point still packs, as
    ``FLT_MAX`` — so turning the exception into the ±inf pattern reproduces the
    native narrowing bit-for-bit. Letting it escape instead would both break
    that engine parity and leave the §6.3 outcome set (``OverflowError`` is no
    ``SofaError``, so sticky mode could not latch it).
    """
    if type(value) is not float:
        value = _as_double(value)
    if value != value:
        return _F32_NAN
    try:
        return _F32.pack(value)
    except OverflowError:
        return _U32.pack(_F32_EXP | (0x80000000 if value < 0.0 else 0))


def pack_f64(value: float) -> bytes:
    """Pack a single fp64 value to 8 little-endian bytes, a NaN as the canonical one."""
    if type(value) is not float:
        value = _as_double(value)
    if value != value:
        return _F64_NAN
    return _F64.pack(value)


def _as_double(value: Any) -> float:
    """The ``float`` that ``struct`` packs for ``value``: an ``int``, a ``float``
    subclass or an object with ``__float__``, any of which could otherwise answer
    ``!=`` its own way and hide a NaN."""
    double: float = _F64.unpack(_F64.pack(value))[0]
    return double


def unpack_f32(data: bytes) -> float:
    """Decode a single little-endian fp32 value from 4 bytes."""
    value: float = _F32.unpack(data)[0]
    if value != value:  # NaN: re-derive it from the raw bits
        return _unpack_f32_bits(_U32.unpack(data)[0])
    return value


def unpack_u32(data: Any) -> int:
    """The raw little-endian 32 bits of an ``fp32`` payload, untouched: what
    :meth:`sofab.Visitor.on_float32_bits` is handed."""
    bits: int = _U32.unpack(data)[0]
    return bits


def unpack_f64(data: bytes) -> float:
    """Decode a single little-endian fp64 value from 8 bytes."""
    value: float = _F64.unpack(data)[0]
    return value


def unpack_f32_array(data: Any, count: int, start: int = 0) -> list[float]:
    """Decode ``count`` little-endian fp32 values.

    ``data`` is any buffer and ``start`` the byte offset the payload begins at,
    so a caller holding the payload inside a larger buffer never slices a copy
    out first (CORELIB_PLAN §6.6: nothing the wire sizes on the way to a value).
    """
    values = list(struct.unpack_from(f"<{count}f", data, start))
    if not any(v != v for v in values):
        return values
    bits = struct.unpack_from(f"<{count}I", data, start)
    return [_unpack_f32_bits(b) if v != v else v for v, b in zip(values, bits)]


def unpack_f64_array(data: Any, count: int, start: int = 0) -> list[float]:
    """Decode ``count`` little-endian fp64 values in one ``struct`` call; see
    :func:`unpack_f32_array` for ``start``."""
    return list(struct.unpack_from(f"<{count}d", data, start))


# The arrays that are packed through a prebuilt ``Struct``, by element count: on a
# short array, building the format and looking it up costs more than the packing.
_SHORT = 8
_F32_SHORT = tuple(struct.Struct(f"<{n}f") for n in range(_SHORT + 1))
_F64_SHORT = tuple(struct.Struct(f"<{n}d") for n in range(_SHORT + 1))


def pack_f32_array(values: list[float]) -> bytes:
    """Encode a list of fp32 values, little-endian, in one ``struct`` call.

    ``values`` holds exact floats and is the encoder's own list: a NaN in it is
    replaced in place by the canonical one.

    ``sum`` looks at the whole list in one C call, and a NaN among the elements
    always makes the result a NaN. The reverse does not hold (``inf - inf``), so
    the elements are only looked at one by one when the sum says there may be one.
    """
    total = sum(values)
    if total != total:
        _canonicalize_nans(values)
    n = len(values)
    try:
        if n <= _SHORT:
            return _F32_SHORT[n].pack(*values)
        return struct.pack(f"<{n}f", *values)
    except OverflowError:  # a magnitude past fp32: see pack_f32
        return b"".join([pack_f32(v) for v in values])


def pack_f64_array(values: list[float]) -> bytes:
    """Encode a list of fp64 values, little-endian; see :func:`pack_f32_array`."""
    total = sum(values)
    if total != total:
        _canonicalize_nans(values)
    n = len(values)
    if n <= _SHORT:
        return _F64_SHORT[n].pack(*values)
    return struct.pack(f"<{n}d", *values)


def _canonicalize_nans(values: list[float]) -> None:
    """Replace every NaN in ``values`` by the canonical one, in place."""
    for i, v in enumerate(values):
        if v != v:
            values[i] = _NAN


# --- fixlen arrays straight into a caller destination -----------------------
#
# The array forms above build a ``list`` the wire sizes, which is what the
# visitor's default route needs. Where the destination already exists — a
# binding's ``words`` slots, a buffer a handler returned — CORELIB_PLAN §6.6
# forbids sizing anything from the wire on the way there, so the payload is
# moved through a **landing zone of a fixed number of elements**: §6.6.2's
# "landing zone for a scalar", widened to a block so the copy still runs at C
# speed. Peak allocation is then the block, whatever the count is.

#: Elements converted per pass. Large enough that the per-pass overhead is
#: amortised, small enough that the staging tuple/array is a constant.
FARRAY_CHUNK = 64

_F32_CHUNK = struct.Struct(f"<{FARRAY_CHUNK}f")
_F64_CHUNK = struct.Struct(f"<{FARRAY_CHUNK}d")
_U32_CHUNK = struct.Struct(f"<{FARRAY_CHUNK}I")


def unpack_farray_into(
    dst: Any, at: int, data: Any, count: int, width: int, start: int = 0
) -> None:
    """Move ``count`` little-endian fp32/fp64 values from ``data`` into ``dst``.

    ``dst`` is a writable ``d``-format buffer (a ``memoryview`` cast, an
    ``array``) and ``at`` the element index to start at; ``data`` is any buffer
    and ``start`` the byte offset the payload begins at, so the caller need not
    slice a copy out first. Nothing sized by ``count`` is allocated: the payload
    crosses in blocks of :data:`FARRAY_CHUNK`.
    """
    fp32 = width == 4
    off = 0
    while off < count:
        n = count - off
        if n > FARRAY_CHUNK:
            n = FARRAY_CHUNK
        pos = start + off * width
        if fp32:
            if n == FARRAY_CHUNK:
                values = _F32_CHUNK.unpack_from(data, pos)
            else:
                values = struct.unpack_from(f"<{n}f", data, pos)
            if any(v != v for v in values):
                # A NaN in the block: re-derive the whole block from its raw
                # bits, as unpack_f32 does for one value.
                if n == FARRAY_CHUNK:
                    bits = _U32_CHUNK.unpack_from(data, pos)
                else:
                    bits = struct.unpack_from(f"<{n}I", data, pos)
                values = tuple(
                    _unpack_f32_bits(b) if v != v else v
                    for v, b in zip(values, bits)
                )
        elif n == FARRAY_CHUNK:
            values = _F64_CHUNK.unpack_from(data, pos)
        else:
            values = struct.unpack_from(f"<{n}d", data, pos)
        dst[at + off : at + off + n] = _array("d", values)
        off += n


#: Bytes of a raw fp32 payload looked at per pass, a multiple of 4.
_RAW_WINDOW = 4096


def canonical_f32_payload(payload: Any) -> bytes:
    """A copy of an fp32 array's wire bytes with every NaN canonical.

    The top byte of a NaN is 0x7F or 0xFF. Those bytes are sliced out, one window
    at a time, and searched in C, so only an element that has one of them (a NaN,
    an infinity or a magnitude of 2**127 and up) is looked at on its own.
    """
    data = bytes(payload)
    out: bytearray | None = None
    for start in range(0, len(data), _RAW_WINDOW):
        tops = data[start + 3 : start + _RAW_WINDOW : 4]
        for top in (0x7F, 0xFF):
            i = tops.find(top)
            while i >= 0:
                pos = start + i * 4
                if _U32.unpack_from(data, pos)[0] & 0x7FFFFFFF > _F32_EXP:
                    if out is None:
                        out = bytearray(data)
                    out[pos : pos + 4] = _F32_NAN
                i = tops.find(top, i + 1)
    return data if out is None else bytes(out)


# --- UTF-8 validation without materializing the string ----------------------

#: Bytes validated per pass. The transient ``str`` each pass builds is bounded
#: by this, so a payload of any length costs a constant.
UTF8_WINDOW = 4096


def utf8_valid(data: Any, start: int, size: int) -> bool:
    """Are ``size`` bytes of ``data`` from ``start`` valid UTF-8?

    CORELIB_PLAN §6.4.3's primitive, for the one caller that needs the answer
    without the value: a `string` read into a destination the caller supplied
    (§6.6.3) still has to be validated (§6.7.2), and decoding it to find out
    would build the very ``str`` the destination exists to avoid.

    The bytes are checked in windows of :data:`UTF8_WINDOW`, with a sequence
    straddling a window boundary carried into the next pass exactly as §6.4.4
    carries one across a fed chunk. Peak allocation is therefore the window,
    whatever the payload's length.
    """
    view = memoryview(data)
    try:
        pos = 0
        while pos < size:
            n = size - pos
            if n > UTF8_WINDOW:
                n = UTF8_WINDOW
            final = pos + n >= size
            try:
                _text, used = _utf8_decode(
                    view[start + pos : start + pos + n], "strict", final
                )
            except UnicodeDecodeError:
                return False
            if used <= 0:
                # An incomplete sequence at the end of a non-final window. UTF-8
                # sequences are at most 4 bytes and the window is far wider, so
                # this can only mean the window *is* the tail — which `final`
                # already covered.
                return False  # pragma: no cover
            pos += used
        return True
    finally:
        view.release()
