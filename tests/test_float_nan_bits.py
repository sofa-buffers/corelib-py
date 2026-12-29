"""NaN has one encoding on the wire; every other float keeps its exact bits.

CORELIB_PLAN §4.6: an encoder writes **every** NaN, whatever its sign, kind
(quiet or signaling) or payload, as the canonical one -- ``0x7FC00000`` for fp32,
``0x7FF8000000000000`` for fp64 -- at a scalar and at every array element. A
decoder accepts every NaN pattern and delivers a NaN, so a non-canonical one is
normalized away on re-encode. ``±0``, ``±inf``, subnormals and every other finite
value round-trip bit for bit.

The shared vectors carry no NaN (JSON has none), so this is the suite §6.5 asks
for. It compares wire bytes, never floats with ``==``, and runs every writer of
every engine that is available: each public method that can put a float payload on
the wire appears in ``SCALAR_WRITERS`` or ``ARRAY_WRITERS`` below.
"""

from __future__ import annotations

import array
import struct

import pytest
from vectors import DECODER_ENGINES as DECODERS
from vectors import ENCODER_ENGINES as ENCODERS
from vectors import NO_CAPS, Status, capped

from sofab import Binding, Encoder, SofaArgumentError, Visitor
from sofab._core import _RAW_WINDOW, _unpack_f32_bits, unpack_f32

CANONICAL = {4: bytes.fromhex("0000c07f"), 8: bytes.fromhex("000000000000f87f")}

#: Every kind of NaN §6.5 names, as bit patterns.
F32_NANS = {
    "canonical": 0x7FC00000,
    "negative": 0xFFC00000,
    "quiet, payload": 0x7FC00001,
    "quiet, negative, full payload": 0xFFFFFFFF,
    "signaling, lowest bit": 0x7F800001,
    "signaling, highest bit": 0x7FA00000,
    "signaling, full payload": 0x7FBFFFFF,
    "signaling, negative": 0xFF800001,
}
F64_NANS = {
    "canonical": 0x7FF8000000000000,
    "negative": 0xFFF8000000000000,
    "quiet, payload": 0x7FF8000000000001,
    "quiet, negative, full payload": 0xFFFFFFFFFFFFFFFF,
    "signaling, low word only": 0x7FF0000000000001,
    "signaling, low word full": 0x7FF00000FFFFFFFF,
    "signaling, high word only": 0x7FF0000100000000,
    "signaling, highest bit": 0x7FF4000000000000,
    "signaling, negative": 0xFFF0000000000001,
    # What a narrowing to fp32 keeps and what it drops: bit 29 is the lowest
    # payload bit fp32 has, and a payload below it narrows to an all-zero
    # mantissa, which would be an infinity.
    "signaling, lowest bit fp32 keeps": 0x7FF0000020000000,
    "signaling, all bits fp32 drops": 0x7FF000001FFFFFFF,
}

#: The values next to a NaN whose bits must not change, ``±inf`` above all: they
#: differ from a NaN in the mantissa only.
F32_EXACT = {
    "+0": 0x00000000,
    "-0": 0x80000000,
    "+inf": 0x7F800000,
    "-inf": 0xFF800000,
    "smallest subnormal": 0x00000001,
    "largest subnormal, negative": 0x807FFFFF,
    "largest finite": 0x7F7FFFFF,
    "largest finite, negative": 0xFF7FFFFF,
    "1.5": 0x3FC00000,
}
F64_EXACT = {
    "+0": 0x0000000000000000,
    "-0": 0x8000000000000000,
    "+inf": 0x7FF0000000000000,
    "-inf": 0xFFF0000000000000,
    "smallest subnormal": 0x0000000000000001,
    "largest subnormal, negative": 0x800FFFFFFFFFFFFF,
    "largest finite": 0x7FEFFFFFFFFFFFFF,
    "largest finite, negative": 0xFFEFFFFFFFFFFFFF,
    "1.5": 0x3FF8000000000000,
}

NANS = {4: F32_NANS, 8: F64_NANS}
EXACT = {4: F32_EXACT, 8: F64_EXACT}


def _raw(bits: int, width: int) -> bytes:
    return bits.to_bytes(width, "little")


def _double(bits: int) -> float:
    """The Python float with this fp64 bit pattern, NaN payload included."""
    value: float = struct.unpack("<d", _raw(bits, 8))[0]
    return value


def _frame(payload: bytes, width: int) -> bytes:
    """A scalar float field with id 7, by hand: header, fixlen_word, payload."""
    return bytes([7 << 3 | 2, width << 3 | (width == 8)]) + payload


def _array_frame(payload: bytes, width: int) -> bytes:
    """A float array field with id 7, by hand: header, count, fixlen_word, payload."""
    count = len(payload) // width
    word = []
    while count > 0x7F:
        word.append(count & 0x7F | 0x80)
        count >>= 7
    word.append(count)
    return bytes([7 << 3 | 5, *word, width << 3 | (width == 8)]) + payload


def _is_nan_pattern(raw: bytes, width: int) -> bool:
    bits = int.from_bytes(raw, "little")
    inf = 0x7F800000 if width == 4 else 0x7FF0000000000000
    return bits & ((1 << (8 * width - 1)) - 1) > inf


def _canonicalized(payload: bytes, width: int) -> bytes:
    """What an encoder has to make of these element bytes."""
    return b"".join(
        CANONICAL[width] if _is_nan_pattern(e, width) else e
        for e in (payload[i : i + width] for i in range(0, len(payload), width))
    )


def _wire(enc_cls, write, *, size: int | None = None) -> bytes:
    """What ``write(encoder)`` puts on the wire, through a buffer of ``size``."""
    if size is None:
        enc = enc_cls()
        write(enc)
        return enc.getvalue()
    out = bytearray()
    enc = enc_cls.over_buffer(bytearray(size), 0, out.extend)
    write(enc)
    enc.flush()
    return bytes(out)


#: Every public writer of one float, as ``write(enc, value)``.
SCALAR_WRITERS = {
    "write_float32": (4, lambda e, v: e.write_float32(7, v)),
    "write_float64": (8, lambda e, v: e.write_float64(7, v)),
}
#: Every public writer of a float array that takes values.
ARRAY_WRITERS = {
    "write_float32_array": (4, lambda e, v: e.write_float32_array(7, v)),
    "write_float32_array_bounded": (
        4, lambda e, v: e.write_float32_array_bounded(7, v, len(v))),
    "write_float64_array": (8, lambda e, v: e.write_float64_array(7, v)),
    "write_float64_array_bounded": (
        8, lambda e, v: e.write_float64_array_bounded(7, v, len(v))),
}

each_encoder = pytest.mark.parametrize("enc_cls", ENCODERS)
each_decoder = pytest.mark.parametrize("dec_cls", DECODERS)
each_width = pytest.mark.parametrize("width", [4, 8])
each_scalar_writer = pytest.mark.parametrize("writer", list(SCALAR_WRITERS))
each_array_writer = pytest.mark.parametrize("writer", list(ARRAY_WRITERS))
#: The default encoder, then the smallest buffer there is, one that splits every
#: element, and one a single fp64 just fits.
each_buffer = pytest.mark.parametrize("size", [None, 1, 3, 8])


def _exact_doubles(width: int) -> list[float]:
    """The values of ``EXACT[width]`` as Python floats."""
    fmt = "<f" if width == 4 else "<d"
    return [struct.unpack(fmt, _raw(b, width))[0] for b in EXACT[width].values()]


# --- encode -------------------------------------------------------------------


@each_encoder
@each_scalar_writer
@each_buffer
@pytest.mark.parametrize("name", list(F64_NANS))
def test_a_scalar_nan_is_written_as_the_canonical_one(name, size, writer, enc_cls):
    width, write = SCALAR_WRITERS[writer]
    wire = _wire(enc_cls, lambda e: write(e, _double(F64_NANS[name])), size=size)
    assert wire == _frame(CANONICAL[width], width)


@each_encoder
@each_scalar_writer
@each_buffer
def test_every_other_scalar_keeps_its_exact_bits(size, writer, enc_cls):
    width, write = SCALAR_WRITERS[writer]
    for value, bits in zip(_exact_doubles(width), EXACT[width].values()):
        wire = _wire(enc_cls, lambda e, v=value: write(e, v), size=size)
        assert wire == _frame(_raw(bits, width), width), hex(bits)


class _Sub(float):
    """A float subclass that hides what it holds from ``==`` and ``!=``."""

    __hash__ = None  # type: ignore[assignment]

    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False


class _HasFloat:
    """Not a float: compares by identity, so ``v != v`` is false for a NaN too."""

    def __init__(self, value):
        self._value = value

    def __float__(self):
        return self._value


@each_encoder
@pytest.mark.parametrize("wrap", [_Sub, _HasFloat])
def test_a_nan_in_a_float_like_object_is_canonical_too(wrap, enc_cls):
    nan = _double(F64_NANS["signaling, negative"])
    for width, write in SCALAR_WRITERS.values():
        assert _wire(enc_cls, lambda e, w=write: w(e, wrap(nan))) == _frame(
            CANONICAL[width], width)
        one = struct.pack("<f" if width == 4 else "<d", 1.5)
        assert _wire(enc_cls, lambda e, w=write: w(e, wrap(1.5))) == _frame(one, width)
    for width, write in ARRAY_WRITERS.values():
        assert _wire(enc_cls, lambda e, w=write: w(e, [wrap(nan)])) == _array_frame(
            CANONICAL[width], width)


@each_encoder
@each_array_writer
@each_buffer
def test_every_array_element_is_canonical_or_exact(size, writer, enc_cls):
    """Each NaN between two values that must not change, and each of those next
    to a NaN on both sides."""
    width, write = ARRAY_WRITERS[writer]
    exact = list(zip(_exact_doubles(width), EXACT[width].values()))
    elems, payload = [], b""
    for i, bits in enumerate(list(F64_NANS.values()) * 2):
        value, value_bits = exact[i % len(exact)]
        elems += [value, _double(bits)]
        payload += _raw(value_bits, width) + CANONICAL[width]
    wire = _wire(enc_cls, lambda e: write(e, elems), size=size)
    assert wire == _array_frame(payload, width)


@each_encoder
@each_array_writer
def test_a_nan_is_found_at_every_position_of_every_length(writer, enc_cls):
    """Both parities and both ends: an engine may look at elements in pairs or
    blocks. The long arrays pass the encoder's scratch buffer. Two NaNs, as the
    first one narrows to the canonical fp32 NaN with no check at all."""
    width, write = ARRAY_WRITERS[writer]
    nans = [_double(F64_NANS[k]) for k in
            ("signaling, low word only", "quiet, negative, full payload")]
    one = struct.pack("<f" if width == 4 else "<d", 1.5)
    lengths = [(n, range(n)) for n in range(1, 10)]
    lengths += [(n, (0, 1, 2, 3, 64, n - 2, n - 1)) for n in (128, 129, 999)]
    for n, positions in lengths:
        for at in positions:
            expected = _array_frame(one * at + CANONICAL[width] + one * (n - at - 1), width)
            for nan in nans:
                elems = [1.5] * n
                elems[at] = nan
                for size in (None, 9000):
                    wire = _wire(enc_cls, lambda e, v=elems: write(e, v), size=size)
                    assert wire == expected, (n, at)


@each_encoder
@each_array_writer
def test_an_array_without_a_nan_keeps_its_exact_bits(writer, enc_cls):
    """Infinities of both signs and magnitudes whose sum overflows, which a check
    that adds the elements up must not take for a NaN."""
    width, write = ARRAY_WRITERS[writer]
    elems = _exact_doubles(width) * 20
    payload = b"".join(_raw(b, width) for b in EXACT[width].values()) * 20
    for size in (None, 9000, 1):
        assert _wire(enc_cls, lambda e: write(e, elems), size=size) == _array_frame(payload, width)


@each_encoder
def test_a_nan_next_to_an_fp32_overflow(enc_cls):
    """A magnitude past fp32 becomes an infinity, and the NaN beside it stays the
    canonical one."""
    elems = [1e300, _double(F64_NANS["negative"]), -1e300, 1.5]
    wire = _wire(enc_cls, lambda e: e.write_float32_array(7, elems))
    assert wire == _array_frame(bytes.fromhex("0000807f 0000c07f 000080ff 0000c03f"), 4)


@each_encoder
@each_array_writer
def test_the_callers_list_is_left_alone(writer, enc_cls):
    _width, write = ARRAY_WRITERS[writer]
    elems = [_double(b) for b in F64_NANS.values()]
    write(enc_cls(), elems)
    assert [struct.pack("<d", v) for v in elems] == [_raw(b, 8) for b in F64_NANS.values()]


# --- encode, from raw fp32 bits -------------------------------------------------


@each_encoder
@each_buffer
def test_raw_scalar_bits_are_canonical_or_exact(size, enc_cls):
    for bits in (*F32_NANS.values(), *F32_EXACT.values()):
        raw = _raw(bits, 4)
        wire = _wire(enc_cls, lambda e, b=bits: e.write_float32_bits(7, b), size=size)
        assert wire == _frame(_canonicalized(raw, 4), 4), hex(bits)


@each_encoder
@each_buffer
@pytest.mark.parametrize("kind", [bytes, bytearray, memoryview])
def test_a_raw_array_payload_is_canonical_or_exact(kind, size, enc_cls):
    exact = list(F32_EXACT.values())
    payload = b"".join(
        _raw(exact[i % len(exact)], 4) + _raw(bits, 4)
        for i, bits in enumerate(list(F32_NANS.values()) * 2)
    )
    given = kind(payload)
    wire = _wire(enc_cls, lambda e: e.write_float32_array_bits(7, given), size=size)
    assert wire == _array_frame(_canonicalized(payload, 4), 4)
    assert bytes(given) == payload, "the caller's buffer must not be written to"


@each_encoder
def test_a_nan_is_found_at_every_position_of_a_raw_payload(enc_cls):
    one, nan = _raw(0x3FC00000, 4), _raw(F32_NANS["signaling, lowest bit"], 4)
    window = _RAW_WINDOW // 4  # elements the pure engine looks at per pass
    lengths = [(n, range(n)) for n in range(1, 10)]
    lengths += [
        (n, (0, window - 1, window, n - 1)) for n in (window + 1, 2 * window, 2 * window + 3)
    ]
    for n, positions in lengths:
        for at in positions:
            payload = one * at + nan + one * (n - at - 1)
            wire = _wire(enc_cls, lambda e, p=payload: e.write_float32_array_bits(7, p))
            assert wire == _array_frame(_canonicalized(payload, 4), 4), (n, at)


@each_encoder
def test_a_raw_payload_without_a_nan_goes_out_as_it_is(enc_cls):
    payload = b"".join(_raw(b, 4) for b in F32_EXACT.values()) * 40
    for size in (None, 9000, 1):
        wire = _wire(enc_cls, lambda e: e.write_float32_array_bits(7, payload), size=size)
        assert wire == _array_frame(payload, 4)


# --- decode, then re-encode -----------------------------------------------------


class _Rewriter(Visitor):
    """Writes back every float it is handed."""

    def __init__(self, enc) -> None:
        self.enc = enc
        self.seen: list[float] = []

    def on_float32(self, field_id, value):
        self.seen.append(value)
        self.enc.write_float32(field_id, value)

    def on_float64(self, field_id, value):
        self.seen.append(value)
        self.enc.write_float64(field_id, value)

    def on_float32_array(self, field_id, values):
        self.seen.extend(values)
        self.enc.write_float32_array(field_id, values)

    def on_float64_array(self, field_id, values):
        self.seen.extend(values)
        self.enc.write_float64_array(field_id, values)


def _feed(dec, wire: bytes, step: int) -> None:
    for i in range(0, len(wire), step):
        status = dec.feed(wire[i : i + step])
    assert status is Status.COMPLETE


@each_encoder
@each_decoder
@each_width
@pytest.mark.parametrize("step", [1, 1 << 20], ids=["byte by byte", "whole"])
def test_every_scalar_pattern_decodes_and_re_encodes(step, width, dec_cls, enc_cls):
    for bits in (*NANS[width].values(), *EXACT[width].values()):
        raw = _raw(bits, width)
        rw = _Rewriter(enc_cls())
        _feed(dec_cls(**NO_CAPS, visitor=rw), _frame(raw, width), step)
        (value,) = rw.seen
        assert (value != value) == _is_nan_pattern(raw, width), hex(bits)
        assert rw.enc.getvalue() == _frame(_canonicalized(raw, width), width), hex(bits)


@each_encoder
@each_decoder
@each_width
@pytest.mark.parametrize("step", [1, 1 << 20], ids=["byte by byte", "whole"])
def test_every_array_pattern_decodes_and_re_encodes(step, width, dec_cls, enc_cls):
    payload = b"".join(
        _raw(b, width) for b in (*NANS[width].values(), *EXACT[width].values())
    )
    rw = _Rewriter(enc_cls())
    _feed(dec_cls(**NO_CAPS, visitor=rw), _array_frame(payload, width), step)
    assert sum(v != v for v in rw.seen) == len(NANS[width])
    assert rw.enc.getvalue() == _array_frame(_canonicalized(payload, width), width)


@each_encoder
@each_decoder
@each_width
def test_a_bound_nan_decodes_and_re_encodes(width, dec_cls, enc_cls):
    """The other route a value is delivered by: into a binding's storage."""
    raws = [_raw(b, width) for b in (*NANS[width].values(), *EXACT[width].values())]
    b = Binding()
    b = b.float32(7, at=0) if width == 4 else b.float64(7, at=0)
    for raw in raws:
        words = array.array("d", [0.0])
        assert dec_cls(**NO_CAPS, binding=b, words=words).feed(_frame(raw, width)) is Status.COMPLETE
        assert (words[0] != words[0]) == _is_nan_pattern(raw, width)
        enc = enc_cls()
        (enc.write_float32 if width == 4 else enc.write_float64)(7, words[0])
        assert enc.getvalue() == _frame(_canonicalized(raw, width), width)


@each_encoder
@each_decoder
def test_a_whole_message_re_encodes_with_the_canonical_nan(dec_cls, enc_cls):
    # nested.f32 = 0x7F800001 (wire 01 00 80 7f), which becomes 00 00 c0 7f. The
    # rest of the message comes back byte for byte.
    wire = bytes.fromhex("5602200100807f07a606560707c60c07ce0c07")
    assert _reencode_message(wire, dec_cls, enc_cls) == bytes.fromhex(
        "5602200000c07f07a606560707c60c07ce0c07")


def _reencode_message(wire: bytes, dec_cls, enc_cls) -> bytes:
    """Structural decode -> re-encode of a whole message (mirrors the harness).

    A transcoder must reproduce the input byte-for-byte, and the input carries
    three contentless frames — ``56 07`` (id 10, nested inside the ``a6 06`` …
    ``07`` frame of id 100), ``c6 0c 07`` (id 200) and ``ce 0c 07`` (id 201) — so
    every sequence it copies closes with ``write_sequence_end_keep``: it must
    preserve a frame it was handed, never decide it away. Dropping one is the
    message layer's call (MESSAGE_SPEC §2), made from the values, not the bytes.
    """
    class Transcoder(Visitor):
        """Writes back every field it is handed, in order."""

        def __init__(self) -> None:
            self.enc = enc_cls()

        def on_sequence_begin(self, field_id):
            self.enc.write_sequence_begin_lazy(field_id)
            return None

        def on_sequence_end(self):
            self.enc.write_sequence_end_keep()

        def on_unsigned(self, field_id, value):
            self.enc.write_unsigned(field_id, value)

        def on_signed(self, field_id, value):
            self.enc.write_signed(field_id, value)

        def on_float32(self, field_id, value):
            self.enc.write_float32(field_id, value)

        def on_float64(self, field_id, value):
            self.enc.write_float64(field_id, value)

        def on_string(self, field_id, value):
            self.enc.write_string(field_id, value)

        def on_bytes(self, field_id, value):
            self.enc.write_bytes(field_id, value)

        def on_unsigned_array(self, field_id, values_):
            self.enc.write_unsigned_array(field_id, values_)

        def on_signed_array(self, field_id, values_):
            self.enc.write_signed_array(field_id, values_)

        def on_float32_array(self, field_id, values_):
            self.enc.write_float32_array(field_id, values_)

        def on_float64_array(self, field_id, values_):
            self.enc.write_float64_array(field_id, values_)

    t = Transcoder()
    assert dec_cls(**NO_CAPS, visitor=t).feed(wire) is Status.COMPLETE
    enc = t.enc
    return enc.getvalue()


def test_unpack_f32_bits_matches_struct_on_ordinary_values():
    """The raw-bit widening agrees with the ordinary one on every non-NaN value.

    ``_unpack_f32_bits`` exists for NaNs: the public helpers reach
    its bit path only for a NaN and take ``struct``'s exact conversion otherwise,
    so its own non-NaN fallback is what any future caller that skips that test
    would land in. Pin the two to each other — a bit path that quietly disagreed
    on ordinary values would be a landmine for the next caller — comparing the
    raw doubles, so ``-0.0`` and the infinities are compared by bits and not by
    ``==``.
    """
    for hexbits in ("0000803f", "00000080", "0000807f", "000080ff", "ffff7f7f", "00000000"):
        raw = bytes.fromhex(hexbits)
        via_bits = _unpack_f32_bits(int.from_bytes(raw, "little"))
        assert struct.pack("<d", via_bits) == struct.pack("<d", unpack_f32(raw)), hexbits


# --- the raw fp32 channel -------------------------------------------------------
#
# ``on_float32_bits`` / ``on_float32_array_bits`` hand over the bits as received, a
# NaN's included, and the raw writers above put them back with every NaN canonical.


class _BitTaker(Visitor):
    """A consumer of wire bits: it never sees a ``float``."""

    def __init__(self) -> None:
        self.scalars: list[tuple[int, int]] = []
        self.arrays: list[tuple[int, int, bytes]] = []
        self.values: list[float] = []

    def on_float32(self, field_id, value):  # pragma: no cover - must not fire
        self.values.append(value)

    def on_float32_array(self, field_id, values):  # pragma: no cover
        self.values.extend(values)

    def on_float32_bits(self, field_id, bits):
        self.scalars.append((field_id, bits))

    def on_float32_array_bits(self, field_id, count, payload):
        # The bytes stop being valid when this returns (§6.7), so copy.
        self.arrays.append((field_id, count, bytes(payload)))


RAW_PAYLOAD = b"".join(_raw(b, 4) for b in (*F32_NANS.values(), *F32_EXACT.values()))


@each_encoder
@each_decoder
def test_a_scalar_fp32_reaches_a_bit_consumer_as_wire_bits(dec_cls, enc_cls):
    for bits in (*F32_NANS.values(), *F32_EXACT.values()):
        raw = _raw(bits, 4)
        taker = _BitTaker()
        assert dec_cls(**NO_CAPS, visitor=taker).feed(_frame(raw, 4)) is Status.COMPLETE
        assert taker.values == [], "the raw channel must replace the value one"
        assert taker.scalars == [(7, bits)]

        out = enc_cls()
        out.write_float32_bits(*taker.scalars[0])
        assert out.getvalue() == _frame(_canonicalized(raw, 4), 4)


@each_encoder
@each_decoder
@pytest.mark.parametrize("step", [3, 1 << 20], ids=["chunked", "whole"])
def test_every_element_of_an_fp32_array_reaches_it_as_wire_bits(step, dec_cls, enc_cls):
    """Whole, and split across fed chunks: the handler gets the same bytes."""
    taker = _BitTaker()
    dec = dec_cls(**capped(reassembly=bytearray(256)), visitor=taker)
    _feed(dec, _array_frame(RAW_PAYLOAD, 4), step)
    assert taker.values == []
    ((field_id, count, payload),) = taker.arrays
    assert (field_id, count, payload) == (7, len(RAW_PAYLOAD) // 4, RAW_PAYLOAD)

    out = enc_cls()
    out.write_float32_array_bits(field_id, payload)
    assert out.getvalue() == _array_frame(_canonicalized(RAW_PAYLOAD, 4), 4)


@pytest.mark.parametrize("dec_cls", DECODERS)
def test_the_raw_array_view_does_not_outlive_the_callback(dec_cls):
    """§6.7: "validity ends when the callback returns". The view is released on
    the way out, so a handler that kept it holds a released one rather than a
    window onto the decoder's buffer."""
    kept: list = []

    class Keeper(Visitor):
        def on_float32_array_bits(self, field_id, count, payload):
            kept.append(payload)

    enc = Encoder()
    enc.write_float32_array(2, [1.0, 2.0])
    enc.flush()
    assert dec_cls(**NO_CAPS, visitor=Keeper()).feed(enc.getvalue()) is Status.COMPLETE
    with pytest.raises(ValueError):
        bytes(kept[0])


@pytest.mark.parametrize("enc_cls", ENCODERS)
def test_the_raw_writes_refuse_what_they_cannot_represent(enc_cls):
    """§6.3: a caller mistake is ``InvalidArgument``."""
    enc = enc_cls()
    with pytest.raises(SofaArgumentError):
        enc.write_float32_bits(1, 1 << 32)
    with pytest.raises(SofaArgumentError):
        enc.write_float32_bits(1, -1)
    with pytest.raises(SofaArgumentError):
        enc.write_float32_bits(1, 1.0)
    with pytest.raises(SofaArgumentError):
        enc.write_float32_array_bits(1, b"\x00\x00\x00")
    with pytest.raises(SofaArgumentError):
        enc.write_float32_array_bits(1, b"\x00\x00\x00\x00", count=2)


@pytest.mark.parametrize("enc_cls", ENCODERS)
def test_an_empty_raw_fp32_array_still_carries_its_fixlen_word(enc_cls):
    """§4.8: the ``fixlen_word`` is present even when the array is empty, so an
    empty fp32 and an empty fp64 array stay distinguishable."""
    raw = enc_cls()
    raw.write_float32_array_bits(1, b"")
    raw.flush()
    ordinary = enc_cls()
    ordinary.write_float32_array(1, [])
    ordinary.flush()
    assert raw.getvalue() == ordinary.getvalue()
