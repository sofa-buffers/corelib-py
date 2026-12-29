"""SofaBuffers encoder (``OStream`` equivalent).

**One buffer-ownership model** (CORELIB_PLAN §5.1): the encoder writes into a
**fixed** output buffer and drains it through a flush sink when that buffer
fills. It never grows or reallocates the buffer it writes into — "what was
handed over is what gets written". Three construction shapes express that one
model:

* ``Encoder.over_buffer(buf, offset, flush)`` — the primitive, and the only one
  that takes a caller-supplied buffer. Writes into ``buf``, reserving ``offset``
  bytes at the front for a lower-layer header, draining via the ``flush`` sink
  when full; *without* a sink a full buffer reports :class:`SofaBufferError`,
  which is the shape a caller sizes from a generated ``MAX_SIZE``.
* ``Encoder(writer)`` — the same primitive over a scratch buffer of
  :data:`_SCRATCH_SIZE` bytes installed **with** a sink that forwards to
  ``writer.write``. This is §5.1's "unbounded schema" shape, so a message of any
  size streams out through bounded memory *as it is written*, rather than
  accumulating until :meth:`Encoder.flush`.
* ``Encoder()`` — the same again, with the sink appending into the *result* the
  encoder hands back from :meth:`Encoder.getvalue`. What grows there is the
  message being returned, not a buffer the encoder writes into.

The scratch buffer of the latter two is one allocation, made once at
construction and never resized; §5.1 puts even that in the generated layer,
which knows the schema — so generated code that can bound its message should
prefer ``over_buffer`` with a ``MAX_SIZE``-sized buffer and no sink.

Sequences are framed **lazily**: :meth:`Encoder.write_sequence_begin_lazy` holds
the header back until the sequence receives content, so a sequence-typed field
whose value equals its declared default is omitted rather than emitted as an
empty ``begin``/``end`` frame (MESSAGE_SPEC §2). The closer picks the outcome —
:meth:`Encoder.write_sequence_end` drops a contentless sequence,
:meth:`Encoder.write_sequence_end_keep` forces the frame out (wrapper-array
elements, explicit empty arrays). Held-back ids are encoder state, never buffer
content, so a flush cannot split a pending run *by construction*: a pending header
occupies no buffer space, and the buffer only fills through a write — which
commits the whole run before its first byte goes out. A tiny output buffer
therefore produces exactly the one-shot bytes.

The run itself has no fixed window: it is :data:`sofab.MAX_DEPTH` slots wide, so
the hold-back reaches the full depth and every depth is canonical (CORELIB_PLAN
§6.0.1 — only a heap-free profile may bound the run and frame eagerly beyond the
bound). It is sized at construction and never grows, which §6.6 requires of every
piece of the codec's bounded working state.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable
from operator import index as _index
from struct import Struct as _Struct
from typing import Any, Callable, SupportsIndex

from . import _core
from ._varint import encode_varint, zigzag_encode
from .types import (
    ARRAY_MAX,
    FIXLEN_MAX,
    ID_MAX,
    MAX_DEPTH,
    MIN_OUTPUT_BUFFER,
    SIGNED_MAX,
    SIGNED_MIN,
    UNSIGNED_MAX,
    FixlenSubtype,
    SofaArgumentError,
    SofaBufferError,
    SofaError,
    WireType,
)

#: Size of the scratch buffer the convenience constructors install (CORELIB_PLAN
#: §5.1 "unbounded schema" shape). One allocation per encoder, made once at
#: construction and never resized — the encoder drains it through its sink
#: whenever it fills, so the memory an encode holds is this constant and not the
#: message. A kibibyte is large enough that the drain is amortized to nothing
#: (one sink call per ~1 kB of output) and small enough to stay off the cost of
#: a per-message encoder.
_SCRATCH_SIZE = 1024

# The wire types and fixlen subtypes as plain ints. Every one of these is used
# as a *number* -- OR-ed into a header, passed to _header -- and reaching it
# through the enum class costs a global load plus an attribute lookup on every
# write call. The enum members stay in the public signatures; only the arithmetic
# uses these.
_WT_UNSIGNED = int(WireType.UNSIGNED)
_WT_SIGNED = int(WireType.SIGNED)
_WT_FIXLEN = int(WireType.FIXLEN)
_WT_ARRAY_UNSIGNED = int(WireType.ARRAY_UNSIGNED)
_WT_ARRAY_SIGNED = int(WireType.ARRAY_SIGNED)
_WT_ARRAY_FIXLEN = int(WireType.ARRAY_FIXLEN)
_WT_SEQUENCE_START = int(WireType.SEQUENCE_START)
_WT_SEQUENCE_END = int(WireType.SEQUENCE_END)
_ST_FP32 = int(FixlenSubtype.FP32)
_ST_FP64 = int(FixlenSubtype.FP64)
_ST_STRING = int(FixlenSubtype.STRING)
_ST_BLOB = int(FixlenSubtype.BLOB)

#: Bytes a varint can occupy (§4.1), and therefore the room the in-place
#: fast path in :meth:`Encoder._emit_varint` requires before it writes.
_VARINT_MAX = 10

FlushSink = Callable[[bytes], None]
Writer = object  # anything with .write(bytes)


#: The raw fp32 wire form: four little-endian bytes, written from the bits and
#: never from a float.
_U32_LE = _Struct("<I")

#: ``operator.index`` where it already returns an exact ``int`` (3.10 on). The
#: integer writers send every value that is not an exact ``int`` through it, so
#: their varint math runs on a plain ``int`` and never on a subclass whose ``&``
#: / ``|`` are Python code (an ``IntFlag`` builds a new member per byte). Before
#: 3.10 ``index()`` returns an ``int`` subclass as it is, so there the exact
#: ``int`` is made from it -- after ``index()``, so a float is still refused.
if sys.version_info >= (3, 10):
    _int_index = _index
else:  # pragma: no cover - Python 3.9 only
    def _int_index(value: SupportsIndex) -> int:
        return int(_index(value))


def _as_int(value: object, what: str) -> int:
    """Coerce ``value`` to the ``int`` an integer field will be written from.

    The rule is Python's own: a type that considers itself *losslessly* an
    integer implements ``__index__`` — ``int``, ``bool``, ``IntEnum``, NumPy
    integers do; ``float`` deliberately does not, because ``3.7`` cannot become
    an integer without discarding information. This is the same line CPython
    draws wherever an integer is required (``seq[i]``, ``range(x)``,
    ``bytes(n)``), and the same values both engines already agreed on.

    Anything else is refused with :class:`SofaArgumentError` (§6.3
    ``InvalidArgument``) rather than truncated: writing ``3`` for a caller's
    ``3.7`` would be a value change the receiver has no way to detect.
    """
    try:
        # The TypeError this raises *is* the check — asking the object whether it
        # is an integer is cheaper and more accurate than any isinstance test.
        return _index(value)  # type: ignore[arg-type]
    except TypeError:
        raise SofaArgumentError(
            f"{what} must be an integer, not {type(value).__name__}"
        ) from None


def _blob_len(data: object) -> int:
    """The byte length of a blob value that is not an exact ``bytes`` or
    ``bytearray``, or :class:`SofaArgumentError`.

    A blob is a byte string, so the value must be one: ``bytes``, ``bytearray``
    (subclasses included) or a one-dimensional ``memoryview`` of format ``'B'``
    -- exactly the values that compare equal to a ``bytes`` of the same content,
    which is what a generated omission test compares a blob field with. Its
    ``len()`` is then its byte count, the unit a schema ``maxlen`` counts in.

    Anything else is refused rather than converted: ``bytes(n)`` would turn an
    int into ``n`` zero bytes, ``bytes([...])`` a list into a payload, and a
    buffer of wider items (``array('H')``, a ``memoryview`` cast to ``'H'``)
    has a ``len()`` that counts items, not the bytes that reach the wire.
    """
    if isinstance(data, (bytes, bytearray)):
        return len(data)
    if isinstance(data, memoryview) and data.format == "B" and data.ndim == 1:
        return data.nbytes
    raise SofaArgumentError(
        "blob must be bytes, bytearray or a memoryview of format 'B', "
        f"not {type(data).__name__}"
        + (f" of format {data.format!r}" if isinstance(data, memoryview) else "")
    )


# --- caller bounds -------------------------------------------------------------
#
# Two kinds of bound reach a writer, and neither is held by the library.
#
# * A schema's maxlen or count is a number only the caller knows: it rides the
#   call as an argument (``write_string_bounded``, ``write_bytes_bounded``, the
#   ``cap`` of the array writers). ``None`` (or a negative ``cap``) leaves it
#   unchecked. Such a bound is compared as a number, exactly as Python compares
#   (a bound no value can meet refuses every value), and one that is no number
#   raises Python's own TypeError. The native engine does the same.
# * A declared integer width is a TYPE: it is in the writer's name
#   (``write_u8``, ``write_i16_array``, ...), the way other ports spell
#   ``writeUInt8``. A width passed as an argument would cost an argument on every
#   call of a native writer for a number that is one of six constants.

#: The C ssize_t range the native engine's ``cap`` parameter is converted to.
_SSIZE_MAX = (1 << 63) - 1
_SSIZE_MIN = -(1 << 63)

#: The range of each width-typed writer: name -> (lo, hi).
_WIDTHS = {
    "u8": (0, 0xFF), "u16": (0, 0xFFFF), "u32": (0, 0xFFFFFFFF), "u64": (0, UNSIGNED_MAX),
    "i8": (-0x80, 0x7F), "i16": (-0x8000, 0x7FFF), "i32": (-0x80000000, 0x7FFFFFFF),
    "i64": (SIGNED_MIN, SIGNED_MAX),
}


def _elem_refusal(kind: str, v: int, width: str | None) -> str:
    """The text an array element outside its range is refused with: the 64-bit
    range's own wording first, so an untyped writer's message is unchanged."""
    if kind == "unsigned":
        if v < 0 or v > UNSIGNED_MAX:
            return f"unsigned array value {v} out of range"
        return f"unsigned array value {v} exceeds {width}"
    if v < SIGNED_MIN or v > SIGNED_MAX:
        return f"signed array value {v} out of range"
    return f"signed array value {v} outside {width}"


def _cap_of(cap: int) -> int:
    """A width-typed array writer's ``cap`` that is not a plain int in C
    ``ssize_t`` range: its integer value, or the error the native engine's
    C-typed parameter raises -- Python's own TypeError for a non-integer, an
    OverflowError outside the range. A negative cap means no count bound."""
    cap = int(_index(cap))   # an exact int: Python 3.9 index() returns a bool as is
    if cap > _SSIZE_MAX or cap < _SSIZE_MIN:
        raise OverflowError(f"cap {cap} does not fit a C ssize_t")
    return cap


# --- width-typed writer factories ---------------------------------------------
#
# Each width-typed writer is its own function, made here once per width at class
# creation, so the width is a closure constant and a call is one Python call: a
# thin method delegating to a shared one costs every call a second, which the
# encode of a whole message measured at +2%. The body is written once, here.


_ScalarWriter = Callable[["Encoder", SupportsIndex, SupportsIndex], None]


def _unsigned_scalar(width: str, doc: str) -> _ScalarWriter:
    hi = _WIDTHS[width][1]

    def write(self: Encoder, field_id: SupportsIndex, value: SupportsIndex, /) -> None:
        # write_unsigned within the width: the value's own 64-bit range first,
        # then the width, then the header -- the native engine's order.
        if not self._begin():
            return
        try:
            if type(value) is not int:
                try:
                    value = _int_index(value)
                except TypeError:
                    value = _as_int(value, "unsigned value")
            if value < 0 or value > UNSIGNED_MAX:
                raise SofaArgumentError(f"unsigned value {value} out of range")
            if value > hi:
                raise SofaArgumentError(f"unsigned value {value} exceeds {width}")
            self._header(field_id, _WT_UNSIGNED)
            self._emit_varint(value)
        except SofaError as exc:
            self._fail(exc)

    write.__name__ = write.__qualname__ = f"write_{width}"
    write.__doc__ = doc
    return write


def _signed_scalar(width: str, doc: str) -> _ScalarWriter:
    lo, hi = _WIDTHS[width]

    def write(self: Encoder, field_id: SupportsIndex, value: SupportsIndex, /) -> None:
        # write_signed within the width; see _unsigned_scalar.
        if not self._begin():
            return
        try:
            if type(value) is not int:
                try:
                    value = _int_index(value)
                except TypeError:
                    value = _as_int(value, "signed value")
            if value < SIGNED_MIN or value > SIGNED_MAX:
                raise SofaArgumentError(f"signed value {value} out of range")
            if value < lo or value > hi:
                raise SofaArgumentError(f"signed value {value} outside {width}")
            self._header(field_id, _WT_SIGNED)
            self._emit_varint(zigzag_encode(value))
        except SofaError as exc:
            self._fail(exc)

    write.__name__ = write.__qualname__ = f"write_{width}"
    write.__doc__ = doc
    return write


_ArrayWriter = Callable[["Encoder", SupportsIndex, Iterable[SupportsIndex], int], None]


def _unsigned_array_writer(width: str, doc: str) -> _ArrayWriter:
    top = _WIDTHS[width][1]   # the width's end, never past the 64-bit range's

    def write(self: Encoder, field_id: SupportsIndex, values: Iterable[SupportsIndex],
              cap: int, /) -> None:
        # The count bound is checked as an integer before anything else, as the
        # native engine's C-typed parameter is converted before its body runs;
        # a plain int in range -- every generated call -- costs no Python call.
        if type(cap) is not int or not _SSIZE_MIN <= cap <= _SSIZE_MAX:
            cap = _cap_of(cap)
        if not self._begin():
            return
        try:
            seq = list(values)
            if cap >= 0 and len(seq) > cap:
                raise SofaArgumentError(f"array of {len(seq)} elements exceeds cap {cap}")
            self._array_header(field_id, _WT_ARRAY_UNSIGNED, len(seq))
            # Hot path: the varint codec is inlined over the whole array so each
            # element costs a loop iteration rather than a Python call, and the
            # cursor lives in a local until the loop ends or has to drain. The
            # view and capacity are re-read after every drain — a sink may
            # install a different buffer (see _put).
            hi = top   # read per element: a local, not the closure's cell
            buf = self._fixed_ba
            limit = self._cap - _VARINT_MAX   # last cursor an inline varint fits at
            cursor = self._cursor
            try:
                for v in seq:
                    if type(v) is not int:
                        try:
                            v = _int_index(v)
                        except TypeError:
                            v = _as_int(v, "unsigned array value")
                    if v < 0 or v > hi:
                        raise SofaArgumentError(_elem_refusal("unsigned", v, width))
                    if cursor > limit:
                        # Too close to the end for the inline path: _put splits
                        # the element across the drain and may land in a fresh
                        # buffer, so everything it touches is re-read after it.
                        self._cursor = cursor
                        try:
                            self._put(encode_varint(v))
                        finally:
                            # Whatever _put reached is authoritative, including
                            # when it failed partway: the outer finally must not
                            # rewind the cursor over bytes it already wrote.
                            cursor = self._cursor
                        buf = self._fixed_ba
                        limit = self._cap - _VARINT_MAX
                        continue
                    # Varints are emitted by width, not one group at a time.
                    # One and two bytes get a straight line each -- between them
                    # that is nearly every id, length and count on the wire --
                    # and anything longer runs a loop that does TWO 7-bit groups
                    # a turn: five steps where two single-group turns cost eight.
                    # ``>= 0x4000`` means at least three groups remain, so both
                    # bytes that loop writes are certain to need a continuation
                    # bit. The array elements this loop encodes are the case that
                    # gets there -- 8.4 groups per element on the u64 workload.
                    if v < 0x80:
                        buf[cursor] = v
                        cursor += 1
                    elif v < 0x4000:
                        buf[cursor] = (v & 0x7F) | 0x80
                        buf[cursor + 1] = v >> 7
                        cursor += 2
                    else:
                        while v >= 0x4000:
                            buf[cursor] = (v & 0x7F) | 0x80
                            buf[cursor + 1] = ((v >> 7) & 0x7F) | 0x80
                            cursor += 2
                            v >>= 14
                        if v >= 0x80:
                            buf[cursor] = (v & 0x7F) | 0x80
                            cursor += 1
                            v >>= 7
                        buf[cursor] = v
                        cursor += 1
            finally:
                # Also on the way out of a rejected element: what was written
                # stays written, exactly as it did when the buffer was growable.
                self._cursor = cursor
        except SofaError as exc:
            self._fail(exc)

    write.__name__ = write.__qualname__ = f"write_{width}_array"
    write.__doc__ = doc
    return write


def _signed_array_writer(width: str, doc: str) -> _ArrayWriter:
    bottom, top = _WIDTHS[width]

    def write(self: Encoder, field_id: SupportsIndex, values: Iterable[SupportsIndex],
              cap: int, /) -> None:
        # See _unsigned_array_writer.
        if type(cap) is not int or not _SSIZE_MIN <= cap <= _SSIZE_MAX:
            cap = _cap_of(cap)
        if not self._begin():
            return
        try:
            seq = list(values)
            if cap >= 0 and len(seq) > cap:
                raise SofaArgumentError(f"array of {len(seq)} elements exceeds cap {cap}")
            self._array_header(field_id, _WT_ARRAY_SIGNED, len(seq))
            lo, hi = bottom, top   # see _unsigned_array_writer
            buf = self._fixed_ba   # see _unsigned_array_writer: codec inlined
            limit = self._cap - _VARINT_MAX
            cursor = self._cursor
            try:
                for v in seq:
                    if type(v) is not int:
                        try:
                            v = _int_index(v)
                        except TypeError:
                            v = _as_int(v, "signed array value")
                    if v < lo or v > hi:
                        raise SofaArgumentError(_elem_refusal("signed", v, width))
                    u = (v << 1) ^ (v >> 63)
                    if cursor > limit:
                        self._cursor = cursor
                        try:
                            self._put(encode_varint(u))
                        finally:
                            cursor = self._cursor   # see _unsigned_array_writer
                        buf = self._fixed_ba
                        limit = self._cap - _VARINT_MAX
                        continue
                    if u < 0x80:
                        buf[cursor] = u
                        cursor += 1
                    elif u < 0x4000:
                        buf[cursor] = (u & 0x7F) | 0x80
                        buf[cursor + 1] = u >> 7
                        cursor += 2
                    else:
                        while u >= 0x4000:
                            buf[cursor] = (u & 0x7F) | 0x80
                            buf[cursor + 1] = ((u >> 7) & 0x7F) | 0x80
                            cursor += 2
                            u >>= 14
                        if u >= 0x80:
                            buf[cursor] = (u & 0x7F) | 0x80
                            cursor += 1
                            u >>= 7
                        buf[cursor] = u
                        cursor += 1
            finally:
                self._cursor = cursor
        except SofaError as exc:
            self._fail(exc)

    write.__name__ = write.__qualname__ = f"write_{width}_array"
    write.__doc__ = doc
    return write


class Encoder:
    """Encodes SofaBuffers fields to a byte stream."""

    _flush_view: memoryview | None

    def __init__(self, writer: Writer | None = None, *, sticky: bool = False) -> None:
        """Create an encoder over a scratch buffer the library installs for you.

        This is §5.1's "unbounded schema" shape: a **fixed** buffer of
        :data:`_SCRATCH_SIZE` bytes installed **with** a flush sink, never a
        buffer that grows. With ``writer`` (any object with ``write(bytes)``) the
        sink forwards to it, so the message streams out while it is written and
        the encoder holds at most one scratch buffer of it; with no writer the
        sink appends into the result :meth:`getvalue` hands back.

        Pass ``sticky=True`` to latch the first error instead of raising on every
        call (inspect it via :attr:`error`).

        A caller that wants to own the buffer — the conformant shape for
        generated code, which knows the schema — uses :meth:`over_buffer`
        instead.
        """
        self._writer = writer
        # The in-memory model's sink is the *result* it hands back — the "growing
        # result" §5.1 names for the unbounded shape, which is the message, not a
        # buffer the encoder writes into. It is the list of drained chunks
        # :meth:`getvalue` joins, and it stays ``None`` until the first drain: a
        # message that fits in the scratch buffer never allocates one at all.
        self._in_memory = writer is None
        self._result: list[bytes] | None = None
        self._cursor = 0
        self._flush_sink: FlushSink | None = None
        self._sticky = sticky
        self._error: SofaError | None = None
        self._depth = 0
        # Ids of the innermost open sequences whose header has not been written
        # yet (MESSAGE_SPEC §2 lazy framing). Always a contiguous suffix of the
        # open sequences: writing any field commits the whole run at once, so
        # :meth:`write_sequence_end` can simply pop the last entry.
        #
        # Sized to the full MAX_DEPTH here, at construction, and never resized:
        # CORELIB_PLAN §6.6 requires an implementation that can allocate to hold
        # back to the full MAX_DEPTH (so there is no fixed window and no
        # eager-framing fallback) *and* requires that state to be "sized to its
        # full extent when the codec is constructed", naming this exact shape as
        # what it forbids — "a pending run that doubles as nesting deepens
        # allocates on a write path".
        #
        # ``_spare`` is the second such run, and exists for one case: a flush
        # sink that re-enters the encoder while a run is being committed. The
        # two are swapped there, so the sink's own run never overwrites the one
        # being emitted and no allocation happens on that path either.
        self._pending: list[int] = [0] * MAX_DEPTH
        self._spare: list[int] = [0] * MAX_DEPTH
        self._npending = 0
        # The one allocation, made here and never resized. Installed exactly as
        # :meth:`buffer_set` would (the checks it makes are constants here: a
        # zero offset into a buffer of _SCRATCH_SIZE >= MIN_OUTPUT_BUFFER).
        scratch = bytearray(_SCRATCH_SIZE)
        self._flush_view = None
        self._fixed = memoryview(scratch)
        self._fixed_ba = scratch
        self._cap = _SCRATCH_SIZE
        self._installs = 1

    def _has_sink(self) -> bool:
        """Whether a flush can occur — i.e. whether the installed buffer is a
        sink-installed one, which is what :data:`~sofab.MIN_OUTPUT_BUFFER` binds
        (§5.1). All three shapes of sink count: the caller's callback, the
        writer, and the in-memory result."""
        return (
            self._in_memory or self._writer is not None or self._flush_sink is not None
        )

    @classmethod
    def over_buffer(
        cls,
        buffer: bytearray,
        offset: int = 0,
        flush: FlushSink | None = None,
        *,
        sticky: bool = False,
    ) -> Encoder:
        """Create an encoder that writes into a fixed caller-owned buffer.

        Rust/C/Java-style construction: bytes are written directly into
        ``buffer``, reserving ``offset`` bytes at the front for a lower-layer
        header. When the buffer fills, the encoder calls ``flush`` with the
        bytes written so far; ``flush`` is expected to drain them and (via
        :meth:`buffer_set`) hand back a fresh buffer so encoding continues. With
        no ``flush`` sink a full buffer raises :class:`SofaBufferError`. Pass
        ``sticky=True`` to latch the first error instead of raising per call
        (inspect it via :attr:`error`).

        With a ``flush`` sink the buffer must leave at least
        :data:`~sofab.MIN_OUTPUT_BUFFER` bytes past ``offset``; without one there
        is no minimum. See :meth:`buffer_set`, which enforces both.
        """
        self = cls.__new__(cls)
        self._flush_view = None
        self._writer = None
        self._in_memory = False
        self._result = None
        self._cap = 0
        self._cursor = 0
        self._installs = 0
        self._flush_sink = flush
        self._sticky = sticky
        self._error = None
        self._depth = 0
        self._pending = [0] * MAX_DEPTH
        self._spare = [0] * MAX_DEPTH
        self._npending = 0
        self.buffer_set(buffer, offset)
        return self

    def buffer_set(self, buffer: bytearray, offset: int = 0) -> None:
        """Install a new fixed output buffer mid-stream.

        Mirrors C ``sofab_ostream_buffer_set`` / Rust ``buffer_set`` / Java
        ``bufferSet``: typically called from inside the flush sink to hand the
        encoder a fresh buffer so encoding continues without interruption.
        ``offset`` bytes are reserved at the front (e.g. for a framing header).

        The offset belongs to *this installation*, not to the buffer
        (CORELIB_PLAN §5.1): the cursor starts at ``offset`` and the offset is
        then consumed, so a later flush the sink returns from without installing
        anything resumes at 0. Re-installing — even the *same* buffer — is what
        re-arms the reservation, which is how a sink gets fresh header room in
        every flushed unit rather than only in the first.

        :data:`~sofab.MIN_OUTPUT_BUFFER` binds here, and only for a buffer that
        is installed **with** a flush sink: ``len(buffer) - offset`` must be at
        least that many bytes, checked at installation and at every mid-stream
        set, so an unusable buffer is refused where it is handed over rather than
        partway through a message. Without a sink no flush can occur and no
        minimum applies — the buffer holds the message or reports
        :class:`SofaBufferError` — which is what keeps a caller sizing from a
        generated ``MAX_SIZE`` exact, down to a zero-byte remainder.
        """
        if not 0 <= offset <= len(buffer):
            raise SofaArgumentError("offset must be within the buffer")
        usable = len(buffer) - offset
        if usable < MIN_OUTPUT_BUFFER and self._has_sink():
            raise SofaArgumentError(
                f"a buffer installed with a flush sink needs at least "
                f"MIN_OUTPUT_BUFFER={MIN_OUTPUT_BUFFER} usable byte(s), got {usable}"
            )
        self._drop_flush_view()
        self._fixed = memoryview(buffer)
        # The same storage under both views: the memoryview for slice writes
        # (twice as fast as a bytearray's, and it cannot resize the caller's
        # buffer by accident), the bytearray for the single-byte writes of the
        # inlined varint loops (a third faster than the memoryview's).
        self._fixed_ba = buffer
        self._cap = len(buffer)
        self._cursor = offset
        # Counted so _drain can tell whether the sink took the buffer (installed
        # a replacement) or merely copied it and returned.
        self._installs += 1

    # --- error / output handling --------------------------------------------

    @property
    def error(self) -> SofaError | None:
        """The first error recorded in sticky mode, or ``None``."""
        return self._error

    def _put(self, data: bytes) -> None:
        n = len(data)
        if self._in_memory and n >= self._cap:
            # A divisible run at least as long as the whole buffer, in the model
            # whose sink is the result: hand it over as its own chunk instead of
            # copying it through the buffer a bufferful at a time. Every caller
            # passes a fresh, immutable ``bytes`` (an encoded ``str``, a copied
            # blob, a packed float array), so the result may keep it as-is, and
            # draining first is what keeps the wire order.
            if self._cursor:
                self._drain()
            if self._result is None:
                self._result = [data]
            else:
                self._result.append(data)
            return
        # Hoisted for the common no-drain path, but they must be re-read after any
        # drain: the flush sink may call buffer_set() to hand back a *different*
        # buffer (the documented pattern — see over_buffer), which replaces both.
        # Writing through a stale view sent everything past the first flush into the
        # orphaned buffer while the fresh one was emitted zeroed. A sink that drains
        # and reuses the same buffer was unaffected, which is why this survived.
        mv = self._fixed
        cap = self._cap
        pos = 0
        while pos < n:
            if self._cursor >= cap:
                self._drain()
                mv = self._fixed
                cap = self._cap
                # Defensive: _drain either raises (no sink) or leaves the cursor
                # inside the buffer — at 0, or at the offset a sink installed,
                # which buffer_set bounds — so a still-full buffer is unreachable.
                if self._cursor >= cap:  # pragma: no cover
                    raise SofaBufferError("encoder buffer full")
            take = min(cap - self._cursor, n - pos)
            mv[self._cursor : self._cursor + take] = data[pos : pos + take]
            self._cursor += take
            pos += take

    def _drop_flush_view(self) -> None:
        """Let go of the kept flush slice: its buffer stops being ours here.

        Dropped, not released. A sink that *took* the buffer is holding this very
        view (§5.1.5), and releasing it would pull the memory out from under a
        transport that owns it. The reference simply goes, exactly as ``_fixed``'s
        export of the same buffer does when it is rebound.
        """
        self._flush_view = None

    def _drain(self) -> None:
        if self._in_memory:
            # The sink is the result the encoder hands back: the drained bytes are
            # kept as a chunk for :meth:`getvalue` to join, which costs one copy
            # here and none there (``b"".join`` of a single chunk returns it
            # unchanged). The buffer is never taken, so the cursor resumes at 0.
            chunk = bytes(self._fixed[0 : self._cursor])
            if self._result is None:
                self._result = [chunk]
            else:
                self._result.append(chunk)
            self._cursor = 0
            return
        if self._writer is None and self._flush_sink is None:
            raise SofaBufferError("encoder buffer full")
        # CORELIB_PLAN §5.1 "what a returning flush callback leaves behind": a sink
        # that returns without installing a buffer *copied*, so the active buffer
        # stays active and encoding resumes at 0. A sink that *took* the buffer must
        # install a replacement before returning, and that installation's offset is
        # the new cursor — resetting to 0 here would silently drop the header room it
        # just reserved and overwrite it with payload in every packet but the first.
        installs = self._installs
        # §5.1.6: the sink is handed the installed buffer itself, never a copy
        # of it and never any other memory. A copy would be "memory other than
        # the installed output buffer" -- and it would also make §5.1.5's other
        # half unreachable, because a sink cannot *take* a buffer it was never
        # given. The view is over the caller's bytearray, so a sink that keeps
        # it has taken the buffer and must install a replacement before it
        # returns; one that copies simply lets the view go.
        # A streaming encode drains a full buffer over and over -- 977 times for
        # a megabyte through a kibibyte -- and every one of those flushes wants
        # the same slice. §6.6.2 settles whether that slice may be kept: "whether
        # it allocates one per call or keeps one and reuses it, is an
        # optimization it makes for its language -- not a conformance question."
        # So the full-buffer slice is made once per installation and handed out
        # again; only a short final flush builds one.
        full = self._cursor == self._cap
        if full:
            view = self._flush_view
            if view is None:
                view = self._flush_view = memoryview(self._fixed)[0 : self._cursor]
        else:
            view = memoryview(self._fixed)[0 : self._cursor]
        if self._writer is not None:
            self._writer.write(view)  # type: ignore[attr-defined]
        else:
            self._flush_sink(view)  # type: ignore[misc, arg-type]
        if self._installs == installs:
            # The sink copied, so the buffer is ours again. The short slice goes;
            # the kept one stays for the next flush and is released when the
            # installation ends. Either way the caller's bytearray was already
            # pinned for the whole installation by ``_fixed``, so nothing here
            # decides whether it can be resized.
            if not full:
                view.release()
            self._cursor = 0
        else:
            # The sink took the buffer, so the view it is holding is its own now.
            # buffer_set already let go of ours; this is only the reminder that
            # the kept slice must not be handed out over someone else's memory.
            self._flush_view = None

    def bytes_used(self) -> int:
        """Bytes standing in the output buffer, i.e. written since it was
        installed and not yet drained.

        The buffer is fixed, so this never exceeds its size — for the
        convenience models, :data:`_SCRATCH_SIZE`. It is *not* the length of the
        message: bytes already drained to the writer/sink are no longer here.
        """
        return self._cursor

    def flush(self) -> int:
        """Drain buffered bytes to the writer / flush sink; return the count."""
        used = self._cursor
        if used and self._has_sink():
            self._drain()
        return used

    def getvalue(self) -> bytes:
        """Return the encoded message (in-memory model only).

        Only ``Encoder()`` retains one: with a writer the bytes have already
        been handed over, and with :meth:`over_buffer` they are in the caller's
        buffer — returning the undrained tail of either would be partial output
        dressed up as a whole message (CORELIB_PLAN §5.1), so both raise
        :class:`SofaArgumentError`.
        """
        if not self._in_memory:
            raise SofaArgumentError("getvalue() is only valid for the in-memory model")
        chunks = self._result
        if chunks is None:  # never drained: the message is the buffer prefix
            return bytes(self._fixed[0 : self._cursor])
        if not self._cursor:  # fully drained (the usual case, after flush())
            return b"".join(chunks)
        return b"".join([*chunks, bytes(self._fixed[0 : self._cursor])])

    # --- internal write helpers ---------------------------------------------

    def _emit_varint(self, value: int) -> None:
        """Write a varint into the output buffer (the hot path).

        With a whole varint's room left it is encoded straight into the buffer,
        with no intermediate ``bytes`` object; on the last few bytes of the
        buffer it goes through the shared codec and the chunk-aware
        :meth:`_put`, which splits it across the drain. Both paths produce the
        same bytes — the split is what ``MIN_OUTPUT_BUFFER == 1`` asserts.
        """
        cursor = self._cursor
        if cursor + _VARINT_MAX <= self._cap:
            buf = self._fixed_ba
            # By width -- see _unsigned_array_writer. A field header is one byte
            # while the id is below 16 and two up to 4096, so those two are the
            # ones this site sees.
            if value < 0x80:
                buf[cursor] = value
                self._cursor = cursor + 1
            elif value < 0x4000:
                buf[cursor] = (value & 0x7F) | 0x80
                buf[cursor + 1] = value >> 7
                self._cursor = cursor + 2
            else:
                while value >= 0x4000:
                    buf[cursor] = (value & 0x7F) | 0x80
                    buf[cursor + 1] = ((value >> 7) & 0x7F) | 0x80
                    cursor += 2
                    value >>= 14
                if value >= 0x80:
                    buf[cursor] = (value & 0x7F) | 0x80
                    cursor += 1
                    value >>= 7
                buf[cursor] = value
                self._cursor = cursor + 1
        else:
            self._put(encode_varint(value))

    def _header(self, field_id: SupportsIndex, wtype: int) -> None:
        """Write a field header — the single choke point every field write passes
        through, and therefore where a held-back sequence run is committed.

        The field about to be written is *content*, which proves every enclosing
        sequence differs from its declared default and must be framed after all.
        Only genuine field writes reach here: a sequence is opened by
        :meth:`write_sequence_begin_lazy` (which never writes) and closed by
        :meth:`write_sequence_end` / :meth:`write_sequence_end_keep` (which emit
        the bare ``0x07`` end marker themselves), so no gate on ``wtype`` is
        needed and no writer can bypass the commit.
        """
        if not isinstance(field_id, int):
            field_id = _as_int(field_id, "id")
        if field_id < 0 or field_id > ID_MAX:
            raise SofaArgumentError(f"id {field_id} out of range 0..{ID_MAX}")
        if self._npending:
            self._commit_pending()
        self._emit_varint((field_id << 3) | wtype)

    def _commit_pending(self) -> None:
        """Emit the held-back sequence headers, outermost first.

        Cold: it runs at most once per non-default sequence, never per field.
        The run is swapped out for the spare before the first byte goes out, so
        a flush sink that re-enters the encoder starts a fresh run of its own
        and cannot see a half-committed one. Both lists are construction-time
        state, so the swap allocates nothing (§6.6).
        """
        run = self._pending
        n = self._npending
        self._pending = self._spare
        self._spare = run
        self._npending = 0
        for i in range(n):
            self._emit_varint((run[i] << 3) | _WT_SEQUENCE_START)

    def _begin(self) -> bool:
        """Sticky-mode gate. Returns ``False`` if the op should be skipped."""
        return not (self._sticky and self._error is not None)

    def _fail(self, exc: SofaError) -> None:
        if self._sticky:
            if self._error is None:
                self._error = exc
        else:
            raise exc

    # --- scalars ------------------------------------------------------------

    def write_unsigned(self, field_id: SupportsIndex, value: SupportsIndex) -> None:
        """Write an unsigned integer field as a base-128 varint.

        ``value`` must be an integer in ``0..UNSIGNED_MAX`` (64-bit), else
        :class:`SofaArgumentError`. "Integer" is Python's own rule — anything with
        ``__index__`` (``int``, ``bool``, ``IntEnum``, NumPy integers). A
        ``float`` is refused rather than truncated, ``3.0`` included; write
        ``int(x)`` if that is what you mean.
        """
        if not self._begin():
            return
        try:
            if type(value) is not int:
                try:
                    value = _int_index(value)
                except TypeError:
                    value = _as_int(value, "unsigned value")
            if value < 0 or value > UNSIGNED_MAX:
                raise SofaArgumentError(f"unsigned value {value} out of range")
            self._header(field_id, _WT_UNSIGNED)
            self._emit_varint(value)
        except SofaError as exc:
            self._fail(exc)

    def write_signed(self, field_id: SupportsIndex, value: SupportsIndex) -> None:
        """Write a signed integer field, ZigZag-encoded into a varint.

        ``value`` must be an integer in ``SIGNED_MIN..SIGNED_MAX`` (64-bit),
        else :class:`SofaArgumentError` — see :meth:`write_unsigned` for what counts
        as an integer.
        """
        if not self._begin():
            return
        try:
            if type(value) is not int:
                try:
                    value = _int_index(value)
                except TypeError:
                    value = _as_int(value, "signed value")
            if value < SIGNED_MIN or value > SIGNED_MAX:
                raise SofaArgumentError(f"signed value {value} out of range")
            self._header(field_id, _WT_SIGNED)
            self._emit_varint(zigzag_encode(value))
        except SofaError as exc:
            self._fail(exc)

    # The width-typed scalar writers (see "caller bounds" above), one per width.
    # Made by _unsigned_scalar / _signed_scalar so that each holds its own code:
    # one shared method behind six thin ones would cost every call a second
    # Python call, which measured +2% on the encode of a whole message.
    write_u8 = _unsigned_scalar(
        "u8", """:meth:`write_unsigned` for a field declared ``u8`` (or an enum or
        bitfield of that width): a value above 255 is :class:`SofaArgumentError`
        before any byte of the field is written.""")
    write_u16 = _unsigned_scalar("u16", """:meth:`write_u8` for ``u16``: 0..65535.""")
    write_u32 = _unsigned_scalar("u32", """:meth:`write_u8` for ``u32``: 0..4294967295.""")
    write_i8 = _signed_scalar(
        "i8", """:meth:`write_signed` for a field declared ``i8`` (or an enum of
        that width): a value outside -128..127 is :class:`SofaArgumentError`
        before any byte of the field is written.""")
    write_i16 = _signed_scalar("i16", """:meth:`write_i8` for ``i16``: -32768..32767.""")
    write_i32 = _signed_scalar(
        "i32", """:meth:`write_i8` for ``i32``: -2147483648..2147483647.""")

    def write_bool(self, field_id: SupportsIndex, value: bool) -> None:
        """Write a boolean as an unsigned field (``1``/``0``)."""
        self.write_unsigned(field_id, 1 if value else 0)

    def write_float32(self, field_id: SupportsIndex, value: float) -> None:
        """Write a 32-bit IEEE-754 float as a little-endian fixlen field.

        Every NaN is written as ``0x7FC00000``: NaN has one encoding on the wire
        (CORELIB_PLAN §4.6). Every other fp32 value keeps its exact bits.
        """
        self._write_fixlen(field_id, _core.pack_f32(value), _ST_FP32)

    def write_float32_bits(self, field_id: SupportsIndex, bits: SupportsIndex) -> None:
        """Write a 32-bit float from its **raw wire bits**.

        ``bits`` is an unsigned 32-bit integer — the little-endian payload as it
        lay on the wire, which is what :meth:`sofab.Visitor.on_float32_bits`
        hands back. No float is constructed and the bits go out as they are,
        except a NaN, which is written as the canonical ``0x7FC00000`` like
        everywhere else (§4.6). The payload of a NaN therefore does not survive.

        Out of ``0..0xFFFFFFFF`` is :class:`SofaArgumentError` (§6.3).
        """
        if not self._begin():
            return
        try:
            raw = _as_int(bits, "fp32 bits") if not isinstance(bits, int) else bits
            if raw < 0 or raw > 0xFFFFFFFF:
                raise SofaArgumentError(
                    f"fp32 bits {raw} out of range 0..{0xFFFFFFFF}"
                )
        except SofaError as exc:
            self._fail(exc)
            return
        if (raw & 0x7FFFFFFF) > 0x7F800000:
            raw = 0x7FC00000  # NaN has one encoding (§4.6)
        self._write_fixlen(field_id, _U32_LE.pack(raw), _ST_FP32)

    def write_float64(self, field_id: SupportsIndex, value: float) -> None:
        """Write a 64-bit IEEE-754 float as a little-endian fixlen field.

        Every NaN is written as ``0x7FF8000000000000``; see :meth:`write_float32`.
        """
        self._write_fixlen(field_id, _core.pack_f64(value), _ST_FP64)

    def write_string(self, field_id: SupportsIndex, text: str) -> None:
        r"""Write a UTF-8 string as a fixlen field (STRING subtype).

        Encoding is strict UTF-8 (``str.encode("utf-8")`` with no ``errors=``).
        Python ``str`` is a Unicode string type, so per CORELIB_PLAN §6.4 it is
        **always strict**: ``SOFAB_STRICT_UTF8`` is a no-op for it and is
        omitted entirely (documented as always-ON). A ``str`` that cannot be
        encoded as valid UTF-8 — a lone/unpaired surrogate such as ``'\ud800'``
        — is refused with :class:`SofaArgumentError` (the encode-side
        ``InvalidArgument`` outcome, MESSAGE_SPEC §8 producer-side MUST NOT),
        never silently replaced. Embedded ``U+0000`` is valid UTF-8 and
        round-trips unchanged.
        """
        if not self._begin():
            return
        try:
            data = text.encode("utf-8")
        except UnicodeEncodeError as exc:
            self._fail(SofaArgumentError(f"string field is not valid UTF-8: {exc}"))
            return
        self._write_fixlen(field_id, data, _ST_STRING)

    def write_bytes(self, field_id: SupportsIndex,
                    data: bytes | bytearray | memoryview) -> None:
        """Write a raw byte blob as a fixlen field (BLOB subtype).

        ``data`` must be a byte string: ``bytes``, ``bytearray`` or a
        one-dimensional ``memoryview`` of format ``'B'``. Anything else -- an
        int, a list, an ``array.array`` or a ``memoryview`` of wider items -- is
        :class:`SofaArgumentError`, never converted (see :func:`_blob_len`).

        A blob longer than :data:`sofab.FIXLEN_MAX` is refused with
        :class:`SofaArgumentError` (see :meth:`_write_fixlen`) — on the *declared*
        length, before the copy, so an oversized payload is never duplicated
        just to be rejected.
        """
        if not self._begin():
            return
        t = type(data)
        try:
            n = len(data) if t is bytes or t is bytearray else _blob_len(data)
        except SofaError as exc:
            self._fail(exc)
            return
        if n > FIXLEN_MAX:
            self._fail(SofaArgumentError(
                f"fixlen payload of {n} bytes exceeds FIXLEN_MAX={FIXLEN_MAX}"))
            return
        # An exact bytes is immutable and goes out as it is (bytes() would hand
        # back the same object, at the price of a call); anything else is copied
        # once, so a sink that runs mid-write cannot change what is written.
        self._write_fixlen(field_id, data if t is bytes else bytes(data),  # type: ignore[arg-type]
                           _ST_BLOB)

    def write_string_bounded(self, field_id: SupportsIndex, text: str,
                             maxlen: int | None, /) -> None:
        """:meth:`write_string` with the caller's bound on the UTF-8 length.

        ``maxlen`` counts UTF-8 **bytes** -- the unit a schema's ``maxlen``
        counts in, which a ``str``'s own ``len()`` does not. Only this call has
        that length without a second encode, so the bound is taken here: a
        longer payload is :class:`SofaArgumentError` before any byte of the
        field is written. ``None`` checks none.
        """
        if not self._begin():
            return
        try:
            data = text.encode("utf-8")
        except UnicodeEncodeError as exc:
            self._fail(SofaArgumentError(f"string field is not valid UTF-8: {exc}"))
            return
        if maxlen is not None and len(data) > maxlen:
            self._fail(SofaArgumentError(
                f"string of {len(data)} UTF-8 bytes exceeds maxlen {maxlen}"))
            return
        self._write_fixlen(field_id, data, _ST_STRING)

    def write_bytes_bounded(self, field_id: SupportsIndex,
                            data: bytes | bytearray | memoryview,
                            maxlen: int | None, /) -> None:
        """:meth:`write_bytes` with the caller's bound on the blob length.

        Checked on the declared length, after the ``FIXLEN_MAX`` screen and
        before the copy: a longer blob is :class:`SofaArgumentError` and nothing
        of the field is written. ``None`` checks none.
        """
        if not self._begin():
            return
        t = type(data)
        try:
            n = len(data) if t is bytes or t is bytearray else _blob_len(data)
        except SofaError as exc:
            self._fail(exc)
            return
        if n > FIXLEN_MAX:
            self._fail(SofaArgumentError(
                f"fixlen payload of {n} bytes exceeds FIXLEN_MAX={FIXLEN_MAX}"))
            return
        if maxlen is not None and n > maxlen:
            self._fail(SofaArgumentError(f"blob of {n} bytes exceeds maxlen {maxlen}"))
            return
        # An exact bytes is immutable and goes out as it is (bytes() would hand
        # back the same object, at the price of a call); anything else is copied
        # once, so a sink that runs mid-write cannot change what is written.
        self._write_fixlen(field_id, data if t is bytes else bytes(data),  # type: ignore[arg-type]
                           _ST_BLOB)

    def _write_fixlen(self, field_id: SupportsIndex, data: bytes,
                      subtype: int) -> None:
        if not self._begin():
            return
        try:
            n = len(data)
            # §6.2: FIXLEN_MAX is a format-wide ceiling, so a longer payload
            # could only be framed by a fixlen word (§4.6, length range
            # 0..2,147,483,647) that every conformant decoder rejects — this
            # port's own included. Refusing it here is §6.3's InvalidArgument;
            # emitting it would hand the caller an unreadable message while
            # reporting success (the encode-side form of §5.1). The check
            # precedes the field header, so a refused field leaves nothing
            # behind on the wire.
            if n > FIXLEN_MAX:
                raise SofaArgumentError(
                    f"fixlen payload of {n} bytes exceeds FIXLEN_MAX={FIXLEN_MAX}")
            self._header(field_id, _WT_FIXLEN)
            self._emit_varint((n << 3) | subtype)
            self._put(data)
        except SofaError as exc:
            self._fail(exc)

    # --- arrays -------------------------------------------------------------

    def write_unsigned_array(self, field_id: SupportsIndex,
                             values: Iterable[SupportsIndex]) -> None:
        """Write an array of unsigned integers, each as a varint.

        The element count must be ``0..ARRAY_MAX`` and every element an integer
        in ``0..UNSIGNED_MAX``, else :class:`SofaArgumentError` (see
        :meth:`write_unsigned` for what counts as an integer). A zero-count array
        is a valid, fully-specified empty array on the wire
        (``[header][count=0]``).
        """
        self.write_u64_array(field_id, values, -1)

    # The width-typed unsigned array writers, one per element width; see
    # _unsigned_array_writer and the scalar writers above.
    write_u8_array = _unsigned_array_writer(
        "u8", """:meth:`write_unsigned_array` for an array of ``u8`` (or of an enum
        or bitfield of that width), with the schema's ``count`` as ``cap``.

        More than ``cap`` elements is :class:`SofaArgumentError` before the header,
        so nothing of the field is written; a negative ``cap`` checks no count. An
        element above 255 is :class:`SofaArgumentError` from the per-element range
        check every element already passes -- where the loop reaches it, so the
        header and the elements before it are already written: the message is
        failed and must be discarded, as generated ``encode()`` does by raising.
        ``cap`` is an integer: anything else is a TypeError, one outside a C
        ``ssize_t`` an OverflowError.""")
    write_u16_array = _unsigned_array_writer(
        "u16", """:meth:`write_u8_array` for ``u16`` elements.""")
    write_u32_array = _unsigned_array_writer(
        "u32", """:meth:`write_u8_array` for ``u32`` elements.""")
    write_u64_array = _unsigned_array_writer(
        "u64", """:meth:`write_u8_array` for ``u64`` elements: only the count is the
        caller's bound, an element is held to the 64-bit range as always.""")

    def write_signed_array(self, field_id: SupportsIndex,
                           values: Iterable[SupportsIndex]) -> None:
        """Write an array of signed integers, each ZigZag-encoded into a varint.

        The element count must be ``0..ARRAY_MAX`` and every element an integer
        in ``SIGNED_MIN..SIGNED_MAX``, else :class:`SofaArgumentError` (see
        :meth:`write_unsigned` for what counts as an integer). A zero-count array
        is a valid, fully-specified empty array (``[header][count=0]``).
        """
        self.write_i64_array(field_id, values, -1)

    # The width-typed signed array writers; see write_u8_array.
    write_i8_array = _signed_array_writer(
        "i8", """:meth:`write_signed_array` for an array of ``i8`` (or of an enum of
        that width), with the schema's ``count`` as ``cap`` -- see
        :meth:`write_u8_array`. An element outside -128..127 is refused.""")
    write_i16_array = _signed_array_writer(
        "i16", """:meth:`write_i8_array` for ``i16`` elements.""")
    write_i32_array = _signed_array_writer(
        "i32", """:meth:`write_i8_array` for ``i32`` elements.""")
    write_i64_array = _signed_array_writer(
        "i64", """:meth:`write_i8_array` for ``i64`` elements: only the count is the
        caller's bound.""")

    def write_bool_array(
        self, field_id: SupportsIndex, values: Iterable[object]
    ) -> None:
        """Write an array of booleans, each as the varint ``1`` or ``0``.

        The array half of :meth:`write_bool`, and canonical for the same reason
        (§4.4): an element is tested for truth and ``true`` goes out as ``1``,
        so a re-encode of a tolerantly decoded array is the canonical form of
        it. On the wire this is an array of unsigned — booleans have no wire
        type of their own — so a zero-count array is the same empty array
        :meth:`write_unsigned_array` writes.

        Any object may be an element: it is tested for truth exactly as ``if``
        would test it, which is what :meth:`write_bool` does for a scalar. The
        test runs **per element, inside the loop** rather than up front, so a
        ``__bool__`` that raises leaves the same partial write the other array
        writers leave — the native engine reaches that state too, and the two
        have to be indistinguishable.
        """
        self.write_bool_array_bounded(field_id, values, None)

    def write_bool_array_bounded(self, field_id: SupportsIndex,
                                 values: Iterable[object],
                                 cap: int | None, /) -> None:
        """:meth:`write_bool_array` with the caller's ``cap``: more elements than
        that is :class:`SofaArgumentError` before the header; ``None`` or a
        negative ``cap`` checks no count, as on the width-typed array writers. A
        boolean has no width (§4.4), so there is no element bound."""
        if not self._begin():
            return
        try:
            seq = list(values)
            if cap is not None and len(seq) > cap and cap >= 0:
                raise SofaArgumentError(f"array of {len(seq)} elements exceeds cap {cap}")
            self._array_header(field_id, _WT_ARRAY_UNSIGNED, len(seq))
            # A boolean element is always exactly one byte, 0x00 or 0x01, so
            # this is _unsigned_array_writer's inlined codec with every varint
            # case removed rather than a second copy of one. The view and the
            # capacity are re-read after each drain — a sink may install a
            # different buffer (see _put).
            buf = self._fixed_ba
            room = self._cap
            cursor = self._cursor
            try:
                for v in seq:
                    if cursor >= room:
                        # No room for even one byte: _put drains, and may land
                        # in a fresh buffer, so everything it touches is re-read.
                        self._cursor = cursor
                        try:
                            self._put(b"\x01" if v else b"\x00")
                        finally:
                            cursor = self._cursor
                        buf = self._fixed_ba
                        room = self._cap
                        continue
                    buf[cursor] = 1 if v else 0
                    cursor += 1
            finally:
                # What was written stays written, on the way out of a raising
                # element as much as on the ordinary path.
                self._cursor = cursor
        except SofaError as exc:
            self._fail(exc)

    def write_float32_array(self, field_id: SupportsIndex, values: Iterable[float]) -> None:
        """Write an array of 32-bit floats as a packed little-endian fixlen array.

        The element count must be ``0..ARRAY_MAX``, else :class:`SofaArgumentError`.
        A NaN element is written as the canonical NaN, as by :meth:`write_float32`.
        A zero-count array emits ``[header][count=0][fixlen_word]`` — the
        ``fixlen_word`` is always present (so empty fp32/fp64 arrays stay
        distinguishable) but there is no payload (§4.8).
        """
        self._write_float_array(field_id, values, _ST_FP32, _core.pack_f32_array, 4, None)

    def write_float32_array_bounded(self, field_id: SupportsIndex,
                                    values: Iterable[float],
                                    cap: int | None, /) -> None:
        """:meth:`write_float32_array` with the caller's ``cap`` (see
        :meth:`write_bool_array_bounded`)."""
        self._write_float_array(field_id, values, _ST_FP32, _core.pack_f32_array, 4, cap)

    def write_float32_array_bits(
        self, field_id: SupportsIndex, payload: Any, count: int | None = None
    ) -> None:
        """Write an ``fp32`` array from its **raw wire bytes**.

        ``payload`` is any bytes-like object holding the array's little-endian
        payload — ``4 * count`` bytes, which is what
        :meth:`sofab.Visitor.on_float32_array_bits` hands back. Pass ``count``
        to state it, or leave it out and it is ``len(payload) // 4``; a length
        that is not a multiple of four is :class:`SofaArgumentError`.

        The array half of :meth:`write_float32_bits`: every element goes out as
        it is, except a NaN, which is written as the canonical one.
        """
        if not self._begin():
            return
        try:
            view = memoryview(payload).cast("B")
            try:
                n = view.nbytes
                if n % 4:
                    raise SofaArgumentError(
                        f"an fp32 array payload of {n} bytes is not a whole "
                        "number of 4-byte elements"
                    )
                have = n // 4
                if count is not None and count != have:
                    raise SofaArgumentError(
                        f"count={count} does not match the {have} elements "
                        f"{n} payload bytes carry"
                    )
                self._array_header(field_id, _WT_ARRAY_FIXLEN, have)
                # §4.8: the fixlen_word is always present, empty array included.
                self._emit_varint((4 << 3) | _ST_FP32)
                self._put(_core.canonical_f32_payload(view))
            finally:
                view.release()
        except SofaError as exc:
            self._fail(exc)

    def write_float64_array(self, field_id: SupportsIndex, values: Iterable[float]) -> None:
        """Write an array of 64-bit floats as a packed little-endian fixlen array.

        The element count must be ``0..ARRAY_MAX``, else :class:`SofaArgumentError`.
        A NaN element is written as the canonical NaN, as by :meth:`write_float64`.
        A zero-count array emits ``[header][count=0][fixlen_word]`` — the
        ``fixlen_word`` is always present (so empty fp32/fp64 arrays stay
        distinguishable) but there is no payload (§4.8).
        """
        self._write_float_array(field_id, values, _ST_FP64, _core.pack_f64_array, 8, None)

    def write_float64_array_bounded(self, field_id: SupportsIndex,
                                    values: Iterable[float],
                                    cap: int | None, /) -> None:
        """:meth:`write_float64_array` with the caller's ``cap`` (see
        :meth:`write_bool_array_bounded`)."""
        self._write_float_array(field_id, values, _ST_FP64, _core.pack_f64_array, 8, cap)

    def _write_float_array(
        self,
        field_id: SupportsIndex,
        values: Iterable[float],
        subtype: int,
        pack_array: Callable[[list[float]], bytes],
        elem_size: int,
        cap: int | None,
    ) -> None:
        if not self._begin():
            return
        try:
            seq = [*map(float, values)]
            if cap is not None and len(seq) > cap and cap >= 0:
                raise SofaArgumentError(f"array of {len(seq)} elements exceeds cap {cap}")
            self._array_header(field_id, _WT_ARRAY_FIXLEN, len(seq))
            # §4.8: a fixlen array ALWAYS carries its fixlen_word (the shared
            # element subtype/width), even when empty, so an empty fp32 and fp64
            # array stay distinguishable on the wire. The payload loop then runs
            # zero times for a zero-count array.
            self._emit_varint((elem_size << 3) | subtype)
            self._put(pack_array(seq))
        except SofaError as exc:
            self._fail(exc)

    def _array_header(self, field_id: SupportsIndex, wtype: int, count: int) -> None:
        # Defensive: count is always len() of a materialized list, so it is
        # non-negative and can't exceed ARRAY_MAX without exhausting memory first.
        if count < 0 or count > ARRAY_MAX:  # pragma: no cover
            raise SofaArgumentError(f"array count {count} out of range 0..{ARRAY_MAX}")
        self._header(field_id, wtype)
        self._emit_varint(count)

    # --- sequences ----------------------------------------------------------

    def write_sequence_begin_lazy(self, field_id: SupportsIndex) -> None:
        """Open a nested sequence (sub-message) under ``field_id``, **holding its
        header back** until the sequence turns out to have content.

        MESSAGE_SPEC §2 omits a sequence-typed *field* whose value equals its
        declared default, and "not one child was written" is exactly that
        condition — evaluated per child field, recursively, for free, because the
        message layer already omits every child equal to its own default. A
        sequence closed with nothing in it therefore emits **nothing** instead of
        a two-byte empty frame, and an all-default message becomes the empty byte
        string. The predicate is never a byte image of the object, so in-memory
        padding cannot influence it.

        This is the only way to open a sequence. How it closes decides whether a
        contentless one survives: :meth:`write_sequence_end` drops it,
        :meth:`write_sequence_end_keep` forces the frame out.

        Must be balanced by a later :meth:`write_sequence_end` /
        :meth:`write_sequence_end_keep`. Refuses to open a sequence nested deeper
        than :data:`sofab.MAX_DEPTH` (255), raising :class:`SofaArgumentError`.
        """
        if not self._begin():
            return
        try:
            if self._depth >= MAX_DEPTH:
                raise SofaArgumentError(f"nesting exceeds MAX_DEPTH={MAX_DEPTH}")
            # This is the one write that does not go through _header — the id is
            # held back rather than emitted — so it applies the same rule itself.
            if not isinstance(field_id, int):
                field_id = _as_int(field_id, "id")
            if field_id < 0 or field_id > ID_MAX:
                raise SofaArgumentError(f"id {field_id} out of range 0..{ID_MAX}")
            # No hold-back window to exhaust: the run is MAX_DEPTH slots wide
            # and the depth check above has already bounded what can reach it
            # (CORELIB_PLAN §6.0.1: only a heap-free profile may bound the run
            # and frame eagerly beyond the bound). There is therefore no
            # eager-framing fallback, and the "pending is a contiguous suffix of
            # the open sequences" invariant holds unconditionally. Placing into
            # the slot, never appending: the list does not grow (§6.6).
            self._pending[self._npending] = field_id
            self._npending += 1
            self._depth += 1
        except SofaError as exc:
            self._fail(exc)

    def write_sequence_end(self) -> None:
        """Close the innermost open sequence, letting it **vanish** if it received
        no content.

        Use it wherever absence encodes the same value as an empty frame: a
        ``struct``/``union`` field, and an array field whose declared ``default``
        is the empty collection (MESSAGE_SPEC §2). Where the frame must be
        visible, close with :meth:`write_sequence_end_keep` instead.

        Raises :class:`SofaArgumentError` if no sequence is currently open.
        """
        if not self._begin():
            return
        try:
            if self._depth <= 0:
                raise SofaArgumentError("sequence_end without matching begin")
            if self._npending:
                # The innermost open sequence is the last held-back one (the
                # pending run is a suffix), so dropping it is a plain pop: no
                # header and no end marker ever reach the wire.
                self._npending -= 1
                self._depth -= 1
                return
            self._emit_varint(_WT_SEQUENCE_END)
            self._depth -= 1
        except SofaError as exc:
            self._fail(exc)

    def write_sequence_end_keep(self) -> None:
        """Close the innermost open sequence, **keeping** its frame even when it
        received no content.

        Behaves like a write: it first emits any held-back headers — this frame's
        and every enclosing one's — and then the end marker, so an empty sequence
        reaches the wire as ``begin`` + ``end``.

        Required wherever the frame carries information beyond its contents:

        * a **wrapper-array element** (``struct``/``union``/nested row): element
          presence is what carries a dynamic array's length — *highest present id
          + 1* (MESSAGE_SPEC §5.1) — so dropping an all-default element would
          change the decoded length, not just the bytes;
        * an array field already known to **differ from a non-empty declared
          default**: absence would reconstruct that default, so the empty frame is
          the only encoding of "explicitly empty" (§2, §3).

        The two failure directions are not symmetric, which is why this is the
        safe choice when in doubt: using it where :meth:`write_sequence_end` would
        do costs one non-canonical empty frame that every decoder normalizes away,
        while the reverse silently changes an array's length.

        Raises :class:`SofaArgumentError` if no sequence is currently open.
        """
        if not self._begin():
            return
        try:
            if self._depth <= 0:
                raise SofaArgumentError("sequence_end without matching begin")
            if self._npending:
                self._commit_pending()
            self._emit_varint(_WT_SEQUENCE_END)
            self._depth -= 1
        except SofaError as exc:
            self._fail(exc)
