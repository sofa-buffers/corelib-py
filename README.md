<p align="center"><img src="assets/sofabuffers_logo.png" alt="SofaBuffers" height="140"></p>

# SofaBuffers

<b>Structured Objects For Anyone</b><br>
<i>... so optimized, feels amazing.</i>

[Would you like to know more?](https://github.com/sofa-buffers)

## SofaBuffers Python library

[![CI](https://github.com/sofa-buffers/corelib-py/actions/workflows/ci.yml/badge.svg)](https://github.com/sofa-buffers/corelib-py/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fsofa-buffers%2Fcorelib-py%2Fbadges%2Fcoverage.json)](https://github.com/sofa-buffers/corelib-py/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://sofa-buffers.github.io/corelib-py/)

[GitHub repository](https://github.com/sofa-buffers/corelib-py)

A **streaming** Python implementation of the SofaBuffers (*Sofab*) serialization format
without runtime dependencies. Messages of any size are written and read through small
buffers, and the bytes are identical to every other SofaBuffers library.

It is the runtime for **generated code**: [`sofabgen`](https://github.com/sofa-buffers/generator) emits one class per
message that calls the primitives here. The wire format is specified in the [SofaBuffers documentation](https://github.com/sofa-buffers/documentation).

There are two engines with the same API and the same bytes: a compiled one and one in pure
Python, which is used where the compiled one is not available.

### Requirements

Python 3.9 or newer, CPython or PyPy. CI runs CPython 3.9 to 3.15 and PyPy.

### Dependencies

None at runtime. Building the compiled engine needs a C compiler and `Cython`.

### Packaging

The distribution is `sofa-buffers-corelib`, the import package `sofab`:

```bash
pip install sofa-buffers-corelib
```

```python
import sofab   # Encoder, Decoder, Visitor, wire-format types and limits
print(sofab.__version__)   # release of this runtime
```

### Native accelerator

```python
import sofab
print(sofab.IMPL)        # "native" when the compiled extension is loaded
```

| | |
|---|---|
| Wheels with the compiled engine | CPython 3.9 to 3.15 on Linux (glibc and musl, x86-64 and ARM64), macOS (Intel and Apple Silicon) and Windows x86-64 |
| Elsewhere | `pip` compiles it if there is a C compiler, otherwise it installs the pure-Python engine |
| `SOFAB_PUREPYTHON=1` | use the pure-Python engine at runtime |

### Feature flags

The full wire format is always included, and strings are always checked.
`SOFAB_DISABLE_NATIVE=1` builds the package without the compiled engine.

## Why this design

| Goal | How |
|------|-----|
| Streaming **out** | `Encoder` writes into a fixed buffer and drains it to a file, socket or function while the message is written. |
| Streaming **in** | `Decoder.feed` takes chunks of any size and hands each field to your handler. |
| Runs everywhere | Compiled engine where possible, pure Python otherwise. |
| No unnecessary copies | Skipped fields are stepped over, not copied. |
| Little allocation | With a `Binding` or your own destinations, decoding creates no object per field. |
| Small footprint | No runtime dependencies. |
| Type safety | Fully annotated (`py.typed`); a value of the wrong type or width is refused, never converted or cut. |
| Errors checked once | `Encoder(sticky=True)` keeps its first error in `enc.error` and ignores later writes. |
| Canonical output in one pass | `write_sequence_begin_lazy` holds a sequence header back until the sequence has content. |
| Reserve-offset | `Encoder.over_buffer(buf, offset=…)` leaves room at the front for a protocol header. |
| Cross-language compatibility | The shared conformance vectors run in the test suite, on both engines. |

## Usage

### Serialize

```python
from sofab import Encoder

enc = Encoder()
enc.write_unsigned(1, 42)
enc.write_signed(2, -7)
enc.write_string(3, "hi")
data = enc.getvalue()
```

To write to a file or socket while encoding, pass anything with a `write` method:

```python
with open("msg.sofab", "wb") as fh:
    enc = Encoder(fh)                 # streams out; nothing accumulates
    enc.write_unsigned(1, 42)
    enc.flush()                       # push the tail
```

Writers that check a limit from the schema refuse a larger value with `SofaArgumentError`:

| Writer | Checks |
|---|---|
| `write_u8` … `write_u32`, `write_i8` … `write_i32` | the width |
| `write_u8_array` … `write_u64_array`, `write_i8_array` … `write_i64_array` | the width of each element, and the `count` |
| `write_string_bounded`, `write_bytes_bounded` | the `maxlen`, in bytes |
| `write_bool_array_bounded`, `write_float32_array_bounded`, `write_float64_array_bounded` | the `count` |

```python
from sofab import SofaArgumentError

enc = Encoder()
enc.write_string_bounded(4, "héllo", 8)       # 6 bytes: written
try:
    enc.write_string_bounded(5, "é" * 5, 8)   # 10 bytes: refused, nothing written
except SofaArgumentError as exc:
    print(exc)                                # string of 10 UTF-8 bytes exceeds maxlen 8
```

Nothing is written in this case, except for an array whose element is too large: then discard
the output.

| Value | Notes |
|---|---|
| integer field | takes everything Python accepts as an integer; a `float` is refused |
| blob field | takes `bytes`, `bytearray` or a `memoryview` of bytes |
| 32-bit float | rounded to the nearest value; too large becomes infinity |
| `NaN` | always written as `0x7FC00000` (`fp32`) or `0x7FF8000000000000` (`fp64`); sign and payload are lost |

#### Nested sequences

Open a nested message with `write_sequence_begin_lazy(id)`. The closer depends on the position
in the schema, not on the value:

| Position | Closer | A sequence without content |
|---|---|---|
| struct / union field, array field | `write_sequence_end` | is not written |
| struct, union or array **inside** an array | `write_sequence_end_keep` | is written as an empty frame |

### Serialize stream

Into your own buffer, drained by a function whenever it is full:

```python
from sofab import Encoder

out = bytearray()                                            # or a socket / file write
enc = Encoder.over_buffer(bytearray(16), offset=0, flush=out.extend)  # tiny buffer
for i in range(1_000_000):
    enc.write_unsigned(i % 128, i)
enc.flush()                                                  # push the tail
```

Without a function, the buffer holds the whole message or the write raises `SofaBufferError`:

```python
buf = bytearray(Point.MAX_SIZE)
enc = Encoder.over_buffer(buf, offset=0)
point.serialize(enc)
wire = memoryview(buf)[: enc.bytes_used()]   # no copy
```

### Deserialize

```python
from sofab import Decoder, Status, Visitor

class Handler(Visitor):
    def on_unsigned(self, field_id, value): ...
    def on_string(self, field_id, value): ...

dec = Decoder(visitor=Handler(),                     # the four are all required
              max_dyn_array_count=65536,             # see "Decode limits" below
              max_dyn_string_len=1 << 20, max_dyn_blob_len=1 << 20,
              reassembly=64 * 1024)                  # see "reassembly" below
for chunk in socket_chunks():
    st = dec.feed(chunk)
    if st is Status.INVALID:
        raise ValueError(dec.error)
```

| Result of `feed` | Meaning |
|---|---|
| `Status.COMPLETE` | the bytes end at a field boundary |
| `Status.INCOMPLETE` | the bytes end inside a field or an open sequence; feed more, or treat it as truncation at the end of input |
| `Status.INVALID` | malformed message; the reason is in `dec.error`. Every further `feed` returns it again |

There is **no** `finish()`/`end()`. `reset()` starts the next message. A field without a
handler is skipped; so is a field whose type on the wire is a different one.

The hooks above receive finished Python objects. The following ones are asked first and can
return a buffer of yours, which the decoder then fills instead. A buffer that is too small is
refused with `SofaArgumentError`.

#### Integer arrays: `on_array_begin`

```python
from array import array

class Handler(Visitor):
    def __init__(self):
        self.ports = array("H", bytes(2 * 64))     # your storage, your size

    def on_array_begin(self, field_id, wtype, count):
        if field_id == 7:                          # `ports: { array, items: u16 }`
            return (self.ports, None, 0xFFFF)      # dst, elem_min, elem_max
        return None                                # anything else: the list
```

Return `(destination, smallest, largest)`, or `None` for the normal list. The destination has
slots of 1, 2, 4 or 8 bytes. A value outside the range makes the message `INVALID`. Without a
destination, `None` in its place, only the range is checked.

On the compiled engine this costs about a third of building a list. On the pure-Python engine
it is slightly slower.

#### Blobs: `on_blob_begin`

```python
class Handler(Visitor):
    def __init__(self):
        self.frame = bytearray(1 << 20)     # your buffer, your ceiling

    def on_blob_begin(self, field_id, size):
        if field_id == 9:
            return self.frame               # filled; on_bytes is not called
        return None                         # anything else: a bytes as before
```

#### Strings: `on_string_begin`

`size` is the length in bytes, and the buffer receives checked UTF-8:

```python
class Handler(Visitor):
    def __init__(self):
        self.name = bytearray(256)

    def on_string_begin(self, field_id, size):
        if field_id == 3:
            return self.name                # filled; on_string is not called
        return None                         # anything else: a str as before
```

#### Float arrays: `on_float_array_begin`

Every element takes 8 bytes, also for 32-bit floats:

```python
from array import array

class Handler(Visitor):
    def __init__(self):
        self.samples = array("d", [0.0] * 4096)

    def on_float_array_begin(self, field_id, subtype, count):
        return self.samples if field_id == 5 else None
```

#### Bounding what a decode holds: `reassembly`

A string, blob or array that is cut by a chunk boundary is joined in one buffer, which you
size. It never grows:

```python
caps = dict(max_dyn_array_count=65536,           # required; see "Decode limits"
            max_dyn_string_len=1 << 20, max_dyn_blob_len=1 << 20)

dec = Decoder(visitor=handler, reassembly=64 * 1024, **caps)           # decoder sizes it
dec = Decoder(visitor=handler, reassembly=bytearray(1 << 20), **caps)  # or you do
```

It must hold the largest single value that you read; otherwise `feed` raises
`SofaArgumentError`. Skipped fields and messages fed in one piece do not need it. The minimum
is `sofab.MIN_REASSEMBLY` (16).

#### Float arrays against their default: `sofab.float_array_bits_equal`

Compares two float arrays bit by bit: `-0.0` differs from `0.0`, and a `NaN` equals only the
same `NaN`.

```python
from sofab import float_array_bits_equal

float_array_bits_equal([-0.0, 1.5], [0.0, 1.5])   # False; `==` says True
```

For repeated comparisons with the same default:

```python
from sofab import FloatArrayDefault

d = FloatArrayDefault([0.0, 1.5])
d.matches([0.0, 1.5])    # True
d.matches([-0.0, 1.5])   # False
```

#### Arrays of strings, blobs or structs: `sofab.collectors`

Such an array arrives as a sequence whose field ids are the element indices. Three functions
create the slot for an element:

| Function | For |
|---|---|
| `reserve_leaf` | a string or blob |
| `reserve_elem` | a struct, a union or a numeric array |
| `reserve_row` | an array of strings, blobs, structs or arrays |

```python
from sofab import (UNBOUNDED, FixlenSubtype, Visitor, WireType,
                   reserve_elem, reserve_leaf)

MAX_DYN_ARRAY_COUNT = 256   # the receiver's cap, stated by you

class Row:
    def __init__(self):
        self.x = 0

class Doc(Visitor):
    def __init__(self):
        self.tags: list[str] = []   # array<string>, no count: the cap applies
        self.rows: list[Row] = []   # array<Row, count 16>
        self._scope = [None]
        self._ix = 0

    def on_sequence_begin(self, field_id):
        scope = self._scope[-1]
        if scope is None and field_id in (3, 4):
            self._scope.append(field_id)
        elif scope == 4:             # a struct element: reserve, then route
            reserve_elem(self.rows, field_id, Row, 16, MAX_DYN_ARRAY_COUNT)
            self._ix = field_id
            self._scope.append("row")
        else:
            return False
        return None

    def on_sequence_end(self):
        self._scope.pop()

    def on_field(self, field):
        if self._scope[-1] == 3:     # a string element: reserve at its header
            if field.type is not WireType.FIXLEN or field.subtype is not FixlenSubtype.STRING:
                return False         # MESSAGE_SPEC §7.3: skip a mistyped element
            reserve_leaf(self.tags, field.id, "", UNBOUNDED, MAX_DYN_ARRAY_COUNT)
        return None

    def on_string(self, field_id, value):
        self.tags[field_id] = value

    def on_unsigned(self, field_id, value):
        if self._scope[-1] == "row" and field_id == 0:
            self.rows[self._ix].x = value
```

Each takes the schema's `count` (`UNBOUNDED` if there is none) and the configured limit, which
is used only then. Exceeding the first raises `SofaDecodeError`, the second `SofaLimitError`.

### Decode into your own storage (`Binding`)

A `Binding` says once where every field goes, so you need no handler:

```python
from sofab import Binding, Decoder

b = (Binding()
     .unsigned(1, at=0, count_at=2)          # -> words slot 0, arrival in slot 2
     .string(3, at=0, maxlen=64)             # -> objects[0]
     .unsigned_array(4, at=8, cap=16, count_at=3))

words = bytearray(b.tree_words_required * 8)     # you allocate; you size it
objs = [None] * b.tree_objects_required
dec = Decoder(binding=b, words=words, objects=objs, reassembly=64 * 1024,
              max_dyn_array_count=65536, max_dyn_string_len=1 << 20, max_dyn_blob_len=1 << 20)
dec.feed(payload)

u = memoryview(words).cast("Q")                  # as many typed views as you like
u[0]                                             # field 1
objs[0]                                          # field 3
list(u[8:8 + u[3]])                              # field 4's u[3] elements
```

You provide two buffers: `words` with 8 bytes per number, and `objects` with one entry per
string or blob.

| Method | Stores |
|---|---|
| `.unsigned`, `.signed` and their `_array` forms | integers; `max_value`, `min_value`, `elem_max`, `elem_min` check the width |
| `.boolean`, `.boolean_array` | 0 or 1; every value other than 0 is 1 |
| `.string`, `.bytes` | a new object in `objects` |
| `.string_into`, `.blob_into` | into a buffer that you put in `objects`; the length goes to `count_at` |
| `.sequence(id, child)` | a nested message, in the same two buffers |

- **`count_at`** names a slot that receives 1 for a value that arrived, or the element count.
  Other slots keep what you put there.
- **`maxlen`** and **`cap`** are limits from the schema; exceeding them is `INVALID`.
- **Unions:** use `Binding(closed=True, which_at=N)` for the child. Slot `N` receives the id of
  the option that arrived last. Give `default=` for the fields of its options; they are
  restored when the option changes.
- **With a visitor**, the binding takes the fields it names and the visitor gets the rest. Use
  `Binding(closed=True)` for a child, so that its unknown fields do not reach the visitor.
- A `Binding` cannot be changed after the first decoder was built with it.

A visitor can also provide the binding itself:

```python
from sofab import Visitor

class Telemetry(Visitor):
    def __init__(self):
        self.words = bytearray(b.tree_words_required * 8)
        self.objects = [None] * b.tree_objects_required

    def destinations(self):                  # asked once, when the decoder is built
        return (b, self.words, self.objects)

t = Telemetry()
Decoder(visitor=t, max_dyn_array_count=65536,   # one handler argument, plus the policy
        max_dyn_string_len=1 << 20, max_dyn_blob_len=1 << 20,
        reassembly=64 * 1024).feed(payload)
assert memoryview(t.words).cast("Q")[0] == u[0]
```

### Code generator

`sofabgen --lang python` emits a `@dataclass` per message. A hand-written stand-in:

```python
from dataclasses import dataclass
from sofab import Binding, Decoder, Encoder, Status

# generated by: sofabgen --lang python
@dataclass
class Point:
    x: int = 0
    y: int = 0

    #: Field id -> slot, built once from the schema.
    BINDING = Binding().signed(1, at=0, count_at=2).signed(2, at=1, count_at=3)

    def serialize(self, e: Encoder) -> None:    # streaming out: write into any encoder
        e.write_signed(1, self.x)
        e.write_signed(2, self.y)

    def deserialize(self, words) -> None:       # streaming in: read your slots back
        q = memoryview(words).cast("q")
        u = memoryview(words).cast("Q")
        if u[2]:
            self.x = q[0]
        if u[3]:
            self.y = q[1]

    # The receiver caps generated code bakes in from the sofabgen config: the
    # numbers are the generated layer's, never the codec's (§6.2.1).
    MAX_DYN_ARRAY_COUNT = 65536
    MAX_DYN_STRING_LEN = 1 << 20
    MAX_DYN_BLOB_LEN = 1 << 20
    #: Derived from the schema by the generator, the same way: the largest
    #: single value this receiver READS, since a skipped field needs no room.
    REASSEMBLY = 1 << 20

    @classmethod
    def decoder(cls):                           # §6.1.1: the streaming reader
        words = bytearray(cls.BINDING.tree_words_required * 8)
        return Decoder(binding=cls.BINDING, words=words,
                       max_dyn_array_count=cls.MAX_DYN_ARRAY_COUNT,
                       max_dyn_string_len=cls.MAX_DYN_STRING_LEN,
                       max_dyn_blob_len=cls.MAX_DYN_BLOB_LEN,
                       reassembly=cls.REASSEMBLY), words

    def encode(self) -> bytes:                  # one-shot wrapper over serialize()
        e = Encoder()
        self.serialize(e)
        return e.getvalue()

    @classmethod
    def decode(cls, data: bytes) -> "Point":    # one-shot wrapper over deserialize()
        dec, words = cls.decoder()
        if dec.feed(data) is not Status.COMPLETE:
            raise ValueError(dec.error or "incomplete message")
        o = cls()
        o.deserialize(words)
        return o

wire = Point(x=3, y=4).encode()
got = Point.decode(wire)             # got.x == 3, got.y == 4
```

Streaming:

```python
# streaming out: a 2-byte buffer, drained to the sink as the message is written
packets = bytearray()                        # or a socket / file write
enc = Encoder.over_buffer(bytearray(2), offset=0, flush=packets.extend)
Point(x=3, y=4).serialize(enc)
enc.flush()                                  # push the tail
streamed = bytes(packets)                    # == wire, out of a buffer half its size

# streaming in: the same object, fed one byte at a time
dec, words = Point.decoder()
for i in range(len(streamed)):
    st = dec.feed(streamed[i : i + 1])       # COMPLETE / INCOMPLETE / INVALID
got_streamed = Point()
got_streamed.deserialize(words)
```

### Decode limits

Every decoder needs three limits for fields without one in the schema:

```python
dec = Decoder(binding=b, words=words, reassembly=64 * 1024,
              max_dyn_array_count=65536, max_dyn_string_len=1 << 20, max_dyn_blob_len=1 << 20)
```

There are no defaults: a missing one raises `SofaArgumentError`. A field that exceeds its limit
raises `SofaLimitError` before anything is allocated. They do not apply to a field that

- is skipped,
- goes into a buffer of yours, or
- has a limit in the schema.

Tell the decoder about limits in the schema with `maxlen` and `cap` in a `Binding`, or with
`on_schema_bound` in a visitor. Exceeding them is `INVALID`:

```python
from sofab import Binding, FixlenSubtype, Visitor, WireType

b = Binding().string(1, at=0, maxlen=4194304)   # `name: { string, maxlen: 4194304 }`

class Names(Visitor):                           # the same statement, by hand
    def on_schema_bound(self, field_id, n, wtype, subtype):
        if field_id == 1 and wtype is WireType.FIXLEN and subtype is FixlenSubtype.STRING:
            return 4194304
        return -1                               # not the field the schema declared
```

Return `-1` for every field and type you did not declare.

| Exception | Meaning |
|---|---|
| `SofaBufferError` | the message does not fit a buffer without a sink |
| `SofaArgumentError` | a value, limit or buffer that is not allowed |
| `SofaDecodeError` | malformed message |
| `SofaLimitError` | a configured limit was exceeded; not a subclass of `SofaDecodeError` |
| `SofaIncompleteError` | the bytes end inside a field |

All are subclasses of `SofaError`.

## Memory handling

| Buffer | Owner | Must stay valid |
|---|---|---|
| Output buffer | caller (`over_buffer`), otherwise the encoder (1 KiB) | until the message is read or flushed |
| `memoryview` handed to a sink | owner of the output buffer | until the sink returns; copy it, or take the buffer |
| Input chunk | caller | during the `feed` call |
| Objects passed to a handler | your handler | as long as you like |
| Destinations, `words`, `objects` | caller | until the message is complete |

- **Output buffer.** It is never grown. Without a sink, a full buffer raises `SofaBufferError`.
  A sink only ever receives memory inside the installed buffer.
- **Taking the buffer.** A sink that keeps it calls `buffer_set(buf, offset)` before it
  returns; the offset given there reserves header room. Otherwise writing resumes at offset 0
  of the same buffer.
- **`Encoder()`** collects the message in memory. A string or blob of 1 KiB or more goes
  straight into the result instead of through the buffer.
- **`MIN_OUTPUT_BUFFER` is `1`** (`sofab.MIN_OUTPUT_BUFFER`). It applies to
  `len(buf) - offset` of a buffer installed with a sink; a smaller one is refused with
  `SofaArgumentError` at `over_buffer` or `buffer_set`. Without a sink there is no minimum.
- **No wire value decides an allocation in the codec** if you provide the destinations, with a
  `Binding` or the `on_…_begin` hooks. `on_string`, `on_bytes` and the array hooks receive new
  objects, and those are as large as the value.

Python needs a `memoryview` to refer to a part of a buffer. Each has a fixed size:

| View of | When |
|---|---|
| output buffer | two per installed buffer, and one for a shorter last flush |
| input buffer | one per `bytes` object taken out of it |
| destination | one per buffer returned by an `on_…_begin` hook |
| `words` | three per decoder with a `Binding`, and one per array in it |

## Build & test

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e . pytest ruff mypy   # compiles the native engine if there is a C compiler
pytest                              # all tests, on the active engine
SOFAB_PUREPYTHON=1 pytest           # all tests, on the pure-Python engine
ruff check src/sofab tests
mypy --strict src/sofab
```

`SOFAB_REQUIRE_ENGINE=native` or `=python` makes the run fail if the other engine is active.
The tests include the shared conformance vectors from `assets/`, copied from `corelib-c-cpp`;
the run prints how many vectors and checks it executed.

CI also runs the tests on a big-endian machine (s390x, emulated).

## Benchmarks

```bash
python bench/perfbench.py bench     # throughput in MB/s
python bench/perfbench.py perf      # time per operation
bash bench/run_callgrind.sh         # instructions per operation (needs valgrind)
python bench/compare_protobuf.py    # both engines and protobuf (pip install protobuf)
```

Workloads and output format are the same for every SofaBuffers library ([BENCH_SPEC](https://github.com/sofa-buffers/documentation/blob/main/BENCH_SPEC.md)). The
instruction counts do not depend on the machine's speed; the others do.
The `blob 1MB` rows mostly measure memory bandwidth. Compare them with each other only.

Results for all languages are in the [arena](https://github.com/sofa-buffers/arena).
