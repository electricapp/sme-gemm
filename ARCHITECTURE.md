# Architecture

`sme-gemm` is an Apple-Silicon GEMM library: streaming-mode **SME** (Scalable
Matrix Extension) kernels written in C++ against `arm_sme.h`, driven from a thin
Rust crate. It exists because the Rust ecosystem (gemm, faer, candle, ndarray)
has no on-CPU SME path on Apple M4+.

This document is the design overview. The public API is documented in the
rustdoc on `lib.rs`, the in-kernel epilogue interpreter in the header comment of
`csrc/epilogue.h`, and the SME hot loop in the comment above `streaming_tiles` in
`csrc/gemm_half.h`.

---

## 1. The Apple SME model

SME on Apple Silicon is not the server-SME model, and most design decisions
follow from the differences.

- **Per-cluster shared unit, not per-core.** Each CPU cluster (P and E) has one
  SME matrix unit shared by all its cores. On M5 nearly all the throughput is
  the P unit: one P thread reaches ~4.1 of ~5.0 f16 TF/s and 4-5 threads
  saturate it, while a busy E thread runs ~9x slower than a P thread (§2.1).
- **Streaming mode.** SME runs inside a region bracketed by `SMSTART`/`SMSTOP`
  (`__arm_streaming` / `__arm_locally_streaming`). Inside it the SVE registers
  become streaming SVE at the streaming vector length and the ZA accumulator is
  live. Entering and leaving the region, and the `dispatch` hop to reach a
  cluster, cost fixed time, which is why small problems take a different path
  (§2.3).
- **SVL = 512 bits**, giving 32 fp16/bf16 lanes, 16 f32, 8 f64. The kernels are
  therefore built around 32-wide tiles: a 32×32 ZA tile is the natural MOPA
  output, packed panels are `[K, 32]` tile-major, and M/N are cut into 32-row
  and 32-column tiles.
- **ZA accumulator tiles.** MOPA reads two streaming-SVE vectors and accumulates
  a rank-1 update into a 2-D ZA tile. A GEMM tile loops MOPA over K, then reads
  the tile back out in horizontal or vertical slices and stores it to C.
- **ZA tile indices are instruction immediates.** `svmopa_za16_m(0, ...)`,
  `svread_hor_za16_m(.., 0, ..)` and `svst1_hor_za16(0, ..)` encode the tile
  number in the instruction, so it cannot be a runtime value. A kernel keeping
  two tiles in flight — `za0` for N-tile `nt`, `za1` for `nt+1`, run in lockstep
  so consecutive MOPAs never collide — must hard-code both. This is why the hot
  loop cannot be parameterized over "which tile" and is one large function; see
  the `streaming_tiles` header comment.

---

## 2. Dispatch, blocking, and packing

### 2.1 Multi-cluster dispatch

The kernels parallelize with `dispatch_apply` on the global queue, which runs
work on every core of both clusters. Nearly all SME throughput is the P unit:
with all ten cores busy an E thread runs ~9× slower than a P thread. Two rules
follow everywhere:

- Work is cut into items small enough that an E thread holding one only delays
  the tail. M-chunks are two tiles (`M_CHUNK = 2`, kept even because
  `run_narrow_rowmajor` pairs M-tiles).
- No SME loop carries a dispatch barrier or waits on one specific item. Items
  are claimed off atomic cursors, so a fast worker takes whatever is ready next
  (§2.4, §2.9).

### 2.2 Flat-M parallelism

When M has too few tiles to split, the f16f16 and b16b16 packed paths
parallelize over N instead: A is packed once into a shared buffer and
even-aligned N-tile-pair chunks (`N_CHUNK = 4`) go to both clusters, through the
`[nt_lo, nt_hi)` range `run_streaming` takes. The split needs at least three
chunks: with two, the makespan is the E-cluster's half, which costs more than
running the call on the caller's cluster. The M-chunk path has no such floor,
because its chunks pack their own A slice and a second cluster overlaps that
NEON pack with MOPA issue.

### 2.3 Small- and large-problem paths

Dispatch and the streaming transition cost a few µs each, so the kernels fork by
size:

- **Direct-load B** (f32, f64; B under a footprint budget). B is read straight
  from a row-major `rhs` with no pack. It is re-read once per M-tile, so the
  gate is B's footprint (`n*k*elem`), not the flop count: packing is what makes
  a large B's address range contiguous. f64's budget is smaller, its N-tile
  being 8 lanes.
- **Packed B.** B pre-packed by the caller or built inside the parallel region
  (§2.10); A packed per M-chunk.

Direct-load runs serially below a flop floor and dispatches above it. Its chunks
are claimed off a shared cursor by a pool one worker short of the chunk count,
so a P worker comes back for the spare instead of the call ending on an E
worker; below four chunks the pool is the chunk count. Each worker packs the A
chunk it is about to compute, so the pack overlaps MOPA issue.

The f32 A-pack goes through ZA while A is cache-resident: a vertical ZA load
writes a tile column and a horizontal store reads a row, so 32 instructions
transpose a 16×16 block, where the NEON 4×4 transpose is issue-bound at about
one instruction per float. Once A is DRAM-sized the NEON path's memory-level
parallelism wins, so the ZA pack is gated on A's footprint.

A C with one N-band (n up to the tile width: 16 lanes for f32, i8 and the
widening kernels, 8 for f64, 32 for f16f16/b16b16) leaves a super-tile's hi-N
tiles as pad, and two live accumulators cannot keep the MOPA unit busy: each
one's MOPAs wait on its last. Those calls run M-tiles in pairs against the one
band, the first in tiles 0/2 and the second in 1/3 (`pair_accumulate` in
`sme_tile.h`; `run_narrow_rowmajor` in the f16f16, b16b16 and i8 kernels). Each
tile sums the same depths in the same order as a lone super-tile, so results
are unchanged, and the dispatchers choose the paired loop nest as its own
instantiation. It pays where A is cache-resident and K is deep. Where A streams
from DRAM the call is bound on reading A, and each A vector feeds one MOPA
either way.

Rust's `sme_worth_it(m,n,k)` requires `has_sme() && k >= 2` and a flop floor:
`1<<12` once `m*n >= 8`, `1<<18` below, since a MOPA pays for a whole 32×32 tile
whatever the output shape. The floor applies only where the fallback is
O(m·n·k). `Packed<T>` and `Q4Weights` would have to unpack their weights first
(O(n·k) regardless of m), so they dispatch on capability alone.

### 2.4 Cache blocking

The packed path uses BLIS-style `jc→ic→mt→nt` blocking, so each packed panel
streams from DRAM once rather than once per opposing tile. The `jc` loop sits
outside the M-chunks, so one B-block serves every M-chunk while it is
L2-resident, and the (N-block, M-chunk) pairs run as one flat `dispatch_apply`
in block-major order (GCD hands out indices in order). A dispatch per block
would wait on its E-thread chunks every block. The f32 row reductions
(`gemm_sme_f32_rows*`) span all of N and keep a single block.

Block sizes come from a per-dtype byte budget over whole 32-wide super-tiles
(one tile in f16f16/b16b16, two packed bands in the others), counting A-block
plus B-block:

| kernels              | budget |
| -------------------- | ------ |
| f16f16, b16b16       | 8 MB   |
| widening 16-bit, int | 16 MB  |
| f32, f64             | 24 MB  |

Budgets are sized to the smaller cluster, since chunks go to both and the M5
E-cluster L2 is 6 MB against the P-cluster's 16. Dense MOPA-bound shapes are
insensitive to the constant. When the problem fits, the outer loops run once.

### 2.5 Streaming regions contain only MOPA

Scalar code inside a streaming region runs at roughly a tenth of its normal
rate, so an `__arm_streaming` or `__arm_locally_streaming` function contains
MOPAs, ZA reads and writes, and the vectorized store epilogue. Elementwise work
that does not map onto ZA runs outside the region: the attention softmax is
parallel NEON in `csrc/attention.cc`. Elementwise work that does map onto ZA
stays in: the Q4 unpack is LUTI4, an FMLA into ZA and a MOVA out (§2.9).

The first rule also covers a trailing gelu, silu, sigmoid or tanh, which costs
~2.5 ns an output in a streaming epilogue. Every entry point reaches its kernel
through `na_run` (`csrc/neon_act.h`), which hands the kernel the op-graph
without that last node and then runs the node as a NEON pass over C, in row
chunks across cores when C is large. The two halves are one call, so no driver
can drop the activation or apply it twice. The pass computes in f32 for the
16-bit types and in the output's own precision for f32 and f64. An activation
stays in the kernel where something reads its result there: a later node, or a
row reduction. Cheap nodes (bias, scale, clamp, relu) stay fused. Streaming mode
has no scatter store, so a dequant into a strided `dst` stores its tile densely
and copies the cells out.

Vectorizing such a loop with SVE in place is not an option: with ZA live across
the call, Apple clang 21 aborts with
`Invalid size request on a scalable vector`, and `noinline` does not avoid it.
The same abort fires on an SVE load from `base + (d >> shift) * 32` in a
streaming loop; stepping a separate block counter avoids it.

### 2.6 Operand packing

Both operands land in the same tile-major panel, packed by one template over the
MOPA atom (`csrc/pack.h`). A band is `kTile` lanes — A's rows or B's columns —
by K, stored as `ceil(K / kGroup)` depth groups of one 64-byte vector:
`band[p*kRow + kGroup*i + s] = src[i, kGroup*p + s]`. One lane's group is a
unit of `kGroup × sizeof(T)` bytes (2, 4 or 8), and in every kernel a depth group
is four lane groups of `16 / unit` lanes, so all six atoms pack the same way,
chosen by which stride is 1:

| operand layout           | lanes at each depth | routine                                                           |
| ------------------------ | ------------------- | ----------------------------------------------------------------- |
| row-major A, col-major B | strided             | N×N transpose of units: 8×8 of 2 bytes, 4×4 of 4, 2×2 of 8        |
| col-major A, row-major B | contiguous          | copy each depth row (`kGroup` 1) or interleave `kGroup` (ST2/ST4) |

The rules that hold across the layer:

- **Walk the panel depth-outer.** A store that strides one lane-row is a cache
  line, so a lane-outer loop re-walks the whole `k × lanes` panel once per lane.
- **Two transposes a step.** Each lane's 32 contiguous bytes load together and
  the two `vtrn` ladders overlap; one alone runs latency-bound over its strided
  loads.
- **Bands share source lines.** With lanes contiguous a band covers
  `64 / kGroup` bytes of each source row, so `kGroup` bands advance through depth
  together and every line is consumed on first touch. Past an 8 KB row pitch
  the rows sit pages apart and four bands go together, one page walk per four
  lines; below it more bands only add write streams.
- **Scalar fillers are for edges only** — ragged bands, odd-K slices, and
  layouts with neither stride equal to 1. Edge bands still take the vector
  paths for their whole lane groups, and zero what lies past the edge with
  fixed-size stores.

### 2.7 Flash attention

`flash_attention_{f32,f16,bf16}` run the online-softmax schedule: for each query
block, loop over key blocks computing `S = QKᵀ` with a strided GEMM, fold `S`
into the running per-row max and sum, then accumulate `O += P·V` with a second
GEMM. Only a `block_m × block_n` score tile is live at a time, so traffic is
O(m·d + n·d + n·dv) rather than O(m·n). The softmax passes are parallel NEON
(§2.5); the row-max sweep hides behind the memory-bound exp pass, so it is not
fused into the GEMM.

`FlashParams::auto` keeps the whole score matrix in one tile while it fits a 4M
f32 budget, then uses key tiles of 1024 with as many queries as fit. Query
tiling gives last, since it re-reads K and V once per query block.

The score block and accumulators are thread-local buffers reused across calls,
because allocating up to 16 MB per call costs an mmap and its page faults.
Requests above the cap allocate locally, so a caller cannot pin an arbitrarily
large buffer to a thread. The buffer is taken out of its cell rather than
borrowed, so a re-entrant call allocates instead of panicking.

The buffers are never cleared: every element is written before it is read. Debug
builds poison a reused buffer with all-ones (a NaN in f32, f16 and bf16) to keep
that invariant enforced, since breaking it is otherwise silent — on the first
key block `corr` is 0, so `acc = corr*acc + t` discards finite garbage.

One query row against a KV cache has no GEMM in it: `attention_kv_f16` is NEON
on the calling thread over an f16 cache of row-major
`[position][kv_heads * head_dim]` rows, so appending a key/value row is a row
copy. Scores take FMLAL (f16 × f16 → f32) four key rows at a time with low and
high halves in separate accumulators; the values take FMLAL against f16-rounded
probabilities selected by lane. A transposed key layout would drop the
horizontal sums but cost a strided write per element on every append.
`attention_kv_causal_f16` runs a block of query rows (row i sees keys
`0..=start+i`). Below 32 rows they are independent rows of the same kernel,
spread across cores. From 32 the block's products go to the SME unit
(`csrc/attention_kv_sme.h`) with the same roundings — q·scale and the
probabilities to f16, f32 sums — on the widening MOPA, since f32 logits are
what the softmax needs. Each KV head's keys and values are packed once as MOPA
bands. A unit is one KV head and a tile of R query positions times the head's
g query heads (M = g·R rows, one 32-row tile when g divides 32), so the
group's heads share every K and V load. Per chunk of 1024 keys a unit stores
its scores row-major from ZA, takes the masked softmax in NEON with flash
attention's running max and sum (§2.5), rounds and packs P, and adds P·V from
the MOPA into an f32 output it normalizes at the end. Units go out longest
first, from one cursor. Only the order of the sums differs from the one-row
kernel, so a block row agrees with it to an f16 rounding of a probability, not
bit for bit.

### 2.8 Small m: ZA-vector GEMV

With one live row a MOPA spends 1/32 of its work (1/16 for the 16×16 tiles), so
for m ≤ 4 every kernel but the widening 16-bit ones uses SME2 multi-vector ops into
ZA vector groups instead. One template over the MOPA atom (`csrc/gemv.h`) serves
f16, bf16, f32, f64, i8 and i16. Its op is the lane-indexed FMLA (SDOT for the
ints): four bands of B at one depth times one value of A, picked by lane from a
16-byte replicating load. It issues at least twice as often as the tuple-by-tuple
form, and A is never broadcast in memory.
Four rows is also what ZA holds: 16 vector groups, four per row, one per depth
phase, so an FMLA never waits on the last one into its group.

The form needs one depth of four bands in four consecutive registers, and the B
layout decides how they get there:

- **Packed B** (`gemv_packed`). A band's x4 load is four depths of one band, the
  wrong way round. The strided form of the load spreads them four registers
  apart, so four loads, one per band, leave each depth's four bands side by side.
  That K-loop is inline assembly: clang allocates the four tuples apart from the
  loads and copies all sixteen registers every step, which costs more than the
  FMLAs.
- **Row-major B, not pre-packed** (`gemv_rowb`; f16, bf16, f32). B is read in
  place, and one x4 load is already four adjacent bands at one depth. Loads go
  across up to four column groups before down the rows, because walking one group
  down a power-of-two row stride puts every load in the same L2 bank.

Both sum each band's four depth phases in the same order, so they agree bit for
bit. The kernels take A as `GemvRows`, which only `gemv_rows` can build from a
strided A (by gathering it), so a depth stride cannot reach a kernel that would
ignore it. The row count is a template argument; a runtime count spills.

Storing a pass reads its ZA groups, which waits for every FMLA still in flight into
them, and at small K that drain is as long as the K-loop. One or two rows use half
of ZA, so packed passes alternate between the halves and each stores the sums of the
pass before it, as the one-row Q4 kernel does with its K-blocks.

Small calls are ruled by what crosses between the core and the unit rather than
by the K-loop. Whether a store is plain, scaled or runs an op-graph is settled on
the core when the output is described, since comparing beta in streaming code
waits for the flags to come back, and a plain store never loads alpha and beta,
which the core has only just written.

Packed B runs at the DRAM roof once B is DRAM-sized. Where B is cache-resident one
row is bound by the rate the P-cluster's one SME unit loads B, which more threads
do not raise, and further rows share each load.

The Q4 GEMV reads B band-major: a band is 128 columns, and for each depth it
holds 64 bytes of nibbles, column c at nibble c. One LUTI4 (from a ZT0 table)
turns those 64 bytes into the band's four 32-column tiles at that depth, which
the lane-indexed FMLA multiplies by one A value taken from a 16-byte replicating
load (`LD1RQH`) — so A is never broadcast in memory, and the indexed form issues
at twice the tuple-by-tuple rate. Two depths of a band are one 128-byte line,
loaded as one x2 load: an SME half-line load costs as much as a full one. The
scale factors out of each K-block, so the block sums raw codes and, at the block
edge, `acc*scale` (+`min*sum(A)`) folds into totals. A vg1x4 group w lies in
ZA64 tile w%8, the unit one `ZERO` clears, which bounds what a pass can hold:

- **One f16 row.** Reading a ZA group waits for every FMLA into it to retire, so a
  fold right after a block's last FMLAs stalls the unit. The block sums are
  double-buffered instead: block b sums into set b%2 and folds one 8-depth step
  into block b+1. A pass is either 4 bands with one sum group each, or up to 3
  bands with even and odd depths in separate groups (folded with the same
  scale), because 3 FMLA chains do not cover the accumulate latency. Band
  counts that are a multiple of 4 run in passes of 4, the rest in balanced
  passes of up to 3.
- **Several rows, and one bf16 row.** Rows × bands ≤ 8 sum groups in tiles
  0-3, totals in tiles 4-7, the bands spread evenly over passes; the fold runs
  at the block edge, and a one-row pass of 4 bands or fewer splits depth parity
  as above.

Group indices are register arithmetic, never a table: a core-side load inside
streaming code stalls the unit. A column's bits depend on its pass's layout,
which matters wherever two paths must agree (§2.13). bf16 folds with a bf16 copy
of the scales, built once per weight set. Q4 keeps the GEMV to m ≤ 7, not 4,
because its MOPA path also pays the panel unpack.

A is usually written by the calling core just before the call, and the SME
unit's first read of each line the core stored waits on that core, one line at
a time inside the loop. The kernel loads all of A up front, four vectors per
load with no result used, so those waits overlap; the library's own producers of
SME inputs avoid them entirely (§2.14).

### 2.9 Q4 MOPA path: one shared unpack per B-block

Above the GEMV rows, Q4 unpacks each N-block of B once into a three-slot ring of
f16 (or bf16) panels and multiplies it with the dense `run_streaming`, so the
result is bit for bit eager dequant plus the dense GEMM. The unpack stays in the
streaming region and is all ZA work: LUTI4 turns a 64-byte load into one depth
of a band's four tiles, one FMLA adds `code*scale` onto ZA holding zero or the
min, and MOVA plus four stores write the depth into the four tiles' panels — 8
depths per `ZERO`.
bf16 must round once from f32, so there FMLAL widens `code*scale` exactly into
f32 ZA; its layout splits each row into even and odd columns, and BFCVTN
interleaves them back while rounding. The affine f16 form rounds
`scale*code + min` once, and the eager `dequant_q4_with` computes it exactly in
f64 to match. The unpack costs about one 32-row M-tile of MOPA issue per weight
tile, shared across all of M.

Scheduling lives in `csrc/panel_ring.h` (shared with §2.10). Build units and
GEMM items are two cursors that persistent workers pull from: a build unit is
ready once its slot's previous block is fully multiplied, a GEMM item once its
block is built, and a worker takes whichever is ready (building first while
fewer than two blocks lead the GEMM cursor). Nothing waits on one specific item,
because E-core items run 5–47× slower and any P worker parked behind one stalls
the call. GEMM items are M-chunk × N-subrange, at least 32 per block, so no
single item is long. Block 0's first item per M-chunk packs that chunk of A.

### 2.10 B not pre-packed

A call that does not pre-pack B (`matmul_f16`, `gemm_f32`, …) builds B inside
the parallel region rather than packing it all on the calling thread first. The
f16, bf16, widening and f32 drivers pick one of three schedules:

- **Per-worker columns** (`use_cols`: m ≤ 512, or m ≤ 4096 with ≥ 64 N-tiles and
  A ≤ 8 MB). The first units pack A by M-chunk; each item then takes a narrow
  N-chunk and multiplies it while it is in that worker's cache. At small m a B
  tile meets only a few M-chunks, so a shared panel would cost a cross-core
  (often cross-cluster) round trip per tile for nothing. Each item re-reads all
  of A and spans all of M, which is why a large A, or a narrow N that leaves a
  few long items for E-cores to straggle on, goes to the ring instead.
  - With row-major B and C the item does not pack: its first M-tile multiplies
    straight from B's rows (`run_direct`), so fetching B overlaps the MOPAs
    instead of preceding them on the same core. One load is one 128-byte line —
    two f16 tiles, one f32 super-tile, or (widening) rows 2p and 2p+1 zipped
    into the interleaved bands; a half-line load costs as much as a full one.
    When more M-tiles follow, that pass also writes the line out as packed tiles
    and the rest run the packed kernel on them, because re-walking B's rows per
    M-tile at a stride that is a multiple of 8 KB puts every load in one L2
    bank, and two ZA16 tiles leave no second column to interleave. f16/bf16 pack
    instead at a power-of-two stride from three M-tiles up; f32 and widening
    always go direct, and f32 prefetches B 16 rows ahead on the capturing pass.
  - Otherwise the item NEON-packs its N-chunk into a private panel first.
- **Panel ring** (the rest): §2.9's schedule with a plain copy in place of the
  unpack. f32 ring blocks are 4 MB rather than `run_packed`'s 12 MB, so three
  slots fit L2.
- **In-place GEMV** (m ≤ 4, row-major B; §2.8). Other B layouts pack
  per worker and run the packed GEMV.

Every route keeps each output's K-order identical to the pre-packed entry, and
the tests check them against it bit for bit, across transposed, strided and
column-major layouts.

---

### 2.11 Keeping the SME unit awake

A P-cluster's SME unit idles within a few hundred nanoseconds of its last
streaming instruction and the next call pays about a microsecond to wake it, so
a loop of short GEMVs alternating with NEON layernorm, attention and activations
pays it on every call. While an `SmeWarm` guard is alive, a helper thread at
user-interactive QoS issues short bursts of streaming vector FMLAs back to back
(`csrc/sme_warm.cc`, `src/warm.rs`). The bursts leave ZA alone, which is what
lets them run beside a call: a call sharing the unit with vector work loses
nothing measurable, but sharing it with ZA work halves a one-row Q4 GEMV. So the
helper never tracks calls in flight; an entry point only sets an activity flag
(a relaxed load and, when clear, a store), since any read-modify-write on a line
the helper polls adds ~0.1 µs to the call. With no call for a few milliseconds
the helper sleeps. macOS has no affinity control, so on a chip with several
P-clusters it helps only when the scheduler shares the caller's cluster.

### 2.12 Spinning workers for short NEON passes

One layer's KV attention over a short cache is a few microseconds on one core,
about what `dispatch_apply` charges to wake its workers. While a `HotPool` is
alive (`src/pool.rs`), its workers spin, each on its own 128-byte mailbox, and a
call posts one job to as many of them as it has items to spare, then claims
items itself. The job lives on the caller's stack: the caller returns only once
every engaged worker has counted itself in the job's `finished` counter, which
sits beside the item cursor so the caller waits on one cache line rather than
missing on each worker's mailbox. A worker counts a job as pending whenever its
posted sequence is ahead of its done one, so a job posted before the worker
started is still taken. Shutdown takes the pool's
in-use flag before stopping the workers, so a job is never posted to one that is
leaving. KV attention splits by KV-head group from 64 cached keys, bit for bit
the one-thread result. Idle workers back off to sleeping after a few
milliseconds. The atomics the workers poll (`LIVE`, each mailbox) sit on cache
lines of their own, apart from those a call writes (`IN_USE`, `SEQ`, `JOB`): a
read-modify-write on a line other cores are spinning on waits for each of them
to give it up. A job can also run *alongside* the caller (`pool::alongside`):
posted to the workers only, while the caller does SME work, the caller draining
whatever is still unclaimed when it gets there (a worker may be asleep).

A pool also holds an `SmeWarm` (§2.11): the loops it serves are the ones whose
SME calls follow NEON work. `HotPool::new` starts one worker per P-core left
after the calling thread and that helper (`hw.perflevel0.physicalcpu`, two on a
4-P-core M5); a worker beyond that would share a core with one of them.

### 2.13 Chained GEMVs: `Mlp` and `SelfAttention`

In a transformer block the SME unit idles while NEON runs the activation
between the MLP's two GEMVs, and the attention between the attention block's
two. For one row with 4-bit weights and a `HotPool` alive, `Mlp` and
`SelfAttention` run that NEON work on pool workers beside the GEMVs instead. The
first GEMV publishes an output counter (`done`) after each pass; the workers
take its outputs as they appear, and the second GEMV, started as soon as the
first returns, waits before each K-block until the workers' counter (`ready`)
covers it (`q4_chain` in `csrc/gemm_f16f16_q4.h`, `src/mlp.rs`,
`src/self_attention.rs`).

- Core-side atomics stall streaming code (on M5 a release store ~60 ns while
  the unit's stores drain, a load ~20 ns), so a pass's columns are published one
  K-block into the next pass, the last pass after the streaming code returns,
  and `ready` is read again only past the depths it last covered. The in-kernel
  publish is a store barrier and a plain store (~40 ns): a consumer needs only
  the pass's stores ordered before it, not the earlier loads a release also
  orders.
- `SelfAttention` keeps its `qkv` projection with outputs grouped by KV head
  (each group's queries, key and value adjacent: an exact column permutation of
  the 4-bit weights, made once), so the first pass already holds whole groups. A
  worker appends its group's key and value to the cache row and attends for it;
  `ready` advances over the leading run of finished groups.
- Results are the same bits with or without a pool. Both paths run the grouped
  projection, and a chain is used only where the plain call would also be one
  call on the calling thread (`gemm_sme_f16f16_q4_single`), so every column
  falls in the same pass either way (§2.8). Larger shapes spread over the cores
  unchained, which is faster for them anyway.
- The activation writes its output to a separate buffer, not back over its
  input (§2.14).

### 2.14 Feeding SME from the cores

The SME unit's first read of a cache line a core has just stored waits on that
core: ~20-30 ns a line, one after another inside a kernel's loop, on M5 0.15 µs
over a 384-wide activation vector and 0.4 µs over 1536. Cleaning the line out
(`DC CVAC`/`CIVAC`) or a prefetch hint does not help. A store that bypasses the
core's cache does: everything the library writes for an SME kernel to read next
— the f32→f16 conversion at a `Linear`'s input, the norms' f16 output, the
activation and GLU passes — is stored with `STNP` (`na_stnp16` in
`csrc/neon_act.h`). That works only for lines the writing core has not just read,
so those passes write out of place. Kernels whose input may come from user code
load all of it up front (`sme_touch` in `csrc/sme_tile.h`), so the waits overlap.

### 2.15 2-bit and 1-bit weights: LUTI into SDOT

`Q2Weights` holds a 2-bit code per weight and four int8 values the codes stand
for (ternary by default); `Q1Weights` holds a sign bit per weight (llama.cpp's
`Q1_0`). Both keep an f16 scale per (column, K-block), and one kernel
(`csrc/gemm_q2.cc`) runs both, computing with int8 products rather than f16
ones, because the expansion is cheap enough to let them pay:

- **Why int8.** A lane-indexed int8 SDOT vg1x4 is 256 multiply-adds, twice the
  f16 FMLA lane's 128, at the same issue rate. Feeding it 4-bit codes takes two
  LUTI4 x2 .B per SDOT, which costs more than SDOT saves, so Q4 stays f16. One
  LUTI2 x4 .B turns a whole 64-byte register of 2-bit codes into the 256 bytes
  one SDOT takes, so a one-row 2-bit GEMV runs at about twice the Q4 GEMV's rate
  with the weights in L2, and reads half its bytes from DRAM. At one bit, a
  4-bit index is one column's four signs, and LUTI4 x4 .S looks up 32-bit
  entries of four ±1 bytes: one LUTI4 per SDOT again, from half the bytes.
  (Ternary codes cannot go below two bits here: four trits have 81 states, and
  no M5 LUT takes more than a 4-bit index.)
- **Layout.** A band is 64 columns, and for each quad of depths it holds the
  columns' codes: 64 bytes at two bits, byte c holding column c's four codes;
  32 bytes at one bit, nibble c holding its four signs. The expansion's vector
  v is then columns 16v..16v+15 four depths each, SDOT's first operand as it
  stands, and the lane-indexed SDOT takes four depths of A from a 16-byte
  replicating load. LUTI reads ZT0's 32-bit entries, the low byte at 8-bit
  results: the codebook in entries 0-3, or the sixteen sign patterns. k pads to
  16 depths, with zero activations past k. Each block's 64 f16 scales are stored
  interleaved so FCVT (even halves) and FCVTLT (odd) widen them into four f32
  vectors in column order.
- **Activations.** Before the kernel, NEON quantizes each row of A per K-block,
  `s = amax/127` and `q = round_even(a * 127/amax)`, so every block sum is an
  exact int32.
- **Folds.** At each block edge the sum folds into an f32 total as
  `total + f32(sum) * (scale * s)`, one fused FMLA into an f32 ZA group, block
  by block in K order. Block sums are double-buffered as on the Q4 GEMV (§2.8)
  and read with SME2p1's MOVAZ, which zeroes them as it reads, so no tile-mask
  `ZERO` constrains where groups go. A pass of R rows and B bands with C sum
  chains per (row, band) uses R·B·(2C+1) of the 16 vg1x4 groups: one row runs 3
  bands with alternate quads in two chains, more rows fewer bands, up to 5 rows.
  Larger m runs as balanced groups of at most 5 rows, each a GEMV of its own,
  so int8 results never depend on m; the MOPA path below is a separate opt-in.
  A fold costs about a quarter of a 128-deep block's SDOT time, which is why
  small blocks run slower.
- **Streaming.** A one-row call is bound by reading its weights, and on M5 the
  P-cluster as a whole reads DRAM at ~83 GB/s, one core's SME unit at ~62 on
  its own. Each step therefore issues a `PRFB` for the same depths of the next
  pass's bands, one pass (48 KB of a 2048-deep 1-bit matrix) ahead, and the
  fold does the same for the next pass's scales; that takes the unit to the
  cluster's limit. One row group runs on the calling thread: a second core
  issuing to the same unit adds nothing, and dispatching costs more than it
  gains. Having pool workers read the weights instead, the current matrix's or
  the next one's, measured slower in every arrangement tried: the call then
  waits on them. The E-cluster's DRAM link is separate (~100 GB/s), but its SME
  unit runs this kernel at ~15 GB/s, too little to pay for splitting a call.
- **Bits.** With integer sums and a fixed fold order an output depends only on
  its own column, not on m, the passes, or how a call splits over cores, and
  `src/kernels/lowbit/matmul.rs` computes the same bits in Rust: the fallback,
  and the unit tests' oracle.
- **MOPA path.** `matmul_q{1,2}_mopa` (and `Linear::lowbit_mopa`, from
  `Linear::LOWBIT_MOPA_ROWS` rows) trade int8 activations for the f16 MOPA
  rate, twice the GEMV's at prompt-sized m (`csrc/gemm_f16f16_lowbit.h`). Each
  N-block unpacks into f16 panels in the §2.9 ring and the dense kernel
  multiplies them, so the result is the eager dequant plus the dense GEMM bit
  for bit. A 1-bit weight is its scale, sign flipped for a clear bit (exact):
  per quad each column's nibble becomes the high byte of a u16 TBL index whose
  low byte, 0xff, reads as 0, so one TBL per 8 columns and depth gives the f16
  sign bit to XOR onto −scale. A 2-bit weight is one f16 multiply of its
  codebook value (TBLs of its low and high bytes) by its scale, rounded once.
  The unpack is NEON rather than ZA work as Q4's is: the GEMM keeps the SME
  unit busy, the cores are free, and `STNP` stores keep the panels' lines out
  of their caches (§2.14). The panels carry 16 times a 1-bit code's bytes, so
  at small m the path is bound by writing and reading them, and its cost steps
  with the 32-row tile: on Bonsai's projections it ties the GEMV at 32 rows
  and wins from about 54, hence a threshold of 64. It is opt-in because the f16
  accumulator's error grows with k: with random weights and activations about
  0.65% of the output's RMS at k = 2048 and 1.1% at 6144, against 0.4% from
  int8 activations. Chunks of K chained through C would bound it, but each
  chunk is another pass over the ring: 1024-deep chunks cost 20-45% of the
  rate for 0.47%.

## 3. Translation units and feature gating

There are no stable Rust SME intrinsics — `core::arch` does not expose
`svmopa_za16_m` and inline asm for the full streaming ABI is impractical — so
all kernels are C++26, compiled by `build.rs` with `cc` against `arm_sme.h` on
Apple aarch64 and skipped elsewhere. They build without exceptions or RTTI and
use only the header-only parts of the standard library (`std::atomic` for the
cross-thread counters), so nothing links libc++. Every function Rust calls is
declared once, `extern "C"`, in `csrc/sme_gemm_api.h`, which each TU includes
first; the Rust `extern` blocks (`src/ffi.rs`, `src/probe.rs`, `src/warm.rs`)
mirror it.

`tools/asm_gate.sh` compiles two copies of `csrc/` with `build.rs`'s flags and
diffs the disassembly per function. A refactor that leaves a function's
instructions unchanged leaves its speed unchanged; the functions that differ are
the ones to benchmark.

The kernels share their building blocks through `csrc/sme_tile.h`: a MOPA atom
per element and accumulator type (`Mopa<T, Acc>` fixes the lanes per vector, the
ZA tile size and the K values each MOPA folds), the 2×2 super-tile K-loop with
its live-band variants, the super-tile pair for a C with one N-band (§2.3),
walkers over a super-tile's ZA rows and columns, and the
per-thread A-pack scratch (`apack_scratch<T>`). ZA
tile numbers travel as template arguments, which are constants by the time an
instruction needs one (§1), and every helper and per-slice lambda is
force-inlined, so a kernel built from them is still one streaming function with
no call while ZA is live.

The gating scheme keeps the M4 floor while shipping M5-only instructions in the
same binary:

- **Base `FEAT_SME` TUs (M4+).** `gemm_widen.cc` (f16 and bf16 into f32),
  `gemm_i8i32.cc`, `gemm_f32.cc`, `attention.cc`, `sme_probe.cc` and
  `sme_runtime_shims.cc` compile together with
  `-mcpu=apple-m4 -ffp-contract=fast -O3` into `sme_gemm_base`, using only
  instructions present on every M4.
- **M5 extension TUs.** Each M5-only kernel is its own TU with its target
  feature layered on the same base flags, linked as its own static lib:
  `gemm_f16f16.cc` → `+sme-f16f16`; `gemm_b16b16.cc` → `+sme-b16b16 +sve-b16b16`
  (the SVE feature covers `svmul_bf16`/`svmla_bf16` in the bf16 epilogue);
  `gemm_f64.cc` → `+sme-f64f64`; `gemm_i16i64.cc` → `+sme-i16i64`; `gemm_q2.cc` →
  `+sme2p1` (MOVAZ; LUTI2 is base SME2). Each is called
  only behind a runtime probe, so compiling it with newer features does not
  raise the binary's floor — an M4 never enters those symbols.

`build.rs` also links `clang_rt.osx` from `clang --print-runtime-dir`, since
streaming functions call `__arm_tpidr2_{save,restore}` from compiler-rt.

### 3.1 Fragment headers

Several kernels are split across `.h` fragments `#include`d into the TU that
owns them:

| TU               | fragments                                   |
| ---------------- | ------------------------------------------- |
| `epilogue.h`     | `epilogue_{scalar,f16,f32,f64,tile}.h`      |
| `gemm_f16f16.cc` | `gemm_f16f16_q4.h`, `gemm_f16f16_lowbit.h`  |
| `gemm_b16b16.cc` | `gemm_b16b16_q4.h`                          |
| `attention.cc`   | `attention_kv_sme.h`                        |

The split is for navigability, not compilation. Each fragment closes over its
parent's `static` kernels and typedefs, so it cannot be its own TU without
exporting all of that, and each is included at exactly the point its code would
otherwise occupy, leaving the preprocessed TU and the generated code unchanged.
`csrc/pack.h`, `csrc/panel_ring.h`, `csrc/sme_tile.h`, `csrc/gemv.h`,
`csrc/neon_act.h`, `csrc/gemm_half.h`, `csrc/gemm_float.h` and `csrc/gemm_int.h`
are the exceptions: genuinely shared headers, the first (the §2.6 packer) included
by every MOPA driver, the second (the §2.9/§2.10 scheduler) by the f16, bf16,
widening and f32 drivers, the third (§3) by the kernels built from it, the next two
(the §2.8 GEMV, the §2.5 activation pass) by every driver that takes an epilogue or
an integer output. The last three are kernel templates over the
element type, instantiated by each TU under its own target
features: `gemm_half.h` holds the whole native 16-bit GEMM -- packing, MOPA and
batched kernels and their drivers -- for f16 and bf16
(`gemm_f16f16.cc`, `gemm_b16b16.cc`, whose 4-bit fragments build on it),
`gemm_float.h` the f32/f64 packed, small, batched and row-reduction kernels
(`gemm_f32.cc`, `gemm_f64.cc`), `gemm_int.h` the i8/i16 packed and batched
kernels and their dequant store (`gemm_i8i32.cc`, `gemm_i16i64.cc`). An integer
kernel is instantiated per output type, raw accumulator or dequantized f32, so
no call can pair a buffer with the wrong store. Every fragment needs an entry in
`build.rs`'s `CSRC` list for rerun tracking, since `cc` never sees it.

### 3.2 The runtime probe

`src/probe.rs` and `csrc/sme_probe.cc` detect capabilities via `sysctlbyname` on
the `hw.optional.arm.FEAT_SME*` flags, cached once in a `OnceLock`. `Caps` holds
one bool per group: `sme` (base, M4+), and `sme_f16f16`, `sme_b16b16`,
`sme_i16i64`, `sme_f64f64`, `sme2p1` (M5+). On non-Apple targets every flag is false and
everything falls back to the scalar reference. Per-dtype entry points consult
the matching flag before dispatching to an M5 kernel. The same probe reads the
P-core count (`hw.perflevel0.physicalcpu`) that sizes a `HotPool` (§2.12).

---

## 4. Rust module layout

`lib.rs` is a thin re-export root: crate docs and `pub use`.

- **`element.rs`** — `Accum` (F32 = widening MOPA, M4+; F16 / Bf16 = native
  16-bit accumulate on M5 `FEAT_SME_F16F16` / `FEAT_SME_B16B16`), the sealed
  `Element` trait and its dtype impls, and the reusable `Packed<T>` weight
  panel.
- **`epilogue/`** — the fused-epilogue builder API. `mod.rs` holds the shared
  `EpOp` opcodes, the `#[repr(C)]` `EpNode` mirroring the C struct, the
  `EP_ACT_*` activation table and the scalar f32/f64 activation evaluators.
  `graph.rs` is the element-typed `Epilogue<T>`; `dequant.rs` the i8/i16
  `Dequant`, whose operands are all f32 (the post-dequant domain).
- **`exec/`** — execution glue, one concern per file. `builder.rs`: the
  `Gemm<T, L>` builder and `RowReduce`. The output layout `L` (`RowMajor`,
  `ColMajor`) is a type, so the row reductions, which need whole contiguous
  rows, exist only on a row-major builder. `packed.rs`: the f32/f64 fused
  packed-epilogue paths and `softmax_gemm_f32`/`softmax_rows`. `scalar.rs`: node
  resolution (`resolve_nodes`) and the scalar evaluators (`ep_apply_cell`,
  `apply_ep_scalar`, f64 analogs). `guard.rs`: `sme_worth_it` and the pre-FFI
  footprint checks (`check_strided`, `checked_dims`). `unpack.rs`: the
  SME-packed-B unpackers for the OOM fallback. `macros.rs`: the
  `batched_ep_impl!`/`packed_ep_impl!` macros generating the 16-bit
  batched/packed paths, where f16 and bf16 differ only in symbol, caps and
  fallback. `mod.rs`: the `PackedEpilogue`/`MapElem` dispatch traits.
- **`ffi.rs`** — the `unsafe extern "C"` declarations for every `gemm_sme_*`
  kernel and the `#[repr(C)]` descriptor mirrors (`EpDesc16`, `EpDescF32`,
  `EpDescF64`). Apple aarch64 only.
- **`kernels/`** — public per-dtype entry points: `f16.rs`, `bf16.rs`, `f32.rs`,
  `f64.rs`, `int/` (`i8.rs`, `i16.rs`), `q4/` (`weights.rs` builds and
  dequantizes `Q4Weights`, `matmul.rs` the GEMM entry points) and `lowbit/`
  (`q2.rs` and `q1.rs` pack and quantize `Q2Weights` / `Q1Weights`, `matmul.rs`
  the entry points and the bit-exact reference, §2.15). Each wires the
  worth-it check, the FFI call and the scalar fallback. `attention.rs` and
  `attention_half.rs` hold the flash-attention drivers, `kv_attention.rs` the
  KV-cache attention (§2.7).
- **`warm.rs`** — `SmeWarm`, the per-call activity flag (§2.11), and the
  `SME_GEMM_TRACE` per-call report, which hangs off the same per-call hook.
- **`pool.rs`** — `HotPool`, the spinning workers for short NEON passes, and
  jobs that run alongside the caller (§2.12).
- **`mlp.rs`, `self_attention.rs`** — `Mlp` and `SelfAttention`, transformer
  blocks that chain their GEMVs with the NEON work between them (§2.13).
- **`block.rs`** — `Block`, the pre-norm layer: each half normalizes the f32
  residual stream into thread-local f16 scratch, as the next matmul takes it,
  and adds `SelfAttention` or `Mlp` back in. It holds no state of its own
  beyond the parts, so a layer of another shape is the same parts in another
  order.
- **`convert.rs`** — f16↔f32 slice conversion at a model's edges, NEON (the
  `half` crate converts one value per inline-asm `FCVT`).
- **`linear.rs`, `layout.rs`, `nn.rs`** — the model-level layer over the
  kernels. `Linear` holds a layer's weights (Q4 with a lazily built f16 panel,
  2-bit, 1-bit, or f16) and an optional bias, and routes each call by row
  count: the Q4 GEMV below 8 rows, where reading the weights is the cost, and
  the dense f16 GEMM on the panel from 8, where the Q4 MOPA path would unpack
  every block again per call (the two agree bit for bit). 2-bit and 1-bit
  weights run their int8 GEMM at every row count, or with `lowbit_mopa` the
  f16 MOPA path from 64 rows (§2.15). Its bias goes in front of
  any caller epilogue, where it folds into the accumulator; with `rms_norm_input` a per-row
  `1/rms(x)` goes in front of that (the norm's weight is folded into W by
  `WeightLayout::scale_inputs`). `GatedLinear` stores gate and up interleaved in
  whole 32-column tiles of one `Linear`, so each column quantizes and
  accumulates exactly as it would alone, then runs the gated activation as a
  NEON pass (`csrc/neon_ops.cc`, with `neon_act.h`'s activations). `ModelFloat`
  lets the helpers take f32 or f16 and convert at their edges in thread-local
  scratch. `WeightLayout` / `prepack` accept weights as checkpoints store them;
  `Q4Weights::quantize` lives with the Q4 kernels (`q4/quantize.rs`). `KvCache`
  (in `kernels/kv_attention.rs`) wraps the KV-cache attention. `nn`'s norms run
  a row in NEON on the calling thread: one row is too little work to thread or
  to stream. `nn::Norm` is the layer form, holding weight, bias and eps.
- **`reference.rs`** — the portable scalar GEMM oracle (§6).
- **`probe.rs`** — runtime capability detection and the P-core count (§3.2).
- **`burn.rs`, `candle.rs`** — optional framework adapters, feature-gated.

---

## 5. The fused-epilogue op-graph

A GEMM epilogue (`C = act(beta*(A@B) + bias) ...`) is expressed at runtime as an
ordered op-graph, the runtime analog of a CUTLASS EVT. Rather than a separate
pass over C, the graph is applied in-register at the ZA→C store, between the ZA
read and the store.

### EpNode encoding

```c
typedef struct {
    uint32_t op;      // enum ep_op: which operation
    uint32_t aux;     // activation kind for EP_OP_ACT, else unused
    float    scalar;  // f32 operand for *_SCALAR ops (and leaky/elu alpha)
    const void *ptr;  // operand base for ROW/COL/TENSOR ops
    size_t   ld;      // row stride (elements) for TENSOR ops
} EpNode;
```

`Epilogue` and `Dequant` hold a `Vec<EpNode>`; the FFI descriptor
(`EpDesc16`/`EpDescF32`/`EpDescF64` ↔ `ep_desc16`/`ep_desc_f32`/`ep_desc_f64`)
is `{ n_nodes, nodes* }`. The Rust and C `EpNode` layouts must match exactly.

### Op kinds

- **Elementwise binary** × {SCALAR, ROW (per-M, length m), COL (per-N, length
  n), TENSOR (full m×n at stride `ld`)} for ADD, MUL, SUB, DIV, MAX, MIN.
- **`EP_OP_ACT`** — an activation selected by `aux` (`enum ep_act`): ReLU, GELU,
  SiLU, tanh, sigmoid; the Group-A exact ops (leaky-relu, relu6, hard-sigmoid,
  hard-swish, abs, neg, square, sign, sqrt, softsign, recip, rsqrt); and the
  Group-B transcendentals (exp, log, elu, selu, softplus, mish, exact GELU via
  erf).

### Builder lowering

Each builder method pushes one node (`push_scalar`, `push_vec`, `push_act`) in
call order, and the running value is mutated in that order at the store. Two
exceptions:

- The five named activation shortcuts (`.relu`, `.gelu`, `.silu`, `.tanh`,
  `.sigmoid`) set a trailing `act: Option<u32>` instead of pushing an in-order
  node, so they always apply last, CUTLASS-style and independent of the
  additive/scaling ops. Every other activation (`.leaky_relu`, `.exp`, …) pushes
  an in-order `EP_OP_ACT`. `resolve_nodes` appends the trailing `act` as a final
  node when building the FFI array, and resolves `ld == 0` on TENSOR ops to `n`.
- bf16 evaluates its graph in f32: accumulator and operands upcast, the graph
  runs in f32, and the result rounds back to bf16. bf16 therefore has the same
  op set as f16 and f32, with no divide or transcendental restriction.

### Node-major register-resident store

The store is node-major: it reads a block of 4 slices of the live ZA tile
(rows for row-major C, columns for col-major C) into Z registers and dispatches
each node once per block across all of them, hoisting invariant operands (the
vector that runs along the slices, scalars, activation constants) out of the
per-slice loop with no memory bounce. Interpreting the graph per output slice
instead — an out-of-line node loop with jump-table dispatch and operands
reloaded each slice — would cost ~500K dispatches for a 4096² output, and each
of those calls, made with ZA live, sets up a lazy save. The transcendental
activations sit in a `noinline` helper per dtype; relu, the bf16 widen and round,
and every other common node stay inline. A fused epilogue costs a few
percent over the bare GEMM when compute-bound and up to about a third at the
shallowest store-bound K, in either output layout.

The store is one template over the stored element type and the slice
orientation (`csrc/epilogue_tile.h`); `EpRow<E>` says how a slice computes. f16
holds a slice as one vector, f32 and f64 as the lo/hi halves that come from two
ZA tiles, and bf16 widens its 32 lanes into two f32 halves, runs the graph in
f32 and rounds once at the store. The integer kernels' dequant store is the same
one: its slice reader converts and scales, and 16 columns are one vector
(`EpRowF32One`). A row has the COL operand as its vector and
ROW as a per-slice scalar; a column swaps them. Each kernel hands the store a
slice reader: a ZA row or column, with the tile numbers as template arguments,
or a GEMV row already in registers.

Every vector op on a slice costs a measurable share of a shallow-K GEMM, so the
store does no op it can avoid. beta is 1 in nearly every call, and each kernel
compiles its loop nest both with the `beta * acc` multiply and without it,
choosing per call (`Scale`): testing beta inside the store instead perturbs its
register allocation. The operand fixed per slice (ROW for a row, COL for a
column) is a broadcast load (`EpRow::splat`); bf16 broadcasts its bits and
widens in vector registers, where widening the scalar would take a core register
and a move into the streaming unit on every slice.

A TENSOR operand read down a column is a gather, which streaming SVE lacks, so
the column store takes an `EpColGraph`, which only `EpColGraph::of` makes and
only for a graph with no TENSOR node; col-major C with a TENSOR graph takes the
scalar path. In the f32 and f64 kernels, col-major C with an `EpColGraph` runs
its own instantiation of the tile loops (`QuadC::ColsEp`): inlined beside the
other stores, the column store's register pressure spills their per-tile state.

### Bias-init MOPA fold

The fastest epilogue is none: a pure overwrite `C = A@B` stores ZA→C in one
`st1h {zaNv}` per slice, with no read, scale or store, which dominates at small
K. Any fused epilogue forces the accumulator into registers and loses that.

A leading per-column bias — a single `ADD_COL` node with `beta == 1` and
`!read_dst` — is therefore folded into the ZA accumulator before the K-loop via
a rank-1 FMOPA (`ones[r] * bias[c]`) and dropped from the store-time graph. With
the only node folded away the store reverts to the single-instruction fast path,
making a bias-only epilogue essentially free. The fold adds bias in the element
domain (bias first, then accumulate), a rounding-order change that stays inside
the √K tolerance. It is restricted to the bias-only case: folding a bias
followed by an activation perturbs the layout-sensitive store codegen and
regresses the relu store, so bias+activation keeps the in-store add.

---

## 6. Correctness

- **Scalar oracle (`reference.rs`).** A portable triple-loop GEMM per dtype,
  accumulating in a wider type — f32 for the 16-bit floats, f64 for f32 and f64,
  i32/i64 for the ints — so it bounds the SME kernels' accuracy from above. It
  is both the non-Apple fallback and the test oracle. The int oracles use
  wrapping adds to match SMOPA's modular accumulation, so a debug build does not
  panic where the SME path wraps silently. The fused-epilogue fallback pairs it
  with the scalar op-graph evaluators in `exec/scalar.rs`.
- **Pre-FFI footprint validation.** The strided `gemm_*` entry points assert
  each slice covers its `(rows-1)*row_stride + (cols-1)*col_stride + 1`
  footprint with checked arithmetic before raw pointers cross to C, which honors
  strides literally and cannot bounds-check. This is what makes those `unsafe`
  FFI calls sound from safe Rust (`exec::check_strided`, tested in
  `tests/validation.rs`). The `EpNode` FFI layout is pinned with const asserts
  on both sides.
- **SIMD vs scalar divergence**, all bounded and within the √K tolerance. `log`
  and `exp` are specified at the boundaries (`log(0) = -inf`, `log(x<0) = NaN`,
  `exp` overflow `= +inf`) and both paths honor them. Two deliberate tradeoffs
  differ: the transcendental activations are vector polynomials against the
  scalar path's libm, equal to a few ULP of the type they compute in (gelu and silu
  lose more in their vanishing negative tails, in proportion to the exponent; the
  16-bit passes stop at ~1e-4 relative, below what those types hold); splat-DIV (scalar, ROW-splat or COL-splat divisor) is
  a multiply-by-reciprocal in SIMD, ~1 ULP off true division even on finite
  normals, while vector-operand DIV uses `svdiv` and matches exactly, with the
  reciprocal guarded so a divisor too small to invert falls back to a real
  divide. MAX/MIN/ReLU are maxNum/minNum on every path.
- **OOM and non-Apple fallback contract.** Every `gemm_sme_*` entry point
  returns `int`: `rc == 0` means it ran and wrote C, and `rc != 0` means an
  allocation failed and C was left untouched, so the caller falls back to the
  reference GEMM after unpacking any SME-packed B (`unpack_b16_sme`,
  `unpack_b_i8_sme`). On non-Apple targets the FFI is not compiled and the
  reference path is unconditional. The pure-store fast path is preserved by
  passing a NULL epilogue descriptor when there is no epilogue work.

### Test suites

| suite                  | count | covers                                                        |
| ---------------------- | ----- | ------------------------------------------------------------- |
| `tests/correctness/`   | 147   | dtypes, shapes, layouts, packed/batched, epilogue graphs      |
| doctests               | 22    | the documented API examples                                   |
| `tests/validation.rs`  | 19    | pre-FFI footprint asserts and panic contracts                 |
| `tests/proptest.rs`    | 17    | randomized shapes/strides/operands against the oracle         |
| unit tests             | 18    | in-module invariants; the 2-bit kernel against its reference |
| `tests/guard_page.rs`  | 14    | reads past the declared footprint fault on a `PROT_NONE` page |
| `tests/concurrency.rs` | 4     | one GEMM from many threads, bit-identical, across branches    |

241 total. `tests/correctness/main.rs` holds the shared oracles and shape
tables: `SIZES`, and `TAIL_SIZES` for shapes that clear the flop floor and have
ragged M/N/K tails, where tail-predicate handling is exercised.
`PROPTEST_CASES=N` widens the random sweep for a soak run.

The suite should run in debug as well as release: debug enables the flash
scratch poison (§2.7) and Rust's overflow checks, neither live in release.
`SME_GEMM_C_ASAN=1` additionally builds the kernels under AddressSanitizer.

---

## 7. Benchmarking

Throughput on this machine is sensitive to several things unrelated to the code
under test, so the harnesses are built to control for them.

- **Variants belong in one binary, alternated between timed rounds.** Separate
  builds differ in binary layout as well as thermal state, which on small shapes
  moves results 10–25% on its own. `best_interleaved` in
  `examples/epilogue_bench.rs` and each `examples/vs_*.rs` is the pattern.
- **A sweep should include shapes the change cannot affect.** If those controls
  do not read 1.00×, the harness is measuring something other than the change.
- **Sustained load leaves the machine 5–10% low**, so a headline number follows
  a cooldown. Clock ramp costs the first variant measured ~25%, so a warmup pass
  precedes the first timed round.
- **Below `SME_MIN_FLOPS` the comparison path is the scalar reference**, so a
  ratio measured there reflects the floor rather than the change.
- **A perturbation that does not fail the tests** can mean the code is dead or
  the probe shape falls below a gate, rather than that the change is safe.
- **Probe a change with the shape it dominates.** A pack change shows up only
  where the packed operand is most of the traffic: the A pack with `m ≫ n`, the
  B pack with `n ≫ m`. A square shape reads 1.00× for a fix worth more
  elsewhere.
- **Confirm microbenchmarks in the library, under load.** A one-core,
  L2-resident kernel can rank layouts in the opposite order to the full machine
  reading DRAM.

Throughput lives in `examples/bench.rs` (per dtype), `epilogue_bench.rs` (fusion
overhead), `batched_bench.rs`, `q4_bench.rs`, `q2_bench.rs`, `attention.rs`,
`roofline.rs` and `dequant_bench.rs`. Cross-backend comparisons are
`vs_accelerate`, `vs_ort`, `vs_candle` and `vs_burn`, the last three behind
their feature flags.

---

## 8. Where to look

- **Add a dtype:** an `Element`/`PackedEpilogue`/`MapElem` impl in
  `src/element.rs` and `src/exec/mod.rs`; a reference GEMM in
  `src/reference.rs`; the kernel TU in `csrc/` wired into `build.rs` (base TU
  for an M4 instruction, `feat_tu` for an M5 one); the `extern "C"` decls in
  `csrc/sme_gemm_api.h` and `src/ffi.rs`; the probe flag in `src/probe.rs`; and the entry points in a
  `src/kernels/` module re-exported from `src/lib.rs`.
- **Add an epilogue op:** the opcode in `enum ep_op` (`csrc/epilogue.h`) and the
  mirrored `EpOp` (`src/epilogue/mod.rs`) at the same numeric value; the
  implementation in the one `ep_block` switch in `csrc/epilogue_tile.h`; a
  builder method on `Epilogue`/`Dequant` and the forwarding method on `Gemm`
  (`src/exec/builder.rs`); and the scalar evaluators (`ep_apply_cell`,
  `ep_apply_cell_f64`, `dq_apply_cell` in `src/exec/scalar.rs`, and
  `ep_apply_nodes_scalar_*` in `csrc/epilogue.h`) so the fallback matches. For
  an activation, extend `enum ep_act`, the `EP_ACT_*` constants, the vector
  `ep_act_call_{f16,f32,f64}` and the scalar `ep_act_scalar*`.
- **A perf change:** the hot loop is the streaming body each kernel's
  `run_streaming` dispatches to (`streaming_tiles` in `csrc/gemm_half.h`,
  `gemm_float.h` and `gemm_widen.cc`; `run_streaming` itself in `gemm_int.h`) —
  start with `gemm_half.h` and read the comment above its `streaming_tiles`
  first. The
  monolithic structure and the node-major store are both load-bearing;
  splitting either costs throughput. Measure per §7.
