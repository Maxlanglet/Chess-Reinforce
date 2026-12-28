# Phase S4: Dataset storage and batch loader

**Files:** `src/chess_reinforce/supervised/shard_writer.py`, `src/chess_reinforce/supervised/dataset.py`, `scripts/build_dataset.py`, `src/chess_reinforce/supervised/config.py` (`shard_size`), `src/chess_reinforce/training/replay_buffer.py` (`BatchSource`)
**Tests:** `tests/unit/test_shard_writer.py`, `tests/unit/test_dataset.py`

## Problem

S3 turns a month of games into 27 million training records, but as a stream: one Python object at a time, 13 minutes per month, nothing kept. Training needs the opposite: any record, in random order, millions of times.

The self-play `ReplayBuffer` keeps `Sample` objects in a list, about 5 KB each (20 float32 planes of 8 × 8 plus Python overhead). A month would need about 135 GB of RAM; the machine has 30. S4 writes the records once to disk in a compact format, and reads random batches from it fast enough that the GPU never waits, with the same `sample_batch(batch_size, rng) -> Batch` interface as `ReplayBuffer`, so `Learner.train_step` is unchanged.

## Theory

### What one record holds

S3's decisions changed the format the roadmap planned:

- **The policy label is not always one move.** About 10% of the training records are merged openings, with move counts over several moves.
- **z is not always −1, 0 or +1.** A merged record's z is the mean result, for example −0.5.
- **Every record has a weight** (√n for a position seen in n games), which S4 must keep and turn into a sampling probability.

### Columnar storage: one file per field

A shard is a directory with one `.npy` file per field instead of one file of rows:

```
data/shards/2018-06/
├── manifest.json
├── train/shard_0000/ ... shard_0026/
│   ├── planes.npy          (N, 152)  uint8    packbits of the 19 binary planes
│   ├── halfmove.npy        (N,)      uint8    plane 17 × 100: the half-move clock, 0 to 100
│   ├── legal_offsets.npy   (N+1,)    int64
│   ├── legal.npy           (L,)      int16    sorted policy slots of every record, concatenated
│   ├── policy_offsets.npy  (N+1,)    int64
│   ├── policy_moves.npy    (P,)      int16    the moves played (count > 0)
│   ├── policy_counts.npy   (P,)      uint32   how often each was played
│   ├── z.npy               (N,)      float32
│   └── weight.npy          (N,)      float32
├── val/shard_0000/
└── test/shard_0000/
```

Each file has a single dtype, so it can be memory-mapped as it is; and S6 can add an `engine_value.npy` to every shard without rebuilding anything.

**Planes.** 19 of the 20 planes are 0 or 1: as bits, 19 × 64 / 8 = 152 bytes instead of 5,120. The half-move clock plane holds `clock / 100` on all 64 squares, so it cannot be packed as bits and needs only one number: the clock as an integer.

**Ragged fields with offsets (CSR).** Positions have different numbers of legal moves. Instead of padding every row to the maximum, all the slices are concatenated into one flat array, and an offsets array marks where each record starts:

```
legal_offsets: [0,           3,                 7,         9]
legal:         [12  40  77 | 5  12  300  301 | 88  90]
record i's moves = legal[legal_offsets[i] : legal_offsets[i + 1]]
```

N records have N + 1 offsets; the last one equals the length of the flat array. The policy uses the same structure over the moves actually played: a normal record has one entry, a merged opening a few. Counts are `uint32` because the starting position was played 432,593 times, more than `uint16` holds (65,535). Keeping counts rather than probabilities keeps every option open: the smoothing and the policy are computed at batch time.

**Dtypes chosen against what the network sees.** z and the weight are `float32`, not `float16`: `float16` would round a mean of 1/3 to 0.33325, and `Batch.z` is `float32` anyway, so `float32` loses nothing the network sees. 2 bytes per record (50 MB per month) is not worth a test that cannot be exact.

### Byte budget

| Field | Values per record | Bytes |
| --- | --- | --- |
| planes, packed | 19 × 64 bits | 152 |
| half-move clock | 1 | 1 |
| legal moves | about 30 × int16 | 61 |
| legal offset | about 1 × int64 | 8 |
| policy moves, counts and offset | 1 × (2 + 4) + 8 for a normal record | 14 |
| z, weight | 2 × float32 | 8 |
| **Total** | | **about 244** |

The planes are 60% of a record, not the legal moves as the roadmap's pointer said, and 20 million records take about 5 GB, not 2 to 4.

### Memory mapping

`np.load(path, mmap_mode="r")` does not read the file: it returns an array backed by the file. Indexing a row makes the operating system load that 4 KB page and keep it in its **page cache**, shared by every process and dropped only when memory is needed elsewhere. If the dataset fits in free RAM, it is served from memory after the first read.

The disk is fast in order and slow at random. A batch of 1024 random records touches about 8 files each, so about 8,000 random 4 KB pages; an NVMe drive answering one read at a time manages 10,000 to 20,000 per second, so a cold batch costs about half a second. Reading the same files in order takes seconds for the whole month.

### Sampling: mix everything, respect the weights

**Drift.** Reading shard after shard trains on one part of the data, then the next: the network follows what it saw last, as with a replay buffer that is too small. Here it would be worse: the merged openings leave the `Deduplicator` last, so they all sit in the last shards (every full training shard of June 2018 has a total weight equal to its record count: weight 1 everywhere). Every batch is drawn from the whole split.

**Weights.** Each record is drawn with probability proportional to its weight. This gives the same expected gradient as multiplying its loss by the weight (S3), without changing `alphazero_loss`.

**The ruler.** Lay the records end to end, each as long as its weight, and throw darts:

```
weights:  [ 1,  1,  658,  1,  3 ]
ruler:    [ 1,  2,  660, 661, 664]       np.cumsum(weights), once at load

0──1──2────────────────────────────660──661──664
 r0  r1               r2               r3   r4

dart u ~ Uniform(0, 664)  →  record = searchsorted(ruler, u, side="right")
```

- A binary search: about 25 comparisons per dart for 26 million records. `rng.choice(N, p=...)` would rebuild a cumulative sum of the 26 million probabilities on every call.
- The ruler is `float64`: `float32` has a 24-bit mantissa, so above 2²⁴ ≈ 16.8 million adding a weight of 1 does nothing, and a month totals 26.6 million.
- `side="right"` gives a dart exactly on a mark to the next record, so a record of weight 0 is never drawn.
- A second `searchsorted`, on the shard starts `[0, n0, n0 + n1, ...]`, turns a global record number into (shard, row).

Draws are with replacement. The heaviest record (the starting position, weight 658 out of 26.6 million) appears about 0.025 times per batch of 1024: duplicates within a batch are negligible.

### Vectorised gathering

A batch reads variable-length slices from up to 27 shards. A Python loop over 1024 rows would cost milliseconds of interpreter time; `np.repeat` turns "one value per row" into "one value per entry", and the whole gather is five NumPy calls:

```
rows = [2, 0]  →  starts [7, 0], lengths [2, 3]
row_ids  = repeat([0, 1], [2, 3])                   = [0, 0, 1, 1, 1]
within   = [0, 1, 2, 3, 4] − repeat([0, 2], [2, 3]) = [0, 1, 0, 1, 2]
positions = repeat([7, 0], [2, 3]) + within         = [7, 8, 0, 1, 2]
```

Then `mask[batch_rows, legal] = True` sets every (row, move) pair in one fancy-indexing assignment.

### Label smoothing

Deferred from S3 so that ε lives in one place:

\[
\pi(a) = (1-\varepsilon)\,\frac{n_a}{\sum_b n_b} + \frac{\varepsilon}{k} \quad \text{for each of the } k \text{ legal moves}
\]

ε/k goes to every legal move, the played ones included; illegal moves stay at 0 and each row sums to 1.

## Implementation

### `shard_writer.py`: records to shards

- `ShardWriter(directory, shard_size)`: the fixed-size fields are preallocated (`shard_size` rows) and filled row by row; the ragged ones are lists of small arrays joined at flush. `add(record)` keeps only the non-zero counts (`np.flatnonzero`). `close()` writes the partial last shard and returns a `ShardInfo` (name, records, total weight) per shard.
- **Atomic writes.** A shard is written into `shard_XXXX.tmp/` and renamed when complete; a leftover `.tmp` from a crash is deleted by the next build, and an existing shard is never overwritten.
- `check_shard(arrays)`: offsets start at 0, never decrease and end at the length of their flat arrays; every record has a played move; counts are positive. Run before every write.
- `offsets_of(arrays)`, `load_shard(directory, mmap=True)`.
- `read_record(shard, i)`: record i rebuilt field by field as a `WeightedPosition`. Slow: the reference the batch tests compare against.

### `scripts/build_dataset.py`

    uv run python scripts/build_dataset.py <file>.pgn.zst --name 2018-06 [--limit N] [--set data.shard_size=100000] [--force]

One `ShardWriter` per split, so a validation record can never reach a training shard (as one `Deduplicator` per split in S3). The manifest is written last and atomically: format version, `NUM_PLANES`, source, seed, the `DataConfig`, and per split the shards and the `PositionStats` counts. A directory without a manifest is not a dataset. The script refuses a non-empty output directory, complete or left by a crash, unless `--force`. `build_dataset()` holds the work, so it can be called without the command line.

### `dataset.py`: `PositionDataset(directory, split, smoothing=0.0, preload=True)`

- Loads the manifest and refuses a missing one, another `format_version` or `NUM_PLANES` (S10 will change it), an unknown or empty split.
- Memory-maps every shard, builds the shard starts and the `float64` ruler (the only arrays in RAM: 210 MB for a month).
- `preload`: `os.posix_fadvise(..., POSIX_FADV_WILLNEED)` on every file of the split, so the kernel reads them ahead in order, in the background.
- `sample_indices(batch_size, rng)`: darts, then (shard, row).
- `batch(shards, rows)`: one loop over the shards present (at most 27), not over rows. Fixed fields by plain indexing; legal moves and policy entries with `gather_ragged`; the totals per row with `np.bincount(row_ids, weights=counts)`; the planes with `np.unpackbits(bits, axis=1)` for the whole batch. `BINARY_PLANES` (public now in `deduplication.py`) is the same list for packing and unpacking.
- `sample_batch(batch_size, rng) = batch(*sample_indices(batch_size, rng))`.

`BatchSource` in `replay_buffer.py` is a `Protocol` with that one method; `Learner.train_step` is typed with it instead of `ReplayBuffer`.

## Results

### Tests

- `test_shard_writer.py` (18 tests): shard sizes (full shards, then the rest; no empty shard on an exact multiple; nothing for an empty writer); every record reads back exactly (planes, legal moves, counts, z and weight as float32), including en passant, an underpromotion and castling; every record read back is a valid `Sample`; dtypes and shapes of every file; memory-mapped on load; only the played moves stored; total weights; identical file hashes for two builds and for 1 and 2 workers; a crash on the third `np.save` leaves no shard and the next build cleans up; no overwrite; a clock of 300 and `shard_size = 0` rejected; `check_shard` rejects broken offsets and zero counts.
- `test_dataset.py` (19 tests): weights `[1, 1, 8]` give shares of 0.1, 0.1 and 0.8 within 0.01 over 100,000 draws, with the heavy record in the same shard, alone in its shard, or one record per shard; every index inside its shard and every record drawn; weight 0 never drawn; same seed same indices; refusals (no manifest, format version, `NUM_PLANES`, unknown split, `batch_size = 0`, ε = 1). `gather_ragged` on a hand-made example with an empty slice and a repeated row. **Every batch row matches the record it came from** (all records shuffled, repeats included, across several shards): planes exactly equal, the mask, the policy (`to_sample().pi`) and z. Smoothing: rows sum to 1, illegal moves at 0, each value as the formula. The `Learner` trains three steps on a `PositionDataset` with finite losses.

### One month on disk

June 2018, `shard_size = 1,000,000`:

| Split | Records | Shards | Total weight | On disk |
| --- | --- | --- | --- | --- |
| train | 26,019,691 | 27 | 26,620,228 | 5.9 GiB |
| val | 580,585 | 1 | 592,780 | 135 MiB |
| test | 589,172 | 1 | 601,361 | 137 MiB |

- **244 bytes per record**, measured on the first million games and on the whole month; the estimate was 249 (the average position has 30.4 legal moves, not 33).
- Build time: TODO (about the 13 minutes of S3: writing at 28,000 records/s keeps up with the pipeline, the reader and the encoding are the limit).
- The merged openings are 10% of the training records but 4.1% of the sampling weight. Without deduplication, opening positions were 23% of the positions (S3's "removed" share); √n is the compromise between both.
- The heaviest record weighs 657.7 = √432,593, the starting position.

### Loader speed

Batch of 1024, `smoothing = 0.1`, after loading (0.3 s for 27 shards and the ruler):

| State of the page cache | Time per batch |
| --- | --- |
| Cold: first batches, pages read from disk | 558 ms |
| Partly warm: average of the next 200 batches | 47 ms |
| Warm: every shard read once | **4.7 ms** |

Where the 4.7 ms go (`cProfile` and separate timings):

| Part | Time |
| --- | --- |
| Smoothing scatter (31,000 extra entries) | about 1.8 ms |
| Scatters of the mask and the played moves | about 1.5 ms |
| NumPy memmap overhead (318 small reads per batch) | about 1 ms |
| `gather_ragged` (about 80 calls) | about 0.5 ms |
| Allocating the 19 MB `pi` | 0.3 to 0.9 ms |
| `sample_indices` | 0.18 ms |
| Unpacking the planes | 0.12 ms |

No single step dominates. A 6×64 network at batch 1024 needs about 185 GFLOP per training step (forward and backward), an estimated 10 to 30 ms on the GPU, plus about 3 ms to copy the 30 MB batch. The warm loader is several times faster: **no background thread**. The cold one is a hundred times slower, hence `preload`.

## Lessons

- **Read the upstream output, not the plan.** The roadmap's format (one played move, `int8` z) was written before S3 decided to merge openings; the merged counts, the mean z and the weight changed three fields.
- **Check the arithmetic in pointers.** "Most of it the legal move indices" was wrong: 152 of 244 bytes are planes. Shape × bytes per element, per record, answers it in a minute.
- **Exact relative to what the model sees.** `float32` does not store a `float64` mean exactly either; it stores exactly what `Batch.z` carries, so the tests compare with `np.float32(z)`.
- **Precision of accumulators.** A `float32` cumulative sum stops growing by 1 past 16.8 million; a month is 26.6 million. Sums of many values go in `float64`.
- **Measure in the right state.** The first timing (47 ms) pointed at the code; the profiler on warm data showed 4.7 ms, and the difference was the page cache. Disk order matters more than code speed: 8,000 random pages per batch against one sequential pass.
- **A smoke run catches script bugs that unit tests miss.** The first version of the script wrote every split into the same directory, called `close()` on `(split, writer)` tuples (and used a `split` leaked from the loop above), turned `--force False` into `True` (`type=bool` on a string), and called `os.remove` on a directory. One run on the sample file found all four.
- **Write last, atomically.** A shard renamed from `.tmp`, a manifest written after every shard: a crash leaves nothing that looks valid.
- **NumPy idioms.** `list += array` splits an array into one Python object per number (26 million of them); `np.concatenate` joins arrays. `np.array(x for x in ...)` wraps a generator object instead of looping over it. Square brackets read dicts (`info["records"]`), dots read attributes (`ShardInfo.records`).
- **`np.repeat` removes loops over rows** in ragged data: per-row values become per-entry values.
- **Explore interactively, then test.** IPython with `%autoreload 2` (or `# %%` cells) to try a function on toy arrays and on the real dataset; what was checked by hand becomes a test.

## Still open

- **GPU step time.** The NVIDIA driver did not respond during this phase (`nvidia-smi` fails); time `Learner.train_step` on random tensors at batch 1024 to confirm the loader is faster.
- **Datasets larger than RAM.** Three months (about 20 GB) would not fit in the page cache, and every batch would go back to random reads from disk. Options then: several reader threads (an NVMe serves about 10 times more reads in parallel), or sampling by blocks (a few random shards, read in large chunks, mixed).
- **Several months in one dataset**: one build per month and a `PositionDataset` over several directories, or one build over several files (then the openings would merge across months).
- **Validation in S5** needs a deterministic pass over the whole validation split, not random batches: a `batch(shards, rows)` over consecutive rows does it.
- `engine_value.npy` for S6, as a new column in each shard.
- The smoothing scatter (1.8 ms of 4.7) could be folded into one write per legal move if the loader ever becomes the limit.
