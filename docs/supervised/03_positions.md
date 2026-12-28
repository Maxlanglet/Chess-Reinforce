# Phase S3: Positions from games

**Files:** `src/chess_reinforce/supervised/data_preparation.py`, `src/chess_reinforce/supervised/deduplication.py`, `src/chess_reinforce/supervised/config.py` (`DataConfig`), `scripts/measure_duplicates.py`, `scripts/summarise_positions.py`
**Tests:** `tests/unit/test_data_preparation.py`, `tests/unit/test_dedup.py`, shared games in `tests/unit/chess_games.py`

## Problem

S2 delivers a stream of filtered games. The network learns from positions: an input (the planes), a policy target (which move to play) and a value target (who wins). This phase turns every game into those training examples, in exactly the format self-play already produces (`Sample`), so that the network, `alphazero_loss` and the `Learner` stay unchanged.

Three things make it more than a loop over moves: the examples must be encoded exactly as the network will see positions at play time; the train, validation and test sets must be separated by game, never by position; and the openings appear in hundreds of thousands of games, so they have to be merged instead of repeated.

## Theory

### Imitation learning

Training on what strong players did is **imitation learning** (behaviour cloning): the model learns to copy an expert's actions. In self-play the expert was MCTS and the policy target its visit distribution; here the expert is a 2000+ player and the target the move played. Same network, same loss, different source of targets.

### One example per ply

For every ply of a game, before the move is pushed:

- **Input:** `encode_board(board)`, 20 planes of 8 × 8. Black positions are mirrored, so "my pieces" always move up the board and one network plays both colours.
- **Legal moves:** the policy slots of every legal move (out of 4672). They become the mask: illegal moves get probability 0 before the softmax.
- **Policy label:** the slot of the move played.
- **Value label:** z, the game result from the side to move's view: +1 if that side went on to win, −1 if it lost, 0 for a draw. In a decisive game z alternates sign every ply.

The final position gives no example: no move was played from it.

### Training/serving skew

The repetition plane comes from `board.is_repetition(2)`, which reads the move stack. A FEN has no history, so positions rebuilt from FENs would always have a 0 there, while MCTS at play time encodes boards with a history. Features computed differently at training and at inference are a classic silent bug: nothing crashes, the model just plays worse. Encoding while replaying the game with `board.push` uses the same code path as self-play and MCTS. For the same reason `skip_plies` replays the skipped moves and only leaves them out of the output: skipping the replay would leave the board, the half-move clock and the repetition plane wrong for every later position.

### Splitting by game, with a hash

Consecutive positions of a game differ by one move and share the same z. A split by position would put ply 40 in validation and plies 39 and 41 in training: the value head could memorise "this structure belongs to a won game", and validation would look excellent while the ladder stayed flat. That is **data leakage**.

Each game goes to one split from a hash of its `Site` header (its unique Lichess ID) and the seed, scaled to u in [0, 1): u < `val_fraction` is validation, u < `val_fraction + test_fraction` is test, the rest is training. A hash is deterministic and looks random, so the split does not depend on file order, worker count or chunk size. Python's built-in `hash()` would not do: it is salted per process, and the workers are separate `spawn` processes. `hashlib.blake2b` gives the same bytes everywhere.

Validation is for choices (hyperparameters, when to stop); test is touched once, for an honest final number.

### Deduplication

The starting position is in every game. Kept as is, about 14 copies of it would sit in every batch of 1024.

Identical positions are merged into one record: the policy target is the move counts divided by their total, and z is the mean result. This does not change what the network should learn for the position, only how much the position weighs. The cross-entropy summed over the n copies equals n times the cross-entropy against the averaged target:

\[
\sum_{i=1}^{n} -\log p(a_i) \;=\; n \sum_a \hat\pi(a)\,\bigl(-\log p(a)\bigr), \qquad \hat\pi(a) = \frac{n_a}{n}
\]

and the mean of the z values is the best constant prediction under mean squared error. So the merged record keeps a **weight** between 1 (full deduplication) and n (as if every copy were kept). We use √n: the starting position, in 432,593 training games, weighs about 658. The weight does not go into the loss (`alphazero_loss` takes none): S4 turns it into a sampling probability, which gives the same gradient in expectation.

Merging improves both targets of the opening. The policy becomes the distribution of strong players' choices (natural label smoothing, from data), and the value becomes an average result such as "roughly balanced" instead of a ±1 decided 70 moves later.

This is the same operation as the MCTS policy target (`MCTS.policy_target`: visit counts divided by their total), with games instead of simulations.

### What counts as "the same position"

The network sees only the planes, so two positions are the same exactly when their planes are equal. The FEN is not enough: 1. e4 e5 2. Nf3 Nc6 and 1. Nf3 Nc6 2. e4 e5 reach the same pieces with half-move clocks 2 and 0, which the network sees as different inputs. The key is a 16-byte `blake2b` hash of the planes. With n keys and b bits, the chance of any collision is about n² / 2^(b+1): for 10 million keys, about 3 × 10⁻⁶ with 64 bits and 10⁻²⁵ with 128.

The planes determine the legal moves, so the key does not include them; the `Deduplicator` checks that merged positions have the same legal moves and raises otherwise.

Positions are merged within each split only (one `Deduplicator` per split), so a validation position never reaches the training dictionary.

### Label smoothing

Deferred to S4 by decision: S3 keeps the raw labels (the played move or the move counts), and S4 applies ε when it builds the policy targets, so ε lives in one place.

## Implementation

### `data_preparation.py`: one game to positions (the map, in worker processes)

- `Position`: `planes` (float32), `legal_indices` (int16, sorted), `played`, `z`, `ply`.
- `result_for(result, turn)`: z for one side; raises on `*` or anything else instead of calling an unfinished game a draw.
- `game_positions(game, skip_plies)`: replays from `game.board()` (respects a `FEN` header), one `Position` per ply.
- `split_of(site, seed, val_fraction, test_fraction)` and `position_key(planes)`.
- `game_record(game, config, seed)`: the split and the positions of one game; depends on that game only.
- `iter_positions(path, config, seed, workers, stats, limit)`: `map_filtered_games` from S2 with `functools.partial(game_record, ...)` (workers receive functions by name, so no lambda). A generator: nothing runs until the caller loops, and only one game is in memory at a time.

### `deduplication.py`: merging (the reduce, in the main process)

- `WeightedPosition`: `planes`, `legal_indices`, `move_counts` (aligned with `legal_indices`), `z`, `weight`; `to_sample()` gives a `Sample` with `legal_pi = move_counts / total` as float32.
- `Deduplicator(max_ply, weight)`: `add(position)` returns a position at or past `max_ply` immediately (a count of 1 on the played move, weight 1) and keeps earlier ones; `results()` yields the merged records once every game is in. Only the openings wait in memory.
- Merged entries store their planes packed: the 19 planes that are 0 or 1 as bits (152 bytes instead of 5120), the half-move clock as an integer. `unpack_planes` rebuilds exactly the float32 planes.
- `WEIGHTS`: `"one"`, `"sqrt"`, `"count"` to functions of n.
- `iter_weighted_positions(path, config, seed, stats, limit, position_stats)`: the entry point for S4. Deep positions as they arrive, merged openings at the end; per-split counts in `PositionStats`.

Dependencies go one way: `data_preparation` imports nothing from S3, `deduplication` imports `data_preparation`, S4 will import `deduplication`.

### `DataConfig`

New fields: `dedup_plies` (default 20, see Results), `dedup_weight` (default `"sqrt"`), `workers` (default 8). `skip_plies` stays 0: the merged openings replace skipping.

### Scripts

    uv run python scripts/measure_duplicates.py <file>.pgn.zst --limit 5000000
    uv run python scripts/summarise_positions.py <file>.pgn.zst [--limit N] [--set data.workers=11]

- `measure_duplicates.py`: for each ply, the share of positions already seen in an earlier game, the duplicates removed and the distinct positions up to that ply. It stops if positions minus distinct positions differs from the repeats counted.
- `summarise_positions.py`: the whole pipeline on a file, nothing written; progress, time, peak memory of the main process, and games, positions, records and merged records per split.

## Results

### Tests

- `test_data_preparation.py` (69 tests):
  - `result_for` for every result and colour, and rejection of `*`, `?` and empty results.
  - One position per ply; the played move is always legal; the legal indices are exactly the sorted slots of the legal moves; the played index decodes back to the played move.
  - The Phase 3 round trip `index_to_move(move_to_index(m))` for every legal move of real games, plus a hand-built game with en passant, an underpromotion with capture and castling.
  - The planes equal `encode_board` on the replayed board; after 1. e4, Black's view is mirrored (Black's pawns on the second rank, White's e-pawn on e5).
  - z alternates in decisive games and is 0 in the draw.
  - `skip_plies` drops only the first positions, half-move clock and repetition plane included.
  - The split: deterministic, changed by the seed, shares within 0.2 points of the fractions on 100,000 IDs, identical in a `spawn` process.
  - `iter_positions` with 1 and 2 workers equals `game_positions` and `split_of` game by game.
  - The key: transpositions equal, the same pieces with another half-move clock different.
- `test_dedup.py` (15 tests): packing round-trips exactly; two games sharing 20 plies give 21 merged records with the right counts and mean z (−0.5 and +0.5); positions past `max_ply` pass through with the count on the move played; the weight function is applied; a transposition merges into a 50/50 policy; the same pieces with another half-move clock do not merge; every record is a valid `Sample`; no record comes from a game of another split; every position is counted exactly once.

### Where the duplicates are

First 5,000,000 games of June 2018 (109,752 kept), plies 0 to 59:

| Ply | Already seen | Duplicates removed up to this ply |
| --- | --- | --- |
| 0 | 100.0% | 109,751 |
| 2 | 99.7% | 328,946 |
| 5 | 94.0% | 647,036 |
| 10 | 61.2% | 1,065,445 |
| 15 | 25.7% | 1,277,593 |
| 19 | 9.7% | 1,342,710 |
| 25 | 1.7% | 1,369,404 |
| 27 | 0.9% | 1,371,734 |
| 30 | 0.4% | 1,373,397 |
| 40 | 0.0% | 1,374,606 |

- 1,374,856 of 5,972,277 positions (23%) repeat an earlier one; 4,597,421 are distinct.
- **Choice: `dedup_plies = 20`.** Plies 0 to 19 hold 97.7% of the duplicates. Going on to ply 27 removes 29,000 more but adds about 840,000 distinct entries to keep in memory (852,330 up to ply 19, 1,691,084 up to ply 27). The criterion is benefit (duplicates removed) against cost (entries in memory), not a fixed "below 1%" threshold: positions seen in 2 or 3 games barely change with √n anyway.
- At 5 KB of float32 planes, the merged entries of a whole month would have needed up to about 17 GB; packed, they fit in a few GB.

### One month

`summarise_positions.py` on the whole of June 2018, 8 workers:

| Split | Games | Share | Positions | Records | Merged | Removed |
| --- | --- | --- | --- | --- | --- | --- |
| train | 432,593 | 96.0% | 31,976,476 | 26,019,691 | 2,695,075 | 18.6% |
| val | 8,964 | 2.0% | 662,892 | 580,585 | 96,973 | 12.4% |
| test | 9,084 | 2.0% | 671,816 | 589,172 | 99,036 | 12.3% |

- 20,273,737 games read, 450,641 kept (2.2%), 43,864 of them with `[%eval]`: the exact counts S2 left open. S2's extrapolation (about 430,000 games, 32 million positions) was close.
- 33.3 million positions (73.9 per game) become 27.2 million records.
- Validation and test lose less than training (12% against 18.6%): with 50 times fewer games, fewer of their openings repeat within the split. Their mix holds slightly more opening positions than training's; keep it in mind when comparing training and validation losses.
- The last 1.2 million records arrive in the final seconds: the merged openings leave the `Deduplicator` only once every game is read.
- 788 s (42,000 positions/s), peak memory of the main process 6.1 GB.

### Where the time goes

S2 predicted 5 to 6 minutes for reading and encoding a month; the run took 13. A `cProfile` of the main process on 500,000 games (27.4 s; the profiler inflates small calls) shows it busy all the time, with no waiting on the workers:

| Main process | Time |
| --- | --- |
| Reader: split into games, regex on headers (`iter_game_texts`, `prefiltered`) | about 11 s |
| `position_key`: hashing 5 KB of planes, 213,000 calls | 5.9 s |
| Rebuilding `Position` objects from the workers (dataclass unpickling) | 1.7 s |
| `searchsorted`, `pack_planes`, the rest of `Deduplicator.add` | about 3 s |
| `pickle.loads` of the planes themselves | 0.35 s |

The main process is the bottleneck, as Amdahl's law warned in S2, but not because of the data volume: moving 5 KB per position costs almost nothing. The cost is work done serially that the workers could do: hashing and packing.

## Lessons

- **Know one row's answer.** The first measurement printed 0% duplicates at ply 0, where every game has the same position. The counter was keyed by the position's hash instead of its ply. A row with a known answer, and an invariant between two independent counts (positions minus distinct positions equals repeats), catch this at once; the script now checks the invariant.
- **Measure, then choose.** The "below 1%" threshold was set before seeing data; the measurement showed that the knee of the benefit curve, at ply 20, is the better choice, and that the memory of the merged entries needed packing.
- **Profile before optimising.** The guess was that sending 5 KB per position slowed the main process; the profile showed unpickling at 1% of its time and hashing at 20%.
- **Silent label bugs need tests that check the value, not the shape.** Putting the one-hot on `searchsorted(..., ply)` instead of the played move kept every count at 1; only a test comparing the counted move with the played one fails on it. The same goes for the sign of z (read `board.turn` before `push`).
- **Replay what you skip.** `skip_plies` implemented as `continue` before `push` corrupted every later board, and python-chess's `push` does not check legality.
- **Stable hashes across processes.** `hash()` differs per process; `hashlib` does not. A test computes the split in a `spawn` process.
- **One-way dependencies.** Two modules importing each other fail at import; the pipeline's direction (map, then reduce, then storage) gives the module order.
- **Check auto-imports.** The IDE imported a different `Position` from a script.
- **Generators keep a 40 GB file in a few MB,** but a generator call does nothing until someone loops over it.

## Still open

- Optional: move the hashing and packing into the workers (`game_record` returns positions with their key and packed planes, the `Deduplicator` uses them directly). Estimated gain: 15 to 25% of the main process, 2 to 3 minutes on a 13-minute build that runs a few times in the project. Worth doing only if S4's storage format (planes as bits) makes it free.
- The reader (about 40% of the main process) stays serial; with one `.zst` file it is the limit no number of workers can pass.
- `dedup_weight` (`one`, `sqrt`, `count`) and `skip_plies` compared on the ladder in S5.
- The validation and test splits have a different opening share than training (see One month).
