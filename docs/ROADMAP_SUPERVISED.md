# Chess-Reinforce Supervised Roadmap

A second track, after the self-play roadmap (`docs/ROADMAP.md`, Phases 0 to 11): train the same AlphaZero network on human games and engine evaluations first, then search with it and fine-tune it with self-play.

**Why:** the 200-iteration self-play run (`docs/09_alphazero.md`) never beat `MaterialAgent`, and its value head never learned that a queen is worth more than nothing. From-scratch self-play in Python on one GPU produces about 25,000 games a night; AlphaZero used 44 million. Supervised data gives the network, in hours, the basic chess knowledge that self-play cannot reach at this budget.

**Goal:** about 2000 Elo, measured against Stockfish at limited strength, with the network plus MCTS. **Cleared 2026-12-25:** mcts@400 ladders at 2400–2500 Stockfish Elo (S5 extended ladder, `docs/supervised/05_supervised_training.md`). The 2600+ stretch goal via self-play fine-tuning (S9/S10) was attempted twice and did not improve on the supervised checkpoint; the project is concluded with the supervised + MCTS@400 agent as the final result.

The pipeline:

```
Lichess games (PGN)  ─┐
                      ├─► positions (planes, legal moves, played move, result, eval) ─► sharded dataset ─► supervised training ─► network
Lichess evaluations  ─┘                                                                                                             │
(Stockfish, JSONL)                                                                                                                  ▼
                                     Stockfish ladder (Elo)  ◄─  MCTS with 400–800 simulations  ◄─  self-play fine-tuning (Phase 9 pipeline)
```

Rules for this track:

- **Stockfish evaluations are allowed as training labels here,** and only here. This deliberately lifts the self-play roadmap's rule. The self-play pipeline keeps working on its own, unchanged.
- **Measure before training.** The Stockfish ladder (S1) comes first, so every later phase reports an Elo, not only a loss.
- **Split by game, never by position.** Positions from the same game are near-duplicates; a split by position leaks the test set into training and inflates every metric.
- **Reuse what exists.** `encode_board`, `move_to_index`, `AlphaZeroNetwork`, `alphazero_loss`, `Learner`, `MCTSAgent` and the checkpoint format stay as they are. A supervised checkpoint must load as `mcts:<file>` and as `init_checkpoint` for self-play.
- Correctness first, then measure, then optimise. Every component gets unit tests before the next one uses it.
- Every phase ends with a write-up in `docs/supervised/`, like the self-play phases.

---



## Status overview


| #   | Phase                                | Status |
| --- | ------------------------------------ | ------ |
| S0  | Setup and decisions                  | Done   |
| S1  | Stockfish ladder (benchmark and Elo) | Done   |
| S2  | Lichess data: download and streaming | Done   |
| S3  | Positions from games                 | Done   |
| S4  | Dataset storage and batch loader     | Done   |
| S5  | Supervised training on game results  | Done |
| S6  | Stockfish value labels               |        |
| S7  | A bigger network                     |        |
| S8  | Search at play time                  |        |
| S9  | Self-play fine-tuning                | Done: first run regressed ~70 Elo vs the warm-start checkpoint (see docs/supervised/10) |
| S10 | Fine-tuning, second attempt          | Done: second run stayed flat vs the warm-start checkpoint; no measurable improvement (see docs/supervised/10) |
| S11 | Optional: move history in the input  | Not started (project concluded) |


---



## Phase S0: Setup and decisions

- [x] Install Stockfish (a recent release, 16 or later, for `UCI_LimitStrength` / `UCI_Elo`) and check it runs from `chess.engine.SimpleEngine.popen_uci`
- [x] Add `zstandard` as a dependency (Lichess files are `.zst`, streamed, never fully decompressed)
- [x] Add `data/` to `.gitignore`; decide the disk budget (raw downloads plus encoded shards, aim for under about 100 GB)
- [x] Config file `configs/supervised_small.toml` validated by pydantic, strict keys, saved next to each run (same style as `AlphaZeroConfig`)
- [ ] `docs/supervised/00_setup.md`: data sources and licences, disk budget, the rule change about Stockfish labels

**Pointers:**

- The Lichess database (database.lichess.org) is released under CC0. Check the licence of any third-party dump you use.
- Keep the Stockfish binary path in the config or an environment variable, not in the code.

---



## Phase S1: Stockfish ladder (benchmark and Elo)

**Files:** `agents/stockfish_agent.py`, `evaluation/elo.py`, `scripts/stockfish_ladder.py`

Built first, so that every later phase is measured in Elo. Shares its code with Phase 11 of the self-play roadmap.

- [x] `StockfishAgent` implements the `Agent` protocol: `UCI_LimitStrength = true`, `UCI_Elo = N`, a fixed time per move, one engine process per agent, closed cleanly
- [x] Elo from a match score: `ΔElo = −400 · log10(1/score − 1)`, with a confidence interval from the number of games and the draw rate
- [x] Ladder script: plays `pairs` pairs (both colours, random openings as in `play_match`) against several `UCI_Elo` levels, and reports the score and estimated Elo at each level
- [ ] Baselines on the ladder: `RandomAgent`, `MaterialAgent`, the best self-play checkpoint (`runs/alphazero/20261108-224414/best.pt`)
- [x] Tests: the agent returns legal moves, does not modify the board, the engine process is closed after a crash; Elo of 50% is 0, of 75% about +191
- [ ] `docs/supervised/01_stockfish_ladder.md`

**Pointers:**

- `UCI_Elo` is calibrated at a specific time control (see the Stockfish documentation). Use a per-move time in the same range, and keep it fixed across all runs, otherwise the ladder moves.
- The lowest `UCI_Elo` is about 1320. Below that, `MaterialAgent` and earlier checkpoints are the reference points.
- 20 games give a standard deviation of about 0.08 to 0.1 on the score, roughly ±70 Elo near 50%. Use 50 or more games for any number you want to compare.
- Stockfish games are played outside `run_batched`, but `MCTSAgent` is a `SteppedAgent`: several ladder games can still batch the network side.

---



## Phase S2: Lichess data, download and streaming

**Files:** `data/` (not in git), `src/chess_reinforce/supervised/sources.py`, `src/chess_reinforce/supervised/parallel.py`, `scripts/download_lichess.py`

- [x] Sources:
  - **Games:** the Lichess Elite Database (games between strong players, filtered from Lichess) and/or monthly files from database.lichess.org filtered by rating
  - **Evaluations:** the Lichess evaluations database (`lichess_db_eval.jsonl.zst`), positions with Stockfish evaluations and principal variations
- [ ] Download script with resume and a checksum check, into `raw_dir` (`data/raw/` by default; the second disk in `configs/supervised_small.toml`)
- [x] Streaming readers: `iter_games(path)` over `.pgn.zst` with `chess.pgn.read_game`, `iter_evals(path)` over `.jsonl.zst`, both without decompressing to disk
- [x] Game filters: both players above a rating threshold (start at 2000, try 2200), time control rapid or slower (or blitz if data is short), `Termination` "Normal" (no abandoned or timed-out games for the value target), at least 20 plies
- [x] Count and log what each filter removes
- [x] Tests on a small checked-in sample file (a few games and a few evaluation lines): filters keep and drop the right games, the readers stream without loading everything
- [x] `docs/supervised/02_data.md`

**Pointers:**

- `chess.pgn.read_game` is slow, about a few hundred games per second per core; measure it. Parse with several processes (one file range per worker) the same way `SelfPlayPool` plays games.
- `chess.pgn.read_headers` plus `skip_game` filters by rating without parsing the moves of games you will drop.
- The evaluation file has one JSON object per line: a FEN (without move counters) and a list of evaluations, each with a depth and principal variations holding either `cp` (centipawns) or `mate`. Keep the deepest evaluation.

---



## Phase S3: Positions from games

**Files:** `src/chess_reinforce/supervised/data_preparation.py`, `src/chess_reinforce/supervised/deduplication.py`, `scripts/measure_duplicates.py`

One game becomes one training position per ply, from the side to move's point of view, exactly like a self-play `Sample`.

**Decisions:**

- **Label smoothing belongs to S4, not S3.** S3 keeps the raw labels (the played move, or the move counts after deduplication); S4 applies the smoothing when it builds the policy targets, so ε lives in one place.
- **Deduplicate with a weight.** Identical positions (same planes, not only the same FEN) are merged within each split: the policy target is the move counts divided by their total, z is the mean result, and the merged position keeps a weight between 1 (full deduplication) and N (no deduplication), for example √N or min(N, cap). Duplicates are only searched in the first plies of each game, where nearly all of them are: `dedup_plies = 20` holds 97.7% of them (measured on 110,000 games), and the merged entries keep their planes packed as bits to fit in memory.
- **Split by a key.** Each game goes to train, validation or test by a hash of its `Site` header and the seed, mapped to [0, 1). The split does not depend on file order, worker count or chunk size.

- [x] For every ply: `encode_board(board)` (before the move), the legal move indices (`move_to_index` for every legal move), the played move's index, the game result z from the side to move's view (+1, −1, 0)
- [x] Policy target: one-hot on the played move; optional label smoothing (for example 0.9 on the played move, 0.1 spread over the legal moves), because humans do not play the only good move (the smoothing itself is applied in S4)
- [x] Skip the first few plies (openings are memorised, not computed) or down-weight them
- [x] Deduplicate positions that appear in many games (common openings), keeping the move counts as a soft policy target instead of one sample per game
- [x] Train / validation / test split by game, with a fixed seed; the test games are never used to tune anything
- [x] Tests: the played move is always in the legal indices; Black positions are mirrored like self-play (same planes as `encode_board`); z alternates with the side to move; a game in the validation split has no position in the training split
- [x] `docs/supervised/03_positions.md`

**Pointers:**

- The repetition plane needs the move stack: encode while replaying the game move by move, not from a FEN.
- `index_to_move(move_to_index(move))` round-trips for every legal move (Phase 3 tests); reuse those tests on real games.

---



## Phase S4: Dataset storage and batch loader

**Files:** `src/chess_reinforce/supervised/shard_writer.py`, `src/chess_reinforce/supervised/dataset.py`, `scripts/build_dataset.py`

The self-play `ReplayBuffer` keeps Python `Sample` objects in a list, about 5 KB each. Twenty million positions would need about 100 GB of RAM. The supervised dataset needs a compact, memory-mapped format.

- [x] Shards of fixed size (1 million records) as one directory of `.npy` files each, one file per field, memory-mapped at training time:
  - planes as `uint8` (`np.packbits` for the 0/1 planes; the half-move clock as an integer 0 to 100)
  - legal move indices as one flat `int16` array with per-record offsets
  - the moves played with their counts (`int16`, `uint32`, own offsets: merged openings have several), z and weight (`float32`: merged z is a mean); engine value left for S6, as a new file per shard
- [x] Records drawn in proportion to their weight (S3's √n), across all shards
- [x] `PositionDataset.sample_batch(batch_size, rng) -> Batch`, the **same interface as** `ReplayBuffer`, so `Learner.train_step` works unchanged (`BatchSource` protocol)
- [x] Label smoothing applied when the batch is built
- [x] Unpacking a batch rebuilds exactly the `float32` planes `encode_board` produced (test it)
- [x] Measure the loader speed: 4.7 ms per batch of 1024 from the page cache, 558 ms from disk; no background thread, the files are read ahead at load (`preload`)
- [x] Tests: build a dataset from the sample games, every batch row matches the position it came from (planes, mask, policy, z), shards are reproducible from the same seed
- [x] `docs/supervised/04_dataset.md`

**Pointers:**

- 244 bytes per record measured, 152 of them the packed planes, so 20 million records take about 5 GB.
- Sample across shards uniformly; a run that reads shard after shard trains on one month, then the next, and drifts.

---



## Phase S5: Supervised training on game results

**Files:** `src/chess_reinforce/supervised/trainer.py`, `src/chess_reinforce/supervised/config.py`, `scripts/train_supervised.py`, `configs/supervised_small.toml`
**Tests:** `tests/unit/test_supervised_trainer.py`, `tests/unit/test_supervised_config.py`

- [x] Training loop: `Learner` and `alphazero_loss` unchanged, batches from `PositionDataset`, steps counted in epochs over the training split
- [x] Validation every N steps on the validation split: policy top-1 accuracy (does the network's favourite move equal the played move), policy cross-entropy, value loss, value explained variance
- [x] TensorBoard logging in the same layout as self-play runs (`learn/*`, plus `val/*`)
- [x] Checkpoints with `model = "alpha_zero"` and the network config, so `mcts:<file>` plays them and `init_checkpoint` warm-starts self-play from them
- [x] Run on the small 6×64 network first, to compare with the self-play network on the same ladder
- [x] Value probe (from `docs/09_alphazero.md`): a queen up must be clearly positive, a queen down clearly negative — `scripts/probe_value.py`, see results below
- [x] Ladder: network alone (MCTS with 1 simulation or the policy argmax) and MCTS at 100 and 400 simulations
- [x] Tests: the overfit test on a few hundred positions (as in Phase 9); validation never updates the weights
- [x] Final recipe run (8 epochs, learning rate 4e-3, `value_coef` 0.5: `runs/supervised/20261225-170132`), then `docs/supervised/05_supervised_training.md`

**Sweeps done** (`runs/sweeps/`, full TensorBoard curves read; noise floor about 0.4 top-1 from two identical-setting runs):

- Learning rate 5e-4 to 8e-3: improvement flattens at the top (43.6%, 45.3%, 46.0%, 46.9%, 47.2% val top-1 at ¼ epoch for 5e-4, 1e-3, 2e-3, 4e-3, 8e-3); at the low rates gradient clipping fired on every step. 8e-3 beats 4e-3 by 0.3 top-1 (a tie, under the 0.4 noise floor) and 0.019 policy loss (about 6× the noise); the recipe stays at 4e-3, the rate all epoch results were measured at.
- Epochs 1, 2, 4, 8: 50.4%, 51.1%, 52.3%, 53.0% val top-1. No overfitting at any length; each doubling gains less. The network is full, not overtrained: a bigger network (S7) is the way to raise policy accuracy.
- `value_coef` 0.25, 0.5, 1.0 (2 epochs): 0.25 is strictly worse than 0.5. 1.0 trades about 0.5 top-1 for a better value head. The ladder decides.
- The value head is limited by its labels, not by training: explained variance only moved 0.231 to 0.246 over 8× more training. Game results are noisy per-position labels. That motivates S6.

**Value probe** (`scripts/probe_value.py`, on the 8-epoch checkpoint `runs/sweeps/epochs/8/20261118-202133/checkpoint_203279.pt`):

| Position | Value | Expected |
| --- | --- | --- |
| White queen up, white to move | +0.94 | positive |
| White queen up, black to move | −0.98 | negative |
| Black queen up, black to move | +0.95 | positive |
| Black queen up, white to move | −0.98 | negative |
| Starting position | +0.01 | ≈ 0 |

The sign follows the side to move in all four cases. Over 400 random validation positions the correlation between the value and the material balance is **+0.92** (the early self-play network scored 0.20 in `docs/09_alphazero.md`; the final self-play run `runs/alphazero/20261109-130210/best.pt` also probes well, +0.31 to +0.39, correlation 0.96). The supervised value head is not just unbroken, it is the strongest value head produced so far — but its explained variance (0.25) says it is noisy, not wrong. Whether that noise hurts in play is what the ladder measures.

**Ladder** (2026-12-25, 25 pairs per level, 0.1 s per move, on the 8-epoch checkpoint `runs/sweeps/epochs/8/20261118-202133/checkpoint_203279.pt`; results in `results/ladder/`):

| Agent | Stockfish 1320 | Stockfish 1500 | Estimated Elo |
| --- | --- | --- | --- |
| `material` | 3.0% | 2.0% | 779 ± 106 |
| `policy:` (network alone) | 44.0% | 37.0% | **1340 ± 66** |
| `mcts:@100` | 97.0% | 88.0% | **1880 ± 119** |
| `mcts:@400` | 100% (bound) | 100% (bound) | ≥ ~1978 (bound only) |

`mcts:@400` does not saturate at 1500, so the ladder was extended (`results/ladder/20261225-174657.json`, `20261225-181006.json`):

| Stockfish level | Score (25 pairs) | Δ Elo | Estimated agent Elo |
| --- | --- | --- | --- |
| 1700 | 99% (+49 =1 −0) | +478 (bound) | ≥ ~2178 |
| 1900 | 95% (+47 =1 −2) | +512 [+368, +798] | 2412 [2268, 2698] |
| 2100 | 85% (+41 =3 −6) | +301 [+197, +487] | 2401 [2297, 2587] |
| 2300 | 71% (+29 =13 −8) | +156 [+75, +256] | 2456 [2375, 2556] |
| 2400 | 67% (+28 =11 −11) | +123 [+40, +223] | 2523 [2440, 2623] |
| 2500 | 46% (+18 =10 −22) | −28 [−118, +59] | 2472 [2382, 2559] |

The six levels agree: **mcts@400 is about 2400–2500 Stockfish Elo** (the two ladder runs estimate 2405 ± 120 and 2483 ± 52). That is well past the roadmap's 2000 goal — with 400 simulations and 0.1 s per move.

Three readings:

- **The historical bar is cleared by a wide margin.** The policy network alone beats `MaterialAgent` by about 560 Elo; no self-play network ever beat `MaterialAgent` at all.
- **Search is a huge force multiplier: +540 Elo from 0 to 100 simulations.** The value head steers the search well despite its noisy labels — the S6 premise ("the value head is blind") is outdated. MCTS@400 wins every game at both levels, so 1320/1500 no longer discriminate; higher levels (1700, 1900, 2100) are needed for a point estimate.
- **The policy is now the bottleneck, not the value head.** 53% top-1 gives 1340 alone; with search it does not matter as much. This points at S7 (bigger network) or S8/S9 (search tuning, self-play fine-tuning) rather than S6.

**Final recipe run** (`runs/supervised/20261225-170132`, 8 epochs, 203,279 steps, ~85 minutes): val top-1 53.2%, policy loss 1.506, value loss 0.648, explained variance +0.24 — matching the sweep run (53.0%) within noise. Agent-vs-agent matrix on the final checkpoint (`scripts/play_matrix.py`, `results/matches/20261225-185010.json`, 25 pairs per matchup):

| Matchup | Score | Δ Elo |
| --- | --- | --- |
| `policy:` vs `material` | 89% | **+363** [+271, +526] |
| `mcts:@100` vs `material` | 98% | **+676** [+522, +798] |
| `mcts:@400` vs `material` | 99% | ≥ +478 (bound) |
| `mcts:@100` vs `policy:` | 99% | ≥ +478 (bound) |
| `mcts:@400` vs `policy:` | 99% | ≥ +478 (bound) |
| `mcts:@400` vs `mcts:@100` | 86% | **+315** [+221, +474] |

The matrix confirms the ladder: search is worth ~480+ Elo over the raw policy, and going from 100 to 400 simulations adds another ~315.

**Pointers:**

- Move-matching accuracy on held-out human games of about 45 to 55% is the range strong policy networks reach; a 6×64 network will be at the lower end. (The 8-epoch run reached 53.0%, at the top of that range.)
- The value head overfits much faster than the policy head (one result per game, shared by 80 positions). Watch the validation value loss and lower `value_coef` (for example 0.25 to 0.5) if it rises while the training value loss falls. (Did not happen: with 514,000 parameters for 432,000 games the network is too small to memorise; the value loss never rose.)
- Start from `learning_rate = 1e-3` with warmup and cosine as in Phase 9; the data is fixed, so larger batches (1024 or more) are fine. (4e-3 won the sweep; keep `max_grad_norm = 1.0` unless a clipping-free run at 8e-3 is tried.)

---



## Phase S6: Stockfish value labels

**Files:** `src/chess_reinforce/supervised/evals.py`, `scripts/label_with_stockfish.py`

Game results are noisy targets: a won position can be lost later by a blunder. An engine evaluation of the position itself is a much cleaner value target.

- [ ] Convert centipawns to a value in [−1, 1] with Lichess's win-probability curve: `win% = 50 + 50 · (2 / (1 + exp(−0.00368208 · cp)) − 1)`, so `v = 2 · win% / 100 − 1 = tanh(0.00184104 · cp)`. A mate for the side to move gives +1, against it −1
- [ ] From the Lichess evaluations database: positions with an evaluation become value samples; the first move of the best line can serve as a policy target (an engine policy, not a human one)
- [ ] For positions from games: label a subset with a local Stockfish at a fixed node budget (`chess.engine.Limit(nodes=...)`), several engine processes in parallel, results cached by FEN
- [ ] Value target as a blend: `target = (1 − α) · z + α · v_stockfish`, with α in the config (1.0 = engine only)
- [ ] Compare on the ladder: value from results only, engine only, blend
- [ ] Tests: the conversion is 0 at 0 cp, symmetric, about ±0.73 at ±500 cp, ±1 for mates; the evaluation is from the side to move's view (the FEN's side to move, not White's)
- [ ] `docs/supervised/06_stockfish_labels.md`

**Pointers:**

- Evaluations in the Lichess file are from White's point of view. The network's value is from the side to move's: flip the sign when Black is to move.
- A few thousand nodes per position is enough for value labels and costs a few milliseconds per position per core; deeper labels help less than more positions.
- The evaluation file's FENs have no move history, so their repetition plane is 0. That is correct for those positions, but keep them separate from game positions when measuring.

---



## Phase S7: A bigger network

**Files:** `models/alphazero_network.py` (unchanged), configs, `scripts/benchmark_network.py`

- [ ] Benchmark positions per second for 6×64, 10×128, 15×192 and 20×256 on the GPU, at batch sizes 32 and 256 (inference) and 1024 (training)
- [ ] Mixed precision (`torch.autocast` with bfloat16) for training and inference; check the loss curves match float32 on a short run
- [ ] Train 10×128 on the same data; compare validation accuracy and the ladder with 6×64
- [ ] If it helps and the time allows, 15×192
- [ ] `docs/supervised/07_bigger_network.md`

**Pointers:**

- The GPU is barely used by self-play (the bottleneck is python-chess), and supervised training has no move generation at all. A bigger network is cheap to train here; it is the search that pays for it at play time.
- Measure the network at the batch sizes the search actually produces (15 to 17 boards per call today, see `docs/10_optimization.md`).

---



## Phase S8: Search at play time

**Files:** `algorithms/mcts.py`, `agents/mcts_agent.py`

- [ ] Ladder at 100, 400 and 800 simulations per move, and at a fixed time per move to compare with Stockfish fairly
- [ ] Reuse the search tree between moves (also Phase 10's open item)
- [ ] First play urgency (FPU): score unvisited children slightly below the parent's Q instead of 0; measure on the ladder
- [ ] Tune `c_puct` (1.0 to 2.5) on the ladder with the supervised network
- [ ] No draw contempt in evaluation, or the same for both sides
- [ ] `docs/supervised/08_search.md`

---



## Phase S9: Self-play fine-tuning

**Files:** the Phase 9 pipeline, `configs/alphazero_finetune.toml`, `training/replay_buffer.py` (`MixedBatchSource`), `training/trainer.py` (`build_batch_source`)

- [x] Self-play warm-started from the best supervised checkpoint (`init_checkpoint`), with the same network config
- [x] Lower learning rate (for example 1e-4 to 3e-4), short warmup
- [x] Mix supervised positions into each batch (for example 25%) so the network does not forget what it learned from humans and Stockfish
- [x] Stockfish ladder every N iterations: fine-tuning is kept only if it raises the Elo (first ladder after 15 iterations: 2440 ± 48 vs Stockfish 2400–2600 — flat within noise, see `docs/supervised/09_finetuning.md`)
- [ ] Optional: playout cap randomisation (KataGo): most moves with a cheap search, about 25% with the full search, only those recorded as policy targets
- [x] `docs/supervised/09_finetuning.md`

**Pointers:**

- A warm-started network plays far better than random, so self-play games are longer and fewer per hour. Expect slower iterations than the from-scratch runs.
- If the ladder Elo falls in the first iterations, the learning rate is too high or the supervised mix too low.

**Verdict (2026-12-27):** the first run's `best.pt` lost ~70 Elo (pooled over ~200 games) against the checkpoint it warm-started from, and the final ladder (2480 ± 47) matched the iteration-15 ladder (2440 ± 48): 185 further iterations changed nothing. The gate promoted 18 times on 20-game noise; `policy_kl` sat at ~0.5 every iteration. A second attempt is described in Phase S10.

---



## Phase S10: Fine-tuning, second attempt

**Files:** `configs/alphazero_finetune.toml`, `training/alphazero_config.py` (`LearnerConfig.kl_threshold`, `EvaluationConfig.consecutive_passes`, `EvaluationConfig.anchor_threshold`), `training/learner.py`, `training/trainer.py`, `training/gating.py`

- [x] Gate with statistical power: 40 pairs (80 games, SE ~5.5%) and two consecutive passes before promotion
- [x] Fixed anchor: every evaluation also plays candidate vs the iteration-0 network; promotion requires holding ≥ 50% against it, so drift below the warm start is measured, not hidden by a drifting `best`
- [x] KL cap: `learner.kl_threshold = 0.15` stops an iteration whose mean policy KL crosses it (the first run moved ~0.5 nats per iteration)
- [x] Learning rate 2e-4 → 5e-5
- [x] `docs/supervised/10_finetuning_phase2.md`

**Pointers:**

- Warm-start from the final supervised checkpoint (`checkpoint_203279.pt`) — its val top-1 was still rising at the end; the first fine-tune run's `best.pt` is a noise-selected snapshot and every external test says it is weaker.
- `eval/anchor/score` is the run's health metric: sustained below 0.5 means stop and revert.

---



## Phase S11: Optional, move history in the input

**Files:** `environment/encoding.py`

- [ ] AlphaZero-style input: the last 8 positions (12 piece planes and 2 repetition planes each) plus castling, side to move, move count and fifty-move counter (119 planes); or a cheaper 2 to 4 positions
- [ ] Versioned encoding: `NUM_PLANES` changes break every existing checkpoint, so the version goes into the checkpoint and is checked when loading
- [ ] Storage stays `uint8`; measure the dataset size and loader speed
- [ ] Compare on the ladder with the 20-plane input, same network and data
- [ ] `docs/supervised/11_history.md`

**Pointers:**

- History mostly helps with threats (what the opponent just moved) and repetitions. Expect a modest gain; this is the last phase for a reason.

---



### Milestones

- [x] The supervised value probe: a queen up is clearly positive, a queen down clearly negative (value-head correlation with material +0.92; `docs/supervised/05_supervised_training.md`)
- [x] Beats `MaterialAgent` (the self-play network never did) — by about 560 Elo; mcts@400 sweeps it 100% at 1320/1500
- [x] 50% or more against Stockfish at `UCI_Elo` 1320 (the lowest level) — 100% (bound)
- [x] 50% or more against Stockfish at 1500 — 100% (bound)
- [x] 50% or more against Stockfish at 1800 — 99% at 1700, 95% at 1900 (extended ladder)
- [x] Around 2000 Elo: 50% against Stockfish at 2000, then the match against your friend — **cleared with room to spare**: 85% at 2100, pooled estimate 2400–2500 Elo (2026-12-25)
- [ ] 2600+ Stockfish Elo: the fine-tuning target (S9/S10). First run regressed ~70 Elo vs its warm-start checkpoint (ladder flat: 2440 ± 48 at iteration 15, 2480 ± 47 at the end). Second attempt with a stronger gate, a KL cap and a lower learning rate also stayed within the supervised band (2442 ± 51; −38 Elo vs the warm-start checkpoint, CI [−100, +21]), so the project is concluded without reaching 2600+

---



## Target structure

```
src/chess_reinforce/
├── agents/
│   └── stockfish_agent.py        # S1
├── evaluation/
│   └── elo.py                    # S1, shared with Phase 11
└── supervised/
    ├── sources.py                # S2: streaming readers and filters
    ├── data_preparation.py       # S3: games to positions, split by game
    ├── deduplication.py          # S3: merged openings with move counts and a weight
    ├── shard_writer.py           # S4: records to shards, one .npy file per field
    ├── dataset.py                # S4: PositionDataset.sample_batch, weighted across shards
    ├── evals.py                  # S6: centipawns to values, Stockfish labelling
    ├── config.py                 # S5
    └── trainer.py                # S5
scripts/
├── stockfish_ladder.py
├── download_lichess.py
├── build_dataset.py
├── label_with_stockfish.py
└── train_supervised.py
configs/
├── supervised_small.toml
└── alphazero_finetune.toml
docs/supervised/
data/                             # not in git
```



## References

- [Lichess open database](https://database.lichess.org/) (games, puzzles and the evaluations database)
- [Lichess accuracy and win percentage](https://lichess.org/page/accuracy) (the centipawn to win-probability curve)
- [python-chess: engine communication](https://python-chess.readthedocs.io/en/latest/engine.html) and [PGN parsing](https://python-chess.readthedocs.io/en/latest/pgn.html)
- [Stockfish UCI options](https://official-stockfish.github.io/docs/stockfish-wiki/UCI-&-Commands.html) (`UCI_LimitStrength`, `UCI_Elo`)
- McIlroy-Young et al., *Aligning Superhuman AI with Human Behavior: Chess as a Model System* (KDD 2020), the Maia networks: 6 blocks × 64 channels trained on human games
- [Leela Chess Zero](https://lczero.org/) (training data, network sizes, input planes)
- Wu, *Accelerating Self-Play Learning in Go* (KataGo, 2019), playout cap randomisation
- Silver et al., *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play* (Science, 2018)
