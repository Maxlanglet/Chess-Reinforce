# Phase S1: Stockfish ladder (benchmark and Elo)

**Files:** `src/chess_reinforce/agents/stockfish_agent.py`, `src/chess_reinforce/evaluation/elo.py`, `scripts/stockfish_ladder.py`
**Tests:** `tests/unit/test_elo.py`, `tests/integration/test_stockfish_agent.py`

## Problem

Until now every result was relative: "checkpoint B scores 60% against checkpoint A", "the network never beat `MaterialAgent`". Relative results cannot tell whether a change made the agent better in general, and they cannot say how far the 2000 Elo goal is. The supervised track needs one fixed ruler, built before any training, so that every later phase reports an Elo and not only a loss.

The ruler is Stockfish at limited strength: `UCI_LimitStrength` with `UCI_Elo` from 1320 to 3190 (Stockfish 16). Its levels are calibrated against a rating list, so a score against a known level converts into an absolute rating.

## Theory

### From a score to an Elo difference

Elo only models differences. A player rated Δ points above its opponent is expected to score

    E = 1 / (1 + 10^(−Δ/400))

with a win worth 1, a draw ½ and a loss 0. Solved for Δ:

    Δ = −400 · log10(1/score − 1)

50% gives 0, 64% about +100, 75% about +191, 91% about +400. A score against Stockfish at level L anchors the estimate: rating ≈ L + Δ.

### How much to trust one match

Each game is a sample x ∈ {0, ½, 1}. With W wins, D draws, L losses and N games, the score is s = (W + ½D)/N and the spread of one game is

    σ² = [W(1 − s)² + D(½ − s)² + L·s²] / N,    SE = σ / √N

Draws sit close to the mean, so they lower σ: a drawish match is more informative than a decisive one with the same score. Near 50%, one unit of score is about 695 Elo, so:

| Games | SE (no draws) | 95% interval near 50% |
| --- | --- | --- |
| 20 | 0.11 | about ±160 Elo |
| 50 | 0.07 | about ±100 Elo |
| 100 | 0.05 | about ±70 Elo |

The interval is computed on the score and each end is converted separately: the curve is not linear, so away from 50% the interval is asymmetric, wider on the side of the extreme score.

### Scores at 0% or 100%

At 0% the formula gives −∞ and the standard error is 0, so the normal approximation says nothing. The ladder reports a bound instead, with the **rule of three**: if an event never happens in N trials, its 95% upper bound is about 3/N. Fifty losses mean "the true score is below 6%", that is Elo ≤ L − 478. A score within half a game of 0 or 1 is treated the same way.

### Combining levels

Levels near 50% are precise; levels at 0% or 100% only give bounds. The combined estimate is the inverse-variance weighted mean of L + Δ over the levels that are not bounds, so precise levels count more.

### Time control

`UCI_Elo` is calibrated at one time control (see the Stockfish documentation). With less time Stockfish is weaker than its label, with more it is stronger. The ladder uses a fixed **0.1 s per move** (`DEFAULT_TIME_PER_MOVE`). That is faster than the calibration, so the absolute numbers may be somewhat off, but the value never changes: differences between runs stay meaningful. It is saved in every result file.

## Implementation

### `StockfishAgent`

A plain `Agent` (`select_action(board) -> Move`). Everything that is fixed for the agent's life is set in `__init__`: the binary (from `CHESS_STOCKFISH_PATH`), `UCI_Elo` (checked against the engine's min and max), the time per move, `Threads = 1` and a small `Hash`, so strength does not depend on machine load.

- **One process per agent**, started once, not per move.
- **Context manager.** `with StockfishAgent(elo=1500) as stockfish:` closes the engine even if the match raises.
- **Robust close.** `quit()` asks the engine to exit but raises if the engine is already dead; `close()` is idempotent. `close()` tries the first and always calls the second.
- **No leak on bad setup.** If configuring fails (for example an out-of-range Elo), the process is closed before the error propagates.
- **No seed.** Limited strength adds Stockfish's own randomness, which UCI cannot seed. Openings are still seeded through `play_match`.

### `elo.py`

`expected_score(Δ)` and `elo_difference(score)` are inverse functions; `elo_difference` raises outside (0, 1). `estimate(wins, draws, losses)` returns an `EloEstimate` with the score, Δ, the 95% interval and `is_bound`. It takes plain counts, so it does not depend on `match.py` and is shared with Phase 11 of the self-play roadmap. Unfinished games are passed as draws, like `MatchResult.score`.

### The ladder script

    uv run python scripts/stockfish_ladder.py --agent random --levels 1320
    uv run python scripts/stockfish_ladder.py --agent material --levels 1320 1500
    uv run python scripts/stockfish_ladder.py --agent mcts:runs/alphazero/20261109-130210/best.pt@400 --save-pgn

- Agents come from `build_agent`, the same specs as `play_baseline.py`.
- Each level is a `play_match` of `--pairs` pairs (25 pairs = 50 games), both colours, 8 random opening plies, the same seed at every level, so every level sees the same openings.
- Stockfish moves block inside `run_batched`; the network requests of `MCTSAgent` (a `SteppedAgent`) are still batched across the games.
- Levels are played from the lowest up, and the ladder stops after the first 0%.
- The 300-ply limit: unfinished games count as draws and would pull every score towards 50%, which is exactly the "Elo equals this level" answer. Check that `unfinished` is close to 0.
- Output: `results/ladder/<timestamp>.json` (the config including the time per move, per-level results and estimates, the combined estimate) and optionally one PGN per level.

## Results

### Tests

- `test_elo.py` (20 tests): 50% gives 0, 75% gives +190.85, the two functions invert each other, losing mirrors winning, 0 and 1 raise, more games and more draws narrow the interval, the interval is asymmetric away from 50%, a 0% score is a finite bound.
- `test_stockfish_agent.py` (8 tests, skipped without Stockfish): the `Agent` protocol, legal moves (including the only legal move), the board and its move stack are unchanged, a full `play_match` against `RandomAgent`, the process exits after an exception inside `with`, `close()` survives a `SIGKILL`ed engine and can be called twice, an invalid Elo raises without leaking a process.

### Baselines

Stockfish 16, 0.1 s per move, 50 games per level, 8 opening plies, 300-ply limit, seed 0.

| Agent | Level | W / D / L | Unfinished | Score | Elo (95%) | Time |
| --- | --- | --- | --- | --- | --- | --- |
| `random` | 1320 | 0 / 0 / 50 | 0 | 0.0% | ≤ ~842 | 76 s |
| `material` (depth 2) | 1320 | TODO | | | | |
| `mcts:best.pt@400` (self-play, `20261109-130210`) | TODO | TODO | | | | |

- `random` lost every game by checkmate. Its bound only says "far below 1320": the ladder cannot measure it, which is expected.
- Two `random` runs with the same seed gave different games (one had a threefold repetition draw): Stockfish at limited strength is not deterministic.
- TODO: `material` and the self-play checkpoint, and what they mean for S5.

## Lessons

- **A benchmark should fail, not default.** A missing checkpoint must be an error, never random weights with a plausible-looking Elo.
- **Truncation is a bias, not noise.** Unfinished games counted as draws pull every level towards 50%.
- **Extreme scores are bounds.** The first version reported "522 ± 95" after one lucky draw in 50 games; 522 was produced by the clipping rule, not by the agent. Within half a game of 0% or 100%, report a bound.
- **Fix the time control once.** The ladder only measures progress if it does not move.

## Still open

- `material` and the self-play checkpoint on the ladder.
- Below 1320 the ladder has no reference point; `MaterialAgent` and earlier checkpoints play that role, and get an absolute rating once a later model scores against 1320.
- Several Stockfish processes in parallel, if the ladder becomes too slow at the higher levels.
- Phase S8: compare MCTS and Stockfish at the same time per move.
