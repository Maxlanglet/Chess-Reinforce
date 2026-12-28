# Phase S9: Self-play fine-tuning from a supervised checkpoint

**Files:** `configs/alphazero_finetune.toml`, `src/chess_reinforce/training/trainer.py` (`build_batch_source`), `src/chess_reinforce/training/replay_buffer.py` (`MixedBatchSource`), `src/chess_reinforce/training/alphazero_config.py` (`SupervisedMixConfig`), `scripts/stockfish_ladder.py` (keep/discard)
**Tests:** `tests/unit/test_replay_buffer.py` (`MixedBatchSource`), `tests/unit/test_trainer.py` (supervised mix), `tests/unit/test_alphazero_config.py` (shipped configs)

## Problem

The supervised network (S0–S5, `runs/supervised/20261225-170132/checkpoint_203279.pt`, val top-1 53.2%) plays at 1340 ± 66 Elo on its own and, with MCTS@400, ladders at about 2400–2500 Stockfish Elo. Self-play from scratch taught the search nothing new on top of that value head (docs/09: "bootstrapping cannot invent knowledge"), but self-play *from this checkpoint* has a job the supervised data cannot do: generate positions the network itself reaches, and improve the search's targets there. The risk is the reverse one — 200 iterations of self-play on top of 8 epochs of human games can erase what the supervised training taught, especially the value head's knowledge of material (correlation +0.92).

## What already existed

Warm-starting the Phase 9 pipeline needed no new machinery:

- `AlphaZeroConfig.init_checkpoint` + `build_network`: loads a `model = "alpha_zero"` checkpoint into the network before training. The supervised trainer saves exactly that format, and the two were tested to interoperate (`tests/unit/test_supervised_trainer.py`, `tests/unit/test_trainer.py::test_warm_start_loads_the_checkpoint_weights`).
- `Learner.train_step` takes any `BatchSource`, and `PositionDataset` (S4) implements the same protocol as `ReplayBuffer`.

The only missing piece was the anti-forgetting anchor: a way to draw some of every batch from the supervised dataset while the rest comes from the replay buffer.

## Design

### MixedBatchSource

`Learner` consumes one `BatchSource`. `MixedBatchSource` wraps two of them: each batch row is drawn from the dataset with probability `fraction` and from the buffer otherwise. Rows are assigned per row, so the mix is exact in expectation and the batch size never changes. `ReplayBuffer` samples without replacement, so each source is capped at what it holds and the leftover rows go to the other source; the mix stays exact as long as the two sources together cover the batch.

Wiring: `AlphaZeroConfig.supervised_mix` (`None` = self-play only, so every existing config keeps its behaviour), built by `trainer.build_batch_source`, passed into `run_iteration` and then `train_step`. The dataset import happens only when a mix is configured, so runs without one do not touch the shard files.

Why ~25%: catastrophic-forgetting mitigations in the literature replay old data at 10–50% of batches. 25% anchors the supervised knowledge without starving self-play of its own data — and early in the run, when the buffer is nearly empty and full of the warm-started net's own positions, the supervised fraction is the only external signal there is.

### The config

`configs/alphazero_finetune.toml`, decisions and their reasons:

| Setting | Value | Reason |
|---|---|---|
| `init_checkpoint` | the 8-epoch supervised checkpoint | val top-1 53.2%; architecture must match (strict `load_state_dict`) |
| `iterations`, `steps_per_iteration` | 200 × 320 | same replay ratio (~4) as the from-scratch small config |
| `mcts.num_simulations` | 200 | the search's quality sets every training target; 2× the small config, at the cost of speed |
| `learner.learning_rate` | 2e-4 | the fine-tuning range 1e-4–3e-4, 5× below the from-scratch 1e-3 |
| `learner.warmup_steps` | 100 | short; the schedule then decays over the remaining 63,900 steps |
| `self_play.q_weight`, `truncation_scale` | 0.5, 5.0 | the improved targets from docs/09 |
| `supervised_mix.fraction` | 0.25, smoothing 0.1 | the anchor; smoothing as in the supervised run |
| `evaluation.gating` | false | 40-game matches are noise (docs/09); the ladder is the real keep/discard test |
| `buffer.capacity` | 400,000 | ~20 iterations of games |

### Keep or discard: the ladder, not the gate

The run saves a checkpoint every 10 iterations. After each chunk, `scripts/stockfish_ladder.py` measures the checkpoint against Stockfish; training continues only while the ladder Elo holds or rises. In-run evaluation matches against `best.pt` are kept as a cheap sanity signal, not a decision.

## Running it

```
uv run python scripts/train_alphazero.py configs/alphazero_finetune.toml
```

Between chunks (every `checkpoint_every` × `iterations` iterations, or on demand):

```
uv run python scripts/stockfish_ladder.py mcts:runs/alphazero_finetune/<run>/checkpoint_0040.pt
```

## Expectations and failure pointers

- **Iterations are slower than the from-scratch runs.** A warm-started network does not blunder, so games run longer and finish less often; the from-scratch 200-iteration reference was 9.5 h at 32 games and 100 simulations. Budget the night accordingly, and ladder mid-run rather than only at the end.
- **Policy top-1 may dip at first.** Self-play targets differ from Stockfish-labelled human positions; a lower top-1 with a rising ladder Elo is progress, the reverse is not.
- **If the ladder Elo falls early:** the learning rate is too high, or the supervised fraction too low. Lower `learning_rate` toward 1e-4 or raise `supervised_mix.fraction` and restart from the supervised checkpoint (not from the degraded one).
- **Watch `learn/grad_clipped`:** gradient clipping fired on 70–100% of steps in the from-scratch runs (docs/09); at 2e-4 it should be rarer, and if it is not, the batch mix may be fighting itself.

## Results

The first fine-tuning run (`runs/alphazero_finetune/20261226-134935`) was laddered after 15 iterations — the point where in-run evaluation last promoted `best.pt` (55% vs the previous best). 25 pairs per level, 0.1 s per move, Stockfish 2400–2600 (`results/ladder/20261226-151814.json`):

| Stockfish level | Score (25 pairs) | Δ Elo | Estimated agent Elo |
| --- | --- | --- | --- |
| 2400 | 46% (+14 =18 −18) | −28 | 2372 |
| 2500 | 45% (+16 =13 −21) | −35 | 2465 |
| 2600 | 35% (+10 =15 −25) | −108 | 2492 |

**Estimated Elo 2440 ± 48** — statistically indistinguishable from the warm-start checkpoint's 2400–2500 band. After 15 iterations the fine-tune had not yet moved the needle: the ladder is flat within noise, exactly the regime where the keep/discard rule says "keep training, nothing lost yet". The confidence interval is wide (±48 from 150 games), so a real gain of up to ~50 Elo would still hide in here; a longer run laddered at the same levels is what would tell.

**Update (2026-12-27):** the run completed 200 iterations. The final ladder of `best.pt`@400 came back at **2480 ± 47** (`results/ladder/20261227-104842.json`) — the same band as at iteration 15, so the remaining 185 iterations changed nothing measurable. Worse, direct matches against the warm-start checkpoint (50 games each, `results/matches/20261226-*.json`, pooled ~40% over ~200 games) put `best.pt` about **70 Elo below** the checkpoint it started from. The in-run gate promoted 18 times on 20-game noise (`policy_kl` sat at ~0.5 every iteration, top-1 and value loss never moved). See `docs/supervised/10_finetuning_phase2.md` for the diagnosis and the second attempt.

**Final external evaluation (2026-12-28):** a fresh ladder of the same `best.pt`@400 against Stockfish 2300/2400/2500 came back at **2442 ± 51** (`results/ladder/20261228-140947.json`), and a direct match against the warm-start checkpoint (`results/matches/20261228-143711.json`) scored 44.5% (Δ −38 Elo, 95% CI [−100, +21]). These results are consistent with the earlier ladders and matches: self-play fine-tuning did not produce a measurable improvement over the supervised checkpoint.
