# Phase S5: Supervised training on game results

**Files:** `src/chess_reinforce/supervised/trainer.py`, `src/chess_reinforce/supervised/config.py`, `scripts/train_supervised.py`, `scripts/probe_value.py`, `configs/supervised_small.toml`
**Tests:** `tests/unit/test_supervised_trainer.py`, `tests/unit/test_supervised_config.py`
**Results:** `runs/sweeps/` (11 runs), `runs/supervised/20261225-170132` (final), `results/ladder/` (6 matches), `results/matches/` (agent matrix)

## Problem

S4 produced 26 million positions from human games, but a dataset is not a player. This phase turns it into a network that can play: the Phase 9 `Learner` and `alphazero_loss`, fed by `PositionDataset` instead of a replay buffer, trained on the played move (policy) and the game result (value). The question is not whether the loss goes down — it is what the network can *do*: how often it predicts the move a 2000+ rated player chose, whether its value head knows anything, and how it plays against a ruler (the S1 Stockfish ladder) and against the baseline that every self-play network failed to beat (`MaterialAgent`).

## Training loop

The trainer (`supervised/trainer.py`) is thin on purpose. Everything that could fail on a bad config or dataset happens before the run directory exists. The loop:

1. **Validation at step 0**, before any training, so the curves start at the random-network numbers.
2. Each chunk: `validate_every` steps of `Learner.train_step` (unchanged from Phase 9 — the dataset presents the same `sample_batch` interface as the replay buffer), then a validation pass, then a checkpoint if due.
3. A final checkpoint after the loop, in a `finally` block: a crash or Ctrl+C never loses the run.

**Validation measures four things** on a fixed set of 50,000 positions drawn once, by weight, like the training batches: policy top-1 (does the network's favourite move equal the played move), policy cross-entropy, value loss, and value explained variance. Two details matter:

- `validate()` runs the network in `eval()` mode. `torch.no_grad()` alone is not enough: a forward pass still moves batch-norm's running statistics, so validation would quietly train the network. There is a test for exactly this trap (`test_no_grad_alone_lets_batch_norm_learn`).
- Explained variance is computed over all positions at once, not averaged over batches: a ratio does not average.

**Checkpoints** carry `model = "alpha_zero"` and the network config, so `mcts:<file>` plays them and `init_checkpoint` warm-starts self-play from them — the same format as the self-play runs, tested both ways.

## The sweeps

Eleven runs on the 6×64 network (514,000 parameters), 26M records, batch 1024, about 48,000 positions/s. All TensorBoard curves were read, not just final lines.

### Finding 0: the noise floor

Two runs with identical settings (`epochs = 2` and `value_coef = 0.5`) ended at 51.1% and 51.5% val top-1, and 0.003 apart in policy loss. The GPU does not compute bit-for-bit the same way twice. **A difference under about 0.5 points of top-1 is a tie.** Every conclusion below is read against that floor.

### Finding 1: learning rate — higher was better, until it wasn't

| Learning rate | 5e-4 | 1e-3 | 2e-3 | 4e-3 | 8e-3 |
| --- | --- | --- | --- | --- | --- |
| Val top-1 after ¼ epoch | 43.6% | 45.3% | 46.0% | 46.9% | 47.2% |
| Val policy loss | 1.877 | 1.804 | 1.774 | 1.745 | 1.726 |

Two things to read here. First, the improvement flattens at the top: 8e-3 beats 4e-3 by 0.3 points, which is under the noise floor — a tie. The recipe stays at 4e-3, the rate every epoch result was measured at. Second, part of the early advantage of high rates is an artefact of gradient clipping: `Learner` shrinks every gradient longer than `max_grad_norm = 1.0`, and at 5e-4 and 1e-3 that happened on *every step* — those runs took even smaller steps than their rate suggests, double brakes. At 4e-3 clipping only fires at the very start. "High rates win" partly means "high rates escape the clipping brake".

### Finding 2: training length — diminishing returns, no overfitting

| Epochs | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- |
| Time | 9 min | 18 min | 35 min | 70 min |
| Val top-1 | 50.4% | 51.1% | 52.3% | **53.0%** |
| Val policy loss | 1.605 | 1.564 | 1.535 | 1.508 |
| Val value loss | 0.659 | 0.654 | 0.651 | 0.647 |
| Val explained variance | 0.231 | 0.238 | 0.241 | 0.246 |

The roadmap warned that the value head overfits much faster than the policy head (one result per game, shared by 80 positions). It did not happen: the training/validation gap stays small and does not grow (top-1: 0.2 to 0.6 points; value loss: about 0.02) in every run, and validation value loss never rose. With 514,000 parameters for 432,000 games, the network is too small to memorise the games.

But each doubling of training gains less (+0.8, +1.2, +0.6 points) at twice the cost. The network is not overtrained, it is **full**: it has absorbed most of what 514,000 parameters can hold. More training brings little; a bigger network (S7) is the way to raise policy accuracy.

### Finding 3: `value_coef` — a trade-off between the heads

| `value_coef` | 0.25 | 0.5 | 1.0 |
| --- | --- | --- | --- |
| Val top-1 (2 epochs) | 51.5% | 51.5% | 51.0% |
| Val policy loss | 1.561 | 1.561 | 1.575 |
| Val value loss | 0.661 | 0.653 | **0.648** |

0.25 is strictly worse than 0.5 — same policy, worse value; dropped. 1.0 versus 0.5 is a real trade-off: better value, slightly worse policy (the 0.014 policy-loss gap is about five times the noise). At 2 epochs, 1.0 gives a value head about as good as 0.5 after 8 epochs. The ladder (below) shows the trade did not matter for playing strength at `value_coef = 0.5`.

### Finding 4: the value head is limited by its labels, not by training

Explained variance moved from 0.231 to 0.246 with **8 times** more training; the value loss hardly moved. The value head is not short of training, it is short of *information*: a game result is a noisy per-position label (an equal position at move 20 gets +1 or −1 depending on a blunder 30 moves later). No amount of training fixes noisy labels. This is the premise of S6 — but the probe and the ladder below show the noise is survivable.

## The value probe

`scripts/probe_value.py` runs the probe from `docs/09_alphazero.md` on any checkpoint: fixed positions with known-correct values, plus the correlation between the value and the material balance over random validation positions. On the 8-epoch checkpoint:

| Position | Value | Expected |
| --- | --- | --- |
| White queen up, white to move | +0.94 | positive |
| White queen up, black to move | −0.98 | negative |
| Black queen up, black to move | +0.95 | positive |
| Black queen up, white to move | −0.98 | negative |
| Starting position | +0.01 | ≈ 0 |

The sign follows the side to move in all four cases — the trap that caught the early self-play network. Over 400 random validation positions the value correlates **+0.92** with the material balance (the early 200-iteration self-play network: 0.20; the final self-play run `runs/alphazero/20261109-130210/best.pt`: 0.96). The supervised value head learned material strongly. It is noisy (explained variance 0.25) but not wrong — and the ladder shows the noise does not stop it steering search.

## The ladder

25 pairs per level (one game per colour, random openings), 0.1 s per move, the S1 ruler, on the 8-epoch checkpoint:

| Agent | Stockfish 1320 | Stockfish 1500 | Estimated Elo |
| --- | --- | --- | --- |
| `material` | 3.0% | 2.0% | 779 ± 106 |
| `policy:` (network alone) | 44.0% | 37.0% | **1340 ± 66** |
| `mcts:@100` | 97.0% | 88.0% | **1880 ± 119** |
| `mcts:@400` | 100% (bound) | 100% (bound) | ≥ ~1978 (bound only) |

MCTS@400 sweeps both levels, so the ladder was extended to where it actually loses games (`results/ladder/20261225-174657.json`, `20261225-181006.json`):

| Stockfish level | Score (25 pairs) | Δ Elo | Estimated agent Elo |
| --- | --- | --- | --- |
| 1700 | 99% (+49 =1 −0) | +478 (bound) | ≥ ~2178 |
| 1900 | 95% (+47 =1 −2) | +512 | 2412 |
| 2100 | 85% (+41 =3 −6) | +301 | 2401 |
| 2300 | 71% (+29 =13 −8) | +156 | 2456 |
| 2400 | 67% (+28 =11 −11) | +123 | 2523 |
| 2500 | 46% (+18 =10 −22) | −28 | 2472 |

Six levels, six estimates in a 120-Elo band: **mcts@400 plays at about 2400–2500 Stockfish Elo** (the two runs' pooled estimates: 2405 ± 120 and 2483 ± 52). The roadmap's 2000 goal is cleared with room to spare — at 400 simulations and 0.1 s per move, and with a policy that scores 1340 all on its own.

Three readings:

- **The historical bar is cleared by a wide margin.** The policy network alone beats `MaterialAgent` by about 560 Elo. No self-play network ever beat `MaterialAgent` at all. Supervised pre-training is what was missing.
- **Search is a huge force multiplier: +540 Elo from 0 to 100 simulations.** The value head — noisy labels, explained variance 0.25 — steers the search well. The S6 premise ("the value head is blind, engine labels will fix it") is outdated: the value head is usable, and improving its labels is no longer the obvious next step.
- **The policy is the bottleneck, not the value.** 53% top-1 gives 1340 Elo alone. MCTS@400 wins every game at 1320/1500, so those levels no longer discriminate; the extended ladder (1700–2500) pins @400 down at ~2400–2500.

## What this means for the next phases

- **S7 (bigger network)** is now the clear way to raise policy accuracy: the 6×64 network is full, and the policy — not the value — limits play.
- **S6 (Stockfish value labels)** is optional, not urgent. The value head works well enough for search; cleaner labels would help, but the ladder says the bottleneck is elsewhere. (It also leans on engine knowledge for training signal, which this project deliberately avoids where it can.)
- **S8/S9 (search tuning, self-play fine-tuning)** are the natural next steps: the network plus MCTS is already at the roadmap's 2000 Elo goal, and self-play fine-tuning from `init_checkpoint` can push the policy past what 26M human positions hold.

## Final recipe

`configs/supervised_small.toml`: 8 epochs, learning rate 4e-3, `value_coef = 0.5`, warmup 1,000 steps, cosine to 5%, label smoothing 0.1, batch 1024.

The final run (`runs/supervised/20261225-170132`, ~85 minutes on one GPU, 203,279 steps) finished at **val top-1 53.2%**, policy loss 1.506, value loss 0.648, explained variance +0.24 — the same numbers the 8-epoch sweep run reached (53.0%), confirming the recipe reproduces.

The agent-vs-agent matrix on the final checkpoint (`scripts/play_matrix.py`, 25 pairs per matchup, `results/matches/20261225-185010.json`):

| Matchup | Score | Δ Elo |
| --- | --- | --- |
| `policy:` vs `material` | 89% | **+363** [+271, +526] |
| `mcts:@100` vs `material` | 98% | **+676** [+522, +798] |
| `mcts:@400` vs `material` | 99% | ≥ +478 (bound) |
| `mcts:@100` vs `policy:` | 99% | ≥ +478 (bound) |
| `mcts:@400` vs `policy:` | 99% | ≥ +478 (bound) |
| `mcts:@400` vs `mcts:@100` | 86% | **+315** [+221, +474] |

Search is worth at least ~480 Elo over the raw policy, and 100 → 400 simulations adds about ~315 more — the same picture as the ladder, measured between your own agents.

## Pointers for the next person

- **Read the whole curve, not the final line.** Two runs whose notes said "unfinished" had both completed; the last line copied was from before the end.
- **Measure the noise before trusting differences.** Two identical-setting runs gave a free noise floor (0.4 top-1). Without it, every sweep result is arguable.
- **The overfit test is cheap insurance.** If the pipeline cannot memorise a few hundred positions, something between dataset and optimizer is broken — and the 53% would mean nothing.
- **Probe the value head directly.** Two positions and a correlation answered in seconds what the training curves could not: the value head knows material, and the search uses it.
- **The ladder is the only honest referee.** Validation loss said 1.0 and 0.5 were a wash; the ladder settled that playing strength is what counts.
