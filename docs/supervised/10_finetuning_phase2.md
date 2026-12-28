# Phase S10: Fine-tuning, second attempt — gating, KL cap and a better anchor

**Files:** `configs/alphazero_finetune.toml`, `src/chess_reinforce/training/alphazero_config.py` (`LearnerConfig`, `EvaluationConfig`), `src/chess_reinforce/training/learner.py` (`train_step`), `src/chess_reinforce/training/trainer.py`, `src/chess_reinforce/training/gating.py`
**Follows:** `docs/supervised/09_finetuning.md` (first run, `runs/alphazero_finetune/20261226-134935`)

## What the first run actually showed

The first fine-tuning run (200 iterations, warm-started from the supervised checkpoint
`runs/supervised/20261225-170132/checkpoint_203279.pt`) finished. Its external evaluation
said the fine-tune did not improve on the checkpoint it started from:

| Test | Result | Elo vs reference | 95% CI |
| --- | --- | --- | --- |
| `best.pt` vs supervised checkpoint, MCTS@100, 50 games (`results/matches/20261226-175231.json`) | +13 =10 −27, 36% | −100 | [−198, −15] |
| Same pair, earlier (`results/matches/20261226-155202.json`) | 43% | −49 | [−126, +23] |
| Same pair, earlier (`results/matches/20261226-161056.json`) | 43% | −49 | [−126, +23] |
| Same pair, MCTS@400 (`results/matches/20261226-155440.json`) | 39% | −75 | — |
| Pooled over ~200 games | ~40% | **≈ −70** | — |
| Ladder, `best.pt`@400, after 15 iterations (`results/ladder/20261226-151814.json`) | 2372 / 2465 / 2492 | — | 2440 ± 48 |
| Ladder, `best.pt`@400, after the full run (`results/ladder/20261227-104842.json`) | 52% / 52% / 37% vs SF 2400 / 2500 / 2600 | — | **2480 ± 47** |

The two ladders (2440 ± 48 at iteration 15, 2480 ± 47 at the end) overlap: **185 further
iterations of self-play changed nothing measurable**, while the direct matches say the run's
`best.pt` is ~70 Elo *below* the checkpoint it warm-started from. The run's own TensorBoard
data explains why:

- **`learn/policy_kl ≈ 0.5` from iteration 1 and flat for 200 iterations.** Each iteration
  moved the policy half a nat away from the previous one — enormous for a fine-tune — and the
  network never settled back.
- **`policy_top1` flat at 70%, `value_loss` flat at ~0.23, draw rate flat at ~10%** across
  32,000 gradient steps: the learner was churning on a plateau, not improving.
- **The gate promoted on noise.** `evaluation.pairs = 10` (20 games per gate match) has a
  score standard error of ~11%; a neutral candidate clears the 0.55 threshold roughly a
  quarter of the time by luck. It did: 18 promotions in 200 iterations, at exactly the luck
  rate. `best.pt` is a snapshot that won a few lucky 20-game matches, not a better network —
  the classic winner's curse, and why the rolling `best` could not see its own drift.

## Changes for the second attempt

Three changes, each targeting one of the failure modes above:

### 1. A gate with statistical power

- `evaluation.pairs: 10 → 40` — 80 games per gate match, standard error ~5.5%. A neutral
  candidate now clears 0.55 less than 1% of the time instead of ~25%.
- **Consecutive passes:** a candidate is promoted only after passing the threshold on two
  consecutive evaluations (state tracked in `trainer.train`). A single lucky 55% no longer
  replaces `best`.
- **Fixed anchor:** `init_checkpoint` is kept aside as a permanent reference
  (`best.pt` at iteration 0 is exactly that). Each evaluation also plays candidate vs anchor
  and records the score; promotion additionally requires not losing to the anchor
  (score ≥ 0.5 over the same match). This makes "worse than where we started" a measured
  event instead of something a drifting `best` hides.

### 2. A KL cap in the learner

`learner.kl_threshold: 0.15` — `train_step` tracks the mean `policy_kl` over the iteration's
steps and stops the iteration early once it crosses the cap (the remaining steps are skipped;
the iteration still logs and evaluates). The first run moved ~0.5 nats per iteration; capping
near 0.15 keeps the fine-tune inside the supervised basin. This is the same mechanism as
PPO's `target_kl` (`training/ppo_trainer.py`), applied to the AlphaZero learner.

### 3. Smaller steps

`learner.learning_rate: 2e-4 → 5e-5`. Fine-tuning from a converged network wants roughly
5–10× below the from-scratch range; at 2e-4 the policy KL was already 0.5 per iteration.

## Which checkpoint to warm-start from

**The final supervised checkpoint (`checkpoint_203279.pt`), not an earlier one.** Two
reasons:

1. The supervised run's validation curve was still improving at the end — val top-1 rose
   from 0.5288 (step 153k) to 0.5317 (step 203k) and value loss fell to its minimum. There
   was no overfitting regime where an earlier checkpoint would be "the best" one.
2. Empirically, the direct matches put the *earlier* supervised checkpoint at about −70 Elo
   against the fine-tuned net, and the fine-tuned net at about 2480 ladder Elo — the same
   band the supervised checkpoint itself ladders at. The fine-tune gained nothing; the
   checkpoint it started from is the strongest artifact available.

The `best.pt` of the first fine-tune run should **not** be used as a warm start: it is a
noise-selected snapshot, and every external test of it says it is weaker than the supervised
checkpoint.

## Running it

```
uv run python scripts/train_alphazero.py configs/alphazero_finetune.toml
```

The keep/discard decision stays the Stockfish ladder on the checkpoints (`docs/supervised/09_finetuning.md`);
the in-run gate is now a sanity check with real statistical weight, not the decision.
Between chunks:

```
uv run python scripts/stockfish_ladder.py --agent mcts:runs/alphazero_finetune/<run>/checkpoint_0040.pt --levels 2400 2500 2600
```

## Expectations and failure pointers

- **`learn/policy_kl` should stay under the cap** (0.15). If it pins at the cap every
  iteration, the effective learning rate is still too high — lower it further.
- **`eval/anchor/score` is the run's health metric.** It should hover at or above 0.5.
  A sustained fall below it means the fine-tune is degrading the supervised knowledge; stop
  and revert to the supervised checkpoint.
- **Fewer promotions is expected and good.** With 80-game gates and the consecutive-pass
  rule, a run with no real signal should show zero or one promotion. Many promotions on a
  ladder that does not move would mean the gate is still selecting noise.
- If this run is also flat on the ladder, the conclusion is that self-play fine-tuning at
  this configuration finds no signal beyond the supervised solution, and the next lever is
  the data/search side (S7 bigger network, S11 move history, play-time search tuning)
  rather than more iterations of the same loop.

## Results (2026-12-28)

The second fine-tuning run (`runs/alphazero_finetune/20261227-112400`) completed 200 iterations. Its TensorBoard metrics show the same plateau as the first run: `learn/policy_kl` stayed near 0.53 per iteration, `learn/policy_top1` stayed flat around 69–70%, and `learn/value_loss` stayed flat around 0.23–0.24. The in-run anchor score hovered around 0.48–0.50, with only a single promotion, and the external ladder and direct match both say the result is within noise of the warm-start checkpoint:

| Test | Result | Δ Elo | 95% CI |
| --- | --- | --- | --- |
| Ladder, `best.pt`@400, SF 2300/2400/2500 (`results/ladder/20261228-140947.json`) | 71% / 53% / 44% | — | **2442 ± 51** |
| `best.pt` vs warm-start checkpoint, MCTS@400, 100 games (`results/matches/20261228-143711.json`) | +33 =23 −44, 44.5% | −38 | [−100, +21] |

This run was better behaved than the first (one promotion instead of 18, and the gate no longer promoted on 20-game noise), but it still did not improve on the supervised checkpoint. The conclusion for this project is that self-play fine-tuning from the supervised solution, at this network size, data mix, and search configuration, does not produce a measurable Elo gain; the project therefore concludes with the supervised + MCTS@400 agent as the strongest artifact.
