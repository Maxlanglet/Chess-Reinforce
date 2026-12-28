# Phase 5: Actor-Critic and PPO

**Files:** `models/actor_critic.py`, `models/blocks.py`, `models/registry.py`, `algorithms/ppo.py`, `training/ppo_trainer.py`, `training/rollout.py`, `training/session.py`, `training/cli.py`, `training/training_config.py`, `scripts/train_ppo.py`
**Tests:** `tests/unit/test_ppo.py`, `tests/unit/test_ppo_trainer.py`

## Problem

Phase 4 proved that the pipeline works end to end, and measured why REINFORCE learns slowly. Two of its four problems are about the algorithm, not about chess:

- **Credit assignment.** Every move of a won game got the same +1, including its blunders. A single game said almost nothing about which move mattered.
- **One gradient step per batch.** Each batch of 32 games (about 4,500 positions) was used for exactly one Adam step and then thrown away. An iteration spent about 5 s playing and 0.03 s learning.

This phase fixes both without changing the opponent (`RandomAgent`), the reward (+1, 0, −1 at the end of the game) or the encoding. A **critic** (a value head) gives every position an estimate of the expected result, so each move can be credited for how much it changed that estimate. **PPO** makes it safe to reuse the same batch for several passes of minibatch updates.

The other two Phase 4 problems, sparse reward and a random opponent, are left for self-play and search (Phases 6 to 9).

## Theory

### Value function and advantage

The critic learns `V(s)`, the expected final result from position `s`, from the point of view of the side to move: +1 means "I expect to win", −1 "I expect to lose". With it, the advantage of a move is

```
A_t = G_t − V(s_t)
```

This is the Phase 4 baseline, but **per position** instead of one mean for the whole batch. A win from a position the critic already rated as +0.9 teaches little; a win from a position rated −0.5 teaches a lot. This is A2C (Advantage Actor-Critic). In the code it is the `gae_lambda = 1` case of GAE below, which `test_gae_matches_hand_computation` checks against `z − V`.

### Generalized Advantage Estimation (GAE)

`G_t − V(s_t)` still uses the final result of the whole game, so its variance is as high as in REINFORCE. The other extreme is the one-step **TD error**:

```
δ_t = r_t + γ · V(s_{t+1}) − V(s_t)
```

It only asks whether the position after the move is better than the position before it. Its variance is low, but it is only as good as the critic. GAE mixes the two with a weight `λ`:

```
A_t = δ_t + (γλ) · δ_{t+1} + (γλ)² · δ_{t+2} + …
```

| `λ` | Advantage | Bias / variance |
| --- | --- | --- |
| 0 | `δ_t` (one-step TD) | Trusts the critic completely: low variance, biased while the critic is wrong |
| 1 | `G_t − V(s_t)` (Monte Carlo) | Ignores the critic for the target: unbiased, high variance |
| 0.95 (default) | Exponentially weighted mix | Mostly the critic for nearby steps, the real result for distant ones |

The critic's training target is the **λ-return** `R_t = A_t + V(s_t)`.

In this project the reward is 0 on every move except the agent's last one, and `γ = 1`. For every move but the last, `δ_t = V(s_{t+1}) − V(s_t)`: the move is credited with how much it changed the critic's opinion. Only the last move sees `z` directly: `δ_{T−1} = z − V(s_{T−1})`.

### The PPO clipped objective

After one gradient step the policy has changed, so the batch was no longer sampled from it (Phase 4, "Why sampling matters"). PPO corrects for this with the **probability ratio** between the new policy and the policy that played the games:

```
r_t(θ) = π_θ(a_t | s_t) / π_old(a_t | s_t)
```

and limits how far a single batch can move the policy by clipping that ratio:

```
L_clip = − mean_t [ min( r_t · A_t,  clip(r_t, 1 − ε, 1 + ε) · A_t ) ]
```

Once a move's probability has risen by more than `ε = 20%` (for a positive advantage) or fallen by more than 20% (for a negative one), the clipped term is constant and the gradient through it is 0. The batch can then be reused for several epochs: each extra epoch can only push the policy a bounded distance from the one that collected the data.

The full loss adds the critic and the entropy bonus:

```
loss = L_clip + c_v · mean_t (V(s_t) − R_t)²  −  β · mean_t H(π_θ(· | s_t))
```

## Implementation

### Network: `ActorCriticNetwork`

```
(batch, 20, 8, 8)
  → conv_layers: Conv 3×3 20 → 64, ReLU, then 3 × [Conv 3×3 64 → 64, ReLU]   (shared trunk)
  ├─ policy head: Conv 1×1 64 → 73, Flatten                           → (batch, 4672) logits
  └─ value head:  Conv 1×1 64 → 4, ReLU, Flatten, Linear 256 → 64, ReLU,
                  Linear 64 → 1, Tanh, squeeze                        → (batch,) value in [−1, 1]
```

- The trunk is the same `conv_layers` block as `PolicyNetwork` (moved to `models/blocks.py` so both networks share it). The policy head is identical, so the action layout of Phase 3 is unchanged.
- The value head first shrinks the 64 channels to 4 with a 1×1 convolution and then uses a small fully connected layer. This is a scaled-down version of the AlphaZero value head. The `tanh` keeps the output in the same range as the result `z`.
- `forward` returns `(logits, value)`. `policy_logits(planes)` returns the logits only, so `PolicyAgent` can play with either network without knowing which one it has (`PolicyModel = PolicyNetwork | ActorCriticNetwork`).
- `models/registry.py` maps the name stored in each checkpoint (`"policy"` or `"actor_critic"`) to its class. `load_policy_network` rebuilds the right network from any run, and checkpoints without a `"model"` key are treated as REINFORCE policy networks.

### From a game to training data

Collecting games is shared with REINFORCE: `training/rollout.py` plays `games_per_iteration` games with a sampling `PolicyAgent` against `RandomAgent` and returns a `Rollout`. Compared with Phase 4, the rollout also keeps each game's result `z` (`outcomes`) and its number of agent positions (`lengths`), because GAE needs the positions of one game in order, game by game.

`snapshot()` then runs the network **once** over the whole batch, before any update, and stores:

1. `old_log_probs`: `log π_old(a_t | s_t)` of the moves that were actually played. These stay fixed for all the epochs.
2. The critic's values, split back into games with `torch.split(values, rollout.lengths)`.
3. For each game, rewards `[0, …, 0, z]` and `compute_gae(rewards, values, γ, λ)`, which loops backwards over the game and returns the advantages and the λ-returns.

Details that are easy to get wrong:

- **Whose value is it?** `agent_positions` only keeps the agent's own moves, so every value, reward and advantage is from the agent's point of view, and "the next position" is the agent's next turn, two plies later. The opponent's move in between is part of the environment, as in Phase 4. No sign flipping is needed in GAE. That changes in Phase 6, where both sides are the same network.
- **The value after the last position is 0.** `compute_gae` uses `last_value = 0.0`. For a checkmate or a draw this is correct: the game is over. For a game **truncated** at `max_plies` it is not: the game did not end, and the correct target would bootstrap from `V` of the last position. Here a truncated game is treated as a draw, exactly as in REINFORCE.
- **Advantages are normalised per minibatch.** `normalize_advantages` (from Phase 4) is applied to each minibatch's advantages in `learn()`, not once to the whole batch. The λ-returns used as value targets are not normalised.
- **The skip rule is inherited.** An iteration with no decisive game is skipped (`rollout.has_decisive_game`, `test_all_truncated_batch_is_skipped`). With a critic this is no longer strictly necessary: in an all-draw batch the advantages are `0 − V(s)`, not all zero, and they would still teach the critic that these positions are drawn. In the run below no iteration was skipped, so it made no difference.

### The loss: `ppo_loss`

`ppo_loss(network, states, masks, actions, old_log_probs, advantages, returns, ...)` computes the masked distribution with the same `mask_logits` as `PolicyAgent`, then the clipped policy loss, the MSE value loss and the entropy, and returns the total loss plus diagnostics:

| Diagnostic | Meaning | Healthy range |
| --- | --- | --- |
| `policy_loss` | The clipped objective | Small, around 0 (advantages are normalised) |
| `value_loss` | MSE between `V(s)` and the λ-returns | Falling, or stable |
| `entropy` | Mean entropy of the masked policy | Falling slowly, not collapsing |
| `approx_kl` | `mean(log π_old − log π_new)`, how far the policy moved | Below `target_kl` |
| `clip_fraction` | Share of positions where the ratio left `[1 − ε, 1 + ε]` | Roughly 0.1 to 0.3 |
| `explained_variance` | `1 − Var(R − V) / Var(R)`: 1 = perfect critic, 0 = no better than the mean | Rising towards 1 (see the caveat below) |

The tests pin down each part of the objective:

- `test_unchanged_policy_has_ratio_one`: before any update, the ratio is exactly 1, nothing is clipped, the KL is 0 and the policy loss is `−mean(A)`.
- `test_clipped_ratio_gives_no_policy_gradient`: with the old log-probs shifted so that the ratio is about 2.7, every term is clipped and the policy head gets **no gradient at all**. This is the property PPO relies on.
- `test_update_moves_probability_with_advantage_sign`: the sign test from Phase 4. One SGD step raises the probability of the played move for `A = +1` and lowers it for `A = −1`.
- `test_value_loss_fits_returns`: 50 Adam steps cut the value loss by more than 10×, so the value head can learn a target.
- `test_explained_variance_handles_single_position`: see "Lessons" below.

### Training loop: `ppo_trainer.py`

```
setup (training/session.py): run folder, seeds, network, Adam, TensorBoard writer, config.json

for each iteration:
    rollout = collect_games(...)                      # 64 sampled games vs RandomAgent
    if the batch has a decisive game:
        old_log_probs, advantages, returns = snapshot(...)
        for epoch in range(ppo_epochs):
            for each shuffled minibatch of minibatch_size positions:
                ppo_loss → backward → clip_grad_norm_ → Adam step
            if mean approx_kl of this epoch > target_kl: stop
    log metrics (x-axis: games played)
    every eval_every iterations: greedy agent vs RandomAgent
    every checkpoint_every iterations: save network and optimizer state
final evaluation; a checkpoint is also saved in a finally block
```

- **Early stopping on KL.** PPO's clip limits each position's ratio, but many epochs over the same data can still drift the policy as a whole. After each full epoch, the mean `approx_kl` of its minibatches is compared with `target_kl`, and the remaining epochs are skipped if it is exceeded. The check runs after the epoch, so the last epoch can overshoot the target.
- **Shared infrastructure.** Phase 4's trainer was split up: `rollout.py` (play games), `session.py` (run folder, network from the registry, optimizer, writer, evaluation, checkpoints) and `cli.py` (every config field becomes a `--option`). The REINFORCE and PPO trainers now only differ in how they learn from a rollout, so their logs, evaluation and checkpoints can be compared directly.
- **TensorBoard's x-axis is games played**, not iterations, so runs with different `games_per_iteration` can be compared on the same chart. The two Phase 4 runs were logged by iteration, so in TensorBoard their x-axis must be multiplied by 32 or 64.
- `describe_update` prints one line per logged iteration: epochs run, value loss, explained variance, KL, clip fraction and entropy.

New TensorBoard metrics, next to the `train/`, `eval/`, `time/` and `weights/` groups of Phase 4:

| Group | Metrics |
| --- | --- |
| `ppo/` | `epochs`, `policy_loss`, `value_loss`, `entropy`, `approx_kl`, `clip_fraction`, `explained_variance`, `grad_norm` (all averaged over the iteration's minibatches) |

### Configuration

`PPOConfig` extends `TrainConfig`, so every Phase 4 field still exists. Changed defaults and new fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `learning_rate` | 3e-4 | Adam learning rate (REINFORCE: 1e-3) |
| `entropy_coef` | 0.001 | `β` (REINFORCE: 0.01, lowered after Phase 4) |
| `gae_lambda` | 0.95 | `λ` in GAE |
| `clip_epsilon` | 0.2 | `ε` in the clipped objective |
| `ppo_epochs` | 4 | Maximum passes over each batch |
| `minibatch_size` | 256 | Positions per gradient step |
| `value_coef` | 0.5 | `c_v`, weight of the value loss |
| `target_kl` | 0.03 | Early-stopping threshold on the mean KL of an epoch |
| `output_dir` | `runs/ppo` | |

```bash
make train-ppo ARGS="--games-per-iteration 64 --learning-rate 1e-3"
```

### Playing checkpoints: `agents/factory.py`

PPO and REINFORCE checkpoints are both loaded with the `policy:` spec; the registry picks the right class. After the first evaluation matches (below), the factory was changed so that **`policy:` now samples** instead of playing greedily. `policy:` and `policy-sample:` currently build the same agent, so greedy matches between checkpoints can no longer be played from the command line. This is the roadmap item "Add randomness between policy agents". Greedy evaluation still happens during training (`session.evaluate`).

## Results

Run `runs/ppo/20261103-205551`: `--games-per-iteration 64 --learning-rate 1e-3`, all other values at the `PPOConfig` defaults. That is 500 iterations × 64 games = 32,000 training games against `RandomAgent`, 44 minutes on the GPU. No iteration was skipped.

It is compared with the two REINFORCE runs of Phase 4:

| Run | Games per iteration | Learning rate | `entropy_coef` | Training games | Time |
| --- | --- | --- | --- | --- | --- |
| REINFORCE `20261102-191700` | 32 | 1e-3 | 0.01 | 16,000 | 38 min |
| REINFORCE follow-up `20261103-164455` | 64 | 3e-3 | 0.001 | 32,000 | 65 min |
| PPO `20261103-205551` | 64 | 1e-3 | 0.001 | 32,000 | 44 min |

This is not a controlled experiment: the learning rates differ. The REINFORCE follow-up is the closest comparison (same batch size and entropy coefficient).

### Win rate per training game

Training win rate (sampling agent against `RandomAgent`) over the 2,000 training games up to each point:

| Training games | REINFORCE | REINFORCE follow-up | PPO |
| --- | --- | --- | --- |
| 2,000 | 8% | 8% | 11% |
| 4,000 | 8% | 7% | 24% |
| 8,000 | 35% | 10% | 46% |
| 16,000 | 27% | 44% | **71%** |
| 32,000 | | 48% | **83%** |

PPO reaches the follow-up's final win rate (48%) after about 8,000 games, four times fewer. The greedy evaluation score (40 games every 25 iterations) went from 44% at the start to 71% after about 5,000 games, and stayed between 83% and 91% from about 11,000 games onwards.

PPO is also faster per game than REINFORCE at the same batch size: 44 minutes against 65 for the same 32,000 games. Games ended sooner because the agent mated sooner (average length 290 plies in the first 50 iterations, 107 in the last 50), and playing still dominates the time. Learning took 0.29 s per iteration at the start and 0.07 s at the end, against 3 to 10 s of playing, even with up to 4 epochs of minibatch updates.

### Training curves

Averages per range of iterations (64 games per iteration):

| Iterations | Wins / 64 | Game length | Entropy | Epochs run | `approx_kl` | `clip_fraction` | Explained variance | `grad_norm` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0–49 | 9.3 | 290 | 2.74 | 3.4 | 0.020 | 0.24 | +0.10 | 0.32 |
| 50–99 | 24.4 | 227 | 2.27 | 2.3 | 0.028 | 0.28 | +0.42 | 0.67 |
| 100–199 | 35.2 | 174 | 1.50 | 2.0 | 0.031 | 0.25 | +0.55 | 0.92 |
| 200–299 | 45.8 | 134 | 1.09 | 2.0 | 0.034 | 0.22 | +0.62 | 1.01 |
| 300–399 | 49.3 | 117 | 0.84 | 2.0 | 0.033 | 0.19 | +0.64 | 1.01 |
| 400–499 | 51.6 | 109 | 0.79 | 2.0 | 0.032 | 0.18 | +0.69 | 1.00 |

- **The KL target set the number of epochs.** 443 of the 500 iterations stopped after 2 epochs, 21 ran 3 and 35 ran all 4 (all of them in the first 72 iterations). `ppo_epochs = 4` was rarely reached: with a learning rate of 1e-3, two passes over a batch already move the policy by about `target_kl`.
- **Gradient clipping is active now.** In Phase 4, `grad_norm` never reached `max_grad_norm = 1.0`. Here the average reached 1.0 from iteration 200 onwards, and 32% of iterations averaged above it. The value loss adds its own gradient, and the policy is no longer near uniform.
- **The entropy fell steadily without collapsing**: 2.74 → 0.79. In Phase 4 it stayed flat around 2.9.

### The policy is no longer uniform

Entropy measured on 200 positions from random games, as in Phase 4 (uniform: 3.32):

| Network | Policy entropy | Average probability of its favourite move |
| --- | --- | --- |
| Untrained | 3.32 | 0.05 |
| REINFORCE, 16,000 games | 3.15 | 0.11 |
| REINFORCE follow-up, 32,000 games | **0.05** | **0.98** |
| PPO after 50 iterations (3,200 games) | 2.23 | 0.35 |
| PPO after 500 iterations (32,000 games) | 0.50 | 0.83 |

After 3,200 games PPO already had a clearer preference than REINFORCE after 16,000. After 32,000 games the PPO policy is sharp but not deterministic.

The REINFORCE follow-up from Phase 4 **collapsed**: it plays its favourite move with 98% probability. This is the failure the entropy bonus exists to prevent, and it appeared once the bonus was lowered and the learning rate raised, with nothing limiting how far one update can move the policy. PPO used the same `entropy_coef = 0.001` and did not collapse: the clip and the KL stop bound every update.

### Greedy and sampling against `RandomAgent`

100 games each (50 pairs), 300-ply limit, seed 0:

| Network | Greedy | Sampling |
| --- | --- | --- |
| Untrained | 49.5% | 47.0% |
| REINFORCE, 16,000 games | 72.5% | 57.5% |
| REINFORCE follow-up, 32,000 games | 69.0% | 65.0% |
| PPO, 3,200 games | 65.0% | 57.0% |
| PPO, 32,000 games | **89.0%** (+78 =17 −0, 5 unfinished) | **93.0%** (+86 =7 −0, 7 unfinished) |

A 200-game greedy match (`results/matches/20261103-214859`) gave 90.75% (+168 =13 −5, 14 unfinished).

- **For PPO, sampling beats greedy.** In Phase 4 it was the other way round: greedy play flattered a near-uniform policy. Now the policy itself is strong, so sampling mostly plays the favourite move anyway, and the randomness breaks the repetitions that a deterministic policy walks into. Draws fell from 41 (REINFORCE, greedy) to 17 (PPO, greedy) and 7 (PPO, sampling).
- **The collapsed REINFORCE policy is not strong.** Near-deterministic, it still scores only 65–69%. Being confident is not the same as being right.

### Head to head

| Match | Games | Result (first agent's view) | Score |
| --- | --- | --- | --- |
| PPO vs REINFORCE, both greedy (`20261103-214916`) | 200 | +100 =0 −100 | 50% |
| PPO vs REINFORCE, both sampling (`20261104-160440`) | 200 | +151 =23 −5, 21 unfinished | **86.5%** |
| `MaterialAgent` (depth 2) vs PPO greedy (`20261103-215156`) | 100 | +88 =11 −1 | 93.5% for `MaterialAgent` |

- **The greedy match measured nothing.** Its 200 games are **2 distinct games**, each played 100 times: with two deterministic agents and a fixed starting position, every pair of games is identical. Each side won every game it played as White. The 50% score is an artefact, and that is why `policy:` now samples.
- **With sampling, PPO is clearly stronger.** It won 76 of 100 games as White and 75 as Black. Of the 200 games, 156 ended in checkmate. The rest were 21 truncated games, 9 insufficient material, 8 stalemates, 4 threefold repetitions and 2 fifty-move draws.
- **`MaterialAgent` is still far ahead.** A two-ply material search wins 88 of 100 games and mates in about 51 plies on average. The PPO network won a single game. It learned to beat a random mover, which never punishes a hanging piece, so it has never been taught not to hang one.

### What the critic learned

On the same 200 random-game positions, the value head predicts **+0.74 on average, with a standard deviation of only 0.09** (range +0.44 to +0.87; the start position gets +0.84). Its correlation with the material balance is **0.01**.

The critic has mostly learned the **average result against this opponent**. The agent wins about 83% of its training games, and the critic says "I am probably winning" in every position, whoever is ahead. That alone makes it a much better baseline than REINFORCE's batch mean. It also explains why the advantages still help: within a game, the critic's small changes between consecutive positions are what GAE turns into per-move credit. But it is not yet a position evaluator. Against a random opponent there is little to evaluate, because almost every position ends up won.

This is also why the `explained_variance` of +0.69 overstates the critic. The value targets are λ-returns, `R_t = A_t + V(s_t)`, so they are built from the critic's own values. Far from the end of a game, `R_t` is mostly `V` of the next few positions. A critic that predicts a smooth, nearly constant curve along each game explains a lot of the variance of its own targets without predicting much about results.

## Lessons

- **PPO is the first algorithm that makes real progress here.** At the same batch size and 32,000 games, it reached an 83% training win rate against REINFORCE's 48%, in less wall time, without a policy collapse. Reusing each batch for a few bounded steps and crediting moves with a per-position baseline are worth more than any REINFORCE hyperparameter tried.
- **Bounding updates matters as much as making them bigger.** Lowering the entropy bonus and raising the learning rate made REINFORCE collapse onto a 98%-deterministic, mediocre policy. The same entropy bonus under PPO's clip and KL stop gave a policy that is sharp (0.50) but still explores. The KL stop, not `ppo_epochs`, set the number of epochs, so `target_kl` and the learning rate are the levers to tune.
- **Two greedy agents cannot be evaluated against each other.** From a fixed start position they play the same game every time: 200 games, 2 distinct. Matches between learned agents need sampling, a temperature or randomised openings. Phase 11's tournament must have randomised openings from the start.
- **Report greedy and sampling together, and check the entropy.** This was Phase 4's lesson, and it paid off again. It showed that sampling now beats greedy for PPO, and that the follow-up REINFORCE run collapsed, which its scores alone did not reveal.
- **Explained variance is not proof of a good critic.** With bootstrapped targets it is partly self-referential. Probing the value head on positions it was not trained on (the 0.01 correlation with material) showed what it actually learned.
- **Edge cases in minibatching appear in long runs.** Three iterations logged `NaN` explained variance. In each one the number of positions left one position over after splitting into minibatches of 256 (5,377 and 3,329 positions), and the variance of a single value is `NaN`. The run predates the guard in `explained_variance` and `test_explained_variance_handles_single_position`, added in commit `26d03a0`. `normalize_advantages` already handled this case, so training itself was not affected.
- **The opponent is now the bottleneck.** A random opponent never punishes anything, so the policy learns to mate a random mover and the critic learns "I usually win". The 93.5% loss to `MaterialAgent` shows how little that transfers. A stronger and adapting opponent is the job of Phase 6 (self-play against itself and earlier checkpoints).

## Still open from the roadmap

- **Randomness between policy agents.** `policy:` now samples, which made the PPO vs REINFORCE match meaningful. But greedy play between checkpoints can no longer be requested, because `policy:` and `policy-sample:` are the same. Restoring `greedy=kind == "policy"` and adding a temperature or random openings to matches would give both options.
- **Truncated games bootstrap from 0.** They are treated as draws. Bootstrapping from `V` of the last position would be more correct, and matters more once self-play games get long.
- **Rerun with the `PPOConfig` defaults** (`learning_rate = 3e-4`). The run above used 1e-3, and its KL stop triggered after 2 epochs in almost every iteration. A lower learning rate would let more epochs run per batch, which is the point of PPO.
