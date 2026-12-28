# Phase 4: REINFORCE (first learning agent)

**Files:** `models/policy_network.py`, `agents/policy_agent.py`, `algorithms/reinforce.py`, `training/training_config.py`, `training/reinforce_trainer.py`, `scripts/train_reinforce.py`, `agents/factory.py`
**Tests:** `tests/unit/test_policy_network.py`, `tests/unit/test_policy_agent.py`, `tests/unit/test_reinforce.py`, `tests/integration/test_reinforce_trainer.py`

## Problem

Phases 1 to 3 built a world (the environment), opponents (the baselines) and a translation layer (the encoding). Nothing in them learns. This phase adds the first agent whose moves come from a neural network and whose weights improve from game results alone: no piece values, no Stockfish, only +1, 0 or −1 at the end of each game.

REINFORCE is the simplest algorithm that can do this. It is not expected to play well. Its job is to prove that the whole pipeline (encode, choose, play, assign rewards, compute a gradient, update) is correct end to end, and to show by measurement *why* the later phases need more than this.

## Theory



### The policy gradient

The network defines a policy `π_θ(a | s)`: a probability for every legal move `a` in position `s`. The goal is to maximise the expected game result `J(θ) = E[z]`, where `z` is +1 for a win, 0 for a draw and −1 for a loss.

The result `z` is not a differentiable function of the weights: it comes out of a game of chess. The policy gradient theorem gets around this:

```
∇J(θ) = E[ Σ_t ∇ log π_θ(a_t | s_t) · G_t ]
```

`G_t` is the return that followed move `t`. In words: for every move the agent played, push up its log-probability in proportion to how well things went afterwards. Moves from won games become more likely, moves from lost games less likely. Averaged over many games, moves that tend to win rise and moves that tend to lose fall.

REINFORCE estimates this expectation from sampled games and turns it into a loss that PyTorch can minimise:

```
loss = − mean_t [ log π_θ(a_t | s_t) · A_t ]  −  β · mean_t [ H(π_θ(· | s_t)) ]
```

- `A_t` is the **advantage**: the return minus a baseline (below).
- `H` is the **entropy** of the move distribution, and `β` is `entropy_coef`.



### Why sampling matters

The formula is only valid for moves drawn *from the policy itself*. That is why the agent **samples** moves during training. Taking the argmax would always play the same move, so the agent would never see what happens after the alternatives. It is also why each batch can only be used once: after one update the policy has changed, so the old games were no longer sampled from it (this limit is what PPO relaxes in Phase 5).

### Baseline

Subtracting any quantity `b` that does not depend on the action from `G_t` leaves the expected gradient unchanged, but can reduce its variance a lot. Without a baseline, a batch where most games are won pushes up *every* move. With the batch mean as the baseline, only moves that did better than average are pushed up.

### Entropy bonus

Entropy measures how spread out the policy is. For a uniform choice over `n` legal moves it is `log n`, its maximum. The bonus rewards the network for staying spread out, which prevents an early collapse onto one move before it has explored the others.

## Implementation



### Network: `PolicyNetwork`

```
(batch, 20, 8, 8)
  → Conv 3×3, 20 → 64, ReLU
  → 3 × [Conv 3×3, 64 → 64, ReLU]
  → Conv 1×1, 64 → 73          (policy head)
  → Flatten                     → (batch, 4672) logits
```

- 127,113 parameters with the defaults (`channels=64`, `num_layers=4`).
- Four 3×3 layers give each output square a 9×9 receptive field, so every square can see the whole board.
- The 1×1 head outputs `(73, 8, 8)`: one plane per move type. Flattening it gives `index = move_type × 64 + from_square`, exactly the Phase 3 action layout, so no reshuffling is needed.
- No batch norm and no residual connections yet. They come in Phase 7, and leaving them out here avoids the train/eval mode differences of batch norm.
- `mask_logits(logits, mask)` sets every illegal slot to `-inf`, so after the softmax its probability is exactly 0. The same function is used when playing and when computing the loss, so both see the same distribution.



### Agent: `PolicyAgent`

`PolicyAgent(network, greedy=False, seed=None)` implements the `Agent` protocol:

1. encode the board and its legal mask, add a batch dimension, move them to the network's device;
2. under `torch.no_grad()`, compute the masked logits;
3. `greedy=True`: take the argmax; `greedy=False`: sample from the softmax with `torch.multinomial`;
4. turn the index back into a move with `index_to_move`.

Sampling uses the agent's own seeded `torch.Generator`, so a seeded game is reproducible, in the same way as the seeded `random.Random` of the baselines. Training uses sampling; evaluation uses greedy play.

### From a game to training data: `algorithms/reinforce.py`


| Function                           | What it does                                                                                                                      |
| ---------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `outcome_for_agent(record, color)` | `z` = +1 if the agent won, −1 if it lost, 0 for a draw or a truncated game                                                        |
| `agent_positions(record, color)`   | Replays the game from the start and returns the encoded states, legal masks and action indices **for the agent's own moves only** |
| `compute_returns(n, z, gamma)`     | `G_t = z · γ^(n−1−t)`: the last move gets `z`, earlier moves are discounted                                                       |
| `normalize_advantages(returns)`    | `(G − mean) / (std + 1e-8)` over the whole batch                                                                                  |
| `reinforce_loss(...)`              | The loss above, plus the detached mean entropy for logging                                                                        |


Details that are easy to get wrong:

- **The sign per player.** The environment only ever rewards the mover, and a player never loses on its own move (Phase 1). `outcome_for_agent` reads the winner from `record.outcome` instead, so the agent's moves get −1 when the opponent delivered mate. `test_outcome_for_agent_win_and_loss` checks both colours.
- **Only the agent's moves are trained on.** The opponent is part of the environment. `agent_positions` skips its moves, and `test_agent_positions_match_played_moves` checks that every stored index decodes back to the move that was actually played, for both colours.
- **The baseline is the batch mean.** `normalize_advantages` subtracts the mean return of the batch (the baseline) and divides by the standard deviation (which keeps the step size similar from batch to batch). One consequence: a draw has return 0, but if the batch won more than it lost, the mean is positive and the draw's advantage becomes **negative**. Draws are discouraged in a winning batch.
- **Degenerate batches are skipped.** If every return is equal (for example, every game was drawn or truncated), the normalised advantages are all 0 and there is nothing to learn. The trainer then skips the update instead of taking a step driven by the entropy term alone (`test_all_truncated_batch_is_skipped`).
- `gamma = 1.0` **in the training config.** `compute_returns` defaults to the module constant `GAMMA = 0.99`, but the trainer passes `config.gamma`, which is 1.0. With 1.0, every move of a game gets the same return.
- **The loss is a mean over positions, not over games.** A 150-move game contributes five times as many terms as a 30-move game.
- `test_loss_moves_probability_in_right_direction` is the sign test for the whole loss: one Adam step with advantage +1 raises the probability of e2e4 from the start position, and with −1 it lowers it.



### Training loop: `reinforce_trainer.py`

```
setup: run folder, seeds, network, Adam, TensorBoard writer, config.json

for each iteration:
    play games_per_iteration games against RandomAgent
        (sampling PolicyAgent; colours alternate; seed = iteration × games_per_iteration + game)
    turn every game into (states, masks, actions, returns)
    stack everything into one batch on the device
    advantages = normalize_advantages(returns)
    if not all zero:
        loss.backward()
        clip_grad_norm_(max_grad_norm)
        one Adam step
    log metrics
    every eval_every iterations: greedy agent vs RandomAgent, eval_pairs pairs
    every checkpoint_every iterations: save network and optimizer state
```

- Each game uses a fresh `PolicyAgent` and `RandomAgent` with a seed derived from the iteration and game number, so a run is reproducible and no two games share a seed. Evaluation seeds are offset by `EVAL_SEED_OFFSET = 1_000_000` so they never overlap with training seeds.
- `IterationStats` counts every game exactly once as a win, draw, loss or unfinished game (`test_every_game_is_counted_once`).
- A checkpoint is also saved in a `finally` block, so an interrupted run keeps its latest weights.
- `scripts/train_reinforce.py` turns every `TrainConfig` field into a command-line option (`--learning-rate 3e-3`), and the full config is written to `config.json` and to TensorBoard's text tab.

TensorBoard metrics:


| Group      | Metrics                                                                                                                          |
| ---------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `train/`   | `wins`, `draws`, `losses`, `unfinished`, `decisive_games`, `game_length`, `positions`, `skipped`, `loss`, `entropy`, `grad_norm` |
| `eval/`    | `score`, `wins`, `draws`, `losses`, `unfinished` (greedy agent vs `RandomAgent`)                                                 |
| `time/`    | `play_seconds`, `learn_seconds`                                                                                                  |
| `weights/` | a histogram per parameter tensor, at every evaluation                                                                            |




### Configuration


| Field                      | Default | Meaning                                         |
| -------------------------- | ------- | ----------------------------------------------- |
| `iterations`               | 500     | Number of updates                               |
| `games_per_iteration`      | 32      | Games per batch (half as White, half as Black)  |
| `max_plies`                | 400     | Truncation limit during training and evaluation |
| `gamma`                    | 1.0     | Discount factor for the returns                 |
| `learning_rate`            | 1e-3    | Adam learning rate                              |
| `entropy_coef`             | 0.01    | `β`, weight of the entropy bonus                |
| `max_grad_norm`            | 1.0     | Gradient clipping threshold                     |
| `channels`, `num_layers`   | 64, 4   | Network size                                    |
| `eval_every`, `eval_pairs` | 25, 20  | Evaluation interval and size (40 games)         |
| `checkpoint_every`         | 50      | Checkpoint interval                             |




### Playing checkpoints: `agents/factory.py`

`scripts/play_baseline.py` now accepts any two agents as short spec strings, so checkpoints can be compared with each other and with the baselines:

```bash
make play ARGS="--agent policy:runs/reinforce/20261102-191700/checkpoint_0499.pt --opponent random --pairs 50 --save-pgn"
```


| Spec                            | Agent                                    |
| ------------------------------- | ---------------------------------------- |
| `random`                        | `RandomAgent`                            |
| `material` or `material:3`      | `MaterialAgent` (depth 2 by default)     |
| `policy:<checkpoint.pt>`        | `PolicyAgent`, greedy                    |
| `policy-sample:<checkpoint.pt>` | `PolicyAgent`, sampling (as in training) |


The factory lives in the package rather than the script because the Phase 11 tournament will need it too.

## Results

Run `runs/reinforce/20261102-191700` used the default config: 500 iterations × 32 games = 16,000 training games against `RandomAgent`, about 2.2 million training positions, 39 minutes on the GPU. Only one of the 500 batches was skipped. Its checkpoints were saved under the old naming, so `checkpoint_0499.pt` is the final network (iteration index 499, the 500th update) and `checkpoint_0049.pt` is the one after 50 updates. Checkpoints are now numbered from 1 (`checkpoint_0500.pt`).

### Training curves


| Metric                         | First 50 iterations | Last 50 iterations |
| ------------------------------ | ------------------- | ------------------ |
| Decisive games per batch of 32 | 4.8                 | 10.6               |
| Average game length (plies)    | 314                 | 251                |
| `train/grad_norm`              | 0.05                | 0.10               |
| Play time per iteration        | 5.4 s               | 4.1 s              |
| Learn time per iteration       | 0.04 s              | 0.03 s             |


The evaluation score (greedy, 40 games every 25 iterations) rose from 41% at iteration 0 to around 65–80% from iteration 150 onwards, with a lot of noise: 40 games give a standard error of up to 8 percentage points.

### The policy is still almost uniform

Entropy was measured on 200 positions from random games. A uniform choice over the legal moves gives an average entropy of **3.32** on these positions (the equivalent of roughly 28 equally likely moves), so 3.32 is the maximum.


| Network                               | Policy entropy | Average probability of its favourite move |
| ------------------------------------- | -------------- | ----------------------------------------- |
| Untrained                             | 3.32           | 0.05                                      |
| After 50 updates (`checkpoint_0049`)  | 3.31           | 0.06                                      |
| After 500 updates (`checkpoint_0499`) | 3.17           | 0.10                                      |


After 16,000 games, the network has only a slight preference for some moves. Its favourite move gets 10% probability on average, compared with about 4% for a uniform choice. (`train/entropy` in TensorBoard is lower, around 2.9, because it is measured on the agent's own training positions, which include endgames with fewer legal moves. It stayed flat over the run.)

### Greedy play amplifies a weak preference

100 games each against `RandomAgent`, 300-ply limit:


| Network           | Greedy (always plays its favourite) | Sampling (as in training) |
| ----------------- | ----------------------------------- | ------------------------- |
| Untrained         | 49.5%                               | 47.0%                     |
| After 500 updates | **72.5%**                           | 57.5%                     |


The final greedy result was +46 =41 −1 with 12 unfinished games (`results/matches/20261102-200452`; that file was written before the counting fix and shows the unfinished games as draws).

- **It did learn something.** The untrained network scores 49.5%, as it should. The largest possible standard error of a 100-game score is 5 percentage points, so 72.5% is at least 4.5 standard errors above chance.
- **Greedy play turns a weak preference into a strong result.** The favourite move is only a little better than average, but playing it on every move adds up over a game of 75 moves.
- **Sampling shows what the network actually knows.** At 57.5% against 47.0%, the gain is real but small, and only about two standard errors. The greedy score flatters the policy.

Against its own earlier checkpoint (`checkpoint_0499` vs `checkpoint_0049`, both greedy, 100 games, `results/matches/20261102-200320`), the final network scored +50 =50 −0. It won every game as White, and every game as Black was a threefold repetition (see below). An earlier 10-game check against `MaterialAgent` lost all 10.

### Stalemates and repetitions

The game endings of the 100 greedy games against `RandomAgent`:


| Ending                 | Games                              |
| ---------------------- | ---------------------------------- |
| Checkmate              | 47 (46 by the agent, 1 against it) |
| Threefold repetition   | 21                                 |
| Stalemate              | 16                                 |
| Fifty-move rule        | 4                                  |
| Truncated at 300 plies | 12                                 |


More than half the games did not end in mate, and most of those were positions the agent was winning:

- **Threefold repetitions come from determinism.** A greedy policy always plays the same move in the same position. Once two positions lead to each other, the agent shuffles between them until the environment ends the game (`claim_draw=True`). The repetition plane in the encoding (plane 18) gives the network the information it would need, but it has not learned what to do with it. In the match between two greedy checkpoints, the effect is total: whenever the older network played White, the two shuffled into a repetition.
- **Stalemates are "draws while winning".** With a big material advantage against a random opponent, the agent often reaches positions where the opponent has few moves left. It cannot tell a mating move from a stalemating one, so it sometimes plays the stalemate.
- **The reward does punish both, but too rarely to learn from.** A stalemate earns 0 instead of +1, and in a batch with more wins than losses the mean baseline even makes its advantage negative. But the signal is spread over every move of the game, not just the last one, and these endings are a small part of each batch.

`MaterialAgent` showed the same two weaknesses in Phase 2 for a different reason: its search scores draws as material. A material-based adjudication or reward shaping would fix the stalemates quickly, but it would teach the agent our idea of chess instead of the game's actual result. The project deliberately keeps pure outcome rewards, and relies on search (Phase 8) and temperature (below) instead.

## Why REINFORCE learns so slowly



### 1. Sparse reward

Only decisive games carry a signal. At the start of training, fewer than 5 of 32 games per batch ended in mate; by the end, about 11. The other two thirds are draws or games truncated at 400 plies, all with return 0. A batch with no decisive game teaches nothing and is skipped.

### 2. Credit assignment

With `gamma = 1.0`, every one of the agent's ~75–150 moves in a won game gets the same +1, including its blunders, and every move of a lost game gets −1, including its good moves. A single game says almost nothing about *which* move mattered. Only the average over very many games separates the good moves from the bad, and 16,000 games is not very many for a policy over ~30 legal moves in millions of different positions.

Discounting (`gamma = 0.99`) does not really solve this. It gives the first move of a 150-move game `0.99^149 ≈ 0.22` of the credit, which just assumes that late moves matter more.

### 3. One gradient step per batch

Each batch of 32 games, about 4,500 positions, is used for exactly **one** Adam step and then thrown away. 500 iterations means 500 updates in total. The timing shows how lopsided this is: an iteration spends about 5 s playing and 0.03 s learning.

Gradient clipping was **not** the limit. `train/grad_norm` stayed between 0.01 and 0.6 for the whole run and never reached the `max_grad_norm = 1.0` threshold. The size of each update is set by Adam's learning rate, so the levers are the learning rate and the number of updates per batch.

### 4. The entropy bonus works against learning

The bonus pushes the policy *towards* uniform. That helps when a policy collapses too early, but this policy never left the neighbourhood of uniform (entropy 3.17 out of 3.32). Here the bonus only slows learning down, and the measured entropy shows there is no collapse to protect against.

## What the next phases fix

Each of the four problems has a specific answer in the roadmap:


| Problem                                      | Fixed by                                                    | How                                                                                                                                                                                                                                                                                           |
| -------------------------------------------- | ----------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Credit assignment                            | A value function (Phase 5, Actor-Critic)                    | The network also learns `V(s)`, the expected result from a position. The advantage becomes `A_t = G_t − V(s_t)`, or with GAE a mix of one-step errors `r + γV(s') − V(s)`. A move is then credited for how much it *changed* the expected result, not for the final result of the whole game. |
| One gradient step per batch                  | PPO (Phase 5)                                               | The clipped objective keeps the new policy close to the one that played the games, so each batch can safely be reused for several epochs of minibatch updates instead of one step.                                                                                                            |
| Sparse reward                                | Self-play and search (Phases 6, 8, 9)                       | MCTS turns every position into a training target: the visit-count distribution over all legal moves, plus a value target. Learning no longer waits for a checkmate. Self-play also keeps the opponent at the agent's own level, so games stay decisive and informative as it improves.        |
| Entropy bonus fighting a near-uniform policy | Lower `entropy_coef` now; AlphaZero-style exploration later | AlphaZero has no entropy bonus. It explores with Dirichlet noise at the search root and a temperature on move selection.                                                                                                                                                                      |


The repetitions are also addressed in Phase 8: with a temperature above 0, move selection is no longer deterministic in the opening, and search can see a repetition or stalemate coming as a 0 value instead of stumbling into it.

## Follow-up run

Run `runs/reinforce/20261103-164455` tests the cheap levers from reasons 3 and 4: `--games-per-iteration 64 --learning-rate 3e-3 --entropy-coef 0.001`, everything else unchanged. Twice as many games per batch reduce the noise of each gradient, the higher learning rate makes each of the 500 steps larger, and the smaller bonus stops pulling the policy back towards uniform. It is twice as slow (about 11 s per iteration). Compare it with the first run in TensorBoard on `train/entropy` (it should drop), `eval/score` (it should rise faster) and `train/decisive_games`.

## What we learned

- **Measure the policy, not just the score.** The greedy score (72.5%) looked like solid progress. The entropy (3.17 out of 3.32) and the sampling score (57.5%) showed that the network had barely moved from uniform. Report greedy and sampling scores together, next to the untrained reference.
- **Check a hypothesis against the logs before acting on it.** Clipping looked like a plausible bottleneck until `train/grad_norm` showed it never triggered.
- **The pipeline is correct, and that was the point of this phase.** The sign test, the per-colour position test and a 50-point gain over the untrained network show that the gradient points the right way. Everything learned here (encoding, masking, per-player returns, batching, logging, checkpoints) carries over unchanged to Phase 5.
- **A deterministic policy cannot finish games it is winning.** Repetitions and stalemates cost the agent about a third of its games against a random opponent. Exploration at evaluation time and look-ahead are needed, not just a better policy.
- **REINFORCE against a random opponent is meant to be weak.** It is the "it works, but slowly" baseline that Actor-Critic and PPO will be measured against: win rate per training game, on the same opponent and the same evaluation.
