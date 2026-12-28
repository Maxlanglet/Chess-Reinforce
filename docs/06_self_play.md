# Phase 6: Self-play infrastructure

**Files:** `training/opponent_pool.py`, `training/rollout.py`, `training/ppo_trainer.py`, `training/session.py`, `training/training_config.py`, `evaluation/match.py`, `game.py`, `agents/factory.py`, `scripts/train_self_play.py`, `scripts/play_baseline.py`
**Tests:** `tests/unit/test_opponent_pool.py`, `tests/unit/test_ppo_trainer.py`, `tests/unit/test_match.py`

## Problem

Phase 5 ended with a PPO agent that beats `RandomAgent` about 90% of the time and loses 93.5% of its games to `MaterialAgent`. The algorithm was no longer the bottleneck; the opponent was. A random mover never punishes a hanging piece, so the policy learned to mate a random mover, and the critic learned "I usually win" (+0.74 in almost every position, correlation 0.01 with material).

A fixed opponent cannot fix this. A stronger fixed opponent (`MaterialAgent`) would be beaten 0 times out of 64 at first, and it would only teach the network to exploit `MaterialAgent`'s particular blind spots. What is needed is an opponent that is always about as strong as the learner and gets stronger as the learner does: **the learner itself**.

This phase builds that loop on top of the Phase 5 PPO trainer: both sides of a game played by the current network, an opponent pool of earlier checkpoints, warm starting from a checkpoint, evaluation from random openings, and saved games for inspection. The algorithm (PPO with GAE), the network (`ActorCriticNetwork`) and the reward (+1, 0, −1 at the end) are unchanged.

## Theory



### Why one network can play both sides

Chess is a two-player, zero-sum, symmetric game: what is good for White is bad for Black, by exactly the same amount. Phase 3 already chose to encode every position **from the side to move's point of view** (the board is flipped for Black). For the network, "White to move" and "Black to move" positions look alike: in both cases it sees "my pieces" and "their pieces". So one network, with one policy and one value, can play both colours without knowing which colour it is.

### Value targets with the correct sign

The critic predicts the expected result for the side to move. In a self-play game both trajectories are training data, and each one must be labelled from its own point of view:

```
z_t = +z   if White is to move at position t
z_t = −z   if Black is to move at position t        (z = result from White's point of view)
```

In a game White wins, every position where White was to move gets +1 and every position where Black was to move gets −1. A draw gives 0 to both. Getting this sign wrong teaches the network to help the opponent; it is the single most important invariant of self-play.

In the code, this is done per trajectory rather than per position: the game is split into the White positions and the Black positions (`agent_positions(record, color)`), and each trajectory gets its own `color_z`. GAE then runs on each trajectory separately, exactly as in Phase 5. Within one trajectory, "the next position" is the same side's next turn, two plies later, so **no sign flips are needed inside GAE**. (MCTS in Phase 8 is different: it alternates sides at every level of the tree, and must flip the sign at every step.)

### Which games are on-policy

PPO is an on-policy algorithm: the ratio `π_θ(a | s) / π_old(a | s)` assumes that the moves in the batch were sampled from `π_old`, the network that is being updated (Phase 5). That decides which moves of a game may be used:


| Opponent                            | Moves used for training   | Why                                                                                            |
| ----------------------------------- | ------------------------- | ---------------------------------------------------------------------------------------------- |
| The current network (`self`)        | Both colours              | Both sides were sampled from `π_old`                                                           |
| An earlier checkpoint (`past_self`) | The learner's colour only | The opponent's moves come from a different policy; for the current network they are off-policy |
| A baseline (`random`, `material`)   | The learner's colour only | Same reason                                                                                    |


A pure self-play game therefore gives twice as much data as a game against any other opponent: one game of 150 plies gives 150 training positions instead of 75.

### Why an opponent pool

Training only against the latest version of yourself has two classic failure modes:

- **Forgetting.** The network only ever meets its current self. A weakness that the current self does not exploit is never punished, so it can come back.
- **Cycling.** Strategy A beats B, B beats C, C beats A. Pure self-play can go round in circles without getting stronger overall.

Playing a share of games against a pool of earlier checkpoints (here 20% of games, against the 5 most recent checkpoints) keeps old weaknesses punished. This is a light version of what AlphaStar's league and OpenAI Five did (OpenAI Five played 80% against its latest self and 20% against past selves, the split used here).

### Why there is no replay buffer yet

AlphaZero trains from a replay buffer of recent games, sampled at random. That works because its policy target is the **MCTS visit distribution**, not the move that was played. A move searched by an older network is still a valid target for the current one, so old data can be reused.

PPO's target is the move that was played, weighted by the ratio to the policy that played it. A batch from 10 iterations ago was played by a different network, so it is off-policy and the clipped objective is no longer correct for it. The batch is used for a few epochs and then thrown away. A replay buffer becomes useful in Phase 9, once the targets come from MCTS.

## Implementation



### Choosing an opponent: `OpponentPool`

```
for each game:
    with probability self_play_prob (0.8):  the current network            → label "self"
    otherwise, uniformly among:
        pool_baselines   (e.g. "random", "material")                          → label "random", ...
        the last pool_size (5) checkpoints of pool_dirs + the current run     → label "past_self"
```

- `checkpoints()` lists `checkpoint_*.pt` in each of `pool_dirs` and then in the current run folder, and keeps the last `pool_size`. The current run comes last, so its checkpoints are the most recent even if the folder names sort the other way (`test_current_run_comes_after_pool_dirs`). As the run saves checkpoints every 50 iterations, they push the older ones out (`test_only_the_latest_checkpoints_are_kept`).
- If there is nothing to choose from (no baselines, no checkpoints yet), the opponent is the current network (`test_empty_pool_falls_back_to_self`).
- The choice uses `random.Random(seed)` with the game's seed, so a run is reproducible (`test_same_seed_same_opponent`).
- Past checkpoints play as **sampling** `PolicyAgent`s, so two games against the same checkpoint are not identical. Each checkpoint is loaded once and cached (`test_loaded_networks_are_cached`).
- Every baseline spec is built once in `__init__`, so a typo in `--pool-baselines` fails at start-up and not at iteration 137.



### From a game to training data: `collect_games`

`collect_games` is the Phase 4 and 5 function, with an optional `pool`. Without a pool it plays against `RandomAgent` as before, so `train_ppo.py` is unchanged.

```
for each game (the learner alternates White and Black):
    opponent = pool.sample(learner, seed)
    record   = play_game(white, black, max_plies)
    z        = outcome_for_agent(record, learner_colour)
    trajectories = [(learner_colour, z)]
    if opponent is "self":
        trajectories.append((other colour, −z))           # same network, opposite sign
    for colour, colour_z in trajectories:
        states, masks, actions = agent_positions(record, colour)
        store the positions, colour_z, the trajectory length and record.truncated
```

The `Rollout` now holds one entry in `outcomes`, `lengths` and `truncated` per **trajectory**, not per game. `snapshot()` (Phase 5) splits the values with `torch.split(values, rollout.lengths)` and runs GAE once per trajectory, so it needs no change to handle the second colour. Wins, draws and losses are still counted once per game, from the learner's colour, and also per opponent label in `rollout.results` (one `MatchResult` per label).

The tests check the sign and the bookkeeping:

- `test_self_play_game_gives_two_opposite_trajectories`: a self-play game gives two trajectories, `outcomes[0] == −outcomes[1]`, and together they cover every ply of the game (`num_positions == total_plies`).
- `test_every_game_is_recorded_once_per_opponent`: with a mix of `self` and `random` opponents, every game appears in exactly one opponent's `MatchResult`.



### Changes to the PPO update

- **Truncated games bootstrap from the critic.** This was an open item of Phase 5. `bootstrap_last_value` returns `V(s_last)` for a truncated trajectory and 0 for a finished one (`test_bootstrap_uses_critic_only_when_truncated`). With this value, the TD error of the last move is `0 + V(s_last) − V(s_last) = 0`: an unfinished game no longer tells the critic that the position was a draw. It is an approximation (the true bootstrap would be the value of the position after the opponent's reply, which was never played), and it hardly mattered in the run below: fewer than one game per iteration was truncated.
- **The skip rule is gone.** In self-play, many batches are mostly draws, and the critic must learn from them too. All-draw batches now train (`test_all_truncated_batch_still_updates`). The REINFORCE trainer keeps its skip rule, because there an all-zero batch really has no gradient. `Rollout.has_decisive_game` is no longer used.



### Warm start and reference checkpoint

Self-play from random weights would start with two random movers, and the first thousands of games would teach very little. Instead, the run starts from the Phase 5 PPO checkpoint:

- `--init-checkpoint` copies a checkpoint's weights into the new network (`load_initial_weights`). The optimizer starts fresh. It raises a `ValueError` if the checkpoint holds a different model (for example a REINFORCE `"policy"` network), because the weights would not fit (`test_warm_start_copies_checkpoint_weights`).
- `--reference-checkpoint` adds a fixed opponent to every evaluation. Starting from the same checkpoint as the reference makes the first evaluation about 50% by construction, and any later change is progress or regression against the starting point.



### Evaluation from random openings

Phase 5 showed that two greedy agents play the same game every time from the start position. Evaluation now starts each pair of games from a random opening:

- `random_openings(rng, plies)` plays `plies` random moves from the initial position, and retries if the position is already over (`test_random_opening_is_playable_and_reproducible`).
- `play_match(..., opening_plies=n)` plays **both games of a pair from the same opening**, one with each colour, so neither agent gets an easier position (`test_pair_shares_one_opening_and_records_it`).
- `play_game` takes a `start_fen`, and `GameRecord` stores it. `agent_positions` replays from `record.initial_board()` instead of the start position (`test_agent_positions_replays_from_start_fen`).
- `PlayedGame.opening` keeps the opening moves, so a saved game can be replayed from the real start position (`test_stored_opening_leads_to_the_start_position`).

During training, `evaluate` plays the greedy learner against `RandomAgent`, `MaterialAgent` and the reference checkpoint, `eval_pairs` pairs each, with `eval_opening_plies = 4`.

### Matches, PGN and termination reasons

- `agents/factory.py`: `policy:` is **greedy** again and `policy-sample:` samples. This closes the Phase 5 open item: greedy and sampling matches can both be requested. With `--opening_plies`, greedy matches are no longer 200 copies of 2 games.
- `scripts/play_baseline.py --save-pgn` writes every game as PGN. A game with a random opening starts from the standard position, plays the opening moves and marks the end with the comment `{ end of random opening }`.
- `MatchResult.terminations` counts why games ended (`checkmate`, `stalemate`, `threefold_repetition`, `fifty_moves`, `insufficient_material`, `max_plies`), from `record.outcome.termination`. It is saved in each match's JSON and logged during evaluation as `eval/<opponent>/end/<reason>`. This was added after the run below, so that run has no termination metrics.



### Configuration

`SelfPlayConfig` extends `PPOConfig`, so every Phase 5 field still exists. New fields:


| Field                  | Default          | Meaning                                                    |
| ---------------------- | ---------------- | ---------------------------------------------------------- |
| `init_checkpoint`      | `None`           | Warm start from this checkpoint's weights                  |
| `self_play_prob`       | 0.8              | Share of games against the current network                 |
| `pool_baselines`       | `()`             | Fixed agents in the pool, e.g. `random material:1`         |
| `pool_dirs`            | `()`             | Run folders whose checkpoints join the pool (oldest first) |
| `pool_size`            | 5                | How many of the most recent checkpoints are kept           |
| `reference_checkpoint` | `None`           | Fixed opponent added to every evaluation                   |
| `eval_opening_plies`   | 4                | Random plies before each evaluation pair                   |
| `output_dir`           | `runs/self_play` |                                                            |


```bash
make train-self-play ARGS="--init-checkpoint runs/ppo/20261103-205551/checkpoint_0500.pt \
    --reference-checkpoint runs/ppo/20261103-205551/checkpoint_0500.pt \
    --pool-dirs runs/ppo/20261103-205551 --iterations 300"
```

New TensorBoard metrics, next to the Phase 5 groups:


| Group                  | Metrics                                                                                      |
| ---------------------- | -------------------------------------------------------------------------------------------- |
| `train/<opponent>/`    | `score`, `games`, `unfinished_rate` for each opponent label (`self`, `past_self`, baselines) |
| `eval/reference/`      | `score`, `wins`, `draws`, `losses`, `unfinished` against the reference checkpoint            |
| `eval/<opponent>/end/` | Termination counts (added after the run below)                                               |


`train/self/score` is about 50% by construction: it is the current network against itself, measured from the colour the learner was given. It shows the balance between White and Black, not progress.

## Results

Run `runs/self_play/20261104-205032`: warm-started from PPO `checkpoint_0500` (Phase 5), with the same checkpoint as reference and its run folder as `pool_dirs`. 300 iterations × 32 games = 9,600 games, all other values at the `SelfPlayConfig` defaults (`learning_rate = 3e-4`, `self_play_prob = 0.8`, no baselines in the pool). It took about 20 minutes: 1,057 s of playing and 43 s of learning.

At the start, the pool is the PPO checkpoints 300 to 500. From iteration 250 onwards, the five most recent checkpoints all come from this run.

### Training curves

Averages per range of iterations (32 games per iteration; wins, draws and losses from the learner's colour):


| Iterations | Wins | Draws | Losses | Game length | Positions | Score vs `past_self` | Epochs run | Value loss | Explained variance | Entropy | `grad_norm` |
| ---------- | ---- | ----- | ------ | ----------- | --------- | -------------------- | ---------- | ---------- | ------------------ | ------- | ----------- |
| 0–49       | 12.0 | 8.3   | 11.0   | 133         | 3,867     | 62%                  | 3.9        | 0.102      | 0.31               | 0.65    | 1.00        |
| 50–99      | 10.1 | 14.2  | 7.3    | 146         | 4,305     | 73%                  | 3.8        | 0.066      | 0.39               | 0.58    | 1.04        |
| 100–149    | 8.3  | 18.1  | 5.3    | 157         | 4,624     | 72%                  | 3.6        | 0.049      | 0.31               | 0.65    | 1.12        |
| 150–199    | 7.5  | 18.9  | 5.3    | 157         | 4,602     | 68%                  | 3.6        | 0.047      | 0.35               | 0.73    | 1.15        |
| 200–249    | 6.8  | 19.9  | 5.2    | 151         | 4,414     | 66%                  | 3.4        | 0.047      | 0.32               | 0.76    | 1.18        |
| 250–299    | 6.3  | 21.7  | 4.0    | 154         | 4,528     | 66%                  | 3.2        | 0.038      | 0.37               | 0.74    | 1.22        |


- **Draws took over.** From 8 of 32 games at the start to 22 of 32 at the end. Decisive games fell from 23 to 10 per iteration.
- **The past selves are beaten, but less over time.** The score against `past_self` rose to 73% and then fell back to 66%, as the pool filled with this run's own, more recent checkpoints.
- **More epochs ran than in Phase 5.** With `learning_rate = 3e-4` (the default, which Phase 5's run did not use), 185 of 300 iterations ran all 4 epochs and none stopped after 1. In Phase 5, at 1e-3, almost every iteration stopped after 2. This confirms the Phase 5 expectation: the learning rate decides how much of each batch PPO uses.
- **The value loss fell, the explained variance did not rise.** The value loss went from 0.10 to 0.04, but the explained variance stayed between 0.3 and 0.4. With more draws, the targets cluster around 0, which makes the MSE small without the critic separating won from drawn positions better.
- **The entropy rose slightly**, 0.65 → 0.74. Self-play positions are more varied than games against a random mover, and there is no collapse.



### Evaluation during training

Greedy learner, 40 games per opponent (20 pairs, 4 random opening plies):


| Training games | vs `RandomAgent` | vs `MaterialAgent` | vs reference (W/D/L)          |
| -------------- | ---------------- | ------------------ | ----------------------------- |
| 32             | 96.3%            | 1.3%               | 50.0% (14/12/14)              |
| 1,632          | 92.5%            | 2.5%               | 76.3% (26/9/5)                |
| 3,232          | 87.5%            | 3.8%               | 68.8% (20/14/5, 1 unfinished) |
| 4,832          | 75.0%            | 2.5%               | 73.8% (23/13/4)               |
| 6,432          | 81.3%            | 1.3%               | 80.0% (25/14/1)               |
| 8,032          | 77.5%            | 2.5%               | 73.8% (20/19/1)               |
| 9,600 (final)  | 78.8%            | 2.5%               | 77.5% (22/18/0)               |


Against the reference, losses fell from 14 to 0: the network clearly got stronger than its starting point. Against `RandomAgent` the score fell from 96% to about 79%, and **every lost point was a draw** (3 losses in 520 evaluation games). Against `MaterialAgent` nothing changed: no win in any evaluation.

### Why games end

The run had no termination logging, so the final checkpoint (`checkpoint_0300`) and the starting point (PPO `checkpoint_0500`) were measured afterwards: 200 games per match (100 pairs), 2 random opening plies, 400-ply limit. The greedy match against the PPO checkpoint is `results/matches/20261104-212253` (300-ply limit).


| Match                                  | Score | W / D / L / unfinished | Checkmate | Stalemate | Repetition | Insufficient material | Fifty moves | Max plies |
| -------------------------------------- | ----- | ---------------------- | --------- | --------- | ---------- | --------------------- | ----------- | --------- |
| PPO vs random, greedy                  | 94.0% | 176 / 21 / 0 / 3       | 176       | 8         | 8          | 3                     | 2           | 3         |
| **Self-play vs random, greedy**        | 74.8% | 99 / 101 / 0 / 0       | 99        | **76**    | 25         | 0                     | 0           | 0         |
| PPO vs random, sampling                | 90.0% | 161 / 34 / 1 / 4       | 162       | 6         | 11         | 11                    | 6           | 4         |
| **Self-play vs random, sampling**      | 76.8% | 107 / 93 / 0 / 0       | 107       | **78**    | 14         | 1                     | 0           | 0         |
| PPO vs itself, sampling                | 47.0% | 72 / 43 / 84 / 1       | 156       | 15        | 15         | 4                     | 9           | 1         |
| **Self-play vs itself, sampling**      | 48.0% | 23 / 146 / 31 / 0      | 54        | 50        | 46         | 45                    | 5           | 0         |
| Self-play vs PPO, greedy               | 73.3% | 102 / 89 / 9 / 0       | 111       | 61        | 28         | 0                     | 0           | 0         |
| Self-play vs PPO, sampling             | 72.2% | 98 / 93 / 9 / 0        | 107       | 75        | 14         | 1                     | 3           | 0         |
| Self-play vs `MaterialAgent`, sampling | 5.0%  | 0 / 20 / 180 / 0       | 180       | 9         | 11         | 0                     | 0           | 0         |


Replaying the final positions of these games shows who drew them:

- **Every stalemate was delivered by the self-play network, while far ahead.** In all 290 stalemates of the four matches against random and PPO, the side left without a move was the opponent, and the self-play network was ahead by 32 to 37 points of material on average (piece values 1/3/3/5/9). A typical game: it promotes three or four extra queens and then takes away the opponent king's last square without giving check.
- **Repetitions are the same story.** 79 of the 81 repetitions in those matches happened with the self-play network at least 5 points ahead.
- **In self-play itself, 73% of games are draws.** Against itself, the network draws 146 of 200 games, against 43 for the PPO checkpoint. All 50 stalemates were delivered by the side that was ahead (by 18 points on average), and 45 games ended by insufficient material: both sides traded everything off.



### What the critic learned

The value head was probed on positions from the "self-play vs random, sampling" games where the self-play network was to move and at least 10 points ahead:


| Positions                                      | Self-play `checkpoint_0300` | PPO `checkpoint_0500` |
| ---------------------------------------------- | --------------------------- | --------------------- |
| ≥ 10 ahead, game later ended in mate (3,000)   | +0.28                       | +0.62                 |
| ≥ 10 ahead, game later ended in a draw (3,606) | +0.29                       | +0.58                 |
| Start position                                 | **+0.05**                   | +0.84                 |


Two things changed:

- **The start position is now balanced.** PPO's critic said +0.84 from the start: "I am probably winning" against a random mover. The self-play critic says +0.05. Against an equal opponent, the expected result is close to 0, and the critic learned that. This is the first critic in the project whose value means something about the position rather than about the opponent.
- **A large material lead is worth only +0.3.** That is roughly accurate for this network: more than half of these positions (3,606 of 6,606) come from games it went on to draw. But it is also what keeps the drift going. When the network stalemates from such a position, the last move's advantage is `0 − 0.3 = −0.3`, a weak penalty. In the Phase 5 critic it would have been `0 − 0.6`.



### The drift toward draws

Putting the measurements together:

1. The network learned to win material. It scores 73% against its starting point (102 wins, 9 losses), and losses against the reference in evaluation fell to 0.
2. It never learned to turn a material lead into checkmate. Against `RandomAgent`, a random king often walks into a mate; against itself, the losing side does not. The winning side keeps capturing and promoting, and the game ends in stalemate, repetition or, when both sides trade down, insufficient material.
3. The reward makes this stable. A draw gives 0 to both sides. For the losing side, which expected about −0.3 or worse, a draw is a **better** result than expected, so the moves that led to it get a positive advantage. The same network plays both sides, so it is trained, on half of its data, to steer lost positions toward draws.
4. As draws become frequent, the critic learns that a large lead is worth only about +0.3, so stalemating costs little. Draws make the critic pessimistic, and the pessimistic critic makes draws cheap.

The Phase 5 PPO network against itself draws only 22% of its games, so the effect comes from self-play training, not from the starting checkpoint.

## Lessons

- **Self-play gave the first opponent-independent progress.** Losses against the starting checkpoint fell from 14 of 40 to 0, and the critic now says +0.05 from the start position instead of "I usually win". Neither was possible against a random opponent.
- **A score against random can fall while the agent gets stronger.** Against random, the score fell from 96% to 79% while the agent got better against everything that plays back. Report several opponents together; a single benchmark would have called this run a regression.
- **Count why games end, not only who won.** Wins, draws and losses showed a rising draw rate. The termination counts and the final positions showed the cause: stalemates delivered from positions 35 points ahead. Termination counting was added after this run; it should be logged from the first iteration of every run.
- **In zero-sum self-play, a draw is a reward for the losing side.** The shared network is trained in both roles. Saving a lost position (walking into a stalemate) turned out to be easier to learn than converting a won one (finding a mate), so the draw rate rises unless the winning side gets a stronger signal to convert: a draw penalty, search, or opponents that let mates happen.
- **On-policy algorithms limit what self-play data can be reused.** Games against past checkpoints give half the data of pure self-play games, and nothing can be kept from one iteration to the next. A replay buffer has to wait for MCTS targets.



## Still open from the roadmap

- **The drift toward draws.** Each fix should be its own run, measured with the termination counts:
  - `--pool-baselines random`: games against a random mover, where only checkmate scores and stalemate is easy to avoid.
  - A draw penalty, e.g. a draw value of −0.1 for **both** sides. It must be computed per colour; with `−z` for the second trajectory, a penalty for one side would become a bonus for the other.
  - Training games always start from the initial position; only sampling makes them differ. Random openings for training games (as in evaluation) would give more varied positions.
  - Search (Phase 8) is expected to help, because MCTS sees mate in a few moves directly instead of waiting for the policy to stumble into it. Re-check in Phases 8 and 9.
- **Termination reasons during training.** `rollout.results` already holds a `MatchResult` per opponent, including `terminations`, but `metrics_per_opponent` does not log them. Adding `train/<opponent>/end/<reason>` would make the drift visible in TensorBoard.
- **Replay buffer.** Not implemented: each batch is used for one update and then discarded, as PPO requires (see "Why there is no replay buffer yet"). It belongs to Phase 9, with the MCTS targets.
- **PGN of training games.** PGN is saved by `play_baseline.py --save-pgn`, not during training. Saving a few training games per evaluation would make it possible to inspect what self-play is actually learning.
- **Small clean-ups.**
  - `ppo_trainer.py` has two identical functions, `metrics_per_opponent` and `opponent_metrics`; only the first is used.
  - The module docstring of `agents/factory.py` is a copy of `play_baseline.py`'s usage text.
  - A past-self opponent is built with the same seed as the learner, so both agents draw from identical random sequences. It is probably harmless, but an offset (as in `play_baseline.py`, `seed + 1`) would remove the correlation.
