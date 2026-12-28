# Chess-Reinforce Roadmap

A self-play reinforcement learning chess engine, built step by step:
**environment → baselines → encoding → REINFORCE → PPO → self-play → AlphaZero (network + MCTS) → evaluation**.

Rules for the whole project:

- Correctness first, then measure, then optimise.
- Every component gets unit tests before it is used by the next one.
- No Stockfish evaluations as training labels in this roadmap. Stockfish is only allowed as a benchmark opponent. The supervised track (`docs/ROADMAP_SUPERVISED.md`) lifts this rule on purpose, in its own phases.
- Every phase ends with a short write-up in `docs/` covering the problem, the theory, the decisions and the results.

---

## Status overview


| #   | Phase                                | Status |
| --- | ------------------------------------ | ------ |
| 0   | Project setup                        | Done   |
| 1   | Chess environment                    | Done   |
| 2   | Baseline agents and game runner      | Done   |
| 3   | State and action encoding            | Done   |
| 4   | REINFORCE (first learning agent)     | Done   |
| 5   | Actor-Critic and PPO                 | Done   |
| 6   | Self-play infrastructure             | Done   |
| 7   | Residual policy/value network        | Done   |
| 8   | Monte Carlo Tree Search (PUCT)       | Done   |
| 9   | AlphaZero training pipeline          | Done   |
| 10  | Optimisation (batching, parallelism) | Done   |
| 11  | Evaluation and Elo                   | Next   |

The next track, supervised pre-training on Lichess games and Stockfish evaluations, has its own roadmap: `docs/ROADMAP_SUPERVISED.md`. Its evaluation phase shares Phase 11's tournament and Elo code.


---



## Phase 0: Project setup (done)

- [x] `uv` project with Python 3.13, `src/` layout
- [x] Dependencies: `chess`, `pydantic-settings`; dev: `pytest`
- [x] Pre-commit with Ruff (lint and format)
- [x] Ruff rules: `E, F, I, N, UP, B, SIM`
- [x] `Makefile` with `make test`
- [x] Add `ruff` and `pre-commit` to the dev group, then run `pre-commit install`
- [ ] Fill in the `description` in `pyproject.toml`
- [ ] Extend `.gitignore` with `__pycache__/`, `.pytest_cache/`, `checkpoints/` and `runs/`

---



## Phase 1: Chess environment (done)

**File:** `src/chess_reinforce/environment/chess_env.py`

The environment owns the rules, the game state and the rewards. It knows nothing about agents or tensors.

- [x] `reset(fen=None)` returns the first observation
- [x] `get_observation()` returns a copy of the board, including its move history
- [x] `get_legal_actions()` returns a `list[chess.Move]`
- [x] `step(move)` returns a frozen `StepResult` (observation, reward, terminated, truncated, info)
- [x] `step` is atomic: an illegal move raises `IllegalMoveError` and leaves the state unchanged
- [x] `GameOverError` when playing after the game ended
- [x] Claimable draws end the game (`claim_draw=True`)
- [x] Truncation after `max_plies`, kept separate from termination
- [x] Reward from the mover's perspective: +1 for a win, 0 otherwise
- [x] Tests: 20 opening moves, checkmate for each colour, stalemate, threefold repetition, promotion, castling, en passant, truncation
- [x] `docs/01_environment.md`

**Remember:** the player who moves can never lose on their own move. The loser's −1 is assigned later, by the training code.

---



## Phase 2: Baseline agents and game runner (done)

**Files:** `agents/base.py`, `agents/random_agent.py`, `agents/material_agent.py`, `game.py`

**Goal:** opponents to test against, and one reusable function that plays a full game.

- [x] `Agent` protocol: `select_action(board) -> chess.Move`
- [x] `RandomAgent` with its own seeded `random.Random`
- [x] Tests: legal move returned, no mutation of the board, reproducible with a seed, 20 full random games
- [x] Move `play_game` from the tests into `src/chess_reinforce/game.py`
- [x] `play_game` returns a `GameRecord` (moves, result, termination reason, number of plies)
- [x] `MaterialAgent`: plays the move that maximises material after a one-ply lookahead
- [x] Tests for `MaterialAgent`: takes a free queen, avoids hanging a piece in a simple position
- [x] Script `scripts/play_baseline.py`: plays N games and prints wins, draws and losses
- [x] Benchmark: `MaterialAgent` should clearly beat `RandomAgent` over 100 games
- [x] `docs/02_baselines.md`

**Pointers:**

- Piece values: pawn 1, knight 3, bishop 3, rook 5, queen 9.
- Evaluate from the perspective of the side to move, not from White's.
- Look ahead with `board.push(move)` / `board.pop()` on the copy you receive.
- Break ties randomly with a seeded generator; otherwise the agent plays the same game every time.
- `board.outcome()` in `play_game` is the ground truth for the result string (`"1-0"`, `"0-1"`, `"1/2-1/2"`).

---



## Phase 3: State and action encoding (done)

**File:** `src/chess_reinforce/environment/encoding.py`

**Goal:** turn a `chess.Board` into a tensor, and turn moves into indices the network can output.

### State encoding

- [x] 12 piece planes (6 piece types × 2 colours), each 8×8, values 0 or 1
- [x] Side to move, castling rights (4 planes), en passant square, half-move clock, repetition
- [x] Decide and document: always encode **from the side to move's perspective** (flip the board for Black)
- [x] Output shape `(20, 8, 8)` as a `numpy.float32` array
- [x] Tests: known pieces land on the right planes and squares, flipping is correct for Black, the shape and dtype are right
- [x] Remove the `logger.info(planes)` debug call from `encode_board` before training (it logs every position)



### Action encoding

- [x] 8×8×73 = 4672 AlphaZero encoding (queen-like moves, knight moves, underpromotions), with precomputed lookup tables (1858 reachable slots)
- [x] `move_to_index(move, turn) -> int` and `index_to_move(index, board) -> chess.Move`
- [x] `legal_mask(board) -> np.ndarray[bool]` of shape `(4672,)`
- [x] Tests: round-trip `index_to_move(move_to_index(m)) == m` for every legal move in many random positions; the number of `True` values in the mask equals the number of legal moves
- [x] `docs/03_encoding.md` with a diagram of the planes

**Pointers:**

- Add `numpy` as a dependency. Keep `torch` out of `encoding.py`: convert to a tensor at the model boundary.
- Squares in python-chess run 0 (a1) to 63 (h8). `chess.square_mirror` flips the board.
- Queen promotions are encoded as ordinary queen-like moves; only underpromotions get their own planes.

---



## Phase 4: REINFORCE (first learning agent) (done)

**Files:** `models/policy_network.py`, `algorithms/reinforce.py`, `agents/policy_agent.py`

- [x] Add `torch` with CUDA (use the selector on pytorch.org); check `torch.cuda.is_available()`
- [x] Small CNN: input planes → a few conv layers → 4672 logits
- [x] Mask illegal moves by setting their logits to `-inf` before the softmax
- [x] `PolicyAgent` implements the `Agent` protocol (sample during training, argmax during evaluation)
- [x] Collect trajectories against `RandomAgent`; compute returns G_t with the correct sign per player
- [x] Loss -\sum_t \log \pi_\theta(a_t \mid s_t) G_t, then add a baseline to reduce variance
- [x] Entropy bonus to keep exploring
- [x] TensorBoard logging: loss, win rate against random, average game length
- [x] **Success:** clearly beats `RandomAgent`
- [x] `docs/04_policy_gradient.md`

**Reading:** Spinning Up, "Intro to Policy Optimization" and "Vanilla Policy Gradient".

---



## Phase 5: Actor-Critic and PPO (done)

**Files:** `models/actor_critic.py`, `algorithms/ppo.py`

- [x] Shared trunk with a policy head and a value head (tanh output)
- [x] A2C: advantage A = G_t - V(s_t)
- [x] PPO clipped objective and Generalized Advantage Estimation (GAE)
- [x] Compare against REINFORCE: win rate per training game
- [x] Add randomness between policy agents
- [x] `docs/05_actor_critic.md`

**Reading:** Spinning Up, "PPO"; Schulman et al., *Proximal Policy Optimization Algorithms* (2017).

---



## Phase 6: Self-play infrastructure (done)

**Files:** `training/self_play.py`, `training/replay_buffer.py`

- [x] Both sides use the current model
- [x] Store `(state, policy_target, value_target)` with z_t from the perspective of the side to move (`Sample` in `training/self_play_mcts.py`, Phase 8)
- [x] Test: in a won game, positions where the winner was to move get +1, the others −1 (`tests/unit/test_self_play_mcts.py`)
- [x] Bounded replay buffer with random sampling (`training/replay_buffer.py`, Phase 9)
- [x] Opponent pool of earlier checkpoints
- [x] Save games as PGN for inspection
- [x] Log why games end (`self_play/end/<reason>` in TensorBoard and an `Ending` header in the PGNs, Phase 9)
- [x] `docs/06_self_play.md`

**Known issue: drift toward draws** (run `runs/self_play/20261104-205032`, warm-started from PPO `checkpoint_0500`):

- The score against the reference checkpoint rises (50% → about 80%), so the model is learning.
- But training draws rise (11 → 21 of 32 games), games get longer (113 → 172 plies), and the score against random falls (96% → about 80%). Every lost point is a draw; there are no losses.
- Likely cause: self-play rewards "don't lose" as much as "win" (z = 0 for a draw), so the model stops converting won positions (stalemate, fifty-move rule, repetition). The critic's loss falls only because predicting V ≈ 0 gets easier.
- To confirm: the termination reasons above.
- Possible fixes, each as its own run: `--pool-baselines random` (keep games where only checkmate earns a reward), or a draw penalty (`draw_value` ≈ −0.1 for **both** sides, computed per colour, not with `-z`).
- Expected to improve with MCTS (Phase 8), but not guaranteed. Re-check in Phases 8 and 9.

---



## Phase 7: Residual policy/value network (done)

**File:** `models/alphazero_network.py`

- [x] Initial 3×3 convolution with batch norm and ReLU
- [x] Residual tower (start with 4 to 6 blocks and 64 to 128 channels)
- [x] Policy head → 4672 logits; value head → 1 value in [-1, 1]
- [x] Tests: output shapes, a forward pass on a batch, tanh range
- [x] Measure inference speed (positions per second) on your GPU
- [x] Select the network with `--model alpha_zero`; switch to `eval()` for play and `train()` for learning
- [x] `docs/07_neural_network.md`
- [ ] Finish the PPO run `runs/ppo/20261107-133908` and compare it with the Phase 5 run (see `docs/07_neural_network.md`)

**Optional, parked: batch norm and PPO don't fit perfectly.** PPO's ratio π_θ / π_old should be exactly 1 before the first update. With batch norm, `snapshot` runs in `eval()` (stored statistics, as during play) while `learn` runs in `train()` (each minibatch's statistics), so the ratio starts slightly off 1. `approx_kl` and `clip_fraction` then partly measure batch-norm noise rather than real policy change.

- Measure it before acting: one minibatch through `ppo_loss` in `train()` mode with no optimizer step; `approx_kl` should be ≈ 0 (e.g. < 0.01).
- If it is large: compute the snapshot in `train()` mode on the same minibatches, or accept it for PPO runs.
- Goes away in Phase 9: the AlphaZero loss is supervised (`train()` to learn, `eval()` to play), with no ratio to old probabilities.

---



## Phase 8: Monte Carlo Tree Search (PUCT) (done)

**Files:** `algorithms/mcts.py`, `algorithms/mcts_config.py`, `algorithms/evaluator.py`, `agents/mcts_agent.py`, `training/self_play_mcts.py`

- [x] `MCTSNode`: prior, visit count, value sum, children
- [x] Selection with PUCT: Q + c_{puct} P \frac{\sqrt{N_{parent}}}{1 + N}
- [x] Expansion with the network's priors (legal moves only), behind an `Evaluator` protocol (`NetworkEvaluator`, `UniformEvaluator`)
- [x] Exact values at terminal positions, with the environment's rules (`claim_draw=True`)
- [x] Backpropagation that **flips the sign at every level**
- [x] Dirichlet noise at the root; temperature for move selection; π from the visit counts
- [x] `MCTSAgent` implements the `Agent` protocol; `mcts:<checkpoint.pt>[@simulations]` and `mcts-uniform[:simulations]` in `build_agent`
- [x] Self-play game that records `(planes, π, z)` per position (`play_self_play_game`)
- [x] Tests: it finds mate in one; it never selects an illegal move; the value signs alternate correctly
- [x] Re-check the Phase 6 draw drift: does the MCTS agent convert won positions against `RandomAgent` (score near 100%, few stalemates or fifty-move draws)? (see `docs/08_mcts.md`)
- [x] `docs/08_mcts.md`
- [ ] Optional: first play urgency (FPU), if the search spends too many visits on unexplored moves in lost positions
- [ ] Optional: remove the mate-in-one test duplicated in `tests/unit/test_evaluator.py`

---



## Phase 9: AlphaZero training pipeline (done)

**Files:** `training/trainer.py`, `training/learner.py`, `training/replay_buffer.py`, `training/gating.py`, `training/alphazero_config.py`, `training/self_play_mcts.py`, `algorithms/alphazero_loss.py`

- [x] Loop: self-play with MCTS → replay buffer → train → checkpoint → evaluate
- [x] Loss: -\pi^T \log p + \lambda (z - v)^2, weight decay in AdamW (the `0 · log(0)` NaN is masked after the log-softmax)
- [x] Value targets and the sign test ("winner-to-move positions get +1"), done in Phase 8
- [x] Bounded replay buffer of `Sample`s, with π stored sparsely (a dense π is 18.7 KB, about 80% of a sample)
- [x] AdamW, learning-rate schedule, gradient clipping
- [x] A new checkpoint replaces the old one only if it wins its evaluation match (`evaluation.gating`)
- [x] Watch the draw rate in self-play (Phase 6 known issue): it rose to about 60% by iteration 4; draw contempt in the search (`mcts.draw_contempt`), relative to the root player
- [x] Experiment configs in files (TOML), saved next to each run's results
- [x] `docs/09_alphazero.md`
- [x] A full run with gating and contempt (`runs/alphazero/20261108-224414`, 200 iterations): 100% against random, no win against material in about 1,000 games, a value head that ignores material, learning flat after iteration 50 (see `docs/09_alphazero.md`)
- [x] Value target blended with the root search value (`self_play.q_weight`)
- [x] Truncated games scored by material (`self_play.truncation_scale`)
- [x] Without gating, self-play uses the latest network; gating is off by default
- [ ] Finish the run with the new targets (`runs/alphazero/20261109-130210`); probe the value head every 50 iterations (a queen up vs a queen down)
- [ ] Tests for `q_weight` and `truncation_scale`, including the worker pool path
- [ ] If the value head still ignores material: adjudicate games that stay far ahead in material, or start from a supervised network (`docs/ROADMAP_SUPERVISED.md`)
- [ ] Optional: a less noisy gate (more pairs or SPRT); 40 games give a standard deviation of about 0.056 on the score. Only matters if gating is turned back on

**Reading:** Silver et al., *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play* (Science, 2018).

---



## Phase 10: Optimisation (done)

**Files:** `algorithms/mcts.py`, `algorithms/evaluator.py`, `agents/base.py`, `game.py`, `evaluation/match.py`, `training/self_play_workers.py`, `scripts/profile_self_play.py`

Profile first, then optimise only what the profiler points at.

- [x] Profile self-play (`scripts/profile_self_play.py` with cProfile, `make profile-flame` with py-spy)
- [x] Batched network inference across games: the search is a generator, `run_batched` evaluates every waiting leaf in one call per network (self-play, evaluation matches, `play_game`)
- [x] Parallel self-play workers (`SelfPlayPool`, `self_play.workers`, spawn context, one network per worker)
- [x] Children created only when visited (`MCTSNode` stores moves and priors as lists)
- [x] Cheaper game-over check in the MCTS leaf: `outcome()` + `is_repetition(3)` + `halfmove_clock >= 100` (see `docs/10_optimization.md`)
- [x] `encode_board` no longer copies the move stack when mirroring for Black
- [x] Tests: every fast path gives the same games as the slow one
- [x] `docs/10_optimization.md`
- [ ] Reuse the search tree between moves
- [ ] Mixed precision (`torch.autocast`)
- [ ] Keep a fixed number of games in flight, so the batch does not shrink at the end of an iteration (mean batch 15 to 17 for 32 games per worker)
- [ ] Optional, large: a faster move generator (python-chess legal move generation is about 24% of self-play)

**Result:** about 9.7 positions per second (Phase 9, CPU, batch of one) → about 200 (GPU, 4 workers × 32 games). 200 iterations of 128 games take about 5 to 6 hours.

---



## Phase 11: Evaluation and Elo

**Files:** `evaluation/tournament.py`, `evaluation/elo.py`

- [ ] Tournament runner: both colours, randomised openings, a fixed time or simulation budget
- [ ] Record wins, draws and losses separately
- [ ] Elo estimate: E_A = 1 / (1 + 10^{(R_B - R_A)/400})
- [ ] Opponents: random, material, earlier checkpoints, Stockfish at limited strength
- [ ] Track Elo per checkpoint over training



### Milestones

- [x] Plays complete games without illegal moves
- [x] Consistently beats `RandomAgent` (100% at iteration 200 of `runs/alphazero/20261108-224414`)
- [x] Beats `MaterialAgent` — not by pure self-play, but by the supervised track's checkpoint + MCTS@400 (100% at 1320/1500, ~560 Elo over material; `docs/ROADMAP_SUPERVISED.md`)
- [x] Beats its own earlier checkpoints (in-run evaluation gating; ladders confirm)
- [x] Competitive against limited-strength Stockfish — 95% at 1900, 46% at 2500 (extended ladder, 2026-12-25)
- [x] Around 2000 Elo: the match against your friend — cleared: pooled estimate 2400–2500 Stockfish Elo (2026-12-25)

---



## Target project structure

```
src/chess_reinforce/
├── config.py
├── game.py                  # play_game, GameRecord
├── environment/
│   ├── chess_env.py
│   └── encoding.py
├── agents/
│   ├── base.py              # Agent protocol
│   ├── random_agent.py
│   ├── material_agent.py
│   ├── policy_agent.py
│   └── mcts_agent.py
├── models/
├── algorithms/
├── training/
└── evaluation/
tests/
├── unit/
└── integration/
docs/
scripts/
```



## References

- [python-chess documentation](https://python-chess.readthedocs.io/)
- [OpenAI Spinning Up](https://spinningup.openai.com/)
- [PyTorch documentation](https://pytorch.org/docs/stable/)
- [AlphaZero paper (Science, 2018)](https://www.science.org/doi/10.1126/science.aar6404)
- [DeepMind's AlphaZero blog post](https://deepmind.google/discover/blog/alphazero-shedding-new-light-on-chess-shogi-and-go/)
- [Acquisition of chess knowledge in AlphaZero (PNAS, 2022)](https://www.pnas.org/doi/10.1073/pnas.2206625119)
- [OpenSpiel](https://github.com/google-deepmind/open_spiel)
