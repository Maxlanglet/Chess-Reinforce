# Phase 8: Monte Carlo Tree Search (PUCT)

**Files:** `algorithms/mcts.py`, `algorithms/mcts_config.py`, `algorithms/evaluator.py`, `agents/mcts_agent.py`, `agents/factory.py`, `training/self_play_mcts.py`, `scripts/benchmark_mcts.py`
**Tests:** `tests/unit/test_mcts.py`, `tests/unit/test_evaluator.py`, `tests/unit/test_mcts_agent.py`, `tests/unit/test_self_play_mcts.py`

## Problem

Every agent so far plays from the network alone: one forward pass, one move. The network sees the board, not its consequences. Phase 6 showed where that breaks: the self-play model drifted toward draws, because nothing in a single forward pass tells it that a "winning" move is actually stalemate, or that a position is about to repeat for the third time.

AlphaZero's answer is to put a search on top of the network. The network gives an intuition (priors over moves and a value for the position), and a Monte Carlo Tree Search (MCTS) checks that intuition by looking ahead. The result of the search is a better policy than the network's own, which does two jobs:

- **Playing:** the most visited move is a stronger move than the network's favourite.
- **Teaching:** the visit counts become the training target π for the policy head in Phase 9. The network learns to imitate the search, the next search starts from a better network, and so on.

This phase builds the search, an agent that plays with it, and the self-play loop that records `(position, π, z)` for training. Training itself is Phase 9.

## Theory

### The tree

Each node is a position, each edge a move. The full chess tree has about 35^80 positions, so MCTS grows a small, lopsided part of it: one new node per simulation, placed where it looks most useful. A node stores four things:

| Field | Meaning |
| --- | --- |
| `prior` P | The network's probability for the move that leads to this node |
| `visit_count` N | How many simulations went through this node |
| `value_sum` W | The sum of the values backed up through this node |
| `children` | One child per legal move, empty until the node is expanded |

`Q = W / N` is the average value, computed on demand (0 when N = 0). The prior lives on the child because every node has exactly one incoming move.

**Sign convention:** W and Q are stored **from the point of view of the player who made the move into the node**. The player choosing among a node's children then reads every child's Q as "good for me", and selection needs no minus sign. One level down is always the other player's point of view.

### One simulation

```
select:    walk down while the node has children, choosing a child with PUCT, pushing its move
evaluate:  at the leaf, if the game is over, use the exact result;
           otherwise call the network once and expand the leaf with its priors
backup:    add the value to every node on the path, flipping the sign at every level
```

There is no random rollout to the end of the game, as in classic MCTS: the network's value replaces it.

### Selection with PUCT

Every node is a small bandit problem: keep playing the move that has worked (exploit), or try one that might be better (explore). PUCT scores each child as

```
score(a) = Q(a) + c_puct · P(a) · sqrt(N_parent) / (1 + N(a))
```

`Q` is what the search has measured. The second term `U` is an exploration bonus: large for moves the network likes (`P`), growing slowly as the parent is visited more (`sqrt(N_parent)`), and shrinking each time this move is visited (`1 / (1 + N(a))`). A move that is not being visited slowly becomes more attractive until it gets a visit.

A worked example with three moves and fixed values (A: prior 0.6, value −0.2; B: prior 0.3, value +0.3; C: prior 0.1, value 0.0), `c_puct = 1.5`:

| Simulations | Visits A | Visits B | Visits C |
| --- | --- | --- | --- |
| 20 | 6 | 13 | 1 |
| 200 | 23 | 171 | 6 |
| 800 | 49 | 738 | 13 |

The network said "A, 60%". After 800 simulations the search says "B, 92%". That correction is what the network learns from in Phase 9.

The same example with other values of `c_puct`, after 200 simulations: 8 / 190 / 2 at 0.5 (greedy), 23 / 171 / 6 at 1.5, 54 / 133 / 13 at 4.0 (curious). `c_puct = 1.5` is the default.

The bonus has a blind spot: a move with a 1% prior needs `sqrt(N) > 1 / (1.5 · 0.01) ≈ 67`, about 4,400 parent visits, before its bonus even reaches 1. With a few hundred simulations it is never tried. Dirichlet noise (below) fixes this.

### Terminal positions

A finished game needs no network: its value is exact. From the side to move's point of view, checkmate is −1 (the side to move is mated; it can never have already won) and every draw is 0. These exact values are where real chess knowledge enters the search, even with an untrained network.

- **Same rules as the environment.** `terminal_value` uses `board.outcome(claim_draw=True)`, exactly like `ChessEnvironment`, so the search plays the same game that is being played. It is slow (104 µs against 4.7 µs for `outcome()`, because a threefold claim checks every legal move), but that is 5 to 10% of a network call at batch 1. It can be replaced by a cheaper check in Phase 10, when the network is batched.
- **Draws are exactly 0 in the search.** The tree stores one number per node and flips it at every level. A draw penalty of −0.1 for the side to move would become +0.1 for the other player one level up, so it cannot mean "bad for both". A per-colour draw penalty belongs in the training targets (Phase 9), not in the search.
- **`max_plies` is not a rule of chess.** The search ignores it.
- **A tree, not a graph.** Repetition and the fifty-move rule depend on how a position was reached. In a tree, every node has exactly one path from the root, so its history and its terminal status are fixed. A transposition table that merges move orders would break that (the graph history interaction problem).

### Backpropagation

Chess is zero-sum: a position worth +0.4 for Black is worth −0.4 for White. Going up one level switches player, so the value flips at every step. This is negamax: `V(s) = max over moves of −V(s')`. MCTS is a soft version of it: instead of a hard `max`, selection sends most visits to the best moves, so the averages become dominated by them.

The value returned at the leaf is from the leaf's side to move. The leaf itself stores the view of the player who moved into it, the opponent, so `backup` flips once before the loop and then at every level. Example: the root has White to move, the search goes 1.e4 e5 2.Nf3, and the network says +0.4 for Black at the leaf:

| Node | Who moved into it | Added to W |
| --- | --- | --- |
| after 2.Nf3 (leaf) | White | −0.4 |
| after 1...e5 | Black | +0.4 |
| after 1.e4 | White | −0.4 |
| root | Black | +0.4 (not used for selection) |

The search's estimate of the current position, for the side to move, is therefore `−root.q`.

Every node on the path gets a visit, including the leaf and the root. For every expanded node, `N = 1 + sum of the children's N`: the extra visit is the node's own evaluation.

### The root and Dirichlet noise

The root is the decision being made and the only source of π. It is expanded before the simulation loop, so noise can be added between its expansion and the first selection:

```
P'(a) = (1 − ε) · P(a) + ε · η_a,    η ~ Dirichlet(α, ..., α)
```

A Dirichlet sample is a random probability vector, and α controls how spiky it is. For 35 moves, over 10,000 samples:

| α | Average share of the largest move | Moves above 5%, on average |
| --- | --- | --- |
| 0.03 | 62% | 3.0 |
| 0.3 | 22% | 6.4 |
| 3.0 | 7% | 3.6 |

At α = 0.3 (AlphaZero's value for chess, about 10 / number of legal moves), a handful of random moves get a real boost in each search. With ε = 0.25, a move with prior 0.002 that receives a noise share of 0.2 ends up at about 0.05, 25 times its prior.

Rules: noise only at the root (deeper, it would only make evaluation worse), only in self-play (never in matches), sampled once per search (resampling per simulation averages to uniform), from a seeded `numpy.random.Generator` owned by the `MCTS` object.

### From visit counts to a move and a target

Visit counts, not Q, decide. A move with Q = +0.9 after one visit is one lucky network guess; a move with Q = +0.4 after 280 visits has been checked deeply. A high N means Q stayed high while the search looked deeper.

**The training target** is always `π(a) = N(a) / sum of N`, written at `move_to_index(move, board.turn)` so it uses the same mirrored indices as the network's output for that position.

**The move** is chosen with a temperature τ: `Pr(a) ∝ N(a)^(1/τ)`. With visits [600, 150, 40, 9]:

| τ | Move 1 | Move 2 | Move 3 | Move 4 |
| --- | --- | --- | --- | --- |
| 2.0 | 0.532 | 0.266 | 0.137 | 0.065 |
| 1.0 | 0.751 | 0.188 | 0.050 | 0.011 |
| 0.5 | 0.937 | 0.059 | 0.004 | 0.000 |
| 0.25 | 0.996 | 0.004 | 0.000 | 0.000 |
| 0.1 | 1.000 | 0.000 | 0.000 | 0.000 |

Self-play uses τ = 1 for the first 30 plies (different openings, so the replay buffer is not a thousand copies of one game) and then τ = 0 (the most visited move, so the result z reflects the quality of the positions and not a late dice roll). Matches always use τ = 0; their variety comes from random openings.

**π uses τ = 1 even when the move is chosen greedily.** A soft target keeps the information "e4 is best, d4 is close", where a one-hot target keeps only "e4". One-hot targets would also make the priors overconfident, and PUCT multiplies its exploration bonus by the prior, so the search would stop exploring. The temperature is a decision rule, not knowledge about the position.

## Implementation

### The evaluator

All chess knowledge enters the search through one interface:

```python
# algorithms/evaluator.py
class Evaluator(Protocol):
    def evaluate(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]: ...
```

`NetworkEvaluator` turns a board into priors over the legal moves and a value for the side to move. It goes from legal moves to indices (never the other way), builds the mask from those indices instead of calling `legal_mask` (which would generate the legal moves a second time), and copies the probabilities to the CPU once:

```python
# algorithms/evaluator.py, NetworkEvaluator.evaluate
        indices = [move_to_index(move, board.turn) for move in moves]
        x = torch.from_numpy(encode_board(board)).unsqueeze(0).to(self._device)
        mask = torch.zeros(1, NUM_ACTIONS, dtype=torch.bool, device=self._device)
        mask[0, indices] = True

        with torch.inference_mode():
            logits, value = self._network(x)
            probs = torch.softmax(mask_logits(logits, mask), dim=1)

        probs_cpu = probs[0].cpu().numpy()
        priors = {move: float(probs_cpu[i]) for move, i in zip(moves, indices, strict=True)}
        return priors, value.item()
```

It raises `TrainingEvaluatorError` if the network is in `train()` mode (batch norm would then normalise each position by its own statistics and update the running averages, even under `inference_mode`), and `GameOverEvaluatorError` on a position with no legal moves (softmax over an all-masked row is NaN). The device is read from the network, so the evaluator never moves a network the trainer shares.

`UniformEvaluator` gives equal priors and a value of 0. It isolates the search in tests (a mate can only be found through the exact terminal values) and serves as a search-only baseline.

### The search

```python
# algorithms/mcts.py
def simulate(root: MCTSNode, board: chess.Board, evaluator: Evaluator, c_puct: float) -> None:
    node: MCTSNode = root
    path: list[MCTSNode] = [root]

    pushed = 0
    try:
        while node.is_expanded:
            move, node = select_child(node, c_puct)
            board.push(move)
            pushed += 1
            path.append(node)
        value = evaluate_leaf(node, board, evaluator)
        backup(path, value)
    finally:
        for _ in range(pushed):
            board.pop()


def backup(path: list[MCTSNode], value: float) -> None:
    value = -value  # value is from the leaf's side to move, each node store the view of the player who moved into it
    for node in reversed(path):
        node.visit_count += 1
        node.value_sum += value
        value = -value
```

- **One board, push and pop.** Nodes do not store boards. The board keeps its move history, so repetitions inside the search are detected, both by `terminal_value` and by the repetition plane of `encode_board`. The `finally` restores the board even if the evaluator raises.
- **A terminal leaf is never expanded,** so `is_expanded` stays `False`, and every later simulation that reaches it stops there again and gets the exact value again.
- **`evaluate_leaf` checks for game over before calling the evaluator,** which is the contract `GameOverEvaluatorError` enforces.

`MCTS.search` copies the caller's board once, refuses a finished game (with the same `terminal_value` rule as the leaves), expands the root as simulation 1, adds noise if asked, and runs the remaining simulations:

```python
# algorithms/mcts.py, MCTS.search
        board = board.copy()
        root = MCTSNode()

        value = evaluate_leaf(root, board, self._evaluator)
        backup([root], value)
        if add_noise:
            add_dirichlet_noise(root, self._config.dirichlet_alpha, self._config.dirichlet_epsilon, self._rng)

        for _ in range(self._config.num_simulations - 1):
            simulate(root, board, self._evaluator, self._config.c_puct)
```

After a search, `root.visit_count == num_simulations`, and the children's visits sum to `num_simulations − 1`. `MCTSConfig` therefore requires `num_simulations >= 2`: with 1, only the root is expanded and there are no child visits to choose from.

`select_move` divides by the largest visit count before applying the temperature. The probabilities are the same after normalising, but the largest value is always 1, so `N^(1/τ)` cannot overflow to `inf` (and `inf / inf` to NaN) at small τ:

```python
# algorithms/mcts.py, MCTS.select_move
        counts = np.array([child.visit_count for child in root.children.values()], dtype=np.float64)
        probs = (counts / counts.max()) ** (1 / temperature)
        probs /= probs.sum()
        index = self._rng.choice(len(moves), p=probs)
```

### Configuration

```python
# algorithms/mcts_config.py
class MCTSConfig(BaseModel):
    c_puct: float = Field(default=1.5, gt=0)
    num_simulations: int = Field(default=300, ge=2)
    dirichlet_alpha: float = Field(default=0.3, gt=0)
    dirichlet_epsilon: float = Field(default=0.25, ge=0, le=1)
```

It lives in `algorithms/`, so the search never imports from `training/`.

### The agent

```python
# agents/mcts_agent.py
class MCTSAgent:
    def __init__(self, evaluator: Evaluator, config: MCTSConfig, seed: int | None = None) -> None:
        self._mcts = MCTS(evaluator, config, seed)

    def select_action(self, board: chess.Board) -> chess.Move:
        root = self._mcts.search(board, add_noise=False)
        return self._mcts.select_move(root, temperature=0)
```

No noise, τ = 0, a fresh tree for every move (tree reuse is a Phase 10 optimisation), and one `MCTS` per agent so the random stream continues across moves. Two new agent specs in `build_agent`:

```bash
make play ARGS="--agent mcts:runs/ppo/20261107-133908/checkpoint_0200.pt@50 --opponent random --pairs 100"
make play ARGS="--agent mcts-uniform:200 --opponent random --pairs 5"
```

`mcts:<checkpoint.pt>[@simulations]` loads the network behind a `NetworkEvaluator` and rejects policy-only (REINFORCE) checkpoints, which have no value head. `mcts-uniform[:simulations]` is the search with a `UniformEvaluator`.

### Self-play

`play_self_play_game` plays one game with the same `MCTS` for both sides, through `ChessEnvironment`, so it ends under the same rules as every other game:

```python
# training/self_play_mcts.py
    while not env.is_over:
        root = mcts.search(board, add_noise=True)
        pending.append((encode_board(board), mcts.policy_target(root, board), board.turn))

        temperature = 1.0 if len(moves) < sampling_plies else 0.0
        move = mcts.select_move(root, temperature)
        step = env.step(move)
        board = step.observation
        moves.append(move)
        outcome = step.info["outcome"]

    record = GameRecord(moves=tuple(moves), outcome=outcome, truncated=env.is_truncated, start_fen=start_fen)
    samples = [Sample(planes, pi, outcome_for_agent(record, turn)) for planes, pi, turn in pending]
```

The planes and π are recorded **before** the move, for the position the search looked at. z is only known at the end, so each position keeps its side to move and gets `outcome_for_agent(record, turn)`: +1 if that side won, −1 if it lost, 0 for draws and truncated games. The `GameRecord` lets the existing tools (`MatchResult`, termination counts, PGN) work unchanged.

## Results

### Tests

50 tests across four files, all passing (234 in the whole suite, in about 16 seconds):

- `test_mcts.py` (34): selection (highest prior, highest Q, a neglected move is eventually selected); terminal values for mate by each colour, stalemate, bare kings and threefold repetition; expansion; `evaluate_leaf` never calls the evaluator on a finished game; backup signs with hand-computed numbers; mate in one for both colours; avoiding a move that allows mate in one; `N = 1 + sum of the children's N` over a whole tree; the board restored after simulations and after an evaluator error; root counts, a finished game rejected, the caller's board unchanged; Dirichlet noise keeps a distribution and does nothing at ε = 0; reproducibility with a seed; π in the side to move's indices (including Black); greedy, proportional and overflow-free temperature; `root_value`; `num_simulations = 1` rejected.
- `test_evaluator.py` (6): priors over exactly the legal moves, `train()` mode and finished games rejected, batch norm statistics unchanged.
- `test_mcts_agent.py` (5): the `Agent` protocol, only legal moves on 30 random positions with the board unchanged, mate in one for both colours, the same seed giving the same game.
- `test_self_play_mcts.py` (5): the side that mates gets z = +1 (for both colours), z alternates with the side to move, truncated games get z = 0, and every sample describes the position before its move.

### The signs, on real positions

With the `UniformEvaluator` (equal priors, value 0) and `c_puct = 1.5`:

| Position | Simulations | Result |
| --- | --- | --- |
| White mates with Qxf7# (43 legal moves) | 100 | Qxf7#: 98 visits, Q = +1.000; next best: 1 visit |
| Black mates with Qh4# (30 legal moves) | 100 | Qh4#: 87 visits, Q = +1.000 |
| Black must defend f7 (3...Nf6?? allows Qxf7#) | 200 / 2,000 / 5,000 | safe moves 18 / 279 / about 772 visits each; Nf6: 3 / 4 / 6 visits, Q = −0.333 / −0.500 / −0.667 |

- **The sign works two levels deep:** Black avoids the move that lets White mate.
- **Q is an average, not a minimum.** Nf6 is lost by force (−1), but its Q includes its first, uninformed visits, and the search stopped visiting it once the refutation was found. The visit count (6 of 5,000) is unambiguous, and that is what decides.
- **Qh4# gets fewer visits than Qxf7#** because it comes later in `board.legal_moves`: with equal priors, every child gets one visit before any gets a second. Mate tests therefore need at least `1 + number of legal moves` simulations.

The same mate-in-one search with the first `value = -value` removed from `backup` puts the visits on Qxh7, Qh6, Qg6 and Qg5 (3 each). Qxf7# is not even in the top four. Nothing crashes; only a test catches it.

### Dirichlet noise

The mate-in-one position, with an evaluator that gives Qxf7# a prior of 0.002 and makes every other position look +0.3 for White:

| Simulations | Without noise | With noise (α = 0.3, ε = 0.25), 200 seeds |
| --- | --- | --- |
| 100 | mate never visited | found in 6 of 200 searches |
| 800 | mate never visited | found in 45 of 200 |
| 3,200 | mate never visited | found in 92 of 200 |

Without noise the search is blind to the mate at any budget. With noise it is found in about one search in four at 800 simulations, and once it is visited even once, the exact −1 for the mated side takes over ("visited at least once" and "became the best move" were practically the same count).

### Search without knowledge

`mcts-uniform` against `RandomAgent`, 5 pairs, 300-ply limit:

| Simulations | Wins / draws / losses / unfinished | Score | Terminations |
| --- | --- | --- | --- |
| 50 | 0 / 5 / 3 / 2 | 0.35 | 3 checkmates against it, 5 threefold repetitions, 2 at 300 plies |
| 200 | 0 / 9 / 1 / 0 | 0.45 | 9 threefold repetitions, 1 checkmate against it |

It never wins against a random player. With 50 simulations it cannot see the opponent's threats (that needs one visit per own move and per reply, about 900 simulations), and with every non-terminal value at 0, almost all moves tie, so the greedy choice shuffles the same piece back and forth into a threefold repetition.

### The draw drift check

The Phase 6 question: does the search convert won positions? The PPO-trained `alpha_zero` 6×64 network from Phase 7 (`runs/ppo/20261107-133908/checkpoint_0200.pt`) against `RandomAgent`, 100 pairs, 4 random opening plies, 300-ply limit, on CPU:

| Agent | Wins / draws / losses | Score | Checkmates | Stalemates | Threefold | Insufficient material | Seconds per game |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Network alone (`policy:`, greedy) | 174 / 24 / 2 | 93.0% | 176 | 7 | 14 | 3 | 0.07 |
| Network + MCTS, 50 simulations (`mcts:...@50`) | 193 / 7 / 0 | 98.2% | 193 | 2 | 4 | 0 | 1.56 |

The other ending in the MCTS run was one draw by the fifty-move rule. The results are in `results/matches/20261108-163810.json` (network alone) and `results/matches/20261108-164309.json` (with MCTS, games in the `.pgn` next to it).

- **The search converts won positions.** Draws fall from 24 to 7, stalemates from 7 to 2, threefold repetitions from 14 to 4, and the two losses disappear. Same network, same opponent, same openings: the only difference is 50 simulations per move.
- **It does not remove every draw.** With 50 simulations and around 35 legal moves, most moves get one or two visits, so a stalemate two or three plies deep, or a repetition the opponent can force, is not always reached. More simulations, or a network whose value separates won from drawn positions, should close the rest.
- **The answer to the Phase 6 question is yes for play.** Whether it also stops the drift during training depends on the targets: Phase 9 has to watch the draw rate in self-play, now that π and z come from the search.

This checkpoint's value head was trained by PPO on discounted returns, not on the game result z. It has the right point of view (the side to move, because the encoding is relative), but its values shrink in long games. Phase 9 trains it on proper targets.

## Lessons

- **Search multiplies knowledge, it does not create it.** With a uniform evaluator, 200 simulations lose to a random player. With a network that already plays decently, 50 simulations remove most of the draws the network walks into (24 to 7 over 200 games). Each AlphaZero iteration only needs the search to make the network a little better.
- **Pick one sign convention and test each piece with hand-computed numbers.** A missing flip makes the search avoid mates, silently. Two sign bugs can cancel in an end-to-end test, so `backup` and selection each have their own numeric test.
- **Visit counts decide, not Q.** Q is an average that keeps its early guesses; N says how much the search trusted a move after looking deeper.
- **Exact terminal values are the search's own knowledge.** A checkmate in the tree gives −1 regardless of what the network thinks, which is why even the uniform search finds mate in one, and why the search avoids stalemates the network plays into.
- **Without noise, low-prior moves stay unexplored forever.** The noise only needs to work sometimes; training does the rest.
- **Separate deciding from learning.** The temperature decides how to play; π records what the search thought. Computing them in two functions keeps the training target independent of the move choice.
- **Fake evaluators make the search testable.** Every test of the search runs without a network, in milliseconds, through the `Evaluator` protocol.

## Still open from the roadmap

- **Speed.** 50 simulations per move cost 1.56 s per game on CPU in the match above, against 0.07 s for the network alone (22 times slower). AlphaZero's 800 simulations at batch 1 would make self-play far too slow to train with. Phase 10's batched inference across games is where the 60 to 145× from the Phase 7 benchmark becomes available; `scripts/benchmark_mcts.py` measures the time per simulation and the network's share of it.
- **Sparse π before the replay buffer (Phase 9).** A dense π is 4,672 float32 values (18.7 KB), about 80% of a sample, with only about 35 non-zero entries. A million positions would be 24 GB. Storing the indices and visit shares of the legal moves takes about 210 bytes.
- **Truncated games get z = 0.** Count how often it happens in Phase 9; with claimable draws ending games early, it should be rare.
- **First play urgency (FPU).** An unvisited child counts as Q = 0. In lost positions every unexplored move then looks better than the explored ones, so the search widens instead of deepening. Try the parent's value minus a small reduction (with the parent's sign flipped) if that shows up.
- **Tree reuse between moves (Phase 10).** The new root is an old child whose priors were never noised; it needs fresh noise.
- **The mate-in-one test in `test_evaluator.py`** duplicates the one in `test_mcts.py` and can be removed.
