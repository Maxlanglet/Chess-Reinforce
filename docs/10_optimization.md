# Phase 10: Optimisation

**Files:** `algorithms/mcts.py`, `algorithms/evaluator.py`, `agents/base.py` (`SteppedAgent`), `agents/mcts_agent.py`, `game.py` (`play_game_steps`), `evaluation/match.py`, `environment/encoding.py`, `training/self_play_mcts.py`, `training/self_play_workers.py`, `training/trainer.py`, `training/alphazero_config.py` (`self_play.workers`), `scripts/profile_self_play.py`
**Tests:** `tests/unit/test_mcts.py`, `tests/unit/test_evaluator.py`, `tests/unit/test_match.py`, `tests/unit/test_self_play_mcts.py`, `tests/unit/test_trainer.py`

## Problem

Phase 9 ended with a correct pipeline and an unusable speed: about 9.7 self-play positions per second on CPU, with one network call per simulation. Self-play was 99.9% of an iteration (500 s against 0.5 s of training), and the 200 iterations of the small config would have needed about 27 hours of self-play alone.

The rule for this phase: profile first, then optimise only what the profiler points at, and never change what the search computes. Every optimisation below has a test that compares the fast path with the slow one, move for move.

## Theory

### Where the time goes in one simulation

A simulation walks down the tree (`select_child` and `board.push` at every level), checks whether the leaf is a finished game, asks the network for priors and a value, expands the leaf and backs the value up. With a batch of one, the network call dominates: about 1 to 2 ms, against a few tens of microseconds for everything else.

A network call has a large fixed cost (moving data to the GPU, launching kernels, waiting for the result) and a small cost per board. Evaluating 32 boards in one call costs barely more than evaluating one. The search, though, needs the value of one leaf before it can choose the next path, so a single search cannot batch with itself without changing the algorithm (virtual loss).

**Batching across games does not change the algorithm.** 32 games are independent: each one has exactly one leaf waiting at any time. Collect the 32 leaves, evaluate them in one call, give each game its answer. Every game sees exactly the values it would have seen alone.

### Generators as pausable searches

To batch across games, a search has to stop at the leaf, hand the board to someone else, and resume when the answer arrives. A Python generator does exactly that:

```
search:   ... descend → yield leaf board ──────────────► driver collects boards from all games
                                                         one network call for the whole batch
          resume with (priors, value) ◄───────────────── driver sends each game its own answer
          expand, back up, next simulation ...
```

The search code is written once, as a generator. Two drivers run it:

- `run_with`: answers every board immediately with `evaluator.evaluate`. A batch of one, the old behaviour, used by `MCTSAgent.select_action` and in tests.
- `run_batched`: runs many generators side by side; each round, every network gets one batch with all the boards waiting on it.

Because both drivers run the same generator, "batched gives the same games as one by one" is a property that can be tested exactly.

### Processes, not threads

After batching, the profile shows that most of the time is Python: legal move generation, the tree walk, encoding, building `chess.Move` objects. Python runs one thread at a time (the GIL), so threads would not help. Separate processes each get their own interpreter and their own core.

Each worker owns a copy of the network and plays its share of the iteration's games, batched among themselves. The main process only sends the weights at the start of each iteration and collects the games at the end. The cost is one network copy (and one CUDA context) per worker, and a smaller batch per network call: 128 games over 4 workers is 32 games per batch at most.

### The game-over check

Phase 8 used the environment's rule in the search: `board.outcome(claim_draw=True)`. It is exact but slow (about 104 µs), because it also checks whether the side to move *could* claim a threefold repetition with one of its legal moves, which means playing every legal move. The cheap version is about 5 µs:

```
outcome()  +  is_repetition(3)  +  halfmove_clock >= 100
```

It misses one case: a draw that can only be claimed *with the next move*. In that position the search now keeps going instead of scoring a draw, and the draw is found one ply deeper, where it is a plain threefold repetition. The environment still uses `claim_draw=True`, so the rules of the game do not change; only the search's shortcut does.

## Implementation

### The search as a generator

One simulation:

```python
# algorithms/mcts.py
def simulation_steps(root, board, c_puct, contempt, root_color) -> Generator[chess.Board, Evaluation]:
    path = descend(root, board, c_puct)
    try:
        value = terminal_value(board, draw_value_for(board, root_color, contempt))
        if value is None:
            priors, value = yield board
            expand(path[-1], priors)
        backup(path, value)
    finally:
        for _ in range(len(path) - 1):
            board.pop()
```

- **A finished game never reaches the network.** Its exact value is backed up and the generator moves on to the next simulation without yielding.
- **The board is only valid until the reply is sent.** The search pushes moves onto its own board copy and pops them in `finally`, so the board handed to the driver must be evaluated before the search resumes. `evaluate_batch` reads every board before returning.
- **`finally` always restores the board,** also when the driver closes the generator because another game raised.

`MCTS.search_steps` chains `num_simulations` of these, with the Dirichlet noise added after the first one (which expands the root). `MCTS.search` is `run_with(search_steps(...))`.

### The batched driver

```python
# algorithms/mcts.py, run_batched
        while waiting:
            groups: dict[int, list[int]] = {}  # id(evaluator) -> indices of the generators waiting on it
            for index, (evaluator, _) in waiting.items():
                groups.setdefault(id(evaluator), []).append(index)
            replies: dict[int, Evaluation] = {}
            for indices in groups.values():
                evaluator = waiting[indices[0]][0]
                batch = evaluator.evaluate_batch([waiting[index][1] for index in indices])
                replies.update(zip(indices, batch, strict=True))
            for index, reply in replies.items():  # only after every batch: advance() overwrites waiting[index]
                advance(index, reply)
```

- **Requests carry their network.** `tagged` turns a generator that yields boards into one that yields `(evaluator, board)`. In an evaluation match, the candidate's leaves and the best network's leaves are grouped separately: one batch per network per round.
- **Replies are sent only after every batch is computed,** because sending a reply resumes the generator, which immediately overwrites its entry in `waiting` with its next request.
- **Results keep the input order,** whatever order the games finish in.

`NetworkEvaluator.evaluate_batch` stacks the encoded boards, builds all the legal masks, runs one forward pass, and copies probabilities and values back to the CPU once for the whole batch. It counts its calls and boards, so `boards / calls` is the mean batch size, logged as `self_play/mean_batch_size`.

### Games and matches use the same machinery

- **`SteppedAgent`** (`agents/base.py`) is a protocol for agents that can pause for the network: `select_action_steps(board)` yields requests and returns the move. `MCTSAgent` implements both protocols.
- **`play_game_steps`** (`game.py`) is `play_game` as a generator: a stepped agent's requests are passed through, other agents (`RandomAgent`, `MaterialAgent`) move immediately. `play_game` is `run_batched` over one game.
- **`play_match`** (`evaluation/match.py`) builds every game of the match first, then plays them all side by side with `run_batched`. The gate match and the baseline matches are batched like self-play.
- **`play_self_play_games`** (`training/self_play_mcts.py`) does the same for self-play, one `MCTS` per game.

### Children created only when visited

Before, expanding a node created one `MCTSNode` for each of its 30 to 40 legal moves. With 100 simulations, most of them were never visited. A node now stores its moves and priors as two lists, and its children as a list of `None` until selected:

```python
# algorithms/mcts.py
@dataclass(slots=True)
class MCTSNode:
    value_sum: float = 0.0
    visit_count: int = 0
    moves: list[chess.Move] = field(default_factory=list)
    priors: list[float] = field(default_factory=list)
    children: list["MCTSNode | None"] = field(default_factory=list)
```

`select_child` scores an unvisited child as `c_puct · prior · sqrt(N)` (Q = 0, visit count 0) without creating it, and creates only the winner. The PUCT score is computed inline in one loop, without a function call per child.

### Workers

```python
# training/self_play_workers.py
class SelfPlayPool:
    def __init__(self, config: AlphaZeroConfig, device: torch.device) -> None:
        self._executor = ProcessPoolExecutor(
            max_workers=self._workers,
            mp_context=multiprocessing.get_context("spawn"),  # fork would copy the parent's CUDA state, which breaks CUDA
            initializer=_init_worker,
            initargs=(config.network.model_dump(), str(device)),
        )
```

- **The pool lives for the whole run.** Starting a worker costs seconds (importing torch, initialising CUDA), so it happens once, in `train`, inside a `with` block that shuts the pool down after a crash or Ctrl+C.
- **Each worker builds its network once** in the initializer, sets `torch.set_num_threads(1)` (4 workers × 12 torch threads would fight over the cores), and ignores SIGINT: the main process handles Ctrl+C.
- **Weights travel as CPU tensors** (`state_dict` moved to the CPU, about 2 MB), loaded into the worker's network at the start of each task.
- **Games are dealt by stride** (worker `w` gets games `w, w + workers, ...`) and put back in seed order, so a run with workers is reproducible and its PGNs are in the same order as without.
- `self_play.workers = 1` keeps everything in the main process, which is what the tests and the profiler use by default.

### Smaller fixes

- **`terminal_value`** uses `outcome()`, `is_repetition(3)` and `halfmove_clock >= 100` instead of `outcome(claim_draw=True)` (see Theory).
- **`encode_board` mirrored the whole move stack.** `board.mirror()` copies the board *with* its move stack, so every Black-to-move encoding copied the whole game. It is now `board.copy(stack=False)` then `apply_mirror()`. The repetition flag is read before the copy, while the stack is still there.
- **`scripts/profile_self_play.py`** gained `--games N` (batched self-play), reports the mean batch size, and times the network per board at that batch size.

## Results

### Tests

The suite has 325 tests, all passing in about 22 seconds. The new ones compare each fast path with the slow one:

- `test_mcts.py`: batched searches give the same trees as one-by-one searches; expansion stores moves and priors without creating children; a search only creates the children it visits; a finished game never calls the evaluator; a draw that can only be claimed with the next move is not terminal.
- `test_evaluator.py`: `evaluate_batch` gives the same priors and values as `evaluate` called board by board.
- `test_match.py`: a match between two MCTS agents is batched per network and gives the same games as playing them one by one.
- `test_self_play_mcts.py`: batched self-play games match games played one by one, sample for sample.
- `test_trainer.py`: without gating, the latest network plays; the worker pool plays reproducible games; a training run with workers completes.

### Speed

| Setup | Positions per second | Self-play per iteration |
| --- | --- | --- |
| Phase 9: CPU, one network call per simulation | 9.7 | 434 to 573 s for 32 games |
| GPU, 32 games batched, one process (run `20261108-224414`) | about 53 | about 100 s for 32 games |
| GPU, 4 workers × 32 games batched (run `20261109-130210`) | about 200 | about 88 s for 128 games |

The final setup plays 4× more games per iteration than the overnight run in slightly less time, about 20× faster than Phase 9 per position. The 200 iterations of the small config now take about 5 to 6 hours, evaluations included.

### Where the time goes now

From the py-spy flame graph (`results/profile/flame.svg`, one process, batched games):

| Part | Share of self-play |
| --- | --- |
| `evaluate_batch` (legal moves, encoding, network, copying back) | 31% |
| of which the network forward pass | 11% |
| Legal move generation (python-chess), everywhere | 24% |
| Creating and hashing `chess.Move` objects | about 10% |
| `terminal_value` | 6% |
| `encode_board` | 5% |
| `select_child` | 4% |

The network is no longer the bottleneck: python-chess is. The mean batch size is 15 to 17 boards per call, below the 32 games per worker, because games finish at different times (from under 10 to 300 plies in one iteration) and the last games of an iteration run with small batches.

## Lessons

- **Write the slow path as the reference, then test the fast path against it.** Every optimisation here has a test that plays the same games both ways. That is how a bug in batching shows up as a failed test instead of a slightly weaker network after a night of training.
- **Generators separate "what to compute" from "when to compute it".** The search does not know whether it runs alone or with 31 other games; the drivers decide. One implementation, two schedules.
- **After batching, Python is the cost.** Once the network call is shared, legal move generation and object creation dominate, and only more processes (or a faster move generator) help.
- **Measure the batch you actually get.** 32 games per worker do not mean batches of 32; the tail of each iteration runs with a handful of games. `self_play/mean_batch_size` makes it visible.
- **Hidden copies are expensive.** `board.mirror()` copied the whole game history on every Black-to-move encoding. Nothing was wrong except the speed, so only the profiler could find it.
- **Shortcuts in the search must not change the game.** The cheap game-over check is only used inside the search; the environment keeps the exact rule, and the one position where they differ has its own test.

## Still open

- **Reuse the search tree between moves.** The subtree under the chosen move already has visits; keeping it saves part of the next search. Careful with the Dirichlet noise, which must be added to the new root again.
- **Mixed precision** (`torch.autocast`) for training and inference. Low priority while the network is 11% of self-play.
- **Keep games batched until the end of an iteration.** Starting new games as old ones finish (a fixed number of games in flight) would keep the batch at 32 instead of letting it shrink.
- **A faster move generator.** Legal move generation in python-chess is the largest single cost. A compiled move generator would be the next large speed-up, but it is a large change.
