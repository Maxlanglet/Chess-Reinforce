# Phase 2: Baseline agents and game runner

**Files:** `agents/base.py`, `agents/random_agent.py`, `agents/material_agent.py`, `game.py`, `evaluation/match.py`, `scripts/play_baseline.py`
**Tests:** `tests/unit/test_random_agent.py`, `tests/unit/test_material_agent.py`, `tests/unit/test_game.py`, `tests/integration/test_meterial_vs_random.py`, `tests/integration/test_random_games.py`

## Problem

A learning agent is only meaningful when measured against something. Before training anything, the project needs:

- a common interface that every player (hand-written, neural, MCTS) implements;
- fixed, reproducible opponents of known strength;
- one reusable function that plays a full game, and one that plays a fair match.

The two baselines bracket the early learning agents. `RandomAgent` is the floor: anything that learns at all must beat it. `MaterialAgent` is the first real target: it knows the piece values and a little tactics, but nothing about positions.

## The `Agent` protocol

```python
@runtime_checkable
class Agent(Protocol):
    def select_action(self, board: chess.Board) -> chess.Move: ...
```

- It is a structural `Protocol`, so agents do not inherit from anything. Any class with a matching `select_action` is an agent, and `isinstance(x, Agent)` works thanks to `@runtime_checkable`.
- The agent receives a `chess.Board` and returns a move. It **chooses** a move but never **plays** it; only the environment changes the game state.
- The board an agent receives is the environment's copy, so the agent may look ahead with `push`/`pop`. Agents must still leave it as they found it, and both baselines have a test for that.
- Agents have no `reset` or game-end callback. The future `PolicyAgent` and `MCTSAgent` (Phases 4 and 8) will implement the same single method, so every agent can play every other agent through the same runner.

## `RandomAgent`

Picks a legal move uniformly at random.

- It owns a private `random.Random(seed)` rather than using the global `random` module, so two agents never share a random stream, and a seeded agent always plays the same moves in the same positions.
- `seed=None` gives a non-reproducible agent.
- Tests check that the move is legal, the only legal move is found, the board is not changed, and equal seeds give identical games.

## `MaterialAgent`

A tiny search engine whose only knowledge is the piece values.

### Evaluation

```
material_balance(board, color) = Σ value(piece) × (own count − opponent count)
```

| Piece | Pawn | Knight | Bishop | Rook | Queen | King |
| --- | --- | --- | --- | --- | --- | --- |
| Value | 1 | 3 | 3 | 5 | 9 | 0 |

The balance is always computed for the **side to move**, so the same function serves both colours (`material_balance(board, WHITE) == -material_balance(board, BLACK)`).

### Search

The agent runs a fixed-depth **negamax** search (minimax where each side maximises its own score, and a child's score is negated when passed up):

```
select_action(board):
    for each legal move m:
        push(m); score[m] = -search(board, max_depth - 1); pop()
    return random choice among moves with the best score

search(board, depth):
    if checkmate:                  return -1000      (side to move is mated)
    if depth == 0 or game over:    return material_balance(board, side to move)
    return max over legal moves of -search(child, depth - 1)
```

- `max_depth` counts plies including the agent's own move. The default is **2**: the agent plays a move and considers every reply. With `max_depth=1` it only looks at its own move (the "one-ply lookahead" in the roadmap).
- Depth 2 is what lets it avoid simple blunders. In the `DEFENDED_PAWN` test, depth 1 grabs a pawn with the queen and loses the queen; depth 2 sees the recapture and declines.
- Checkmate is worth `CHECKMATE = 1000`, far above any material total, so a mate always wins over material.
- Ties between equally scored moves are broken with the agent's own seeded `random.Random`. Without this, the agent would play the same game every time (at the start position every move scores 0). A test checks that 20 seeds give more than one first move.
- There is no alpha-beta pruning, move ordering or caching. The cost grows as roughly (number of legal moves)^depth, about 35² ≈ 1,200 leaf positions per move at depth 2. That is fine for a baseline (about 0.13 s per full game against random) but depth 3 and beyond become slow.

### Known weaknesses

These are intentional simplifications, and worth knowing when reading game results:

- **Draws are scored as material, not 0.** When the search reaches a stalemate or other drawn position, it returns the material balance. A side that is a queen up sees a stalemate as "+9", just like a normal winning position, so it can stalemate the opponent by accident.
- **Repetition is not detected in the search.** The search uses `board.is_game_over()` without `claim_draw`, so a threefold repetition (which the environment does end) looks like an ordinary position.
- **No preference for faster mates.** A mate now and a mate in two score the same, so a winning agent may delay the mate. With a depth-2 horizon it can usually only see mate in one anyway.
- **No positional knowledge.** Piece activity, king safety and pawn structure are invisible to it; in quiet positions it effectively plays at random among material-equal moves.

## Game runner: `play_game`

```python
play_game(white, black, max_plies=300, start_fen=None) -> GameRecord
```

Creates a fresh `ChessEnvironment`, asks the agent whose turn it is for a move, steps the environment, and repeats until the game is over. Because agents receive the environment's observation copy, a buggy agent cannot corrupt the game, and an illegal move raises `IllegalMoveError` instead of being ignored.

`GameRecord` is a frozen dataclass:

| Field / property | Meaning |
| --- | --- |
| `moves` | Tuple of every move played |
| `outcome` | `chess.Outcome` (winner and termination reason), or `None` if truncated |
| `truncated` | `True` if the game hit `max_plies` |
| `result` | PGN result string: `"1-0"`, `"0-1"`, `"1/2-1/2"`, or `"*"` when truncated |
| `num_plies` | `len(moves)` |

The termination reason is not a separate field: it is `outcome.termination`. The result comes from `chess.Outcome.result()`, the same ground truth `python-chess` uses.

## Matches: `play_match`

```python
play_match(agent, opponent, num_pairs, max_plies) -> (MatchResult, list[PlayedGame])
```

- Games are played in **pairs**, one with each colour, so neither agent benefits from always having White.
- `MatchResult` counts wins, draws and losses from `agent`'s point of view, and computes `score = (wins + 0.5 × draws) / games`, the usual chess scoring.
- Each `PlayedGame` stores the record together with the White and Black agent names (class names), so the games can be written to PGN.
- The same agent objects are reused for every game, so their random generators keep advancing and each game is different, while the whole match stays reproducible for a given seed.

Truncated games (`"*"`) are currently added to `draws`; the `unfinished` field exists but is never incremented, so it always reads 0. The score is the same either way (both count as half a point), but the summary cannot yet tell a real draw from a cut-off game.

## Baseline script

```bash
uv run python scripts/play_baseline.py --pairs 50 --save-pgn
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--pairs` | 50 | Pairs of games (100 games in total) |
| `--max-plies` | `CHESS_MAX_PLIES` (300) | Truncation limit |
| `--depth` | 2 | `MaterialAgent` search depth |
| `--seed` | 0 | `MaterialAgent` seed; `RandomAgent` uses `seed + 1` |
| `--output` | `results/baseline` | Output folder |
| `--save-pgn` | off | Also write every game to a PGN file |

Each run writes `<timestamp>.json` (config, result, timings) and optionally `<timestamp>.pgn` to the output folder.

## Results

Run `results/baseline/20261101-113717` (`MaterialAgent` depth 2, seed 0, against `RandomAgent`, 100 games, 300-ply limit):

| Wins | Draws | Losses | Unfinished | Score |
| --- | --- | --- | --- | --- |
| 95 | 5 | 0 | 0 | 97.5% |

- All 95 wins were checkmates (48 as White, 47 as Black). Games lasted 57 plies on average (shortest 9, longest 158).
- The 5 draws were 3 stalemates and 2 threefold repetitions, exactly the two weaknesses listed above: the agent cannot tell a stalemate from a win, and it does not see repetitions coming.
- Total time 13 s, about 0.13 s per game.

`MaterialAgent` clearly beats `RandomAgent`, which completes the Phase 2 benchmark. The integration test `test_meterial_vs_random.py` guards this permanently: over 10 seeds per colour (200-ply limit), `MaterialAgent` must never lose.

## What this means for the next phases

- Every future agent only needs `select_action(board)` to be tested against both baselines with `play_match`.
- The first learning agent (Phase 4) should first beat `RandomAgent`, then aim at `MaterialAgent`. Beating `MaterialAgent` requires either learning not to hang pieces, or seeing further than two plies.
- The draw and repetition weaknesses make `MaterialAgent` a slightly soft opponent in winning positions. If it is used for evaluation later, scoring draws as 0 inside the search and using `claim_draw=True` would make it a stronger and fairer benchmark.
