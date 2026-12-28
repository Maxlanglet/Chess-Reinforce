# Phase 1: Chess environment

**File:** `src/chess_reinforce/environment/chess_env.py`
**Tests:** `tests/unit/test_chess_env.py`

## Problem

Every later phase (baselines, REINFORCE, PPO, self-play, MCTS) needs one trusted place that answers three questions:

1. What is the current position, and which moves are legal?
2. What happens when a move is played?
3. Is the game over, and who gets what reward?

If the rules or rewards are wrong here, every learning algorithm built on top silently learns the wrong thing. That is why the environment is kept small, strict and heavily tested, and why it knows nothing about agents, tensors or neural networks.

## Design

`ChessEnvironment` is a thin, Gym-like wrapper around `python-chess`. `python-chess` owns the rules (move generation, check, castling, en passant, promotion, draw detection); the wrapper adds an RL interface, error handling, truncation and rewards.

```
          reset(fen)                         step(move)
              │                                  │
              ▼                                  ▼
   ┌───────────────────────┐   legal?   ┌──────────────────┐
   │  chess.Board (private)│◄───────────│ IllegalMoveError │ (state unchanged)
   │  + cached outcome     │    no      └──────────────────┘
   └───────────┬───────────┘
               │ yes: push(move), recompute outcome
               ▼
   StepResult(observation, reward, terminated, truncated, info)
```

### Public interface

| Member | Returns | Notes |
| --- | --- | --- |
| `ChessEnvironment(max_plies=300)` | | Raises `ValueError` if `max_plies < 1` |
| `reset(fen=None)` | `chess.Board` | Starting position, or any position given as FEN |
| `get_observation()` | `chess.Board` | A **copy** of the board, move history included |
| `get_legal_actions()` | `list[chess.Move]` | All legal moves for the side to move |
| `step(move)` | `StepResult` | Applies one move (one ply) |
| `is_terminated` | `bool` | The game ended by the rules |
| `is_truncated` | `bool` | The ply limit was reached before the game ended |
| `is_over` | `bool` | `is_terminated or is_truncated` |

`StepResult` is a frozen dataclass:

| Field | Type | Meaning |
| --- | --- | --- |
| `observation` | `chess.Board` | Copy of the board after the move |
| `reward` | `float` | Reward for the player who just moved |
| `terminated` | `bool` | Game ended by checkmate or draw |
| `truncated` | `bool` | Game cut off by `max_plies` |
| `info` | `dict` | `{"outcome": chess.Outcome \| None}` (winner and termination reason) |

## Specificities and decisions

### Observations are `chess.Board` copies

The observation is a full `chess.Board`, not a tensor. Turning a board into network input is a separate concern handled in Phase 3 (`encoding.py`).

The board is copied every time, so an agent can push and pop moves on it to look ahead without touching the real game. A test checks that pushing a move on an observation does not change the environment. The copy keeps the move stack, which matters because repetition detection (and later a repetition plane in the encoding) needs the history.

### `step` is atomic

`step` checks legality with `board.is_legal(move)` before changing anything. An illegal move raises `IllegalMoveError` and leaves the position exactly as it was. Playing after the game has ended raises `GameOverError`. Both inherit from `ChessEnvironmentError`, so callers can catch either specifically or both together.

This is deliberately strict: a learning agent that outputs an illegal move is a bug (the action masking in Phase 4 should make it impossible), so it should fail loudly rather than be silently corrected.

### Promotions must name the piece

`e7e8` is not legal; `e7e8q` is. The environment does not guess a default promotion piece.

### Claimable draws end the game

The outcome is computed with `board.outcome(claim_draw=True)`. Threefold repetition and the fifty-move rule therefore end the game as soon as they can be claimed, instead of waiting for the automatic fivefold repetition or seventy-five-move rule. This keeps self-play games shorter and avoids long, pointless shuffling.

The full list of terminations is the one from `chess.Termination`: checkmate, stalemate, insufficient material, threefold repetition, fifty moves (plus the automatic fivefold and seventy-five-move rules, which a claimed draw always reaches first).

The outcome is cached after every `reset` and `step`, so `is_terminated` does not recompute it. `reset(fen)` also computes it, so starting from an already finished position (for example a checkmate FEN) gives a game that is immediately over.

### Truncation is separate from termination

A game that reaches `max_plies` (default 300, set via `CHESS_MAX_PLIES` in `config.py`) is **truncated**, not terminated. The two flags are never both true: if the last allowed ply also ends the game, the game counts as terminated.

The distinction matters for learning. A terminated game has a true result. A truncated game has no result; its final position is not a loss or a draw, so the training code must not treat it as one (later phases either drop these games or bootstrap from the value head).

### Rewards are from the mover's perspective

The reward in a `StepResult` belongs to the player who just moved:

| Situation after the move | Reward |
| --- | --- |
| The mover delivered checkmate | `+1.0` |
| Draw (stalemate, repetition, etc.) | `0.0` |
| Game still running, or truncated | `0.0` |

`_reward_for` also has a `-1.0` branch for when the winner is not the mover, but in legal chess that branch cannot be reached: a player can never lose on their own move. **The loser's −1 is never emitted by the environment.** The training code must assign it to the loser's last move (or, equivalently, compute returns with the sign flipped for alternate plies). This is the main thing to remember when computing returns in Phase 4 and value targets in Phase 6.

Rewards are sparse: every non-final move gets 0, and there is no material or positional shaping. This follows the project rule that no hand-crafted or Stockfish evaluations are used as training signal.

## Tests

`tests/unit/test_chess_env.py` covers:

- 20 legal moves in the starting position; `step` places the piece and switches the side to move
- An illegal move raises and leaves the FEN unchanged
- The observation is a copy
- Checkmate for each colour (Fool's mate for Black, Scholar's mate for White) gives `+1` to the mover
- Stalemate and threefold repetition terminate with reward `0` and the right `Termination`
- Promotion requires a piece; kingside castling moves both king and rook; en passant removes the captured pawn
- Truncation after `max_plies`, then `GameOverError` on the next move
- `max_plies=0` raises `ValueError`

`tests/integration/test_random_games.py` plays 20 full random games through `play_game` and checks that each one either has an outcome or is truncated, never both or neither.
