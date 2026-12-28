# Phase 3: State and action encoding

**File:** `src/chess_reinforce/environment/encoding.py`
**Tests:** `tests/unit/test_encoding.py`, `tests/unit/test_move_encoding.py`

## Problem

The environment and the agents speak in `chess.Board` and `chess.Move` objects. A neural network only understands fixed-size arrays of numbers: it reads a tensor and writes a tensor. This phase builds the translation layer in both directions:

- **State encoding:** `chess.Board` → a `(20, 8, 8)` `float32` array the network reads.
- **Action encoding:** `chess.Move` ↔ an integer in `[0, 4672)`, one integer per output neuron of the network.

`encoding.py` depends only on `chess` and `numpy`. Converting to a `torch` tensor happens at the model boundary (Phase 4).

## The big picture: why moves need an index

A policy network cannot output "e2e4". Its last layer has a fixed number of outputs, and it produces one score (logit) per output. The move index is the **contract** that says which output means which move: output 76 always means "pawn-like slide north by 2 from e2", output 4038 always means "knight jump from g1 to f3", and so on.

Every component from Phase 4 onwards goes through this contract.

### Playing a move (inference)

```
chess.Board
    │ encode_board
    ▼
(20, 8, 8) planes ──► network ──► 4672 logits
                                      │ legal_mask(board): illegal logits → -inf
                                      ▼
                                  softmax → probability per legal move
                                      │ sample (training) or argmax (evaluation)
                                      ▼
                                  index ──► index_to_move(index, board) ──► chess.Move ──► env.step
```

The network scores all 4672 slots, including impossible ones. `legal_mask` is what keeps it honest: it marks the slots of the legal moves in the current position, and every other slot is set to `-inf` before the softmax, so its probability is exactly 0. The network never has to learn the rules of chess; it only has to learn which legal move is good.

### Learning from a move (training)

The other direction is used to compute the loss:

- **REINFORCE / PPO (Phases 4 and 5):** after a game, each played move is turned back into its slot with `move_to_index`. The loss is `-log π(slot) × G_t`, which pushes up (or down) exactly that one output neuron.
- **AlphaZero (Phases 6 to 9):** MCTS produces visit counts for the legal moves. They are written into a 4672-long vector at their `move_to_index` positions, giving the policy target `π` that the network's output is trained to match. MCTS also uses `index_to_move` to turn the network's priors into child nodes.

### Why a fixed, perspective-relative meaning matters

Because a slot always means the same move **relative to the side to move**, what the network learns in one game transfers to every other game. "Push the king's pawn two squares" is one output neuron, whether White plays e2e4 or Black plays e7e5 (`test_mirrored_moves_share_an_index`). This matches the board encoding, which is also flipped for Black, so the network only ever sees the game from "my" side, moving up the board.

## State encoding: `encode_board`

The board is always encoded **from the side to move's perspective**. When Black is to move, the board is mirrored first (`board.mirror()` flips the ranks and swaps the colours), so "my" pieces are always the White pieces of the encoded board and "my" pawns always move towards rank 8.

Indexing is `planes[plane, rank, file]`, with rank 0 being my back rank and file 0 the a-file.

| Plane | Content | Values |
| --- | --- | --- |
| 0–5 | My pawns, knights, bishops, rooks, queens, king | 1 on occupied squares |
| 6–11 | Their pawns, knights, bishops, rooks, queens, king | 1 on occupied squares |
| 12 | My kingside castling right | whole plane 0 or 1 |
| 13 | My queenside castling right | whole plane 0 or 1 |
| 14 | Their kingside castling right | whole plane 0 or 1 |
| 15 | Their queenside castling right | whole plane 0 or 1 |
| 16 | En passant target square | single 1, only if an en passant capture is legal |
| 17 | Half-move clock / 100 | whole plane in [0, 1] (the fifty-move rule triggers at 100) |
| 18 | Position has occurred before (`is_repetition(2)`) | whole plane 0 or 1 |
| 19 | Colour to move (1 = White) | whole plane 0 or 1 |

```
 Start position, White to move           Plane 0 (my pawns)     Plane 6 (their pawns)
 rank 7  r n b q k b n r                 0 0 0 0 0 0 0 0        0 0 0 0 0 0 0 0
 rank 6  p p p p p p p p                 0 0 0 0 0 0 0 0        1 1 1 1 1 1 1 1
  ...                                     ...                    ...
 rank 1  P P P P P P P P                 1 1 1 1 1 1 1 1        0 0 0 0 0 0 0 0
 rank 0  R N B Q K B N R                 0 0 0 0 0 0 0 0        0 0 0 0 0 0 0 0
```

(Printed with rank 7 on top; in the array, row 0 is rank 0.)

Decisions:

- **Scalar features as constant planes.** Castling rights, the clock, repetition and colour are single numbers, broadcast to a full 8×8 plane so every convolution sees them at every square.
- **Repetition is computed before mirroring**, because the mirrored board has no move history.
- **En passant is only marked when the capture is actually legal** (`has_legal_en_passant`), not after every double pawn push. Otherwise two identical positions could get different encodings.
- **The colour plane** breaks the perfect symmetry on purpose. The rules are symmetric, but the position is not entirely (for example, the side with the first move has a small advantage), and it costs one plane.
- No history of previous positions (AlphaZero stacks 8). It can be added later if the network needs it.

## Action encoding: the 73 × 64 layout

Every move is described as "from square + move type". There are 73 move types:

| Types | Meaning | Count |
| --- | --- | --- |
| 0–55 | Queen-like slide: 8 directions × distance 1–7, `type = direction × 7 + (distance − 1)` | 56 |
| 56–63 | Knight jump: 8 offsets | 8 |
| 64–72 | Underpromotion: 3 pawn directions (capture left, straight, capture right) × 3 pieces (N, B, R) | 9 |

Directions in order are N, NE, E, SE, S, SW, W, NW. The index is

```
index = move_type × 64 + from_square        (from_square: 0 = a1 … 63 = h8)
```

so the 4672 outputs reshape naturally to `(73, 8, 8)`: one 8×8 plane per move type, which is the shape a convolutional policy head produces.

Every non-knight, non-underpromotion move is a slide, so this covers all pieces: a king step is a slide of distance 1, castling is the king sliding 2 squares east or west, a pawn push or capture is a slide of distance 1 or 2.

Examples (checked in `test_known_indices`):

| Move | Type | Index |
| --- | --- | --- |
| e2e4 | N, distance 2 → 1 | 1 × 64 + 12 = 76 |
| g1f3 | knight offset (+2, −1) → 63 | 63 × 64 + 6 = 4038 |
| e7e8=N | straight, knight → 67 | 67 × 64 + 52 = 4340 |
| e7e8=R | straight, rook → 69 | 69 × 64 + 52 = 4468 |

### Lookup tables

The mapping is computed once at import by `_build_tables()`:

- `_MOVE_TO_INDEX: dict[(from, to, promotion), int]` for encoding.
- `_INDEX_TO_KEY: list[(from, to, promotion) | None]` of length 4672 for decoding.

Only **1858** of the 4672 slots correspond to a move that can exist on a board; the rest (for example, sliding north from rank 8) stay `None`. These dead slots are always masked out, so they cost nothing but a few unused weights. Keeping them gives the regular `(73, 8, 8)` shape instead of a compact but shapeless list of 1858.

The tables turn encoding and decoding into a dictionary and a list lookup, instead of re-deriving directions and distances for each of the ~35 legal moves in every position, millions of times during training.

### Public functions

```python
move_to_index(move, turn) -> int
index_to_move(index, board) -> chess.Move
legal_mask(board) -> np.ndarray  # shape (4672,), dtype bool
```

- `move_to_index` mirrors the move when `turn` is Black, then looks it up. It only needs the colour, not the board.
- **Queen promotions** have no slot of their own: e7e8=Q is stored as the plain slide e7e8. `move_to_index` drops the queen before the lookup.
- `index_to_move` needs the board to undo that: if the decoded move is a slide onto the last rank by a pawn, it adds the queen promotion back. It then mirrors the move back for Black.
- `index_to_move` raises `ValueError` for out-of-range or dead slots; `move_to_index` raises `ValueError` for a move that cannot be encoded.

## Tests

- **Board:** shape and dtype, pawns on the right squares, 32 pieces at the start, Black's encoding equals the encoding of the mirrored board, castling planes swap with perspective, en passant marks exactly one square and only when legal, scaled half-move clock, repetition, colour, and the input board is not mutated.
- **Tables:** 4672 slots, 1858 reachable, the two tables are inverses, known indices, no queen-promotion keys.
- **Moves:** round trip `index_to_move(move_to_index(m)) == m` for every legal move in every position of 30 random games; legal moves never share a slot; `legal_mask` has as many `True` values as there are legal moves; queen and underpromotions for both colours; dead slots raise.

## What this means for the next phases

- The Phase 4 network takes `(batch, 20, 8, 8)` and outputs `(batch, 4672)` logits. Torch conversion stays in the model code.
- Masking is `logits[~legal_mask(board)] = -inf` before the softmax, both when sampling and when computing the loss.
- Training data stores moves as integers from `move_to_index`, not as `chess.Move`, so batches are plain arrays.
- If a profiler later shows `encode_board` or `legal_mask` as a bottleneck (Phase 10), they are the first candidates for caching or vectorising.
