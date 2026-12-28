# Phase S2: Lichess data, download and streaming

**Files:** `src/chess_reinforce/supervised/sources.py`, `src/chess_reinforce/supervised/parallel.py`, `src/chess_reinforce/supervised/config.py` (`DataConfig`), `scripts/explore_lichess.py`, `scripts/benchmark_sources.py`
**Tests:** `tests/unit/test_sources.py`, `tests/unit/test_parallel.py`, fixtures in `tests/fixtures/` (`sample_games.pgn`, `sample_evals.jsonl`)

## Problem

Supervised training needs two kinds of data: strong human games (which move to play, and who won) and Stockfish evaluations (how good a position is). Lichess publishes both, for free, but the files are large: one month of games is 6 GB compressed and about 40 GB of text, and the evaluations database is 22.5 GB compressed. Neither fits in memory, and decompressing them to disk would waste hundreds of gigabytes.

So this phase builds readers that stream the compressed files one game or one position at a time, filters that keep only the games worth learning from, and counts of what every filter removed. Nothing is encoded or trained yet: S3 turns the games into positions.

## Theory

### The sources

| Source | Content | Format | Used for |
| --- | --- | --- | --- |
| Monthly files (database.lichess.org) | Every rated game of one month | PGN, zstd-compressed (`.pgn.zst`) | Policy (the human move) and value (the result) |
| Lichess Elite Database | Games between strong players, already filtered | PGN in a `.zip` per month | Not used yet; the reader supports it |
| Evaluations database (`lichess_db_eval.jsonl.zst`) | Positions analysed by Lichess users with Stockfish | One JSON object per line, zstd | Value labels in S6 |

The Lichess database is released under CC0 (public domain). We use June 2018 (`lichess_db_standard_rated_2018-06.pgn.zst`): one month gives more positions than S4 needs (see Results), and older months are much smaller than recent ones (recent months are around 30 GB each).

### Why both games and evaluations

The network has two heads. The policy head learns "which move would a strong player make here?", and the move actually played in a game is an excellent target. The value head learns "who is winning here?", and a game only offers its final result z: every position of a game gets the same label, even the positions before a blunder that decided it. Only 3.8% of games are drawn, so even an equal opening position is labelled +1 or −1. One result shared by about 74 positions is a noisy, easily overfitted target, and it is the same kind of target the self-play value head never learned from (`docs/09_alphazero.md`).

A Stockfish evaluation labels the position itself. S5 trains on games alone; S6 adds Stockfish values (local Stockfish on game positions, the `[%eval]` comments some games carry, and the evaluations database) and compares them on the ladder. Games are therefore **not** filtered on having evaluations: only 9% of the kept games have `[%eval]` comments, and requiring them would throw away 91% of the policy data to improve the value target a little.

### Streaming

A zstd file is read through three layers, each asking the one below for a small chunk only when it needs one:

    file on disk (bytes) → zstd stream_reader (decompressed bytes) → TextIOWrapper (text lines) → read_game / json.loads

The readers are Python generators: `yield` hands over one game and pauses the function until the caller asks for the next, so only one game is in memory. The file is opened inside the generator, so it stays open while the caller loops and closes when the loop ends or stops early.

### Which games to keep

- **Rating.** Both players at or above `min_rating` (2000). Only the lower of the two ratings matters: a 2400 beating a 1500 teaches little.
- **Speed.** Lichess's classes from `TimeControl` (`"600+5"`): estimated duration = base + 40 × increment, in seconds. Under 30 s ultrabullet, under 180 bullet, under 480 blitz, under 1500 rapid, otherwise classical; `"-"` is correspondence. Bullet moves are played on reflex, not thought.
- **Termination.** Only `"Normal"`: checkmate, resignation, stalemate, draws by agreement or rule. A game lost on time or abandoned in a winning position teaches the value head the wrong answer.
- **Result.** `1-0`, `0-1` or `1/2-1/2`; `*` (unfinished) has no value target.
- **Length.** At least `min_plies` (20) plies: very short games are mostly early resignations or abandonments.
- **Readable moves.** python-chess does not raise on an illegal move: it records it in `game.errors` and stops the mainline there. Such games are dropped.

The roadmap's starting point was rapid or slower at 2000. That keeps only 0.2% of games, about 40,000 per month (see Results), so we took the roadmap's fallback: blitz or slower, about ten times more data.

### Skipping the moves of rejected games

Parsing moves is the expensive part of `read_game`, and about 98% of games are dropped on their headers. python-chess's `read_game` does not build the game itself: it reads the PGN and calls methods on a **visitor** (`visit_header`, `end_headers`, `visit_move`, ...). The default visitor, `GameBuilder`, turns those calls into a `Game`. Our subclass decides at `end_headers`: if the headers fail, it returns `SKIP`, and python-chess scans the movetext only to find where the game ends, without building a board or checking a move.

### The evaluations file

    {"fen": "... w - -", "evals": [{"pvs": [{"cp": 311, "line": "g2e4 f7f5 ..."}], "knodes": 206765, "depth": 36}, ...]}

- `fen` has 4 fields only: no half-move clock and no move number. python-chess fills in 0 and 1.
- `evals` holds several analyses of the same position. Lichess orders them by number of principal variations, not by depth (asking for more lines costs depth), so the deepest one is found with `max`, ties broken by `knodes`.
- `pvs` are the best lines, best first. Each has either `cp` (centipawns) or `mate` (moves to mate, negative when Black mates).
- **Scores are from White's point of view**, also when Black is to move. The network's value is from the side to move's, so S6 flips the sign; S2 keeps the raw numbers.

### Parallel parsing

python-chess is pure Python, and Python's global interpreter lock lets only one thread run Python code at a time, so threads do not help. Processes do, at the cost of pickling everything sent to or returned from a worker.

The roadmap suggested one file range per worker. That does not work on `.zst`: the decoder's state at any byte depends on everything before it, and there is no index from text positions to compressed bytes. With one file the design is one reader and N workers:

    reader (main process)                              workers (×N)
    decompress → split into games → header check       read_game → move checks → fn(game)
    → chunks of kept game texts ── pickle ──►          ── results and counts ──► reader

- **Header check in the reader.** The reader already sees every header line as text; a regular expression turns them into a dict for the same `reject_headers`. Only the about 2% of games that pass are pickled.
- **Chunks** of a few hundred games spread the fixed cost of each round trip (pickling, waking a process).
- **Backpressure.** At most 2 chunks per worker are in flight; the reader waits for the oldest result before reading on, so memory stays bounded.
- **Order.** Results are collected oldest first, so the output is in file order and equal to the single-process output.
- **Amdahl's law.** The reader is serial, so no number of workers can make the pipeline faster than the reader alone.

## Implementation

### `sources.py`

- `open_text(path)`: a text stream over `.zst`, `.zip` (exactly one member) or a plain file, decompressed as it is read.
- `iter_games(path)`: every game, in file order, `game.errors` set on broken games.
- `speed(time_control)`: the Lichess classes; raises `ValueError` on an unreadable value.
- `reject_headers(headers, config)`: a pure function from a header dict to the first failing reason (`no_result`, `termination`, `bad_time_control`, `speed`, `missing_rating`, `low_rating`) or `None`.
- `reject_moves(game, config)`: `parse_error`, `too_short`, `no_evals` (only with `require_evals`) or `None`.
- `_HeaderFilter`: the visitor that returns `SKIP` on rejected headers, and collects parse errors without logging each one.
- `iter_filtered_games(path, config, stats, limit)`: the kept games; every rejected game is counted in `FilterStats` under its first failing reason, so the counts add up to the total. The caller passes `stats` in and reads it after the loop, because a generator cannot easily return a second value to a `for` loop.
- `PositionEval`: a frozen, slotted record: `fen`, `depth`, `knodes`, `white_cp` or `white_mate`, `best_move` (UCI). The `white_` prefix keeps the point of view impossible to miss.
- `parse_eval_line(line, min_depth, validate)`: a pure function from one line to a `PositionEval` or a reason, cheapest checks first: `malformed` (bad JSON, missing fields, both or neither of `cp` and `mate`), `no_eval`, `shallow`, then with `validate` `bad_fen` (unparseable or impossible position) and `illegal_move`. Castling rights that the pieces no longer allow (positions from the board editor) are repaired instead of rejected.
- `iter_evals(path, config, stats, validate)`: every position, counted in `EvalStats`.

### `parallel.py`

- `iter_game_texts(text)`: (headers, full text) per game, without parsing moves. A header line after movetext starts the next game.
- `prefiltered(text, config, stats, limit)`: in the reader, the texts of the games whose headers pass.
- `map_filtered_games(path, config, fn, workers, stats, chunk_size, limit)`: `fn(game)` for every kept game, in file order, computed in `spawn` worker processes that ignore Ctrl+C (the main process shuts the pool down), as in `SelfPlayPool`. `fn` must be a module-level function: workers receive it by name. In S3, `fn` becomes "game to encoded positions".

### `DataConfig`

New fields: `speeds` (default blitz, rapid, classical), `terminations` (default `Normal`), `require_evals` (default false), `min_eval_depth` (default 20). `raw_dir` and `dataset_dir` point to the second disk in `configs/supervised_small.toml`.

### Scripts

    uv run python scripts/explore_lichess.py <file>.pgn.zst --limit 1000000
    uv run python scripts/explore_lichess.py <file>.jsonl.zst --limit 1000000 [--no-validate]
    uv run python scripts/benchmark_sources.py <file>.pgn.zst --limit 1000000 [--workers 1 2 4 6 8 11] [--work encode|plies]

- `explore_lichess.py`: what a file contains. For games, headers only: speeds, terminations, results, ratings, and what each threshold would keep. For evaluations, every depth kept (`min_eval_depth = 0`): rejections, mates, side to move, depth distribution, size of the scores.
- `benchmark_sources.py`: the reader alone (after a warm-up pass that puts the file into the page cache), the single process, then each worker count, on the same first `--limit` games. Every parallel run must give the same counts and the same number of positions as the single process, or the script stops. The work per kept game is `plies` (parsing only) or `encode` (an S3 preview: `encode_board` and the legal move indices for every position). It ends with the filter summary.

## Results

### Tests

- `test_sources.py` (60 tests):
  - All three formats read the same games.
  - An illegal move is recorded, not raised.
  - The readers stream: a file ending in invalid UTF-8 still yields its first game or position.
  - A zip with several files is rejected.
  - The speed classes, including the boundaries (180 s is blitz, 1500 s is classical).
  - Every header check, missing headers, and the first-failing-reason rule.
  - The fixture's 9 games, each kept or dropped for the expected reason, with counts that add up; this includes a bullet game with an illegal move counted as `speed`, which proves its moves were never parsed.
  - `min_plies` is inclusive.
  - `require_evals` and `min_eval_depth`.
  - The deepest evaluation wins even when it is not first, and ties go to the most nodes.
  - Scores stay from White's view.
  - The 4-field FENs load.
  - Every line check, the castling repair, and what `validate=False` lets through.
- `test_parallel.py` (7 tests): the reader's header split agrees with python-chess, and `map_filtered_games` gives the same games, order and counts as `iter_filtered_games` with 1 and 3 workers and chunks of 1, 2 and 100 games.

### What a monthly file contains

First 1,000,000 games of June 2018, headers only (`explore_lichess.py`, 50 s):

| Speed | Share | Termination | Share |
| --- | --- | --- | --- |
| Ultrabullet | 2.2% | Normal | 65.8% |
| Bullet | 32.7% | Time forfeit | 33.9% |
| Blitz | 46.6% | Abandoned | 0.3% |
| Rapid | 14.9% | Rules infraction, Unterminated | under 0.1% |
| Classical | 3.3% | | |
| Correspondence | 0.2% | | |

- Results: 49.8% White wins, 46.5% Black wins, 3.8% draws, 163 unfinished (`*`).
- No missing ratings. The lower of the two ratings peaks at 1500 to 1600; it is 2000 or more in 6.3% of games.
- The first 100,000 games gave nearly the same percentages, although they cover only about one hour of play.

Kept by the header filters (both ratings at or above the threshold, `Normal` termination):

| Threshold | Rapid or slower | Blitz or slower |
| --- | --- | --- |
| 1800 | 1.6% | 8.5% |
| 2000 | 0.2% | 2.2% |
| 2200 | 0.01% | 0.4% |
| 2400 | 0.0% | 0.03% |

### The filters on 1,000,000 games

Blitz or slower, both at 2000 or more, `Normal`, at least 20 plies:

| Reason | Games | Share |
| --- | --- | --- |
| `low_rating` | 476,019 | 47.6% |
| `termination` | 343,025 | 34.3% |
| `speed` | 158,991 | 15.9% |
| `too_short` | 276 | 0.03% |
| `no_result` | 153 | 0.02% |
| **kept** | **21,536** | **2.2%** |

- 1,934 of the kept games (9.0%) have `[%eval]` comments.
- No game had a parse error.
- The checks run in the order `no_result`, `termination`, `bad_time_control`, `speed`, `missing_rating`, `low_rating`, then the move checks. Each game is counted under its first failure, which changes the attribution, not which games are kept: most bullet games lost on time are counted under `termination`, so "speed 15.9%" does not mean that 15.9% of games are bullet.
- The header filters do nearly all the work: only 0.03% of games are dropped after their moves are parsed.

### The evaluations file

First 1,000,000 lines, validated (31,000 positions/s):

| | Share of kept positions |
| --- | --- |
| Rejected as `bad_fen` (before the castling repair) | 0.6% of lines |
| Centipawn scores | 82.2% |
| Mate scores | 17.8% |
| White to move / Black to move | 52.1% / 47.9% |
| Depth ≥ 15 / 20 / 25 / 30 / 40 | 98.8% / 88.9% / 64.4% / 46.2% / 24.1% |
| \|cp\| < 50 / 50–99 / 100–299 / 300–999 / ≥ 1000 | 38.4% / 13.8% / 13.2% / 14.9% / 2.0% (of all kept positions, mates included in the total) |

- **Why positions fail the board check.** In the first 300,000 lines: 1,387 had castling rights the pieces no longer allow, for example a castled White king still marked `Q`; 55 had impossible material, such as 48 White pawns. Both come from Lichess's board editor. The castling ones are real positions with one wrong flag, so they are now repaired with `clean_castling_rights()` and kept; the others stay rejected.
- `min_eval_depth = 20` keeps 88.9%; the bucket just below (15 to 19) holds 9.8%.
- Mates are far more frequent than in games (puzzles and endgames get analysed), so S6 should check that they do not dominate the value targets.
- Cost per line: `json.loads` about 2 µs, `chess.Board(fen)` about 22 µs, `is_legal` about 1.4 µs. Building the board is about 90% of the cost.

### Speed of each stage

First 200,000 games, one core:

| Stage | Speed |
| --- | --- |
| Decompress and split into lines | 294,000 games/s (628 MB/s of text) |
| Reader: split into games and check headers (regex) | 127,000 to 144,000 games/s |
| Filter with python-chess (`iter_filtered_games`) | 21,000 games/s |
| `read_game` on a kept game | 1,370 games/s |
| S3 preview: `encode_board` and legal move indices | 22,600 positions/s, about 300 games/s (74 plies per game) |

zstd is nearly free; the time is spent in Python reading the headers of every game and encoding the kept ones. The roadmap's "a few hundred games per second" for `read_game` was pessimistic: on these games it parses about 1,400 per second.

### Workers

`benchmark_sources.py --limit 1000000 --chunk-size 200 --work encode` (21,536 kept games, about 108 chunks, 1.59 million positions), Ryzen 5 7600X (6 cores, 12 threads):

| Run | Time | Games/s | Positions/s | Speed-up | Efficiency vs 1 worker |
| --- | --- | --- | --- | --- | --- |
| Reader only | 7.0 s | 143,600 | | | |
| Single process | 114.5 s | 8,700 | 13,900 | 1.00× | |
| 1 worker | 86.0 s | 11,600 | 18,500 | 1.33× | 100% |
| 2 workers | 44.8 s | 22,300 | 35,500 | 2.55× | 96% |
| 4 workers | 23.9 s | 41,900 | 66,700 | 4.80× | 90% |
| 6 workers | 18.1 s | 55,300 | 88,000 | 6.34× | 79% |
| 8 workers | 17.3 s | 57,900 | 92,200 | 6.63× | 62% |
| 11 workers | 15.8 s | 63,100 | 100,400 | 7.23× | 49% |

- **Predictions matched.** Before running: about 119 s for the single process (47 s of filtering plus 72 s of encoding), and 7 to 8× faster with 11 workers.
- **Every run agreed with the single process**: same games, same counts, same number of positions on a million real games.
- **1 worker is already faster than the single process.** That is not parallelism: the reader's regex reads headers about 7 times faster than python-chess, and reading and parsing overlap in two processes.
- **The curve flattens after 6 workers**: 6 physical cores, and 6 workers plus the reader fill them. The other 6 hardware threads share a core with the first ones and add about 15% together.
- **The limit is the CPU, not the reader.** The reader needs 7 s, and the pipeline takes 15.8 s with every core busy.
- **Choice.** 8 workers by default (the machine stays usable), 11 for overnight runs. The difference on a whole month is about 30 seconds.

### One month

These are extrapolations from the first million games, assuming about 20 million games in the month; S3's build will log the exact counts:

| | Estimate |
| --- | --- |
| Kept games | about 430,000 |
| Positions (74 per game) | about 32 million, more than S4's target of about 20 million |
| Time with 8 to 11 workers, encoding included | about 5 to 6 min |
| Time in one process | about 38 min |
| Stored dataset (S4 estimate: 100 to 200 bytes per position) | about 3 to 6 GB |

### Disk

The raw files (28.6 GB) are on a second NVMe disk (1.9 TB, 1.7 TB free), at `/media/max/Nouveau nom/data/raw`; `raw_dir` points there. The system disk has about 33 GB free. The shards should live on an SSD as well: training reads them at random.

## Lessons

- **Explore before filtering.** The roadmap's first guess (rapid or slower at 2000) would have kept 0.2% of the games. Ten minutes of counting headers changed the plan.
- **Cheap checks first.** Deciding from the headers and skipping the moves of 98% of games is what makes filtering fast; the visitor's `SKIP` makes it possible.
- **Count under one reason, in a fixed order.** The counts then add up to the total; the order changes the attribution, so it has to be written down.
- **Prove streaming, do not assume it.** A file ending in invalid bytes shows that the first item arrives before the reader reaches the end.
- **Look at the rejects.** 96% of the "bad" evaluation positions had one wrong castling flag and were worth repairing.
- **Measure stages, predict, then parallelise.** The predictions matched because they were built from separately measured stages. The first speed-up came from a cheaper header path, not from more cores; the curve then followed the physical core count.
- **A fast wrong answer is a bug.** The benchmark checks every parallel run against the single process before reporting a speed.
- **Boundaries.** `batched(..., strict=True)` raises on a short last chunk, which every real file has; only the fixture tests with a chunk size larger than the data caught it.

## Still open

- `scripts/download_lichess.py`: resume with HTTP `Range` requests, verify against Lichess's `sha256sums.txt`, and check the two files downloaded by hand.
- Exact counts for the whole month: S3's dataset build reads the whole file and logs the same summary.
- The evaluations file without validation (`--no-validate`): how much the checks cost on real data.
- A `workers` field in `DataConfig` (default 8), so S3 does not hard-code it.
- Tests for `limit` in `iter_filtered_games`; `iter_evals` has no `limit` yet.
- `_HeaderFilter` is used outside `sources.py`; give it a public name.
- The Elite Database, if more strong games are needed (the reader already reads its `.zip` files).
