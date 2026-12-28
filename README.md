# Chess-Reinforce

A chess engine learned from scratch — a learning project about reinforcement learning, built step by step: environment, baselines, policy gradients, actor-critic, self-play, MCTS, AlphaZero, and a supervised track on Lichess games. Every phase is documented in `docs/` with its problem, theory, implementation, and tests.

**Where it stands:** the supervised network (6×64, trained on 26M Lichess positions) plays at **1340 ± 66 Elo** on its own, and with MCTS@400 ladders at about **2400–2500 Stockfish Elo** (SF 1700–2500, 2026-12-25). Self-play fine-tuning from that checkpoint was attempted twice (S9/S10); both runs stayed within the same 2440–2480 Elo band, and the final direct match against the warm-start checkpoint was 44.5% (−38 Elo, CI [−100, +21]), so the project concludes with the supervised + MCTS@400 agent as the best result.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13:

```sh
uv sync                # installs torch, chess, and the dev group (pytest, ruff)
```

Stockfish must be on `PATH` for the ladder and evaluation scripts (any recent release with `UCI_LimitStrength` / `UCI_Elo`).

The web frontend needs Node packages once, in `scripts/web/`:

```sh
cd scripts/web && npm install
```

## Everyday commands

```sh
make test              # pytest
make lint              # ruff check + format check
make format            # ruff fix + format
```

Training (config in `configs/`, overrides with `ARGS`):

```sh
make train-alphazero CONFIG=configs/alphazero_finetune.toml
make train-supervised
make tensorboard       # http://localhost:6006
```

Playing and evaluating:

```sh
make play-policy                       # browser app against the policy network
make match                             # W/D/L match table between agents (results/matches/)
make match-finetune CHECKPOINT=checkpoint_0040.pt
make ladder LADDER_AGENT="mcts:<checkpoint.pt>@400"
```

`make match` prints the traditional wins/draws/losses table plus the Elo matrix; override the lineup with `MATCH_AGENTS="policy:a.pt mcts:b.pt@400"`, extra script flags with `ARGS`.

### Playing over the tailnet (Docker)

The web app also runs in a container, reachable from any device on your Tailscale network:

```sh
make docker-build
make docker-serve DOCKER_AGENT="mcts:runs/supervised/20261225-170132/checkpoint_203279.pt@400"
```

Then open `http://100.107.160.12:1080` (this machine's Tailscale IP) from your phone or any other tailnet device. `runs/` is mounted read-only, so any checkpoint works without a rebuild; `DOCKER_PORT` changes the host port. The container runs CPU-only (this machine has no NVIDIA Container Toolkit installed — a policy move takes a few seconds on CPU, which is fine for casual play; add `--gpus all` to the `docker run` command if you install the toolkit).

## Layout

```
src/chess_reinforce/
├── environment/       board, rules, plane encoding (20 planes)
├── agents/            random, material, policy, MCTS, Stockfish
├── algorithms/        MCTS, PPO, REINFORCE, AlphaZero loss
├── models/            the AlphaZero-style network (policy + value heads)
├── training/          self-play pipeline, learner, replay buffer, gating
├── supervised/        Lichess dataset: shards, loader, supervised trainer
└── evaluation/        matches, Elo estimates
scripts/               training, ladder, matrix, dataset build, web app
configs/               TOML experiment configs (strict, saved with each run)
docs/                  one document per phase; ROADMAP*.md for the plan
runs/                  checkpoints, games, TensorBoard logs (one dir per run)
results/               ladder and match results (JSON + PGN)
```

## Documentation

Each `docs/0N_*.md` covers one phase end to end — the problem it solves, the theory behind the design, the implementation, and what the tests prove. `docs/ROADMAP.md` is the from-scratch plan (Phases 1–11); `docs/ROADMAP_SUPERVISED.md` is the supervised track (S0–S10) and the current plan, with a status table per phase.

Start with `docs/01_environment.md` for the project's story, or the status table in `docs/ROADMAP_SUPERVISED.md` for where things are now.

## Tests

```sh
make test                          # everything
uv run pytest tests/unit -q        # unit tests only (fast)
uv run pytest tests/integration -q # full games and pipelines (slow)
```

## Data

The Lichess dataset (26M positions from ~2018 games) lives in `data/shards/`, built by `scripts/build_dataset.py` from raw downloads in `data/raw/` (gitignored). `configs/supervised_small.toml` documents the filtering: games above 2000 rating, blitz/rapid/classical, normal terminations.
