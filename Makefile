.PHONY: test lint format train train-smoke tensorboard train-ppo play train-self-play train-alphazero train-supervised profile profile-flame

RUNS_DIR ?= runs
ARGS ?=
CONFIG ?= configs/alphazero_small.toml
SUPERVISED_CONFIG ?= configs/supervised_small.toml

train-alphazero:
	uv run python scripts/train_alphazero.py $(CONFIG) $(ARGS)

train-supervised:
	uv run python scripts/train_supervised.py $(SUPERVISED_CONFIG) $(ARGS)

profile:
	uv run python scripts/profile_self_play.py $(CONFIG) $(ARGS)

profile-flame:
	mkdir -p results/profile
	uv run py-spy record --rate 250 --output results/profile/flame.svg -- python scripts/profile_self_play.py $(CONFIG) --no-breakdown $(ARGS)

test:
	uv run pytest -q

lint:
	uv run ruff check src tests scripts
	uv run ruff format --check src tests scripts

format:
	uv run ruff check --fix src tests scripts
	uv run ruff format src tests scripts

train:
	uv run python scripts/train_reinforce.py --output-dir $(RUNS_DIR)/reinforce $(ARGS)

train-smoke:
	uv run python scripts/train_reinforce.py --output-dir $(RUNS_DIR)/smoke \
		--iterations 3 --games-per-iteration 4 --max-plies 40 \
		--eval-every 1 --eval-pairs 1 --checkpoint-every 2

tensorboard:
	uv run tensorboard --logdir $(RUNS_DIR) --port 6006

play:
	uv run python scripts/play_baseline.py $(ARGS)

train-ppo:
	uv run python scripts/train_ppo.py --output-dir $(RUNS_DIR)/ppo $(ARGS)


train-self-play:
	uv run python scripts/train_self_play.py --output-dir $(RUNS_DIR)/self_play $(ARGS)
