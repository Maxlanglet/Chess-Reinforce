.PHONY: test lint format train train-smoke tensorboard train-ppo play train-self-play train-alphazero train-supervised profile profile-flame match match-finetune ladder docker-build docker-serve docker-logs docker-stop

RUNS_DIR ?= runs
ARGS ?=
CONFIG ?= configs/alphazero_small.toml
SUPERVISED_CONFIG ?= configs/supervised_small.toml
MATCH_AGENTS ?= material policy:runs/supervised/20261225-170132/checkpoint_203279.pt mcts:runs/supervised/20261225-170132/checkpoint_203279.pt@100 mcts:runs/supervised/20261225-170132/checkpoint_203279.pt@400
FINETUNE_RUN ?= runs/alphazero_finetune/20261226-122502
DOCKER_AGENT ?= mcts:runs/supervised/20261225-170132/checkpoint_203279.pt@400
DOCKER_PORT ?= 1080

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

PLAY_CHECKPOINT ?= runs/supervised/20261225-170132/checkpoint_203279.pt

play-policy:
	uv run python scripts/serve_play.py --agent policy:$(PLAY_CHECKPOINT) --port 1080

play-mtcs:
	uv run python scripts/serve_play.py --agent mcts:$(PLAY_CHECKPOINT)@100 --port 1080

play-mtcs-400:
	uv run python scripts/serve_play.py --agent mcts:$(PLAY_CHECKPOINT)@400 --port 1080

# Traditional W/D/L match table between agents (plus the Elo matrix and JSON in results/matches/).
# Override the lineup with: make match MATCH_AGENTS="policy:a.pt mcts:b.pt@400"
match:
	uv run python scripts/play_matrix.py --agents $(MATCH_AGENTS) $(ARGS)

# One finetune checkpoint against the supervised checkpoint it started from.
# Set CHECKPOINT to the one to test, e.g. make match-finetune CHECKPOINT=checkpoint_0040.pt
CHECKPOINT ?= checkpoint_0020.pt
SUPERVISED_CHECKPOINT ?= runs/supervised/20261225-170132/checkpoint_203279.pt
match-finetune:
	uv run python scripts/play_matrix.py \
		--agents policy:$(FINETUNE_RUN)/$(CHECKPOINT) mcts:$(FINETUNE_RUN)/$(CHECKPOINT)@100 mcts:$(FINETUNE_RUN)/$(CHECKPOINT)@400 \
			policy:$(SUPERVISED_CHECKPOINT) mcts:$(SUPERVISED_CHECKPOINT)@100 mcts:$(SUPERVISED_CHECKPOINT)@400 \
		--pairs 10 $(ARGS)

# Stockfish ladder for one agent, e.g. make ladder LADDER_AGENT="mcts:runs/.../checkpoint_0020.pt@400"
LADDER_AGENT ?= mcts:runs/supervised/20261225-170132/checkpoint_203279.pt@400
ladder:
	uv run python scripts/stockfish_ladder.py --agent $(LADDER_AGENT) $(ARGS)

# The web app in a container, reachable from the tailnet at http://<tailscale-ip>:$(DOCKER_PORT).
# runs/ is mounted read-only so any checkpoint works without a rebuild.
# GPU: this machine has no NVIDIA Container Toolkit, so the container runs CPU-only (a few
# seconds per policy move is fine for casual play). Add --gpus all if you install it.
# docker-serve is idempotent: it stops any previous chess-reinforce container first, so
# re-running it (or changing DOCKER_AGENT) just replaces the old one. Detached (-d), so
# the terminal stays free; use docker logs -f chess-reinforce to watch, docker stop to quit.
docker-build:
	docker build -t chess-reinforce .

docker-serve:
	-docker rm -f chess-reinforce 2>/dev/null
	-docker ps -aq --filter ancestor=chess-reinforce | xargs -r docker rm -f 2>/dev/null
	docker run -d --rm --name chess-reinforce \
		-p $(DOCKER_PORT):$(DOCKER_PORT) -e PORT=$(DOCKER_PORT) \
		-e AGENT="$(DOCKER_AGENT)" \
		-v $(PWD)/runs:/app/runs:ro \
		chess-reinforce
	@echo "serving $(DOCKER_AGENT) on http://$$(hostname -I | awk '{print $$1}'):$(DOCKER_PORT) (tailnet: http://100.107.160.12:$(DOCKER_PORT))"
	@echo "logs: docker logs -f chess-reinforce | stop: docker stop chess-reinforce"

docker-logs:
	docker logs -f chess-reinforce

docker-stop:
	-docker stop chess-reinforce
