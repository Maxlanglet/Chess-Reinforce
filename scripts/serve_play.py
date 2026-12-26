"""A small web app to play the trained agents, with a chess.com-style board and live network stats.

Serves an API (play a move, get the agent's reply with its policy/value stats) and a single-page frontend.
The network is loaded once at startup; every move is answered with the agent's top moves and the value for
the side to move, so the board can show a Stockfish-style evaluation bar.

Usage:
    uv run python scripts/serve_play.py --agent mcts:runs/sweeps/epochs/8/20261118-202133/checkpoint_203279.pt@100
    uv run python scripts/serve_play.py --agent policy:runs/supervised/<run>/checkpoint_203279.pt --port 8000
Then open http://127.0.0.1:8000
"""

import argparse
from pathlib import Path
from typing import Any

import chess
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pydantic import BaseModel

from chess_reinforce.agents.factory import build_agent
from chess_reinforce.agents.mcts_agent import MCTSAgent
from chess_reinforce.agents.policy_agent import PolicyAgent
from chess_reinforce.algorithms.evaluator import NetworkEvaluator

FRONTEND_DIR = Path(__file__).parent / "web"


class NoCacheStaticFiles(StaticFiles):
    """Static files that never serve a cached copy, so frontend edits show up on reload."""

    def is_not_modified(self, response_headers, request_headers) -> bool:
        return False

    def file_response(self, full_path, stat_result, scope, status_code=200):
        response = super().file_response(full_path, stat_result, scope, status_code)
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response


class MoveRequest(BaseModel):
    moves: list[str]  # UCI moves from the start, in order; the server replays them, so any server can answer any request


class MoveResponse(BaseModel):
    fen: str
    agent_move: str | None  # the agent's reply, None if the game is over
    top_moves: list[dict[str, Any]]  # the agent's favourite moves at the position before its reply
    value: float  # the network's value for the side to move, before the reply
    game_over: bool
    result: str | None


def create_app(agent_spec: str, simulations: int | None) -> FastAPI:
    app = FastAPI(title="chess-reinforce play")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = build_agent(agent_spec, seed=0, device=device)
    # The stats come from the network behind the agent: MCTSAgent wraps a NetworkEvaluator, PolicyAgent holds the network
    match agent:
        case MCTSAgent():
            inner = agent._mcts.evaluator
            if not isinstance(inner, NetworkEvaluator):
                raise SystemExit(f"only network-backed MCTS agents can show stats, got {type(inner).__name__}")
            network = inner._network
        case PolicyAgent():
            network = agent._network
        case _:
            raise SystemExit(f"cannot read the network from agent {agent_spec!r} ({type(agent).__name__})")
    evaluator = NetworkEvaluator(network)

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        return {
            "agent": agent_spec,
            "type": type(agent).__name__,
            "simulations": simulations,
            "device": str(device),
        }

    @app.post("/api/move", response_model=MoveResponse)
    def move(request: MoveRequest) -> MoveResponse:
        board = chess.Board()
        try:
            for uci in request.moves:
                board.push_uci(uci)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=f"invalid move: {error}") from error

        if board.is_game_over(claim_draw=True):
            return MoveResponse(fen=board.fen(), agent_move=None, top_moves=[], value=0.0, game_over=True, result=board.result(claim_draw=True))

        # Stats at the position the agent is about to play: priors and value from one forward pass
        priors, value = evaluator.evaluate(board)
        ranked = sorted(priors.items(), key=lambda item: item[1], reverse=True)[:5]
        top_moves = [{"move": m.uci(), "probability": round(p, 4)} for m, p in ranked]
        # A chess.com-style eval bar: the value for the side to move, flipped to white's view
        eval_white = value if board.turn == chess.WHITE else -value

        agent_move = agent.select_action(board)
        board.push(agent_move)
        game_over = board.is_game_over(claim_draw=True)
        return MoveResponse(
            fen=board.fen(),
            agent_move=agent_move.uci(),
            top_moves=top_moves,
            value=round(eval_white, 4),  # white's view, for the eval bar
            game_over=game_over,
            result=board.result(claim_draw=True) if game_over else None,
        )

    app.mount("/", NoCacheStaticFiles(directory=FRONTEND_DIR, html=True), name="web")
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", required=True, help="agent spec, e.g. mcts:<checkpoint.pt>@100 or policy:<checkpoint.pt>")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    kind, _, argument = args.agent.partition(":")
    simulations = None
    if kind == "mcts":
        _, _, count = argument.partition("@")
        simulations = int(count) if count else None

    app = create_app(args.agent, simulations)
    logger.info("serving {} on http://{}:{}", args.agent, args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
