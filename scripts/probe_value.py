"""Does the value head know material? The probe from docs/09_alphazero.md, reusable for every checkpoint.

Three fixed positions, each with the side to move flipped, so the value must follow the side to move:
  queen up    white has Q vs K      -> positive for white to move, negative for black to move
  queen down  black has Q vs K      -> the mirror
  starting    equal                 -> near 0
Then, over --positions random positions from the dataset's val split, the correlation between the value and
the material balance (from the mover's perspective): the self-play network scored 0.20 there, a supervised
network that learned material should be clearly higher.

Usage:
    uv run python scripts/probe_value.py runs/sweeps/epochs/8/20261118-202133/checkpoint_203279.pt
    uv run python scripts/probe_value.py runs/supervised/<run>/checkpoint_203279.pt --positions 400 --seed 0
"""

import argparse
from pathlib import Path

import chess
import numpy as np
import torch
from loguru import logger

from chess_reinforce.agents.factory import load_policy_network
from chess_reinforce.agents.material_agent import material_balance
from chess_reinforce.environment.encoding import encode_board
from chess_reinforce.supervised.dataset import PositionDataset

START = chess.Board()
# (name, board, expected sign of the value for the side to move: +1 wins, -1 loses, 0 equal)
# The value is relative to the side to move, so each material setup appears twice, once per side to move.
PROBE_POSITIONS = (
    ("white Q up, white to move", chess.Board("4k3/Q7/8/8/8/8/8/4K3 w - -"), 1),
    ("white Q up, black to move", chess.Board("4k3/Q7/8/8/8/8/8/4K3 b - -"), -1),
    ("black Q up, black to move", chess.Board("4k3/8/8/8/8/8/q7/4K3 b - -"), 1),
    ("black Q up, white to move", chess.Board("4k3/8/8/8/8/8/q7/4K3 w - -"), -1),
    ("starting position", START, 0),
)
# encode_board puts my pieces on plane 2*(piece-PAWN) and theirs on 2*(piece-PAWN)+1, and mirrors the board
# to the side to move; the colour plane (19) says whose turn it is.
MY_PIECE_PLANE = {piece: 2 * (piece - chess.PAWN) for piece in chess.PIECE_TYPES}
COLOUR_PLANE = 19


def value_of(network: torch.nn.Module, board: chess.Board, device: torch.device) -> float:
    """The value for the side to move, from the network's forward pass on the encoded board."""
    planes = torch.from_numpy(encode_board(board)).unsqueeze(0).to(device)
    with torch.no_grad():
        _, value = network(planes)
    return float(value.item())


def _board_from_planes(planes: np.ndarray) -> chess.Board:
    """Rebuild the position as the network sees it (mirrored to the side to move), for the material balance."""
    board = chess.Board(None)
    for piece, plane in MY_PIECE_PLANE.items():
        for rank, file in np.argwhere(planes[plane].astype(bool)):
            board.set_piece_at(chess.square(int(file), int(rank)), chess.Piece(piece, chess.WHITE))
        for rank, file in np.argwhere(planes[plane + 1].astype(bool)):
            board.set_piece_at(chess.square(int(file), int(rank)), chess.Piece(piece, chess.BLACK))
    board.turn = chess.WHITE if planes[COLOUR_PLANE].any() else chess.BLACK
    return board


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="a checkpoint saved by the supervised trainer or self-play")
    parser.add_argument("--positions", type=int, default=400, help="random val-split positions for the correlation")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset", type=Path, default=Path("data/shards/2018-06"), help="dataset directory for the random positions")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network = load_policy_network(args.checkpoint, device)

    def verdict_for(value: float, expected: int) -> str:
        if expected == 0:
            return "ok" if abs(value) < 0.2 else "TOO FAR FROM EQUAL"
        return "ok" if np.sign(value) == expected and abs(value) > 0.1 else "WRONG SIGN OR TOO SMALL"

    logger.info("fixed positions (value for the side to move, expected sign in brackets):")
    for name, board, expected in PROBE_POSITIONS:
        value = value_of(network, board, device)
        logger.info("  {:<28} value {:+.3f}  [{} expected]  {}", name, value, {1: "+", -1: "−", 0: "0"}[expected], verdict_for(value, expected))

    if args.positions:
        # The dataset stores planes, not FENs, and encode_board mirrors black-to-move positions: rebuild the
        # board from the stored planes so the material balance matches the network's perspective.
        dataset = PositionDataset(args.dataset, "val")
        rng = np.random.default_rng(args.seed)
        batch = dataset.sample_batch(args.positions, rng)
        values, balances = [], []
        for i in range(len(batch)):
            board = _board_from_planes(batch.planes[i])
            values.append(value_of(network, board, device))
            balances.append(material_balance(board, board.turn))
        values = np.asarray(values)
        balances = np.asarray(balances, dtype=float)
        correlation = float(np.corrcoef(values, balances)[0, 1]) if len(values) > 2 else float("nan")
        logger.info(
            "over {} val positions: value vs material balance correlation {:+.2f} (self-play network: +0.20), value range [{:+.2f}, {:+.2f}]",
            len(values),
            correlation,
            values.min(),
            values.max(),
        )


if __name__ == "__main__":
    main()
