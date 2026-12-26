import { Chess } from "./chess.esm.js";

const game = new Chess();
let board = null;
let playerColor = "w";
let busy = false;
let lastAgentMove = null;
let lastValue = 0;
let evalVisible = true;
let selected = null; // square of the currently "held" piece, for click-to-deselect

const $ = (id) => document.getElementById(id);

function evalPercent(value) {
  // value is white's view in [-1, 1]; map through a logistic so the bar moves smoothly near 0
  const clamped = Math.max(-1, Math.min(1, value));
  const logistic = 1 / (1 + Math.exp(-4 * clamped));
  return logistic * 100;
}

function updateEval(value) {
  $("eval-fill").style.width = `${evalPercent(value)}%`;
  $("eval-value").textContent = value.toFixed(2);
}

function toggleEval() {
  evalVisible = !evalVisible;
  $("eval-panel").style.display = evalVisible ? "" : "none";
  $("toggle-eval").textContent = evalVisible ? "Hide eval" : "Show eval";
}

function updateTopMoves(moves, agentMove) {
  const tbody = $("top-moves");
  tbody.innerHTML = "";
  for (const { move, probability } of moves) {
    const row = document.createElement("tr");
    if (move === agentMove) row.classList.add("agent-move");
    row.innerHTML = `<td>${move}</td><td>${(probability * 100).toFixed(1)}%</td>`;
    tbody.appendChild(row);
  }
}

function setStatus(text) {
  $("status").textContent = text;
}

function highlight(from, to) {
  board.removeSquareClasses();
  if (from) board.addSquareClass(from, "highlight-8585d");
  if (to) board.addSquareClass(to, "highlight-8585d");
  highlightCheck();
}

// red glow on the king's square while it is in check
function highlightCheck() {
  if (!game.inCheck()) return;
  const turn = game.turn();
  const boardState = game.board();
  for (let rank = 0; rank < 8; rank += 1) {
    for (let file = 0; file < 8; file += 1) {
      const piece = boardState[rank][file];
      if (piece && piece.type === "k" && piece.color === turn) {
        const square = "abcdefgh"[file] + (8 - rank);
        board.addSquareClass(square, "check-8585d");
      }
    }
  }
}

// "Check!" / "Checkmate" in the status line after every position change
function updateCheckStatus() {
  if (game.isCheckmate()) {
    const winner = game.turn() === "w" ? "Black" : "White";
    setStatus(`Checkmate — ${winner} wins!`);
  } else if (game.inCheck()) {
    setStatus("Check!");
  }
}

function position() {
  return game.fen();
}

async function askAgent() {
  if (busy || game.isGameOver() || game.turn() !== (playerColor === "w" ? "b" : "w")) return;
  busy = true;
  setStatus("Thinking…");
  try {
    const response = await fetch("/api/move", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ moves: game.history({ verbose: true }).map((m) => m.from + m.to + (m.promotion || "")) }),
    });
    if (!response.ok) throw new Error(await response.text());
    const data = await response.json();
    // apply the agent's reply instead of game.load(fen): load() would wipe
    // the move history, which undo() and the move list rely on
    if (data.agent_move) {
      game.move(data.agent_move.slice(0, 2) + data.agent_move.slice(2, 4) + (data.agent_move.length > 4 ? data.agent_move.slice(4) : ""));
    }
    board.position(position());
    lastValue = data.value;
    // the eval belongs to the position BEFORE the agent's reply, i.e. after
    // the player's last move — index it by the ply count at that moment
    valueHistory[game.history().length - 1] = data.value;
    updateEval(data.value);
    updateTopMoves(data.top_moves, data.agent_move);
    if (data.agent_move) {
      lastAgentMove = data.agent_move;
      highlight(data.agent_move.slice(0, 2), data.agent_move.slice(2, 4));
    }
    if (data.game_over) {
      setStatus(`Game over: ${data.result}`);
    } else if (game.isCheckmate() || game.isDraw()) {
      updateCheckStatus();
    } else if (game.inCheck()) {
      setStatus("Check!");
    } else {
      setStatus("Your move.");
    }
  } catch (error) {
    setStatus(`Error: ${error.message}`);
  } finally {
    busy = false;
  }
}

function onDrop(source, target) {
  selected = null;
  // dropped back on the same square: this is a deselect, not a move
  if (source === target) return "snapback";
  if (busy) return "snapback";
  if (game.turn() !== playerColor) return "snapback"; // not your turn
  // chess.js throws on illegal moves; check legality first
  const legal = game.moves({ verbose: true }).some((m) => m.from === source && m.to === target);
  if (!legal) return "snapback";
  game.move({ from: source, to: target, promotion: "q" });
  board.position(position());
  highlight(source, target);
  if (game.isCheckmate() || game.isDraw()) {
    updateCheckStatus();
    return;
  }
  askAgent();
}

// remember which square a drag started from, so a second click on the same
// piece (a "click, click" attempt to deselect) can cancel the drag
function onDragStart(source) {
  if (selected === source) {
    selected = null;
    return false; // cancel the drag; the piece snaps back
  }
  selected = source;
  return true;
}

function initBoard() {
  if (typeof window.ChessBoard !== "function") {
    setStatus("Error: chessboard.js failed to load.");
    return;
  }
  board = window.ChessBoard("board", {
    position: "start",
    orientation: playerColor === "w" ? "white" : "black",
    pieceTheme: "https://chessboardjs.com/img/chesspieces/wikipedia/{piece}.png",
    draggable: true,
    onDrop,
    onDragStart,
  });
}

function playAs(color) {
  playerColor = color;
  $("play-as").textContent = `Play as: ${color === "w" ? "White" : "Black"}`;
  board.orientation(color === "w" ? "white" : "black");
  reset();
}

function reset() {
  game.reset();
  selected = null;
  board.position("start");
  board.removeSquareClasses();
  valueHistory = [];
  updateEval(0);
  updateTopMoves([], null);
  lastAgentMove = null;
  setStatus(playerColor === "b" ? "You play Black — the network moves first." : "Your move.");
  if (playerColor === "b") askAgent();
}

function undo() {
  if (busy) return;
  // take back one full round: the agent's reply and the player's last move.
  // If it's the agent's turn (player just moved, reply pending) take one move.
  // Never rewind past the player's first move — otherwise (e.g. playing Black,
  // where the agent opens) we'd land on an empty history with the agent to move
  // and no way to trigger its reply again.
  const maxSteps = Math.max(0, game.history().length - (playerColor === "w" ? 0 : 1));
  const steps = Math.min(game.turn() === playerColor ? 2 : 1, maxSteps);
  for (let i = 0; i < steps; i += 1) {
    game.undo();
  }
  selected = null;
  // the server is stateless, so the eval for the rewound position is unknown;
  // show the eval of the position we landed on (evaluated before the last
  // agent reply, indexed by ply count)
  valueHistory.length = game.history().length + 1;
  lastValue = valueHistory[game.history().length - 1] ?? 0;
  board.position(position());
  board.removeSquareClasses();
  updateEval(lastValue);
  updateTopMoves([], null);
  if (game.turn() !== playerColor && !game.isGameOver()) {
    // we rewound to a position where the agent is to move (e.g. playing Black
    // and the agent opened): let it reply again
    askAgent();
  } else if (game.inCheck()) {
    setStatus("Check!");
  } else {
    setStatus("Your move.");
  }
}

// value received after each ply, indexed by move count, so undo can rewind it
let valueHistory = [];

function flip() {
  board.flip();
}

async function loadInfo() {
  try {
    const response = await fetch("/api/info");
    const info = await response.json();
    $("agent-info").textContent = `${info.type}${info.simulations ? ` @${info.simulations} sims` : ""} — ${info.agent}`;
  } catch {
    $("agent-info").textContent = "unknown agent";
  }
}

function start() {
  initBoard();
  loadInfo();
  $("reset").addEventListener("click", reset);
  $("undo").addEventListener("click", undo);
  $("flip").addEventListener("click", flip);
  $("toggle-eval").addEventListener("click", toggleEval);
  $("play-as").addEventListener("click", () => playAs(playerColor === "w" ? "b" : "w"));
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", start);
} else {
  start();
}
