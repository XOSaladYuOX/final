/**
 * ai-bench-worker.js — ai-benchmark.html 的 Web Worker：在背景跑速度測試、戰術題與整盤自動對戰
 *
 * 訊息：
 *  { type: 'speed', secs }            → { type: 'speed', raw, search, avgMoves }
 *  { type: 'tactic', index, secs }    → { type: 'tactic', index, move, winrate, searched, elapsed }
 *  { type: 'game', index, secs }      → { type: 'move', index, moveNumber } … { type: 'game', index, ... }
 * 對戰：偶數局「困難」執黑、奇數局執白，對手是 ai.js 的「普通」（每手 0.45 秒，與遊戲相同）。
 */
import { FastBoard, Rng } from '../js/fastboard.js';
import { MctsEngine } from '../js/mcts.js';
import { chooseMove } from '../js/ai.js';
import { Game, PASS } from '../js/game.js';
import { BLACK, WHITE } from '../js/rules.js';
import { TACTICS, tacticMoves } from './ai-tactics.js';

/** 引擎思考 secs 秒，回傳決定與統計 */
function search(engine, secs) {
  const start = performance.now();
  while (performance.now() - start < secs * 1000) for (let i = 0; i < 16; i++) engine.iterate();
  const decision = engine.decide();
  const { searched } = engine.summary();
  return { ...decision, searched, elapsed: performance.now() - start };
}

/** 隨機對局速度（純 playout）與實際搜尋速度（含樹的選擇、擴展與回傳） */
function speed(secs) {
  const root = new FastBoard();
  const board = new FastBoard();
  const rng = new Rng(7);
  const moves = new Int16Array(400);
  let n = 0;
  let total = 0;
  const start = performance.now();
  while (performance.now() - start < secs * 1000) {
    board.copyFrom(root);
    total += board.playout(rng, moves, 0);
    n++;
  }
  const raw = n / ((performance.now() - start) / 1000);
  const engine = new MctsEngine(11);
  engine.setPosition([40, 30], 7); // 天元、對方小飛後的局面
  const r = search(engine, secs);
  return { raw, search: r.searched / (r.elapsed / 1000), avgMoves: total / n };
}

async function playGame(index, secs) {
  const game = new Game({ komi: 7 });
  const mctsColor = index % 2 === 0 ? BLACK : WHITE;
  const engine = new MctsEngine(1000 + index);
  const stats = { thinkMs: 0, searched: 0, thinks: 0 };
  let resigned = false;
  while (game.phase === 'playing' && game.moveNumber < 200) {
    let move;
    if (game.toPlay === mctsColor) {
      const moves = game.moves.map((m) => m.point);
      engine.setPosition(moves, game.komi);
      move = engine.openingMove(moves);
      if (move === null) {
        const r = search(engine, secs);
        stats.thinkMs += r.elapsed;
        stats.searched += r.searched;
        stats.thinks++;
        move = r.move;
      }
    } else {
      move = await chooseMove(game, 'normal', { timeLimit: 450 });
    }
    if (move === 'resign') {
      resigned = true;
      break;
    }
    if (move === PASS) game.pass();
    else game.play(move);
    self.postMessage({ type: 'move', index, moveNumber: game.moveNumber });
  }
  let winner;
  let margin = 0;
  if (resigned) {
    winner = mctsColor === BLACK ? WHITE : BLACK;
  } else {
    // 終局：依大量模擬的歸屬判斷死子（與遊戲中的自動判斷相同），再以數子法計分
    const judge = new MctsEngine(7);
    const { dead } = judge.estimateOwnership(game.moves.map((m) => m.point), game.komi, 6000);
    game.phase = 'scoring';
    game.setDead(dead);
    const score = game.score();
    winner = score.winner;
    margin = score.margin;
  }
  return { type: 'game', index, mctsColor, win: winner === mctsColor, winner, margin, resigned, moves: game.moveNumber, ...stats };
}

self.onmessage = async ({ data }) => {
  if (data.type === 'speed') {
    self.postMessage({ type: 'speed', ...speed(data.secs) });
  } else if (data.type === 'tactic') {
    const t = TACTICS[data.index];
    const engine = new MctsEngine(100 + data.index);
    engine.setPosition(tacticMoves(t), 7);
    const r = search(engine, data.secs);
    self.postMessage({ type: 'tactic', index: data.index, move: r.move, winrate: r.winrate, searched: r.searched, elapsed: r.elapsed });
  } else if (data.type === 'game') {
    self.postMessage(await playGame(data.index, data.secs));
  }
};
