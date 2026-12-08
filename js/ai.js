/**
 * ai.js — 電腦對手與死子判斷
 *
 * 簡單：從合法手中隨機挑選，但避開自己的眼。
 * 普通：先用評分規則（提子 → 救被叫吃的子 → 叫吃對方 → 擴大地盤與連接，
 *       並避免自填眼、自己送吃）挑出候選手，再以輕量 Monte Carlo 隨機對局
 *       （UCB1 分配模擬次數，限時約 0.5 秒）決定最佳手。
 *
 * 兩種難度都會以隨機對局估計每個點的歸屬，用來判斷何時該停一手；
 * 終局時也用同樣的方法自動標記可能的死子。
 * 計算以時間切片進行，期間會讓出主執行緒，畫面動畫不會卡住。
 */
import { BLACK, WHITE, EMPTY, opponent, scoreArea } from './rules.js';
import { PASS } from './game.js';

const OFF = 3; // 盤外

/**
 * 隨機對局專用的快速棋盤：四周多一圈「盤外」，鄰點計算不用判斷邊界。
 * 劫只做簡單判斷（禁止立即回提單子），足以應付隨機模擬。
 */
class FastBoard {
  constructor(size) {
    const w = size + 2;
    this.size = size;
    this.cells = new Uint8Array(w * w).fill(OFF);
    this.points = []; // 規則引擎的 index → 快速棋盤的 index
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const p = (y + 1) * w + x + 1;
        this.cells[p] = EMPTY;
        this.points.push(p);
      }
    }
    this.dirs = [1, -1, w, -w];
    this.diagonals = [w + 1, w - 1, -w + 1, -w - 1];
    this.mark = new Uint32Array(w * w);
    this.stamp = 0;
    this.stack = new Int32Array(w * w);
    this.ko = -1;
  }

  /** 載入規則引擎的盤面 */
  load(board) {
    board.cells.forEach((c, i) => { this.cells[this.points[i]] = c; });
    this.ko = -1;
  }

  copyFrom(other) {
    this.cells.set(other.cells);
    this.ko = other.ko;
  }

  /** p 所在棋串的氣數，數到 limit 就提早結束 */
  liberties(p, limit) {
    const { cells, mark, stack, dirs } = this;
    const color = cells[p];
    const stamp = ++this.stamp;
    let top = 0;
    let libs = 0;
    stack[top++] = p;
    mark[p] = stamp;
    while (top) {
      const q = stack[--top];
      for (let k = 0; k < 4; k++) {
        const r = q + dirs[k];
        if (mark[r] === stamp) continue;
        const c = cells[r];
        if (c === EMPTY) {
          mark[r] = stamp;
          if (++libs >= limit) return libs;
        } else if (c === color) {
          mark[r] = stamp;
          stack[top++] = r;
        }
      }
    }
    return libs;
  }

  /** 移除 p 所在棋串，回傳提子數 */
  remove(p) {
    const { cells, stack, dirs } = this;
    const color = cells[p];
    let top = 0;
    let count = 0;
    stack[top++] = p;
    cells[p] = EMPTY;
    while (top) {
      const q = stack[--top];
      count++;
      for (let k = 0; k < 4; k++) {
        const r = q + dirs[k];
        if (cells[r] === color) {
          cells[r] = EMPTY;
          stack[top++] = r;
        }
      }
    }
    return count;
  }

  /** 落子；非法（已有子、自殺、立即回提）回傳 false */
  play(p, color) {
    const { cells, dirs } = this;
    if (cells[p] !== EMPTY || p === this.ko) return false;
    const enemy = 3 - color;
    cells[p] = color;
    let captured = 0;
    let capturedAt = -1;
    for (let k = 0; k < 4; k++) {
      const q = p + dirs[k];
      if (cells[q] === enemy && this.liberties(q, 1) === 0) {
        captured += this.remove(q);
        capturedAt = q;
      }
    }
    if (captured === 0 && this.liberties(p, 1) === 0) {
      cells[p] = EMPTY;
      return false;
    }
    // 只提一子、且自己是只剩一氣的單子 → 形成劫
    let lone = true;
    for (let k = 0; k < 4; k++) if (cells[p + dirs[k]] === color) lone = false;
    this.ko = captured === 1 && lone && this.liberties(p, 2) === 1 ? capturedAt : -1;
    return true;
  }

  /** p 是否為 color 的眼：四周都是自己的子或盤外，且斜角沒有形成假眼 */
  isEye(p, color) {
    const { cells } = this;
    for (let k = 0; k < 4; k++) {
      const c = cells[p + this.dirs[k]];
      if (c !== color && c !== OFF) return false;
    }
    let enemy = 0;
    let edge = 0;
    for (let k = 0; k < 4; k++) {
      const c = cells[p + this.diagonals[k]];
      if (c === OFF) edge = 1;
      else if (c === 3 - color) enemy++;
    }
    return enemy + edge < 2;
  }

  /** 隨機下完一局：雙方輪流在不是自己眼位的空點隨機落子，直到雙方都無處可下 */
  playout(toPlay, maxMoves) {
    const pts = this.points;
    const n = pts.length;
    let color = toPlay;
    let passes = 0;
    for (let m = 0; m < maxMoves && passes < 2; m++) {
      let played = false;
      const start = Math.floor(Math.random() * n);
      for (let k = 0; k < n; k++) {
        const p = pts[(start + k) % n];
        if (this.cells[p] !== EMPTY || this.isEye(p, color)) continue;
        if (this.play(p, color)) {
          played = true;
          break;
        }
      }
      if (played) {
        passes = 0;
      } else {
        passes++;
        this.ko = -1;
      }
      color = 3 - color;
    }
  }

  /**
   * 數子法分差（黑減白、不含貼目）。own 若有傳入，會把每點歸屬累加進去（黑 +1、白 -1）。
   */
  score(own) {
    const { cells, dirs, points } = this;
    let diff = 0;
    for (let i = 0; i < points.length; i++) {
      const p = points[i];
      let c = cells[p];
      if (c === EMPTY) {
        let black = false;
        let white = false;
        for (let k = 0; k < 4; k++) {
          const x = cells[p + dirs[k]];
          if (x === BLACK) black = true;
          else if (x === WHITE) white = true;
        }
        c = black && !white ? BLACK : white && !black ? WHITE : EMPTY;
      }
      if (c === BLACK) {
        diff++;
        if (own) own[i]++;
      } else if (c === WHITE) {
        diff--;
        if (own) own[i]--;
      }
    }
    return diff;
  }
}

/** 讓出主執行緒一下，讓瀏覽器繪製動畫 */
function yieldToBrowser() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/**
 * 以隨機對局估計每點歸屬（+1 必屬黑、-1 必屬白），兩方輪流先手以減少偏差。
 * @returns {Float32Array}
 */
function sampleOwnership(root, playouts) {
  const work = new FastBoard(root.size);
  const own = new Float32Array(root.points.length);
  const maxMoves = root.points.length * 3;
  for (let i = 0; i < playouts; i++) {
    work.copyFrom(root);
    work.playout(i % 2 ? BLACK : WHITE, maxMoves);
    work.score(own);
  }
  for (let i = 0; i < own.length; i++) own[i] /= playouts;
  return own;
}

/** 依歸屬估計找出死子：整串棋在隨機對局中多半屬於對方，就判定為死子 */
function deadFromOwnership(board, own) {
  const dead = [];
  const checked = new Set();
  board.cells.forEach((color, p) => {
    if (color === EMPTY || checked.has(p)) return;
    const { stones } = board.group(p);
    stones.forEach((s) => checked.add(s));
    const sign = color === BLACK ? 1 : -1;
    const average = stones.reduce((sum, s) => sum + own[s], 0) / stones.length;
    if (average * sign < -0.3) dead.push(...stones);
  });
  return dead;
}

/**
 * 終局時自動判斷死子。
 * @param {import('./game.js').Game} game
 * @returns {number[]} 死子所在的點
 */
export function estimateDead(game, playouts = 400) {
  const root = new FastBoard(game.size);
  root.load(game.board);
  return deadFromOwnership(game.board, sampleOwnership(root, playouts));
}

/**
 * 評分規則：數值越高越好。
 * @param {import('./game.js').Game} game
 * @param {number} p 候選點
 * @param {{board:import('./rules.js').Board, captured:number[]}} result 試下的結果
 * @param {number} mine 這個點偏向自己的程度（-1 對方、+1 自己）
 */
function heuristic(game, p, result, mine) {
  const color = game.toPlay;
  const enemy = opponent(color);
  const before = game.board;
  const after = result.board;
  let score = 0;

  // 1. 提子
  if (result.captured.length) score += 60 + 25 * result.captured.length;

  // 2. 救被叫吃的子：相鄰的己方棋串原本只剩一氣，落子後連成的棋串氣數夠多
  const ownGroup = after.group(p);
  const libs = ownGroup.liberties.length;
  const seenGroups = new Set();
  let connected = 0;
  for (const nb of before.neighbors(p)) {
    if (before.cells[nb] !== color || seenGroups.has(nb)) continue;
    const g = before.group(nb);
    g.stones.forEach((s) => seenGroups.add(s));
    connected++;
    if (g.liberties.length === 1) score += libs >= 3 ? 50 + 12 * g.stones.length : libs === 2 ? 12 : 0;
  }

  // 3. 叫吃對方
  const seenEnemy = new Set();
  for (const nb of after.neighbors(p)) {
    if (after.cells[nb] !== enemy || seenEnemy.has(nb)) continue;
    const g = after.group(nb);
    g.stones.forEach((s) => seenEnemy.add(s));
    if (g.liberties.length === 1) score += 18 + 4 * g.stones.length;
  }

  // 4. 自己送吃（沒提子又只剩一氣）要避免；氣越多越安全
  if (libs === 1 && !result.captured.length) score -= 45 + 10 * ownGroup.stones.length;
  else score += 3 * Math.min(libs, 4);

  // 5. 連接：一手連起兩塊以上的棋
  if (connected >= 2) score += 8 * (connected - 1);

  // 6. 地盤：雙方爭奪中的點價值高；填自己的地、打入對方確定的地價值低
  score += 22 * (1 - Math.abs(mine));
  if (mine > 0.8) score -= 25;
  if (mine < -0.8) score -= 20;

  // 7. 開局避免一、二線
  const n = game.size;
  const x = p % n;
  const y = Math.floor(p / n);
  const line = Math.min(x, y, n - 1 - x, n - 1 - y);
  const opening = game.moveNumber < 12;
  if (line === 0) score -= opening ? 14 : 4;
  else if (line === 1 && opening) score -= 4;
  else if (opening) score += 5;

  return score + Math.random() * 3;
}

/**
 * 決定電腦的下一手。
 * @param {import('./game.js').Game} game 目前棋局（不會被修改）
 * @param {'easy'|'normal'} level 難度
 * @param {{timeLimit?:number, isCancelled?:()=>boolean}} [options]
 * @returns {Promise<number|null>} 落子點、PASS，或被取消時回傳 null
 */
export async function chooseMove(game, level, { timeLimit = 500, isCancelled = () => false } = {}) {
  if (game.phase !== 'playing') return PASS;
  const color = game.toPlay;
  const sign = color === BLACK ? 1 : -1;
  const root = new FastBoard(game.size);
  root.load(game.board);

  // 估計每點歸屬
  const own = sampleOwnership(root, level === 'normal' ? 160 : 100);
  // 對方已停一手：若跟著停一手、依估計的死子計分自己會贏，就停一手結束對局
  const opponentPassed = game.lastMove?.point === PASS;
  if (opponentPassed) {
    const dead = deadFromOwnership(game.board, own);
    if (scoreArea(game.board, dead, game.komi).winner === color) return PASS;
  }

  // 合法、且不是自己眼位的點
  const legal = [];
  game.board.cells.forEach((_, p) => {
    if (root.isEye(root.points[p], color)) return;
    const result = game.check(p);
    if (result.ok) legal.push({ p, result });
  });

  if (level === 'easy') {
    // 已明確屬於某一方的點不再下，讓對局能自然結束
    const options = legal.filter(({ p }) => Math.abs(own[p]) < 0.9);
    if (!options.length) return PASS;
    return options[Math.floor(Math.random() * options.length)].p;
  }

  // 普通：評分後取前 10 名作為候選；歸屬已確定且沒有戰術價值的點不考慮
  const candidates = legal
    .map(({ p, result }) => ({ p, h: heuristic(game, p, result, own[p] * sign) }))
    .filter(({ p, h }) => Math.abs(own[p]) < 0.85 || h > 40)
    .sort((a, b) => b.h - a.h)
    .slice(0, 10);
  if (!candidates.length) return PASS;

  // 評分換算成先驗勝率，模擬次數少時以評分為主
  const best = candidates[0].h;
  const worst = candidates[candidates.length - 1].h;
  const PRIOR = 8;
  const stats = candidates.map(({ h }) => {
    const prior = 0.5 + 0.35 * ((h - worst) / (best - worst + 1) - 0.5);
    return { wins: prior * PRIOR, visits: PRIOR };
  });

  // Monte Carlo：以 UCB1 決定下一次要模擬哪個候選手，時間切片避免卡住畫面
  const work = new FastBoard(game.size);
  const enemy = opponent(color);
  const maxMoves = root.points.length * 3;
  const deadline = performance.now() + timeLimit;
  let total = 0;
  while (performance.now() < deadline) {
    const sliceEnd = Math.min(deadline, performance.now() + 12);
    while (performance.now() < sliceEnd) {
      for (let k = 0; k < 8; k++) {
        const logN = Math.log(total + candidates.length * PRIOR);
        let pick = 0;
        let bestUcb = -Infinity;
        stats.forEach((s, i) => {
          const ucb = s.wins / s.visits + 0.8 * Math.sqrt(logN / s.visits);
          if (ucb > bestUcb) {
            bestUcb = ucb;
            pick = i;
          }
        });
        work.copyFrom(root);
        work.play(root.points[candidates[pick].p], color);
        work.playout(enemy, maxMoves);
        const diff = work.score(null) - game.komi;
        stats[pick].wins += sign * diff > 0 ? 1 : 0;
        stats[pick].visits++;
        total++;
      }
    }
    await yieldToBrowser();
    if (isCancelled()) return null;
  }

  // 勝率相近時（差距在幾個百分點內）以評分規則決勝，讓提子、救子等手法更自然
  const value = (i) => stats[i].wins / stats[i].visits + 0.06 * ((candidates[i].h - worst) / (best - worst + 1));
  let choice = 0;
  for (let i = 1; i < stats.length; i++) if (value(i) > value(choice)) choice = i;
  // 對方已停一手、而自己怎麼下都幾乎必輸 → 停一手結束對局
  if (opponentPassed && stats[choice].wins / stats[choice].visits < 0.03) return PASS;
  return candidates[choice].p;
}
