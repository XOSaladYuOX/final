/**
 * nn-features.js — KataGo 神經網路的輸入特徵與輸出後處理（照 cpp/neuralnet/nninputs.cpp 的 fillRowV7）
 *
 * 規則：中國規則數子法、全局同形禁止（positional superko）、禁止自殺、沒有讓子。
 * 22 個平面特徵（每個 9×9）：
 *   0 棋盤範圍　1/2 自己／對方的棋　3/4/5 氣數為 1/2/3 的棋串　6 劫與全局同形禁止點
 *   9–13 最近 5 手的位置　14 會被征吃的棋　15/16 一手前、兩手前盤面會被征吃的棋
 *   17 能征吃對方兩氣棋串的著手　18/19 自己／對方的 Benson 活棋範圍（其餘棋子歸棋子顏色）
 * 19 個全域特徵：0–4 最近 5 手是否停一手、5 自己角度的貼目／20、6–7 同形禁止規則、
 *   14 再停一手就終局、18 貼目奇偶的三角波；其餘在這套規則下為 0。
 * 由 tests/nn-test.html 對照 tools/make_nn_reference.py（已和 KataGo 引擎比對過）逐一驗證。
 */
import { KataBoard, SIZE, BLACK, WHITE, EMPTY, PASS_LOC, posToLoc, locToPos, opp } from './kata-board.js';

export const NUM_BIN = 22;
export const NUM_GLOBAL = 19;
export const AREA = SIZE * SIZE;
export const PASS_POS = AREA;           // 策略輸出中「停一手」的位置
const BIN_SIZE = NUM_BIN * AREA;

/** 一局棋在某一手的狀態；play() 傳回新的狀態，舊的不會被修改（搜尋樹可以共用） */
export class NnState {
  constructor(komi) {
    this.komi = komi;
    this.board = new KataBoard();
    this.pla = BLACK;
    this.recent = [];            // 最近 5 手 [下的一方, loc]，最新的在最後
    this.prevBoards = [];        // 一手前、兩手前的盤面（征子特徵用）
    this.history = new Set([this.board.key]); // 出現過的盤面（全局同形禁止）
    this.everPlayed = new Uint8Array(this.board.board.length);
    this.passes = 0;             // 連續停一手的次數
    this.legalCache = null;
  }

  /** 由棋譜建立狀態（moves 為 9×9 索引 y*9+x，-1 為停一手） */
  static fromMoves(moves, komi) {
    let s = new NnState(komi);
    for (const m of moves) s = s.play(m < 0 ? PASS_LOC : posToLoc(m));
    return s;
  }

  get isOver() {
    return this.passes >= 2;
  }

  play(loc) {
    const s = Object.create(NnState.prototype);
    s.komi = this.komi;
    s.board = this.board.copy();
    s.board.play(this.pla, loc);
    s.pla = opp(this.pla);
    s.recent = [...this.recent.slice(-4), [this.pla, loc]];
    s.prevBoards = [this.board, this.prevBoards[0]];
    s.history = new Set(this.history).add(s.board.key);
    s.everPlayed = this.everPlayed;
    if (loc !== PASS_LOC && !this.everPlayed[loc]) {
      s.everPlayed = this.everPlayed.slice();
      s.everPlayed[loc] = 1;
    }
    s.passes = loc === PASS_LOC ? this.passes + 1 : 0;
    s.legalCache = null;
    return s;
  }

  /** 這一點下了會不會讓盤面回到以前出現過的局面（不含單純劫，與 KataGo 的 superKoBanned 相同） */
  superKoBanned(loc) {
    const b = this.board;
    if (b.board[loc] !== EMPTY || loc === b.koPoint) return false;
    const suicide = b.wouldBeSuicide(this.pla, loc);
    if (suicide || !this.everPlayed[loc]) return false;
    const after = b.copy();
    after.play(this.pla, loc);
    return this.history.has(after.key);
  }

  /** 合法手遮罩：長度 82（81 點＋停一手），1 為合法 */
  legalMask() {
    if (this.legalCache) return this.legalCache;
    const mask = new Uint8Array(AREA + 1);
    for (let p = 0; p < AREA; p++) {
      const loc = posToLoc(p);
      mask[p] = this.board.wouldBeLegal(this.pla, loc) && !this.superKoBanned(loc) ? 1 : 0;
    }
    mask[PASS_POS] = 1;
    this.legalCache = mask;
    return mask;
  }
}

/** 征子結果（每個盤面只算一次）：會被征吃的棋的位置，以及對方兩氣棋串的征吃著手 */
function ladders(board) {
  if (board.ladderCache) return board.ladderCache;
  const stones = [];
  const working = [];
  const solved = new Map();
  const copy = board.copy();
  for (let p = 0; p < AREA; p++) {
    const loc = posToLoc(p);
    const c = board.board[loc];
    if (c !== BLACK && c !== WHITE) continue;
    const libs = board.numLiberties(loc);
    if (libs !== 1 && libs !== 2) continue;
    const head = board.head[loc];
    if (!solved.has(head)) {
      const moves = libs === 1 ? [] : copy.ladderWorkingMoves2Libs(loc);
      const laddered = libs === 1 ? copy.isLadderCaptured(loc, true) : moves.length > 0;
      solved.set(head, laddered);
      if (laddered && libs === 2) working.push({ color: c, moves: moves.map(locToPos) });
    }
    if (solved.get(head)) stones.push(p);
  }
  board.ladderCache = { stones, working };
  return board.ladderCache;
}

/** 貼目奇偶的三角波（81 點棋盤只有奇數貼目可能和棋） */
function komiWave(selfKomi) {
  const floor = Math.floor((selfKomi - 1) / 2) * 2 + 1;
  const delta = Math.min(2, Math.max(0, selfKomi - floor));
  if (delta < 0.5) return delta;
  if (delta < 1.5) return 1 - delta;
  return delta - 2;
}

/** 8 種對稱：bit 2 轉置、bit 1 左右翻、bit 0 上下翻（與 KataGo 相同） */
function symPos(pos, sym) {
  if (pos === PASS_POS) return pos;
  let x = pos % SIZE;
  let y = (pos / SIZE) | 0;
  if (sym & 4) [x, y] = [y, x];
  if (sym & 2) x = SIZE - 1 - x;
  if (sym & 1) y = SIZE - 1 - y;
  return y * SIZE + x;
}

/** 不經對稱變換的特徵：bin 為 22×81 的 0/1，glob 為 19 個數值 */
export function rawFeatures(state) {
  const bin = new Float32Array(BIN_SIZE);
  const glob = new Float32Array(NUM_GLOBAL);
  const { board, pla } = state;
  const o = opp(pla);
  const set = (ch, p) => { bin[ch * AREA + p] = 1; };

  for (let p = 0; p < AREA; p++) {
    const loc = posToLoc(p);
    set(0, p);
    const c = board.board[loc];
    if (c === pla) set(1, p);
    else if (c === o) set(2, p);
    if (c === pla || c === o) {
      const libs = board.numLiberties(loc);
      if (libs >= 1 && libs <= 3) set(2 + libs, p);
    }
  }

  if (board.koPoint !== PASS_LOC) set(6, locToPos(board.koPoint));
  for (let p = 0; p < AREA; p++) if (state.superKoBanned(posToLoc(p))) set(6, p);

  const history = state.recent.length;
  for (let k = 0; k < history; k++) {
    const loc = state.recent[history - 1 - k][1];
    if (loc === PASS_LOC) glob[k] = 1;
    else set(9 + k, locToPos(loc));
  }

  const now = ladders(board);
  for (const p of now.stones) set(14, p);
  for (const w of now.working) if (w.color === o) for (const p of w.moves) set(17, p);
  const prev = history >= 1 ? state.prevBoards[0] : board;
  const prev2 = history >= 2 ? state.prevBoards[1] : prev;
  for (const p of ladders(prev).stones) set(15, p);
  for (const p of ladders(prev2).stones) set(16, p);

  const area = board.calculateArea();
  for (let p = 0; p < AREA; p++) {
    const a = area[posToLoc(p)];
    if (a === pla) set(18, p);
    else if (a === o) set(19, p);
  }

  const selfKomi = pla === WHITE ? state.komi : -state.komi;
  glob[5] = selfKomi / 20;
  glob[6] = 1;
  glob[7] = 0.5;
  if (state.passes >= 1) glob[14] = 1;
  glob[18] = komiWave(selfKomi);
  return { bin, glob };
}

/** 把（已算好的）特徵依對稱寫進批次緩衝區的第 index 筆 */
export function writeSymmetric(features, sym, binBatch, globBatch, index) {
  const base = index * BIN_SIZE;
  for (let ch = 0; ch < NUM_BIN; ch++) {
    const src = ch * AREA;
    const dst = base + ch * AREA;
    for (let p = 0; p < AREA; p++) binBatch[dst + symPos(p, sym)] = features.bin[src + p];
  }
  globBatch.set(features.glob, index * NUM_GLOBAL);
}

/**
 * 神經網路輸出 → 實際數值（與 KataGo nneval.cpp 相同），全部以輪到下的一方為視角：
 * 策略：只在合法手上做 softmax；勝率：勝／負兩個 logit 的 softmax（這套規則沒有「無勝負」）；
 * 領先目數 = lead × 20；ownership = tanh(輸出)。
 */
export function decodeOutput(out, index, sym, legal) {
  const pol = out.policy.subarray(index * (AREA + 1), (index + 1) * (AREA + 1));
  const policy = new Float32Array(AREA + 1);
  let max = -Infinity;
  for (let p = 0; p <= AREA; p++) if (legal[p]) max = Math.max(max, pol[symPos(p, sym)]);
  let sum = 0;
  for (let p = 0; p <= AREA; p++) {
    if (!legal[p]) continue;
    policy[p] = Math.exp(pol[symPos(p, sym)] - max);
    sum += policy[p];
  }
  for (let p = 0; p <= AREA; p++) policy[p] /= sum;

  const v = out.value.subarray(index * 3, index * 3 + 3);
  const vmax = Math.max(v[0], v[1]);
  const win = Math.exp(v[0] - vmax);
  const winrate = win / (win + Math.exp(v[1] - vmax));
  const misc = out.miscvalue.subarray(index * out.miscSize, (index + 1) * out.miscSize);

  const own = out.ownership.subarray(index * AREA, (index + 1) * AREA);
  const ownership = new Float32Array(AREA);
  for (let p = 0; p < AREA; p++) ownership[p] = Math.tanh(own[symPos(p, sym)]);
  return { policy, winrate, lead: misc[2] * 20, ownership };
}
