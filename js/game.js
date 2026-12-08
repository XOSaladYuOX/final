/**
 * game.js — 遊戲流程：輪替、歷史、悔棋、停一手、認輸、點死子與終局
 *
 * 只依賴 rules.js、不碰 DOM，所以測試頁也能直接使用。
 * 狀態流程：playing（對局中）→ scoring（雙方連續停一手後點死子）→ ended（終局）
 */
import { Board, BLACK, WHITE, opponent, tryMove, scoreArea } from './rules.js';

/** 停一手在棋譜中的表示 */
export const PASS = -1;

export class Game {
  /** @param {{size?:number, komi?:number}} [options] */
  constructor({ size = 9, komi = 7 } = {}) {
    this.size = size;
    this.komi = komi;
    this.board = new Board(size);
    this.toPlay = BLACK;
    this.captures = { [BLACK]: 0, [WHITE]: 0 };
    this.moves = [];                               // 棋譜：{ color, point, captured }
    this.snapshots = [];                           // 每一手「之前」的狀態，悔棋時還原
    this.keyHistory = [this.board.key];            // 每一手「之後」的局面 key（含開局）
    this.seen = new Map([[this.board.key, 1]]);    // 局面 key → 出現次數（全局同形禁止）
    this.passes = 0;                               // 連續停一手的次數
    this.phase = 'playing';
    this.dead = new Set();                         // 點死子模式中被標記的死子
    this.result = null;
    this.times = { [BLACK]: 0, [WHITE]: 0 };       // 雙方累計用時（毫秒）
  }

  /** 目前手數（含停一手） */
  get moveNumber() {
    return this.moves.length;
  }

  /** 最後一手；尚未落子時為 null */
  get lastMove() {
    return this.moves[this.moves.length - 1] ?? null;
  }

  /**
   * 檢查輪到的一方能否在 point 落子（不改變狀態）。
   * reason 為 'ko' 時，superko 表示不是「立即回提」而是更早的局面重複。
   */
  check(point) {
    if (this.phase !== 'playing') return { ok: false, reason: 'over' };
    const result = tryMove(this.board, point, this.toPlay, this.seen);
    if (result.reason === 'ko') {
      result.superko = result.key !== this.keyHistory[this.keyHistory.length - 2];
    }
    return result;
  }

  /** 落子；成功時回傳 { ok, color, point, captured } */
  play(point) {
    const result = this.check(point);
    if (!result.ok) return result;
    const color = this.toPlay;
    this.#saveSnapshot();
    this.board = result.board;
    this.captures[color] += result.captured.length;
    this.moves.push({ color, point, captured: result.captured });
    this.#recordPosition();
    this.passes = 0;
    this.toPlay = opponent(color);
    return { ok: true, color, point, captured: result.captured };
  }

  /** 停一手；雙方連續停一手時進入點死子階段 */
  pass() {
    if (this.phase !== 'playing') return { ok: false, reason: 'over' };
    const color = this.toPlay;
    this.#saveSnapshot();
    this.moves.push({ color, point: PASS, captured: [] });
    this.#recordPosition();
    this.passes++;
    this.toPlay = opponent(color);
    if (this.passes >= 2) {
      this.phase = 'scoring';
      this.dead.clear();
    }
    return { ok: true, color, point: PASS, ended: this.phase === 'scoring' };
  }

  /** 認輸（預設為輪到的一方） */
  resign(color = this.toPlay) {
    if (this.phase !== 'playing') return false;
    this.result = { reason: 'resign', winner: opponent(color), loser: color };
    this.phase = 'ended';
    return true;
  }

  /**
   * 悔棋一步：還原到上一手之前的狀態。可連續呼叫。
   * 若對局是因認輸而結束，第一次悔棋只會撤銷認輸。
   */
  undo() {
    if (this.result?.reason === 'resign') {
      this.result = null;
      this.phase = 'playing';
      return true;
    }
    const snap = this.snapshots.pop();
    if (!snap) return false;
    this.moves.pop();
    const key = this.keyHistory.pop();
    const count = this.seen.get(key) - 1;
    if (count > 0) this.seen.set(key, count);
    else this.seen.delete(key);

    this.board = snap.board;
    this.toPlay = snap.toPlay;
    this.captures = snap.captures;
    this.passes = snap.passes;
    this.phase = 'playing';
    this.result = null;
    this.dead.clear();
    return true;
  }

  /** 點死子模式：切換 point 所在整串棋子的死活；空點回傳 false */
  toggleDead(point) {
    if (this.phase !== 'scoring') return false;
    const group = this.board.group(point);
    if (!group) return false;
    const markDead = !this.dead.has(point);
    for (const s of group.stones) {
      if (markDead) this.dead.add(s);
      else this.dead.delete(s);
    }
    return true;
  }

  /** 點死子模式：直接指定所有死子（例如自動判斷的結果） */
  setDead(points) {
    if (this.phase !== 'scoring') return;
    this.dead = new Set(points);
  }

  /** 依目前盤面與死子標記計算數子法分數 */
  score() {
    return scoreArea(this.board, this.dead, this.komi);
  }

  /** 確認死子並計分，對局結束 */
  finishScoring() {
    if (this.phase !== 'scoring') return null;
    const score = this.score();
    this.result = { reason: 'score', winner: score.winner, margin: score.margin, score };
    this.phase = 'ended';
    return this.result;
  }

  /** 對死活有異議時，從點死子模式回到對局 */
  resumePlay() {
    if (this.phase !== 'scoring') return;
    this.phase = 'playing';
    this.passes = 0;
    this.dead.clear();
  }

  /** 轉成可存進 localStorage 的純資料（棋譜加上狀態） */
  serialize() {
    return {
      size: this.size,
      komi: this.komi,
      moves: this.moves.map((m) => m.point),
      phase: this.phase,
      dead: [...this.dead],
      resigned: this.result?.reason === 'resign' ? this.result.loser : null,
      times: { ...this.times },
    };
  }

  /** 由 serialize() 的資料重播棋譜，還原完整對局（含悔棋歷史） */
  static deserialize(data) {
    const game = new Game({ size: data.size, komi: data.komi });
    for (const point of data.moves) {
      // 棋譜中雙方停一手後仍有著手，代表當時選了「繼續對局」
      if (game.phase === 'scoring') game.resumePlay();
      const result = point === PASS ? game.pass() : game.play(point);
      if (!result.ok) throw new Error('棋譜無法重播');
    }
    if (game.phase === 'scoring') {
      if (data.phase === 'playing' || data.resigned) game.resumePlay();
      else game.setDead(data.dead);
    }
    if (data.resigned) game.resign(data.resigned);
    else if (data.phase === 'ended') game.finishScoring();
    game.times = { [BLACK]: data.times?.[BLACK] ?? 0, [WHITE]: data.times?.[WHITE] ?? 0 };
    return game;
  }

  /** 記下落子前的狀態（盤面物件不會被原地修改，可直接保存參考） */
  #saveSnapshot() {
    this.snapshots.push({
      board: this.board,
      toPlay: this.toPlay,
      captures: { ...this.captures },
      passes: this.passes,
    });
  }

  /** 記錄新局面，供全局同形禁止使用 */
  #recordPosition() {
    const key = this.board.key;
    this.keyHistory.push(key);
    this.seen.set(key, (this.seen.get(key) ?? 0) + 1);
  }
}
