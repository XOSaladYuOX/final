/**
 * rules.js — 九路圍棋規則引擎（純邏輯，不碰 DOM）
 *
 * 內容：棋盤資料結構、BFS 找棋串與氣、提子、禁止自殺、
 *       Zobrist hash（用於劫／全局同形禁止）、中國規則數子法計分。
 *
 * 座標約定：index = y * size + x
 *   x：由左到右，對應 A–J（跳過 I）
 *   y：0 為最上方一列，畫面上標示為第 size 路；最下方一列為第 1 路
 */

export const EMPTY = 0;
export const BLACK = 1;
export const WHITE = 2;

/** 取得對手顏色 */
export function opponent(color) {
  return color === BLACK ? WHITE : BLACK;
}

/** 座標字母（依圍棋慣例跳過 I） */
export const COLUMN_LABELS = 'ABCDEFGHJKLMNOPQRST';

/** index → 座標字串，例如 9 路盤的 40 → "E5" */
export function toCoord(index, size) {
  const x = index % size;
  const y = Math.floor(index / size);
  return COLUMN_LABELS[x] + (size - y);
}

/** 座標字串 → index，例如 "E5" → 40；格式不正確時回傳 -1 */
export function fromCoord(coord, size) {
  const match = /^([A-HJ-T])(\d{1,2})$/i.exec(coord.trim());
  if (!match) return -1;
  const x = COLUMN_LABELS.indexOf(match[1].toUpperCase());
  const y = size - Number(match[2]);
  if (x < 0 || x >= size || y < 0 || y >= size) return -1;
  return y * size + x;
}

/* ------------------------------------------------------------------ */
/* Zobrist 亂數表與鄰接表                                              */
/* ------------------------------------------------------------------ */

/** 固定種子的 32 位元亂數產生器（mulberry32），讓同一局面永遠得到相同 hash */
function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (t ^ (t >>> 14)) >>> 0;
  };
}

const tableCache = new Map();

/**
 * 取得某種盤面大小共用的表格（只建立一次）：
 *  - hi / lo：每個點、每種顏色各一組 64 位元（以兩個 32 位元表示）的 Zobrist 亂數
 *  - neighbors：每個點上下左右的相鄰點
 */
function getTables(size) {
  let tables = tableCache.get(size);
  if (tables) return tables;

  const count = size * size;
  const rand = mulberry32(0x9e3779b9 ^ size);
  const hi = new Uint32Array(count * 2);
  const lo = new Uint32Array(count * 2);
  for (let i = 0; i < count * 2; i++) {
    hi[i] = rand();
    lo[i] = rand();
  }

  const neighbors = [];
  for (let i = 0; i < count; i++) {
    const x = i % size;
    const y = Math.floor(i / size);
    const list = [];
    if (y > 0) list.push(i - size);
    if (x > 0) list.push(i - 1);
    if (x < size - 1) list.push(i + 1);
    if (y < size - 1) list.push(i + size);
    neighbors.push(list);
  }

  tables = { hi, lo, neighbors };
  tableCache.set(size, tables);
  return tables;
}

/* ------------------------------------------------------------------ */
/* 棋盤                                                                */
/* ------------------------------------------------------------------ */

export class Board {
  /** @param {number} size 盤面路數 */
  constructor(size = 9) {
    this.size = size;
    this.cells = new Uint8Array(size * size);
    this.hashHi = 0;
    this.hashLo = 0;
    this.tables = getTables(size);
  }

  /**
   * 由文字建立盤面：'X' 為黑、'O' 為白，其他字元為空點，空白會被忽略。
   * rows[0] 是最上方一列。主要給測試與規則說明圖使用。
   * @param {string[]} rows
   */
  static fromRows(rows) {
    const size = rows.length;
    const board = new Board(size);
    rows.forEach((row, y) => {
      [...row.replace(/\s+/g, '')].forEach((ch, x) => {
        if (ch === 'X') board.set(y * size + x, BLACK);
        else if (ch === 'O') board.set(y * size + x, WHITE);
      });
    });
    return board;
  }

  /** 複製盤面（含 hash） */
  clone() {
    const copy = new Board(this.size);
    copy.cells.set(this.cells);
    copy.hashHi = this.hashHi;
    copy.hashLo = this.hashLo;
    return copy;
  }

  /** 局面的唯一識別字串（由 Zobrist hash 組成） */
  get key() {
    return this.hashHi.toString(36) + '.' + this.hashLo.toString(36);
  }

  /** 某點上下左右的相鄰點 */
  neighbors(index) {
    return this.tables.neighbors[index];
  }

  /** 設定某點的顏色，並以 XOR 增量更新 Zobrist hash */
  set(index, color) {
    const old = this.cells[index];
    if (old === color) return;
    const { hi, lo } = this.tables;
    if (old !== EMPTY) {
      const k = index * 2 + old - 1;
      this.hashHi = (this.hashHi ^ hi[k]) >>> 0;
      this.hashLo = (this.hashLo ^ lo[k]) >>> 0;
    }
    if (color !== EMPTY) {
      const k = index * 2 + color - 1;
      this.hashHi = (this.hashHi ^ hi[k]) >>> 0;
      this.hashLo = (this.hashLo ^ lo[k]) >>> 0;
    }
    this.cells[index] = color;
  }

  /**
   * 以 BFS 找出 index 所在的同色相連棋串，以及它的所有氣。
   * @returns {{color:number, stones:number[], liberties:number[]} | null} 空點回傳 null
   */
  group(index) {
    const color = this.cells[index];
    if (color === EMPTY) return null;
    const stones = [index];
    const seen = new Set(stones);
    const liberties = new Set();
    // stones 同時當作 BFS 佇列使用
    for (let head = 0; head < stones.length; head++) {
      for (const n of this.tables.neighbors[stones[head]]) {
        const c = this.cells[n];
        if (c === EMPTY) {
          liberties.add(n);
        } else if (c === color && !seen.has(n)) {
          seen.add(n);
          stones.push(n);
        }
      }
    }
    return { color, stones, liberties: [...liberties] };
  }

  /**
   * 在 index 落下 color（直接修改本盤面）。
   * 只處理「已有棋子」、「提子」與「禁止自殺」；劫由 tryMove 用局面 hash 判斷。
   * @returns {{ok:boolean, reason?:'occupied'|'suicide', captured:number[]}}
   */
  play(index, color) {
    if (this.cells[index] !== EMPTY) return { ok: false, reason: 'occupied', captured: [] };

    this.set(index, color);
    const enemy = opponent(color);
    const captured = [];

    // 先檢查相鄰的敵方棋串：沒有氣就提掉
    for (const n of this.tables.neighbors[index]) {
      if (this.cells[n] !== enemy) continue;
      const g = this.group(n);
      if (g.liberties.length === 0) {
        for (const s of g.stones) {
          this.set(s, EMPTY);
          captured.push(s);
        }
      }
    }

    // 沒有提到子、自己又沒有氣 → 自殺，復原後判為非法
    if (captured.length === 0 && this.group(index).liberties.length === 0) {
      this.set(index, EMPTY);
      return { ok: false, reason: 'suicide', captured };
    }
    return { ok: true, captured };
  }
}

/**
 * 不修改原盤面地試下一手，檢查：已有棋子、自殺、劫（全局同形禁止，Positional Superko）。
 * @param {Board} board 目前盤面
 * @param {number} index 落子點
 * @param {number} color 落子方
 * @param {{has(key:string):boolean}} [seenPositions] 本局出現過的所有局面 key
 * @returns {{ok:true, board:Board, captured:number[]} | {ok:false, reason:'occupied'|'suicide'|'ko', key?:string}}
 */
export function tryMove(board, index, color, seenPositions) {
  if (board.cells[index] !== EMPTY) return { ok: false, reason: 'occupied' };
  const next = board.clone();
  const result = next.play(index, color);
  if (!result.ok) return { ok: false, reason: result.reason };
  if (seenPositions && seenPositions.has(next.key)) return { ok: false, reason: 'ko', key: next.key };
  return { ok: true, board: next, captured: result.captured };
}

/**
 * 找出盤面上所有「只剩一口氣」（被叫吃）的棋子。
 * @param {Board} board
 * @returns {Set<number>}
 */
export function stonesInAtari(board) {
  const result = new Set();
  const checked = new Set();
  for (let i = 0; i < board.cells.length; i++) {
    if (board.cells[i] === EMPTY || checked.has(i)) continue;
    const g = board.group(i);
    for (const s of g.stones) checked.add(s);
    if (g.liberties.length === 1) for (const s of g.stones) result.add(s);
  }
  return result;
}

/**
 * 中國規則數子法計分：子 + 地，白方另加貼目。
 * 被標記為死子的棋子視為已被提走；空地只接觸單一顏色時才算那一方的地。
 * @param {Board} board 終局盤面
 * @param {Iterable<number>} [dead] 死子所在的點
 * @param {number} [komi] 貼目
 */
export function scoreArea(board, dead = [], komi = 7) {
  const count = board.size * board.size;
  const cells = Uint8Array.from(board.cells);
  for (const p of dead) cells[p] = EMPTY;

  const owner = new Uint8Array(count); // 每點最終歸屬：BLACK / WHITE / 0（公氣）
  const visited = new Uint8Array(count);
  let blackStones = 0;
  let whiteStones = 0;
  let blackTerritory = 0;
  let whiteTerritory = 0;

  for (let i = 0; i < count; i++) {
    if (cells[i] === BLACK) {
      blackStones++;
      owner[i] = BLACK;
    } else if (cells[i] === WHITE) {
      whiteStones++;
      owner[i] = WHITE;
    } else if (!visited[i]) {
      // BFS 找出整塊相連的空地，並記錄它接觸到的顏色（BLACK=1、WHITE=2 剛好可當位元旗標）
      const region = [i];
      visited[i] = 1;
      let touches = 0;
      for (let head = 0; head < region.length; head++) {
        for (const n of board.neighbors(region[head])) {
          if (cells[n] === EMPTY) {
            if (!visited[n]) {
              visited[n] = 1;
              region.push(n);
            }
          } else {
            touches |= cells[n];
          }
        }
      }
      if (touches === BLACK || touches === WHITE) {
        for (const p of region) owner[p] = touches;
        if (touches === BLACK) blackTerritory += region.length;
        else whiteTerritory += region.length;
      }
    }
  }

  const blackTotal = blackStones + blackTerritory;
  const whiteTotal = whiteStones + whiteTerritory + komi;
  const diff = blackTotal - whiteTotal;
  return {
    black: { stones: blackStones, territory: blackTerritory, total: blackTotal },
    white: { stones: whiteStones, territory: whiteTerritory, komi, total: whiteTotal },
    owner,
    winner: diff > 0 ? BLACK : diff < 0 ? WHITE : EMPTY,
    margin: Math.abs(diff),
  };
}
