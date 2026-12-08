/**
 * fastboard.js — 電腦搜尋專用的快速棋盤（困難與變態難度共用）
 *
 * 9×9 棋盤外圍多一圈「邊界」，存成 11×11 的 Uint8Array，鄰點計算不必判斷越界。
 * 棋串以「代表子 + 環狀串列」增量維護：落子時合併相鄰棋串，提子時只走訪被提的棋子。
 * 氣數使用「虛擬氣」（pseudo-liberties）：每顆子旁的每個空點各算一口氣，
 * 另外記錄這些空點座標的和與平方和 —— 當 數量 × 平方和 = 和²，代表所有虛擬氣都是同一點，
 * 也就是棋串被叫吃，而那口氣就是 和 / 數量。這樣判斷叫吃只要 O(1)。
 * 盤面另有 Zobrist 雜湊（兩個 32 位元整數），用來判斷全局同形。
 *
 * 座標：規則引擎的點 i = y*9 + x，快速棋盤的點 p = (y+1)*11 + (x+1)；停一手為 -1。
 */

export const EMPTY = 0;
export const BLACK = 1;
export const WHITE = 2;
const EDGE = 3;
export const PASS = -1;
export const N = 9;
export const W = N + 2;
export const AREA = W * W;

const DIRS = [-W, 1, W, -1];
const DIAGS = [-W - 1, -W + 1, W - 1, W + 1];
// 3×3 棋形的 8 個鄰點：北、東北、東、東南、南、西南、西、西北（順時針）
const NB8 = [-W, -W + 1, 1, W + 1, W, W - 1, -1, -W - 1];

/** 規則引擎座標 ↔ 快速棋盤座標 */
export const toFast = (i) => (i < 0 ? PASS : (Math.floor(i / N) + 1) * W + (i % N) + 1);
export const toRule = (p) => (p < 0 ? PASS : (Math.floor(p / W) - 1) * N + (p % W) - 1);

/** 所有棋盤內的點（快速棋盤座標），依規則引擎的順序排列 */
export const POINTS = Int16Array.from({ length: N * N }, (_, i) => toFast(i));

/* ------------------------------------------------------------------ */
/* 亂數與 Zobrist 雜湊表                                                */
/* ------------------------------------------------------------------ */

/** xorshift32 亂數產生器（比 Math.random 快，且可指定種子） */
export class Rng {
  constructor(seed = (Math.random() * 0xffffffff) >>> 0) {
    this.s = seed >>> 0 || 0x9e3779b9;
  }

  /** 0 ≤ 結果 < n 的整數 */
  int(n) {
    let x = this.s;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.s = x >>> 0;
    return this.s % n;
  }

  /** 0 ≤ 結果 < 1 的小數 */
  next() {
    return this.int(0x40000000) / 0x40000000;
  }
}

const ZOBRIST = (() => {
  const rng = new Rng(0x1142927);
  const table = new Int32Array(AREA * 4); // [點][顏色] 的兩個 32 位元
  for (let i = 0; i < table.length; i++) table[i] = rng.int(0x7fffffff) ^ (rng.int(0x7fffffff) << 1);
  return table;
})();

/* ------------------------------------------------------------------ */
/* 3×3 棋形（MoGo／Pachi／Michi 的經典棋形）                             */
/* ------------------------------------------------------------------ */

/**
 * 中央為要下的空點。X、O 為兩種顏色（會自動做黑白互換與 8 種對稱），
 * x 表示「不是 X」、o 表示「不是 O」、? 任意、空白表示盤外。
 */
const PATTERN_SOURCE = [
  ['XOX', '...', '???'], // 扳：包住對方的扳
  ['XO.', '...', '?.?'], // 扳：不被切斷的扳
  ['XO?', 'X..', 'x.?'], // 扳：曲
  ['.O.', 'X..', '...'], // 碰、靠
  ['XO?', 'O.o', '?o?'], // 斷：沒有保護的斷點
  ['XO?', 'O.X', '???'], // 斷：被瞄著的斷點
  ['?X?', 'O.O', 'ooo'], // 斷：衝斷
  ['OX?', 'o.O', '???'], // 斷：小飛的斷
  ['X.?', 'O.?', '   '], // 邊：追
  ['OX?', 'X.O', '   '], // 邊：擋住切斷
  ['?X?', 'x.O', '   '], // 邊：擋住連接
  ['?XO', 'x.x', '   '], // 邊：立
  ['?OX', 'X.O', '   '], // 邊：斷
];

/** 依 8 個鄰點的顏色（每點 2 位元）建立 65536 格的查表，true 表示符合某個棋形 */
export const PATTERN3 = (() => {
  const table = new Uint8Array(1 << 16);
  const rot = (p) => [p[2][0] + p[1][0] + p[0][0], p[2][1] + p[1][1] + p[0][1], p[2][2] + p[1][2] + p[0][2]];
  const flip = (p) => [p[2], p[1], p[0]];
  const swap = (p) => p.map((row) => row.replace(/[XxOo]/g, (ch) => ({ X: 'O', x: 'o', O: 'X', o: 'x' })[ch]));
  const options = { '.': [EMPTY], X: [BLACK], O: [WHITE], ' ': [EDGE], '?': [EMPTY, BLACK, WHITE, EDGE], x: [EMPTY, WHITE, EDGE], o: [EMPTY, BLACK, EDGE] };
  // 3×3 字串中的位置 → NB8 的順序
  const cells = [[0, 1], [0, 2], [1, 2], [2, 2], [2, 1], [2, 0], [1, 0], [0, 0]];
  const variants = [];
  for (const src of PATTERN_SOURCE) {
    let p = src;
    for (let r = 0; r < 4; r++) {
      variants.push(p, flip(p), swap(p), swap(flip(p)));
      p = rot(p);
    }
  }
  for (const v of variants) {
    let codes = [0];
    cells.forEach(([r, c], k) => {
      const next = [];
      for (const code of codes) for (const color of options[v[r][c]]) next.push(code | (color << (2 * k)));
      codes = next;
    });
    for (const code of codes) table[code] = 1;
  }
  return table;
})();

/* ------------------------------------------------------------------ */
/* 快速棋盤                                                             */
/* ------------------------------------------------------------------ */

// 候選手去重：同一個點只放一次，避免候選陣列被重複點塞爆
function hasCand(cands, n, p) {
  for (let i = 0; i < n; i++) if (cands[i] === p) return true;
  return false;
}

export class FastBoard {
  constructor() {
    this.color = new Uint8Array(AREA);
    this.chain = new Int16Array(AREA); // 每顆子所屬棋串的代表子
    this.next = new Int16Array(AREA); // 棋串內的環狀串列
    this.size = new Int16Array(AREA); // 以下皆以代表子為索引
    this.plibs = new Int16Array(AREA);
    this.lsum = new Int32Array(AREA);
    this.lsq = new Int32Array(AREA);
    this.empties = new Int16Array(N * N);
    this.emptyAt = new Int16Array(AREA);
    this.mark = new Uint32Array(AREA);
    this.stamp = 0;
    this.cands = new Int16Array(N * N); // 隨機對局挑選候選手的暫存（已去重，不會超過空點數）
    this.reset();
  }

  /** 清空棋盤 */
  reset() {
    this.color.fill(EDGE);
    this.nEmpty = 0;
    for (const p of POINTS) {
      this.color[p] = EMPTY;
      this.emptyAt[p] = this.nEmpty;
      this.empties[this.nEmpty++] = p;
    }
    this.ko = -1;
    this.toPlay = BLACK;
    this.last = -1;
    this.last2 = -1;
    this.passes = 0;
    this.hashHi = 0;
    this.hashLo = 0;
  }

  copyFrom(o) {
    this.color.set(o.color);
    this.chain.set(o.chain);
    this.next.set(o.next);
    this.size.set(o.size);
    this.plibs.set(o.plibs);
    this.lsum.set(o.lsum);
    this.lsq.set(o.lsq);
    this.empties.set(o.empties);
    this.emptyAt.set(o.emptyAt);
    this.nEmpty = o.nEmpty;
    this.ko = o.ko;
    this.toPlay = o.toPlay;
    this.last = o.last;
    this.last2 = o.last2;
    this.passes = o.passes;
    this.hashHi = o.hashHi;
    this.hashLo = o.hashLo;
  }

  /** 雜湊值轉成字串，方便放進 Set */
  get key() {
    return `${this.hashHi}:${this.hashLo}`;
  }

  /* ---------------- 棋串的基本操作 ---------------- */

  /** 棋串是否只剩一口氣 */
  inAtari(h) {
    const n = this.plibs[h];
    return n > 0 && n * this.lsq[h] === this.lsum[h] * this.lsum[h];
  }

  /** 被叫吃的棋串剩下的那口氣 */
  atariLib(h) {
    return (this.lsum[h] / this.plibs[h]) | 0;
  }

  #addLib(h, lib) {
    this.plibs[h]++;
    this.lsum[h] += lib;
    this.lsq[h] += lib * lib;
  }

  #removeLib(h, lib) {
    this.plibs[h]--;
    this.lsum[h] -= lib;
    this.lsq[h] -= lib * lib;
  }

  #removeEmpty(p) {
    const i = this.emptyAt[p];
    const last = this.empties[--this.nEmpty];
    this.empties[i] = last;
    this.emptyAt[last] = i;
  }

  #addEmpty(p) {
    this.emptyAt[p] = this.nEmpty;
    this.empties[this.nEmpty++] = p;
  }

  #xor(p, c) {
    const k = (p * 2 + c - 1) * 2;
    this.hashHi ^= ZOBRIST[k];
    this.hashLo ^= ZOBRIST[k + 1];
  }

  /** 合併兩個棋串（小的併入大的），回傳新的代表子 */
  #merge(a, b) {
    if (this.size[a] < this.size[b]) [a, b] = [b, a];
    const { chain, next } = this;
    let s = b;
    do {
      chain[s] = a;
      s = next[s];
    } while (s !== b);
    const t = next[a];
    next[a] = next[b];
    next[b] = t;
    this.size[a] += this.size[b];
    this.plibs[a] += this.plibs[b];
    this.lsum[a] += this.lsum[b];
    this.lsq[a] += this.lsq[b];
    return a;
  }

  /** 提走整串棋，回傳提子數 */
  #capture(h) {
    const { color, chain, next } = this;
    const c = color[h];
    let s = h;
    let count = 0;
    do {
      color[s] = EMPTY;
      this.#xor(s, c);
      this.#addEmpty(s);
      count++;
      s = next[s];
    } while (s !== h);
    // 被提的子變成空點後，旁邊的棋串各多一口氣
    s = h;
    do {
      for (let k = 0; k < 4; k++) {
        const n = s + DIRS[k];
        const cn = color[n];
        if (cn === BLACK || cn === WHITE) this.#addLib(chain[n], s);
      }
      s = next[s];
    } while (s !== h);
    return count;
  }

  /* ---------------- 落子 ---------------- */

  /** c 方能否在 p 落子（只判斷已有子、劫與自殺；全局同形另外檢查） */
  isLegal(p, c) {
    const { color, chain } = this;
    if (color[p] !== EMPTY || p === this.ko) return false;
    for (let k = 0; k < 4; k++) {
      const n = p + DIRS[k];
      const cn = color[n];
      if (cn === EMPTY) return true;
      if (cn === c) {
        if (!this.inAtari(chain[n])) return true;
      } else if (cn !== EDGE && this.inAtari(chain[n])) {
        return true;
      }
    }
    return false;
  }

  /** 落子（必須是合法手）或停一手（p = -1），回傳提子數 */
  play(p, c = this.toPlay) {
    this.toPlay = 3 - c;
    this.last2 = this.last;
    this.last = p;
    if (p < 0) {
      this.passes++;
      this.ko = -1;
      return 0;
    }
    this.passes = 0;
    const { color, chain } = this;
    this.#removeEmpty(p);
    color[p] = c;
    chain[p] = p;
    this.next[p] = p;
    this.size[p] = 1;
    this.plibs[p] = 0;
    this.lsum[p] = 0;
    this.lsq[p] = 0;
    this.#xor(p, c);
    for (let k = 0; k < 4; k++) {
      const n = p + DIRS[k];
      const cn = color[n];
      if (cn === EMPTY) this.#addLib(p, n);
      else if (cn !== EDGE) this.#removeLib(chain[n], p);
    }
    let head = p;
    for (let k = 0; k < 4; k++) {
      const n = p + DIRS[k];
      if (color[n] === c && chain[n] !== head) head = this.#merge(head, chain[n]);
    }
    const enemy = 3 - c;
    let captured = 0;
    let capturedAt = -1;
    for (let k = 0; k < 4; k++) {
      const n = p + DIRS[k];
      if (color[n] === enemy && this.plibs[chain[n]] === 0) {
        captured += this.#capture(chain[n]);
        capturedAt = n;
      }
    }
    // 只提一子、自己也是只剩一氣的單子 → 對方不能立即回提
    this.ko = captured === 1 && this.size[head] === 1 && this.inAtari(head) ? capturedAt : -1;
    return captured;
  }

  /** 在 p 落子後的雜湊值（不改變盤面），用來檢查全局同形 */
  hashAfter(p, c) {
    const { color, chain, next } = this;
    const k0 = (p * 2 + c - 1) * 2;
    let hi = this.hashHi ^ ZOBRIST[k0];
    let lo = this.hashLo ^ ZOBRIST[k0 + 1];
    const enemy = 3 - c;
    const seen = [];
    for (let k = 0; k < 4; k++) {
      const n = p + DIRS[k];
      if (color[n] !== enemy) continue;
      const h = chain[n];
      if (seen.includes(h) || !this.inAtari(h)) continue;
      seen.push(h);
      let s = h;
      do {
        const ks = (s * 2 + enemy - 1) * 2;
        hi ^= ZOBRIST[ks];
        lo ^= ZOBRIST[ks + 1];
        s = next[s];
      } while (s !== h);
    }
    return `${hi}:${lo}`;
  }

  /* ---------------- 形狀判斷 ---------------- */

  /** p 是否為 c 的真眼：四周都是自己的子或盤外，且斜角的對方棋子不足以形成假眼 */
  isEye(p, c) {
    const { color } = this;
    for (let k = 0; k < 4; k++) {
      const cn = color[p + DIRS[k]];
      if (cn !== c && cn !== EDGE) return false;
    }
    let bad = 0;
    let edge = 0;
    for (let k = 0; k < 4; k++) {
      const cd = color[p + DIAGS[k]];
      if (cd === EDGE) edge = 1;
      else if (cd === 3 - c) bad++;
    }
    return bad + edge < 2;
  }

  /** c 在 p 落子後的氣數（數到 limit 為止）；會提子時視為氣數充足 */
  libertiesAfter(p, c, limit = 2) {
    const { color, chain, next, mark } = this;
    const stamp = this.nextStamp();
    mark[p] = stamp;
    let libs = 0;
    for (let k = 0; k < 4; k++) {
      const n = p + DIRS[k];
      const cn = color[n];
      if (cn === EMPTY) {
        if (mark[n] !== stamp) {
          mark[n] = stamp;
          if (++libs >= limit) return libs;
        }
      } else if (cn === 3 - c && this.inAtari(chain[n])) {
        return limit;
      }
    }
    let done1 = -1;
    let done2 = -1;
    let done3 = -1;
    for (let k = 0; k < 4; k++) {
      const n = p + DIRS[k];
      if (color[n] !== c) continue;
      const h = chain[n];
      if (h === done1 || h === done2 || h === done3) continue;
      if (done1 < 0) done1 = h;
      else if (done2 < 0) done2 = h;
      else done3 = h;
      let s = h;
      do {
        for (let d = 0; d < 4; d++) {
          const m = s + DIRS[d];
          if (color[m] === EMPTY && mark[m] !== stamp) {
            mark[m] = stamp;
            if (++libs >= limit) return libs;
          }
        }
        s = next[s];
      } while (s !== h);
    }
    return libs;
  }

  /** 取得新的標記編號（用完一輪就清空，避免數字過大拖慢運算） */
  nextStamp() {
    if (++this.stamp > 0x3fffffff) {
      this.mark.fill(0);
      this.stamp = 1;
    }
    return this.stamp;
  }

  /** 落子後自己只剩一口氣（且沒有提子）—— 自緊氣 */
  isSelfAtari(p, c) {
    return this.libertiesAfter(p, c, 2) < 2;
  }

  /** p 周圍 3×3 棋形的編號（查 PATTERN3 用） */
  pattern3(p) {
    const { color } = this;
    let code = 0;
    for (let k = 0; k < 8; k++) code |= color[p + NB8[k]] << (2 * k);
    return code;
  }

  /** p 是否在第一線 */
  static onEdge(p) {
    const x = p % W;
    const y = (p / W) | 0;
    return x === 1 || y === 1 || x === N || y === N;
  }

  /* ---------------- 隨機對局 ---------------- */

  /**
   * 隨機對局選手的依序判斷：
   * 1. 對方剛下的棋串只剩一口氣 → 提掉
   * 2. 自己在對方上一手旁的棋串被叫吃 → 提掉對方旁邊被叫吃的子，或長出去（長了還是只剩一氣就放棄）
   * 3. 對方上一手周圍的空點符合 3×3 棋形 → 照著下
   * 4. 隨機合法手，但絕不填自己的真眼，也不自緊氣
   */
  playoutMove(rng, cands) {
    const c = this.toPlay;
    const L = this.last;
    const { color, chain, next } = this;
    if (L >= 0) {
      // 1. 提子
      const hL = chain[L];
      if (color[L] === 3 - c && this.inAtari(hL)) {
        const lib = this.atariLib(hL);
        if (this.isLegal(lib, c)) return lib;
      }
      // 2. 逃出被叫吃的棋串
      let n = 0;
      for (let k = 0; k < 4; k++) {
        const q = L + DIRS[k];
        if (color[q] !== c) continue;
        const h = chain[q];
        if (!this.inAtari(h)) continue;
        // 提掉旁邊被叫吃的對方棋子也能解圍
        let s = h;
        do {
          for (let d = 0; d < 4; d++) {
            const e = s + DIRS[d];
            if (color[e] === 3 - c && this.inAtari(chain[e])) {
              const lib = this.atariLib(chain[e]);
              if (!hasCand(cands, n, lib) && this.isLegal(lib, c)) cands[n++] = lib;
            }
          }
          s = next[s];
        } while (s !== h);
        const lib = this.atariLib(h);
        if (!hasCand(cands, n, lib) && this.isLegal(lib, c) && this.libertiesAfter(lib, c, 2) >= 2) cands[n++] = lib;
      }
      if (n) return cands[rng.int(n)];
      // 3. 3×3 棋形
      for (let k = 0; k < 8; k++) {
        const q = L + NB8[k];
        if (color[q] === EMPTY && PATTERN3[this.pattern3(q)] && this.isLegal(q, c) && !this.isSelfAtari(q, c)) cands[n++] = q;
      }
      if (n) return cands[rng.int(n)];
    }
    // 4. 隨機
    const total = this.nEmpty;
    if (total === 0) return PASS;
    const empties = this.empties;
    const start = rng.int(total);
    for (let i = start; i < total; i++) {
      const q = empties[i];
      if (!this.isEye(q, c) && this.isLegal(q, c) && !this.isSelfAtari(q, c)) return q;
    }
    for (let i = 0; i < start; i++) {
      const q = empties[i];
      if (!this.isEye(q, c) && this.isLegal(q, c) && !this.isSelfAtari(q, c)) return q;
    }
    return PASS;
  }

  /**
   * 從目前局面隨機下到終局（雙方連續停一手），把每一手記在 moves 裡供 AMAF 使用。
   * @returns {number} 實際下的手數
   */
  playout(rng, moves, offset, maxMoves = 2 * N * N + 20) {
    const cands = this.cands;
    let count = offset;
    for (let m = 0; m < maxMoves && this.passes < 2; m++) {
      const p = this.playoutMove(rng, cands);
      moves[count++] = p;
      this.play(p);
    }
    return count;
  }

  /**
   * 終局數子（黑減白，不含貼目）：棋子算自己的，空點四周全是同一色才算地。
   * own 若有傳入，每點歸屬會累加進去（黑 +1、白 -1，以規則引擎座標為索引）。
   */
  score(own) {
    const { color } = this;
    let diff = 0;
    for (let i = 0; i < POINTS.length; i++) {
      const p = POINTS[i];
      let c = color[p];
      if (c === EMPTY) {
        let b = 0;
        let w = 0;
        for (let k = 0; k < 4; k++) {
          const cn = color[p + DIRS[k]];
          if (cn === BLACK) b = 1;
          else if (cn === WHITE) w = 1;
        }
        c = b && !w ? BLACK : w && !b ? WHITE : EMPTY;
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

  /** 重播規則引擎的棋譜（點為規則引擎座標，-1 為停一手），回傳每一手之後的雜湊集合 */
  static fromMoves(moves) {
    const board = new FastBoard();
    const seen = new Set([board.key]);
    for (const i of moves) {
      board.play(toFast(i));
      seen.add(board.key);
    }
    return { board, seen };
  }
}
