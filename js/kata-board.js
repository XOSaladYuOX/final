/**
 * kata-board.js — 「變態」神經網路用的棋盤，逐行移植自 KataGo（python/katago/game/board.py 與 cpp/game/board.cpp）
 *
 * 神經網路的輸入特徵（征子、Benson 活棋範圍、劫）必須和 KataGo 算出來的完全一樣，
 * 所以這裡刻意沿用 KataGo 的資料結構與演算法，連搜尋順序和節點上限都相同：
 *  - 棋盤是 (9+1)×(9+2)+1 的陣列，外圍是牆；棋串以環狀雙向串列串起，記錄子數與氣數
 *  - 禁止自殺（含多子自殺），與 KataGo 中國規則的 isLegal 相同
 *  - searchIsLadderCaptured：以堆疊做的征子搜尋，最多 25000 個節點
 *  - calculateArea：Benson 演算法找出「不必應也活」的棋與地
 * 另外用 Zobrist 雜湊記錄盤面，供全局同形禁止使用。
 */

export const SIZE = 9;
export const EMPTY = 0;
export const BLACK = 1;
export const WHITE = 2;
const WALL = 3;
export const PASS_LOC = 0;
const DY = SIZE + 1;
const ARRSIZE = (SIZE + 1) * (SIZE + 2) + 1;
const ADJ = [-DY, -1, 1, DY];
const LADDER_NODE_BUDGET = 25000;

/** Zobrist 亂數表：以固定種子產生，雜湊由兩個 32 位元整數組成 */
const ZOBRIST = (() => {
  let s = 0x9e3779b9;
  const next = () => {
    s ^= s << 13; s >>>= 0;
    s ^= s >>> 17;
    s ^= s << 5; s >>>= 0;
    return s;
  };
  const table = new Uint32Array(ARRSIZE * 3 * 2);
  for (let i = 0; i < table.length; i++) table[i] = next();
  return table;
})();

export const opp = (pla) => 3 - pla;
const locOf = (x, y) => (x + 1) + DY * (y + 1);
const locX = (loc) => (loc % DY) - 1;
const locY = (loc) => ((loc / DY) | 0) - 1;
/** 9×9 張量位置（y*9+x）↔ 棋盤陣列位置 */
export const posToLoc = (pos) => locOf(pos % SIZE, (pos / SIZE) | 0);
export const locToPos = (loc) => locY(loc) * SIZE + locX(loc);

export class KataBoard {
  constructor(other) {
    if (other) {
      this.board = other.board.slice();
      this.head = other.head.slice();
      this.stones = other.stones.slice();
      this.libs = other.libs.slice();
      this.next = other.next.slice();
      this.prev = other.prev.slice();
      this.koPoint = other.koPoint;
      this.hashHi = other.hashHi;
      this.hashLo = other.hashLo;
      return;
    }
    this.board = new Int8Array(ARRSIZE);
    this.head = new Int16Array(ARRSIZE);
    this.stones = new Int16Array(ARRSIZE);
    this.libs = new Int16Array(ARRSIZE);
    this.next = new Int16Array(ARRSIZE);
    this.prev = new Int16Array(ARRSIZE);
    this.koPoint = PASS_LOC; // 單純劫禁止點（KataGo 的 simple_ko_point），PASS_LOC 代表沒有
    this.hashHi = 0;
    this.hashLo = 0;
    for (let i = -1; i <= SIZE; i++) {
      this.board[locOf(i, -1)] = WALL;
      this.board[locOf(i, SIZE)] = WALL;
      this.board[locOf(-1, i)] = WALL;
      this.board[locOf(SIZE, i)] = WALL;
    }
    this.head[0] = -1;
    this.next[0] = -1;
    this.prev[0] = -1;
  }

  copy() {
    return new KataBoard(this);
  }

  /** 盤面雜湊（只看棋子，不含輪到誰），53 位元以內可以直接當 Map / Set 的鍵 */
  get key() {
    return (this.hashHi & 0x1fffff) * 4294967296 + this.hashLo;
  }

  #toggle(pla, loc) {
    const i = (loc * 3 + pla) * 2;
    this.hashHi = (this.hashHi ^ ZOBRIST[i]) >>> 0;
    this.hashLo = (this.hashLo ^ ZOBRIST[i + 1]) >>> 0;
  }

  isOnBoard(loc) {
    return loc > 0 && loc < ARRSIZE && this.board[loc] !== WALL;
  }

  numLiberties(loc) {
    const c = this.board[loc];
    return c === BLACK || c === WHITE ? this.libs[this.head[loc]] : 0;
  }

  /** 合法手（不含全局同形）：空點、不是劫禁止點、不是自殺（單子或多子） */
  wouldBeLegal(pla, loc) {
    if (loc === PASS_LOC) return true;
    if (!this.isOnBoard(loc) || this.board[loc] !== EMPTY) return false;
    if (loc === this.koPoint) return false;
    return !this.wouldBeSuicide(pla, loc);
  }

  wouldBeSuicide(pla, loc) {
    const o = opp(pla);
    for (const d of ADJ) {
      const a = loc + d;
      const c = this.board[a];
      if (c === EMPTY || (c === o && this.libs[this.head[a]] === 1)) return false;
    }
    for (const d of ADJ) {
      const a = loc + d;
      if (this.board[a] === pla && this.libs[this.head[a]] > 1) return false;
    }
    return true;
  }

  /** 落子後的氣數，最多算到 maxLibs */
  libertiesAfterPlay(pla, loc, maxLibs) {
    const o = opp(pla);
    const libs = [];
    const captured = [];
    for (const d of ADJ) {
      const a = loc + d;
      if (this.board[a] === EMPTY) {
        libs.push(a);
        if (libs.length >= maxLibs) return maxLibs;
      } else if (this.board[a] === o && this.numLiberties(a) === 1) {
        libs.push(a);
        if (libs.length >= maxLibs) return maxLibs;
        const h = this.head[a];
        if (!captured.includes(h)) captured.push(h);
      }
    }
    const wouldBeEmpty = (p) => this.board[p] === EMPTY || (this.board[p] === o && captured.includes(this.head[p]));
    const connecting = [];
    for (const d of ADJ) {
      const a = loc + d;
      if (this.board[a] !== pla) continue;
      const h = this.head[a];
      if (connecting.includes(h)) continue;
      connecting.push(h);
      let cur = a;
      do {
        for (const k of ADJ) {
          const p = cur + k;
          if (p !== loc && wouldBeEmpty(p) && !libs.includes(p)) {
            libs.push(p);
            if (libs.length >= maxLibs) return maxLibs;
          }
        }
        cur = this.next[cur];
      } while (cur !== a);
    }
    return libs.length;
  }

  /** 落子（呼叫前須先確認合法） */
  play(pla, loc) {
    if (loc === PASS_LOC) this.koPoint = PASS_LOC;
    else this.#add(pla, loc);
  }

  /** 落子並傳回還原用的紀錄（征子搜尋用） */
  playRecorded(pla, loc) {
    const o = opp(pla);
    const capDirs = [];
    for (let i = 0; i < 4; i++) {
      const a = loc + ADJ[i];
      if (this.board[a] === o && this.libs[this.head[a]] === 1) capDirs.push(i);
    }
    const koPoint = this.koPoint;
    this.play(pla, loc);
    return { pla, loc, koPoint, capDirs, selfCap: this.board[loc] === EMPTY };
  }

  undo(rec) {
    const { pla, loc } = rec;
    this.koPoint = rec.koPoint;
    if (loc === PASS_LOC) return;
    const o = opp(pla);
    for (const dir of rec.capDirs) {
      const a = loc + ADJ[dir];
      if (this.board[a] === EMPTY) this.#floodFill(o, a);
    }
    if (rec.selfCap) this.#floodFill(pla, loc);
    this.#toggle(pla, loc);
    this.board[loc] = EMPTY;
    const h = this.head[loc];
    const count = this.stones[h];
    this.stones[h] = 0;
    this.libs[h] = 0;
    this.#changeSurroundingLiberties(loc, o, +1);
    if (count > 1) {
      let cur = loc;
      do {
        this.head[cur] = PASS_LOC;
        cur = this.next[cur];
      } while (cur !== loc);
      for (const d of ADJ) {
        const a = loc + d;
        if (this.board[a] === pla && this.head[a] === PASS_LOC) this.#rebuildChain(pla, a);
      }
    }
    this.head[loc] = 0;
    this.next[loc] = 0;
    this.prev[loc] = 0;
  }

  #floodFill(pla, loc) {
    this.libs[loc] = 0;
    this.stones[loc] = 0;
    const front = this.#floodFillHelper(loc, loc, loc, pla);
    this.next[loc] = front;
    this.prev[front] = loc;
  }

  #floodFillHelper(head, tail, loc, pla) {
    this.board[loc] = pla;
    this.#toggle(pla, loc);
    this.head[loc] = head;
    this.stones[head]++;
    this.next[loc] = tail;
    this.prev[tail] = loc;
    this.#changeSurroundingLiberties(loc, opp(pla), -1);
    let nextTail = loc;
    for (const d of ADJ) {
      if (this.board[loc + d] === EMPTY) nextTail = this.#floodFillHelper(head, nextTail, loc + d, pla);
    }
    return nextTail;
  }

  #rebuildChain(pla, loc) {
    this.libs[loc] = 0;
    this.stones[loc] = 0;
    const front = this.#rebuildChainHelper(loc, loc, loc, pla);
    this.next[loc] = front;
    this.prev[front] = loc;
  }

  #rebuildChainHelper(head, tail, loc, pla) {
    for (const d of ADJ) {
      if (this.board[loc + d] === EMPTY && !this.#isGroupAdjacent(head, loc + d)) this.libs[head]++;
    }
    this.head[loc] = head;
    this.stones[head]++;
    this.next[loc] = tail;
    this.prev[tail] = loc;
    let nextTail = loc;
    for (const d of ADJ) {
      const a = loc + d;
      if (this.board[a] === pla && this.head[a] !== head) nextTail = this.#rebuildChainHelper(head, nextTail, a, pla);
    }
    return nextTail;
  }

  #add(pla, loc) {
    const o = opp(pla);
    this.board[loc] = pla;
    this.#toggle(pla, loc);
    this.head[loc] = loc;
    this.stones[loc] = 1;
    let libs = 0;
    for (const d of ADJ) if (this.board[loc + d] === EMPTY) libs++;
    this.libs[loc] = libs;
    this.next[loc] = loc;
    this.prev[loc] = loc;

    // 吃掉相鄰棋串（不分顏色）的一口氣，同一串只算一次
    const seen = [];
    for (const d of ADJ) {
      const a = loc + d;
      const c = this.board[a];
      if ((c === BLACK || c === WHITE) && !seen.includes(this.head[a])) {
        seen.push(this.head[a]);
        this.libs[this.head[a]]--;
      }
    }
    for (const d of ADJ) if (this.board[loc + d] === pla) this.#merge(loc, loc + d);

    let captured = 0;
    let capLoc = 0;
    for (const d of ADJ) {
      const a = loc + d;
      if (this.board[a] === o && this.libs[this.head[a]] === 0) {
        captured += this.stones[this.head[a]];
        capLoc = a;
        this.#remove(a);
      }
    }
    if (this.libs[this.head[loc]] === 0) this.#remove(loc);
    const h = this.head[loc];
    this.koPoint = captured === 1 && this.stones[h] === 1 && this.libs[h] === 1 ? capLoc : PASS_LOC;
  }

  #changeSurroundingLiberties(loc, pla, delta) {
    const seen = [];
    for (const d of ADJ) {
      const a = loc + d;
      if (this.board[a] === pla && !seen.includes(this.head[a])) {
        seen.push(this.head[a]);
        this.libs[this.head[a]] += delta;
      }
    }
  }

  #countImmediateLiberties(loc) {
    let n = 0;
    for (const d of ADJ) if (this.board[loc + d] === EMPTY) n++;
    return n;
  }

  #isGroupAdjacent(head, loc) {
    for (const d of ADJ) if (this.head[loc + d] === head) return true;
    return false;
  }

  #merge(loc0, loc1) {
    let parent = loc0;
    let child = loc1;
    if (this.stones[this.head[loc0]] < this.stones[this.head[loc1]]) {
      parent = loc1;
      child = loc0;
    }
    const ph = this.head[parent];
    const ch = this.head[child];
    if (ph === ch) return;
    const newStones = this.stones[ph] + this.stones[ch];
    let newLibs = this.libs[ph];
    let loc = child;
    do {
      for (const d of ADJ) {
        const a = loc + d;
        if (this.board[a] === EMPTY && !this.#isGroupAdjacent(ph, a)) newLibs++;
      }
      this.head[loc] = ph;
      loc = this.next[loc];
    } while (loc !== child);
    this.stones[ch] = 0;
    this.libs[ch] = 0;
    this.stones[ph] = newStones;
    this.libs[ph] = newLibs;
    const plast = this.prev[ph];
    const clast = this.prev[ch];
    this.next[clast] = ph;
    this.next[plast] = ch;
    this.prev[ch] = plast;
    this.prev[ph] = clast;
  }

  #remove(group) {
    const h = this.head[group];
    const pla = this.board[group];
    const o = opp(pla);
    let loc = group;
    do {
      this.#changeSurroundingLiberties(loc, o, +1);
      const nextLoc = this.next[loc];
      this.board[loc] = EMPTY;
      this.#toggle(pla, loc);
      this.head[loc] = 0;
      this.next[loc] = 0;
      this.prev[loc] = 0;
      loc = nextLoc;
    } while (loc !== group);
    this.stones[h] = 0;
    this.libs[h] = 0;
  }

  /* ---------------- 征子 ---------------- */

  #findLiberties(loc, buf) {
    let cur = loc;
    do {
      for (const d of ADJ) {
        const lib = cur + d;
        if (this.board[lib] === EMPTY && !buf.includes(lib)) buf.push(lib);
      }
      cur = this.next[cur];
    } while (cur !== loc);
  }

  #findLibertyGainingCaptures(loc, buf) {
    const o = opp(this.board[loc]);
    const checked = [];
    let cur = loc;
    do {
      for (const d of ADJ) {
        const a = cur + d;
        if (this.board[a] !== o) continue;
        const h = this.head[a];
        if (this.libs[h] === 1 && !checked.includes(h)) {
          this.#findLiberties(a, buf);
          checked.push(h);
        }
      }
      cur = this.next[cur];
    } while (cur !== loc);
  }

  #hasLibertyGainingCaptures(loc) {
    const o = opp(this.board[loc]);
    let cur = loc;
    do {
      for (const d of ADJ) {
        const a = cur + d;
        if (this.board[a] === o && this.libs[this.head[a]] === 1) return true;
      }
      cur = this.next[cur];
    } while (cur !== loc);
    return false;
  }

  #wouldBeKoCapture(loc, pla) {
    if (this.board[loc] !== EMPTY) return false;
    const o = opp(pla);
    let capturable = -1;
    for (const d of ADJ) {
      const a = loc + d;
      if (this.board[a] !== WALL && this.board[a] !== o) return false;
      if (this.board[a] === o && this.libs[this.head[a]] === 1) {
        if (capturable >= 0) return false;
        capturable = a;
      }
    }
    return capturable >= 0 && this.stones[this.head[capturable]] === 1;
  }

  #connectionLiberties(loc, pla) {
    let n = 0;
    for (const d of ADJ) {
      const a = loc + d;
      if (this.board[a] === pla) n += Math.max(0, this.libs[this.head[a]] - 1.5);
    }
    return n;
  }

  /** 兩氣的棋串：攻方先下時能征吃的著手（0～2 個） */
  ladderWorkingMoves2Libs(loc) {
    const c = this.board[loc];
    if ((c !== BLACK && c !== WHITE) || this.libs[this.head[loc]] !== 2) return [];
    const o = opp(c);
    const moves = [];
    this.#findLiberties(loc, moves);
    const working = [];
    for (const m of moves) {
      if (!this.wouldBeLegal(o, m)) continue;
      const rec = this.playRecorded(o, m);
      if (this.isLadderCaptured(loc, true)) working.push(m);
      this.undo(rec);
    }
    return working;
  }

  /** 征子搜尋：loc 所在棋串能否被征吃（defenderFirst：守方先下） */
  isLadderCaptured(loc, defenderFirst) {
    if (!this.isOnBoard(loc)) return false;
    const c = this.board[loc];
    if (c !== BLACK && c !== WHITE) return false;
    const startLibs = this.libs[this.head[loc]];
    if (startLibs > 2 || (defenderFirst && startLibs > 1)) return false;
    const pla = c;
    const o = opp(pla);
    const maxDepth = SIZE * SIZE * 2;
    const moveLists = new Array(maxDepth);
    const moveCur = new Int32Array(maxDepth);
    const records = new Array(maxDepth);
    let depth = 0;
    let nodes = 0;
    moveLists[0] = [];
    moveCur[0] = -1;
    let ret = false;
    let fromDeeper = false;
    const savedKo = this.koPoint;
    if (defenderFirst) this.koPoint = PASS_LOC; // 守方先下時，假設所有的劫都對守方有利

    for (;;) {
      if (depth <= -1) {
        this.koPoint = savedKo;
        return ret;
      }
      if (nodes >= LADDER_NODE_BUDGET) {
        depth--;
        while (depth >= 0) this.undo(records[depth--]);
        this.koPoint = savedKo;
        return false;
      }
      if (depth >= maxDepth - 1) {
        ret = false;
        fromDeeper = true;
        depth--;
        continue;
      }
      const isDefender = (defenderFirst && depth % 2 === 0) || (!defenderFirst && depth % 2 === 1);

      if (moveCur[depth] === -1) {
        const libs = this.libs[this.head[loc]];
        if ((!isDefender && libs <= 1) || (!isDefender && libs >= 3) || (isDefender && libs >= 2)
          || (isDefender && this.koPoint !== PASS_LOC)) {
          ret = !isDefender && libs <= 1;
          fromDeeper = true;
          depth--;
          continue;
        }
        const list = [];
        if (isDefender) {
          this.#findLibertyGainingCaptures(loc, list);
          this.#findLiberties(loc, list);
        } else {
          this.#findLiberties(loc, list);
          const m0 = list[0];
          const m1 = list[1];
          let libs0 = this.#countImmediateLiberties(m0);
          let libs1 = this.#countImmediateLiberties(m1);
          // 雙劫：攻方視為成功
          if (libs0 === 0 && libs1 === 0 && this.#wouldBeKoCapture(m0, o) && this.#wouldBeKoCapture(m1, o)
            && this.libertiesAfterPlay(pla, m0, 3) <= 2 && this.libertiesAfterPlay(pla, m1, 3) <= 2
            && !this.#hasLibertyGainingCaptures(loc)) {
            ret = true;
            fromDeeper = true;
            depth--;
            continue;
          }
          if (!ADJ.includes(m0 - m1)) {
            if (libs0 >= 3 && libs1 >= 3) {
              ret = false;
              fromDeeper = true;
              depth--;
              continue;
            } else if (libs0 >= 3) list.length = 1;
            else if (libs1 >= 3) list.splice(0, 1);
          }
          if (list.length > 1) {
            libs0 += this.#connectionLiberties(m0, pla);
            libs1 += this.#connectionLiberties(m1, pla);
            if (libs1 > libs0) {
              list[0] = m1;
              list[1] = m0;
            }
          }
        }
        moveLists[depth] = list;
        moveCur[depth] = 0;
      } else {
        if (fromDeeper) this.undo(records[depth]);
        if ((isDefender && !ret) || (!isDefender && ret)) {
          fromDeeper = true;
          depth--;
          continue;
        }
        moveCur[depth]++;
      }

      if (moveCur[depth] >= moveLists[depth].length) {
        ret = isDefender;
        fromDeeper = true;
        depth--;
        continue;
      }
      const move = moveLists[depth][moveCur[depth]];
      const p = isDefender ? pla : o;
      if (!this.wouldBeLegal(p, move)) {
        ret = isDefender;
        fromDeeper = false;
        continue;
      }
      records[depth] = this.playRecorded(p, move);
      nodes++;
      depth++;
      moveCur[depth] = -1;
      moveLists[depth] = [];
    }
  }

  /* ---------------- Benson 活棋範圍 ---------------- */

  /**
   * KataGo 的 calculateArea（nonPassAliveStones、safeBigTerritories、unsafeBigTerritories 皆為 true，禁止自殺）：
   * 不必應也活的棋與它圍住的地歸該方，其餘棋子歸棋子的顏色
   */
  calculateArea() {
    const result = new Int8Array(ARRSIZE);
    this.#areaForPla(BLACK, result);
    this.#areaForPla(WHITE, result);
    for (let y = 0; y < SIZE; y++) {
      for (let x = 0; x < SIZE; x++) {
        const loc = locOf(x, y);
        if (result[loc] === EMPTY) result[loc] = this.board[loc];
      }
    }
    return result;
  }

  #areaForPla(pla, result) {
    const o = opp(pla);
    const regionHeadByLoc = new Int16Array(ARRSIZE);
    const nextEmptyOrOpp = new Int16Array(ARRSIZE);
    const bordersDeadPla = new Uint8Array(ARRSIZE);
    const vital = [];
    const regionHeads = [];
    const vitalStart = [];
    const vitalLen = [];
    const internal = [];
    const containsOpp = [];
    const adjacentToPlaHead = (loc, h) => {
      for (const d of ADJ) if (this.board[loc + d] === pla && this.head[loc + d] === h) return true;
      return false;
    };
    const build = (head, tail, loc, r) => {
      if (regionHeadByLoc[loc] !== PASS_LOC) return tail;
      regionHeadByLoc[loc] = head;
      if (this.board[loc] === EMPTY) {
        const start = vitalStart[r];
        let len = 0;
        for (let i = 0; i < vitalLen[r]; i++) {
          if (adjacentToPlaHead(loc, vital[start + i])) vital[start + len++] = vital[start + i];
        }
        vitalLen[r] = len;
      }
      if (internal[r] < 2) {
        let isInternal = true;
        for (const d of ADJ) if (this.board[loc + d] === pla) { isInternal = false; break; }
        if (isInternal) internal[r]++;
      }
      if (this.board[loc] === o) containsOpp[r] = true;
      nextEmptyOrOpp[loc] = tail;
      let nextTail = loc;
      for (const d of ADJ) {
        const a = loc + d;
        if (this.board[a] === EMPTY || this.board[a] === o) nextTail = build(head, nextTail, a, r);
      }
      return nextTail;
    };

    let atLeastOnePla = false;
    for (let y = 0; y < SIZE; y++) {
      for (let x = 0; x < SIZE; x++) {
        const loc = locOf(x, y);
        if (regionHeadByLoc[loc] !== PASS_LOC) continue;
        if (this.board[loc] !== EMPTY) {
          atLeastOnePla ||= this.board[loc] === pla;
          continue;
        }
        const r = regionHeads.length;
        regionHeads.push(loc);
        vitalStart.push(vital.length);
        internal.push(0);
        containsOpp.push(false);
        let len = 0;
        for (const d of ADJ) {
          const a = loc + d;
          if (this.board[a] !== pla) continue;
          const h = this.head[a];
          let present = false;
          for (let j = 0; j < len; j++) if (vital[vitalStart[r] + j] === h) present = true;
          if (!present) vital[vitalStart[r] + len++] = h;
        }
        vitalLen.push(len);
        nextEmptyOrOpp[loc] = build(loc, loc, loc, r);
        vital.length = vitalStart[r] + vitalLen[r];
      }
    }

    const plaHeads = [];
    for (let y = 0; y < SIZE; y++) {
      for (let x = 0; x < SIZE; x++) {
        const loc = locOf(x, y);
        if (this.board[loc] === pla && !plaHeads.includes(this.head[loc])) plaHeads.push(this.head[loc]);
      }
    }
    const killed = new Uint8Array(plaHeads.length);
    const vitalCount = new Int16Array(ARRSIZE);
    for (;;) {
      for (const h of plaHeads) vitalCount[h] = 0;
      for (let r = 0; r < regionHeads.length; r++) {
        if (bordersDeadPla[regionHeads[r]]) continue;
        for (let j = 0; j < vitalLen[r]; j++) vitalCount[vital[vitalStart[r] + j]]++;
      }
      let killedAnything = false;
      for (let i = 0; i < plaHeads.length; i++) {
        if (killed[i] || vitalCount[plaHeads[i]] >= 2) continue;
        killed[i] = 1;
        killedAnything = true;
        let cur = plaHeads[i];
        do {
          for (const d of ADJ) {
            const a = cur + d;
            if (this.board[a] === EMPTY || this.board[a] === o) bordersDeadPla[regionHeadByLoc[a]] = 1;
          }
          cur = this.next[cur];
        } while (cur !== plaHeads[i]);
      }
      if (!killedAnything) break;
    }

    for (let i = 0; i < plaHeads.length; i++) {
      if (killed[i]) continue;
      let cur = plaHeads[i];
      do {
        result[cur] = pla;
        cur = this.next[cur];
      } while (cur !== plaHeads[i]);
    }
    for (let r = 0; r < regionHeads.length; r++) {
      const head = regionHeads[r];
      const alive = atLeastOnePla && !bordersDeadPla[head];
      const mark = alive && (internal[r] <= 1 || !containsOpp[r]);
      if (!mark && !(atLeastOnePla && !containsOpp[r])) continue;
      let cur = head;
      do {
        if (mark || result[cur] === EMPTY) result[cur] = pla;
        cur = nextEmptyOrOpp[cur];
      } while (cur !== head);
    }
  }
}
