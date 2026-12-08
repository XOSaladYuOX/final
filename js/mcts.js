/**
 * mcts.js — 「困難」電腦對手：MCTS（UCT + RAVE）搜尋引擎（由 ai-worker.js 在 Web Worker 中執行）
 *
 * 搜尋流程（每一輪）：
 *  1. 選擇：從樹根往下，每層挑 UCT 與 RAVE 混合分數最高的子節點；
 *     RAVE 權重 β 用 Gelly–Silver 公式 β = ñ / (n + ñ + n·ñ / RAVE_EQUIV)
 *  2. 擴展：節點被走訪足夠次數後，替所有合法手建立子節點，並依先驗知識給予「虛擬勝場」
 *     （提子、救子、叫吃、3×3 棋形加分；第一線、自填眼、自緊氣扣分）
 *  3. 模擬：用 fastboard.js 的啟發式隨機對局下到終局
 *  4. 回傳：更新路徑上每個節點的勝率，並以 AMAF（all moves as first）更新兄弟節點的 RAVE 統計
 * 下一手時沿用對應的子樹（樹重用），不必從頭搜尋。
 */
import { FastBoard, Rng, PASS, BLACK, WHITE, EMPTY, POINTS, PATTERN3, AREA, N, toFast, toRule } from './fastboard.js';

const RAVE_EQUIV = 3000;   // Gelly–Silver 公式中 RAVE 與實際勝率權重相等時的次數
const UCT_C = 0.15;        // UCT 探索常數
const EXPAND_VISITS = 16;   // 節點被走訪幾次後才展開
const PRIOR_EVEN = 10;     // 每個子節點預設 10 場虛擬對局、勝率 50%
const RESIGN_RATE = 0.05;  // 勝率低於 5% 且已下過 20 手時認輸
const DEAD_RATIO = 0.7;    // 超過 70% 的模擬歸對方 → 死子
const DIRS = [-(N + 2), 1, N + 2, -1];
const NB8 = [-(N + 2), -(N + 2) + 1, 1, N + 3, N + 2, N + 1, -1, -(N + 3)];
const STAR_POINTS = ['C3', 'C7', 'G3', 'G7'].map((c) => (9 - Number(c[1])) * N + 'ABCDEFGHJ'.indexOf(c[0]));
const TENGEN = 4 * N + 4;

class Node {
  constructor(move, color) {
    this.move = move;     // 快速棋盤座標，-1 為停一手
    this.color = color;   // 下這手的一方；勝率皆以這一方的角度記錄
    this.children = null;
    this.n = 0;           // 實際走訪次數與勝場
    this.w = 0;
    this.rn = 0;          // RAVE（AMAF）次數與勝場
    this.rw = 0;
    this.pn = 0;          // 先驗知識給的虛擬次數與勝場
    this.pw = 0;
  }

  /** 選擇用的分數：實際勝率與 RAVE 勝率依 β 混合，再加上 UCT 探索項 */
  urgency(logParent) {
    const n = this.n + this.pn;
    let value = (this.w + this.pw) / n;
    if (this.rn > 0) {
      const beta = this.rn / (this.rn + n + (n * this.rn) / RAVE_EQUIV);
      value = (1 - beta) * value + (beta * this.rw) / this.rn;
    }
    return value + UCT_C * Math.sqrt(logParent / n);
  }
}

/** 棋串的氣數（數到 limit 為止） */
function chainLiberties(board, h, limit) {
  const { color, next, mark } = board;
  const stamp = board.nextStamp();
  let libs = 0;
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
  return libs;
}

export class MctsEngine {
  constructor(seed) {
    this.rng = new Rng(seed);
    this.root = null;
    this.rootMoves = [];
    this.board = new FastBoard();
    this.work = new FastBoard();
    this.moves = new Int16Array(512);
    this.amaf = new Uint8Array(AREA);
    this.path = [];
    this.scoreColor = new Uint8Array(AREA); // 計分用的暫存
    this.scoreSeen = new Uint8Array(AREA);
    this.scoreStack = new Int16Array(AREA);
  }

  /** 設定要搜尋的局面；若和上次的樹根接得上就沿用子樹 */
  setPosition(moves, komi) {
    const { board, seen } = FastBoard.fromMoves(moves);
    this.board = board;
    this.seen = seen;
    this.komi = komi;
    this.moveNumber = moves.length;
    this.opponentPassed = moves.length > 0 && moves[moves.length - 1] === PASS;
    let node = null;
    const prev = this.rootMoves;
    if (this.root && this.komi === this.rootKomi && moves.length >= prev.length && prev.every((m, i) => m === moves[i])) {
      node = this.root;
      for (let i = prev.length; i < moves.length && node; i++) {
        const p = toFast(moves[i]);
        node = node.children?.find((ch) => ch.move === p) ?? null;
      }
    }
    this.reused = node ? node.n : 0;
    this.root = node ?? new Node(board.last, 3 - board.toPlay);
    this.rootMoves = moves.slice();
    this.rootKomi = komi;
    this.ownCount = new Float64Array(N * N * 2); // [點][黑/白] 在模擬終局的歸屬次數
    this.ownTotal = 0;
    // 樹根各子節點在模擬終局的目數總和與次數（下這手一方的角度），索引為落點，停一手放在最後
    this.rootScore = new Float64Array(AREA + 1);
    this.rootScoreN = new Float64Array(AREA + 1);
  }

  /** 展開節點：建立所有合法手（加上停一手）並給予先驗 */
  #expand(node, board, depth) {
    const c = board.toPlay;
    const enemy = 3 - c;
    const { color, chain } = board;
    const children = [];
    const last = board.last;
    for (const p of POINTS) {
      if (color[p] !== EMPTY || !board.isLegal(p, c)) continue;
      let captures = 0;
      let saves = false;
      let ataris = 0;
      for (let k = 0; k < 4; k++) {
        const q = p + DIRS[k];
        if (color[q] === enemy) {
          const h = chain[q];
          if (board.inAtari(h)) captures += board.size[h];
          else if (chainLiberties(board, h, 3) === 2) ataris++;
        } else if (color[q] === c && board.inAtari(chain[q])) {
          saves = true;
        }
      }
      // 全局同形：只有提子的手可能讓盤面重複（樹根則全部檢查）
      if ((captures || depth === 0) && this.seen.has(board.hashAfter(p, c))) continue;
      const child = new Node(p, c);
      let pn = PRIOR_EVEN;
      let pw = PRIOR_EVEN / 2;
      const eye = board.isEye(p, c);
      const libs = board.libertiesAfter(p, c, 3);
      if (eye) {
        pn += 40; // 自填眼：大量虛擬敗場
      } else {
        if (captures) {
          pn += 10 + 4 * captures;
          pw += 10 + 4 * captures;
        }
        if (saves && libs >= 2) {
          pn += libs >= 3 ? 15 : 6;
          pw += libs >= 3 ? 15 : 6;
        }
        if (ataris && libs >= 2) {
          pn += 6;
          pw += 6;
        }
        if (libs < 2 && !captures) pn += 15; // 自緊氣
        if (PATTERN3[board.pattern3(p)]) {
          pn += 8;
          pw += 8;
        }
        if (FastBoard.onEdge(p) && !captures && !saves) pn += 8; // 第一線
        if (last >= 0 && NB8.some((d) => last + d === p)) {
          pn += 4;
          pw += 4;
        }
      }
      child.pn = pn;
      child.pw = pw;
      children.push(child);
    }
    const pass = new Node(PASS, c);
    pass.pn = PRIOR_EVEN;
    pass.pw = children.length > 4 ? 0 : PRIOR_EVEN / 2;
    children.push(pass);
    node.children = children;
  }

  /** 執行一輪 MCTS */
  iterate() {
    const board = this.work;
    board.copyFrom(this.board);
    const path = this.path;
    path.length = 0;
    let node = this.root;
    path.push(node);
    let depth = 0;
    const moves = this.moves;
    const root = this.root;
    while (board.passes < 2) {
      if (!node.children) {
        if (node.n < EXPAND_VISITS && node !== root) break;
        this.#expand(node, board, depth);
      }
      const logN = Math.log(node.n + 1);
      let best = null;
      let bestValue = -Infinity;
      const forcePass = node === root && this.moveNumber >= 20;
      for (const ch of node.children) {
        // 中盤以後讓「停一手」至少分到 5% 的模擬，才能可靠比較停一手的勝率
        if (forcePass && ch.move === PASS && ch.n < node.n * 0.05) {
          best = ch;
          break;
        }
        const v = ch.urgency(logN);
        if (v > bestValue) {
          bestValue = v;
          best = ch;
        }
      }
      moves[depth++] = best.move;
      board.play(best.move);
      node = best;
      path.push(node);
    }
    // 樹中雙方連續停一手 → 對局結束，用實際計分方式（依歸屬移除死子後數子）評估；
    // 否則以隨機對局下到終局再數子
    let end = depth;
    let score;
    if (board.passes >= 2) {
      score = this.#terminalScore(board);
    } else {
      end = board.playout(this.rng, moves, depth);
      score = board.score(null) - this.komi;
      const own = this.ownCount;
      for (let i = 0; i < POINTS.length; i++) {
        const p = POINTS[i];
        let c = board.color[p];
        if (c === EMPTY) {
          let b = 0;
          let w = 0;
          for (let k = 0; k < 4; k++) {
            const cn = board.color[p + DIRS[k]];
            if (cn === BLACK) b = 1;
            else if (cn === WHITE) w = 1;
          }
          c = b && !w ? BLACK : w && !b ? WHITE : EMPTY;
        }
        if (c) own[i * 2 + c - 1]++;
      }
      this.ownTotal++;
    }
    // 貼 7 目可能和棋：和棋對雙方都不算勝，讓電腦力求贏棋
    const winner = score > 0 ? BLACK : score < 0 ? WHITE : EMPTY;
    this.#backup(path, moves, end, winner, score);
  }

  /** 回傳：更新勝率，並以 AMAF 更新每層兄弟節點的 RAVE 統計 */
  #backup(path, moves, end, winner, score) {
    const amaf = this.amaf;
    amaf.fill(0);
    const first = this.root.color === BLACK ? WHITE : BLACK; // 樹根之後第一手的顏色
    const colorAt = (i) => ((i & 1) === 0 ? first : 3 - first);
    const depth = path.length - 1;
    for (let i = end - 1; i >= depth; i--) if (moves[i] >= 0) amaf[moves[i]] = colorAt(i);
    for (let d = depth; d >= 0; d--) {
      if (d < depth && moves[d] >= 0) amaf[moves[d]] = colorAt(d);
      const node = path[d];
      node.n++;
      if (node.color === winner) node.w++;
      if (d === 1) {
        const k = node.move < 0 ? AREA : node.move;
        this.rootScore[k] += node.color === BLACK ? score : -score;
        this.rootScoreN[k]++;
      }
      const children = node.children;
      if (!children) continue;
      for (let k = 0; k < children.length; k++) {
        const ch = children[k];
        if (ch.move >= 0 && amaf[ch.move] === ch.color) {
          ch.rn++;
          if (ch.color === winner) ch.rw++;
        }
      }
    }
  }

  /** 樹根子節點依走訪次數排序 */
  ranked() {
    return (this.root.children ?? []).filter((c) => c.n > 0).sort((a, b) => b.n - a.n);
  }

  /** 每點歸屬：+1 必屬黑、-1 必屬白（規則引擎座標） */
  ownership() {
    const own = new Float32Array(N * N);
    const t = Math.max(1, this.ownTotal);
    for (let i = 0; i < own.length; i++) own[i] = (this.ownCount[i * 2] - this.ownCount[i * 2 + 1]) / t;
    return own;
  }

  /** 依歸屬找出死子：整串棋平均超過 70% 的模擬歸對方 */
  deadStones() {
    const { color, chain } = this.board;
    const t = Math.max(1, this.ownTotal);
    const dead = [];
    const sums = new Map();
    POINTS.forEach((p, i) => {
      const c = color[p];
      if (c !== BLACK && c !== WHITE) return;
      const h = chain[p];
      const s = sums.get(h) ?? { c, stones: [], other: 0 };
      s.stones.push(i);
      s.other += this.ownCount[i * 2 + (c === BLACK ? 1 : 0)] / t;
      sums.set(h, s);
    });
    for (const s of sums.values()) if (s.other / s.stones.length > DEAD_RATIO) dead.push(...s.stones);
    return dead;
  }

  /** 依死子計算目前盤面的分數（黑減白、含貼目） */
  scoreWithDead(dead) {
    const col = this.scoreColor;
    col.set(this.board.color);
    for (const i of dead) col[toFast(i)] = EMPTY;
    return this.#areaScore(col) - this.komi;
  }

  /** 樹中終局：超過 DEAD_RATIO 的模擬歸對方的棋子當死子移除，再數子 */
  #terminalScore(board) {
    const col = this.scoreColor;
    col.set(board.color);
    const t = this.ownTotal;
    if (t > 0) {
      for (let i = 0; i < POINTS.length; i++) {
        const p = POINTS[i];
        const c = col[p];
        if (c !== BLACK && c !== WHITE) continue;
        if (this.ownCount[i * 2 + (c === BLACK ? 1 : 0)] > DEAD_RATIO * t) col[p] = EMPTY;
      }
    }
    return this.#areaScore(col) - this.komi;
  }

  /** 數子法（黑減白、不含貼目）：只被一種顏色包圍的空地才算地，與規則引擎的計分一致 */
  #areaScore(col) {
    const seen = this.scoreSeen;
    const stack = this.scoreStack;
    seen.fill(0);
    let diff = 0;
    for (let i = 0; i < POINTS.length; i++) {
      const p = POINTS[i];
      const c = col[p];
      if (c === BLACK) diff++;
      else if (c === WHITE) diff--;
      else if (!seen[p]) {
        let top = 0;
        let size = 0;
        let touch = 0;
        stack[top++] = p;
        seen[p] = 1;
        while (top > 0) {
          const q = stack[--top];
          size++;
          for (let k = 0; k < 4; k++) {
            const r = q + DIRS[k];
            const cr = col[r];
            if (cr === EMPTY) {
              if (!seen[r]) {
                seen[r] = 1;
                stack[top++] = r;
              }
            } else if (cr !== 3) touch |= cr;
          }
        }
        if (touch === BLACK) diff += size;
        else if (touch === WHITE) diff -= size;
      }
    }
    return diff;
  }

  /** 開局：第一手直接下天元，天元被佔就下星位 */
  openingMove(moves) {
    const own = this.board.toPlay;
    const stones = POINTS.reduce((n, p) => n + (this.board.color[p] === own ? 1 : 0), 0);
    if (stones > 0 || moves.length > 2) return null;
    if (this.board.color[toFast(TENGEN)] === EMPTY) return TENGEN;
    const free = STAR_POINTS.filter((i) => this.board.color[toFast(i)] === EMPTY);
    return free[this.rng.int(free.length)];
  }

  /**
   * 思考結束後決定要下哪一手：
   * 認輸（勝率 < 5% 且已下 20 手）、停一手（對方停一手而自己已贏，或停一手不比任何一手差）、
   * 否則下走訪次數最多的一手。
   */
  decide() {
    const ranked = this.ranked();
    const me = this.board.toPlay;
    const moves = ranked.filter((c) => c.move !== PASS);
    const best = moves[0];
    const pass = ranked.find((c) => c.move === PASS);
    const rate = (c) => c.w / c.n;
    const slot = (c) => (c.move < 0 ? AREA : c.move);
    const meanScore = (c) => this.rootScore[slot(c)] / Math.max(1, this.rootScoreN[slot(c)]);
    const dead = this.deadStones();
    const lead = this.scoreWithDead(dead) * (me === BLACK ? 1 : -1);
    const info = { winrate: best ? rate(best) : pass ? rate(pass) : 0.5, dead };
    if (!best) return { move: PASS, reason: 'no-moves', ...info };
    if (this.opponentPassed && lead > 0) return { move: PASS, reason: 'opponent-passed', ...info };
    if (rate(best) < RESIGN_RATE && this.moveNumber >= 20) return { move: 'resign', ...info };
    if (pass && this.rootScoreN[AREA] >= 30 && rate(pass) >= rate(best) - 0.005 && meanScore(pass) >= meanScore(best) - 0.5) {
      return { move: PASS, reason: 'no-value', ...info };
    }
    return { move: toRule(best.move), ...info };
  }

  /**
   * 進度摘要：前 3 個候選點（走訪次數、佔比、勝率）、勝率、模擬次數。
   * playouts 是樹根累計的模擬次數（含沿用的子樹），searched 是這一手新做的模擬次數
   */
  summary() {
    const total = Math.max(1, this.root.n);
    const top = this.ranked().filter((c) => c.move !== PASS).slice(0, 3)
      .map((c) => ({ move: toRule(c.move), visits: c.n, share: c.n / total, winrate: c.w / c.n }));
    return { playouts: this.root.n, searched: this.root.n - this.reused, top, winrate: top[0]?.winrate ?? 0.5 };
  }

  /** 終局用：從局面隨機模擬多次，估計每點歸屬與死子 */
  estimateOwnership(moves, komi, playouts = 4000) {
    this.setPosition(moves, komi);
    this.root = new Node(this.board.last, 3 - this.board.toPlay);
    const b = this.work;
    for (let i = 0; i < playouts; i++) {
      b.copyFrom(this.board);
      b.toPlay = i & 1 ? BLACK : WHITE; // 雙方輪流先手，減少偏差
      b.ko = -1;
      b.passes = 0; // 對局已因雙方停一手結束時，仍要繼續模擬收完
      b.playout(this.rng, this.moves, 0);
      for (let k = 0; k < POINTS.length; k++) {
        const p = POINTS[k];
        let c = b.color[p];
        if (c === EMPTY) {
          let bl = 0;
          let wh = 0;
          for (const d of DIRS) {
            if (b.color[p + d] === BLACK) bl = 1;
            else if (b.color[p + d] === WHITE) wh = 1;
          }
          c = bl && !wh ? BLACK : wh && !bl ? WHITE : EMPTY;
        }
        if (c) this.ownCount[k * 2 + c - 1]++;
      }
      this.ownTotal++;
    }
    return { ownership: this.ownership(), dead: this.deadStones() };
  }
}
