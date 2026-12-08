/**
 * puct.js — 「變態」電腦對手的搜尋：AlphaZero 式 PUCT 蒙地卡羅樹搜尋
 *
 * 不跑隨機模擬：神經網路的 policy 當作每個子節點的先驗機率，value／score lead 當作評估值。
 *  - 選擇：Q + c·P·√N / (1+n)，c 隨總訪問數緩慢增加（同 KataGo 的 cpuct 公式）；
 *    沒走過的子節點用 FPU（父節點的值減去一點），避免把時間花在先驗很低的點
 *  - 效用 = 勝率換算成 [-1, 1]，再加上一小項領先目數（贏定時也會下得厚實，不會亂下）
 *  - 批次：用 virtual loss 一次挑出多個葉節點，一起送進神經網路
 *  - 根節點用 8 種對稱的平均評估（policy 更穩定），其他節點隨機挑一種對稱
 *  - 樹重用：下一手時，沿著實際下的棋往下找，延用對應的子樹
 *  - 雙方連續停一手的節點是終局：依 ownership 判定死子後數子（和實際終局的計分方式相同）。
 *    注意：剛好停一手、輪到死子的主人下時，網路會以「盤上的子都算活」來預測 ownership，
 *    所以判定一律用「停一手之前」的盤面（結尾的停一手全部去掉）
 */
import { NnState, AREA, PASS_POS } from './nn-features.js';
import { BLACK, WHITE, EMPTY, PASS_LOC, posToLoc } from './kata-board.js';
import { Board, scoreArea } from './rules.js';

const CPUCT = 1.0;
const CPUCT_LOG = 0.45;
const CPUCT_BASE = 500;
const FPU_REDUCTION = 0.2;
const ROOT_FPU_REDUCTION = 0.1;
const SCORE_UTILITY = 0.15;   // 領先目數佔效用的比重
const SCORE_SCALE = 6;        // 領先目數的換算尺度（atan）
const DEAD_THRESHOLD = 0.6;   // ownership 絕對值超過這個值才算確定歸屬
const ALL_SYMMETRIES = [0, 1, 2, 3, 4, 5, 6, 7];

/** 輪到下的一方的效用：勝率 [-1, 1] 加上一小項領先目數 */
function utility(winrate, lead) {
  return 2 * winrate - 1 + SCORE_UTILITY * (2 / Math.PI) * Math.atan(lead / SCORE_SCALE);
}

/** 去掉結尾連續的停一手 */
function withoutTrailingPasses(moves) {
  let k = moves.length;
  while (k > 0 && moves[k - 1] < 0) k--;
  return moves.slice(0, k);
}

/** 神經網路的 ownership（輪到下的一方的視角）換成黑方視角 */
function blackOwnership(ownership, pla) {
  return pla === BLACK ? ownership : ownership.map((o) => -o);
}

/** 依 ownership（+1 必屬黑）找出死子：整串棋的平均歸屬確定（> 0.6）屬於對方 */
export function deadStones(cells, ownBlack) {
  const seen = new Uint8Array(AREA);
  const dead = [];
  for (let p = 0; p < AREA; p++) {
    const color = cells[p];
    if (color === EMPTY || seen[p]) continue;
    const chain = [p];
    seen[p] = 1;
    let sum = 0;
    for (let i = 0; i < chain.length; i++) {
      const q = chain[i];
      sum += ownBlack[q];
      const x = q % 9;
      for (const n of [q - 9, q + 9, x > 0 ? q - 1 : -1, x < 8 ? q + 1 : -1]) {
        if (n >= 0 && n < AREA && !seen[n] && cells[n] === color) {
          seen[n] = 1;
          chain.push(n);
        }
      }
    }
    const avg = sum / chain.length;
    if ((color === BLACK && avg < -DEAD_THRESHOLD) || (color === WHITE && avg > DEAD_THRESHOLD)) dead.push(...chain);
  }
  return dead;
}

/** 依 ownership 判定死子後數子（與遊戲的計分完全相同）：輪到下的一方領先幾目 */
export function areaLead(state, ownBlack) {
  const cells = boardCells(state.board);
  const board = new Board(9);
  board.cells.set(cells);
  const s = scoreArea(board, deadStones(cells, ownBlack), state.komi);
  const blackLead = s.black.total - s.white.total;
  return state.pla === BLACK ? blackLead : -blackLead;
}

/** KataBoard → 81 格的顏色陣列（索引 y*9+x，與規則引擎相同） */
export function boardCells(board) {
  const cells = new Uint8Array(AREA);
  for (let p = 0; p < AREA; p++) cells[p] = board.board[posToLoc(p)];
  return cells;
}

class Node {
  constructor(parent, move, prior) {
    this.parent = parent;
    this.move = move;        // 0..80 為落子位置，81 為停一手
    this.prior = prior;
    this.state = null;       // 第一次走到時才建立
    this.children = null;    // 展開後依先驗由高到低排序
    this.eval = null;        // 神經網路評估（輪到下的一方的視角）
    this.terminal = null;    // 終局節點的數子結果
    this.judge = null;       // 根節點在對手停一手後：去掉停一手的盤面的 ownership（黑方視角）
    this.n = 0;
    this.virtual = 0;
    this.pending = false;    // 已排進這一批的神經網路評估
    this.symmetric = false;  // 是否已用 8 種對稱評估（只有根節點需要）
    // 以下累計值都是「下這一手的人」的視角
    this.sumU = 0;
    this.sumW = 0;
    this.sumL = 0;
  }

  /** 對下這一手的人而言的平均效用 */
  get q() {
    return this.sumU / this.n;
  }
}

export class PuctSearch {
  /**
   * @param {(requests:{state:NnState, syms:number[]}[]) => Promise<{policy:Float32Array, winrate:number, lead:number, ownership:Float32Array}[]>} evaluate
   *   批次評估：每個盤面可以指定多種對稱，回傳平均後的結果（輪到下的一方的視角）
   */
  constructor(evaluate) {
    this.evaluate = evaluate;
    this.root = null;
    this.rootMoves = [];
    this.komi = 7;
  }

  /** 設定目前的盤面（moves 為規則引擎座標，-1 為停一手）；能延用上一棵樹就延用 */
  setPosition(moves, komi) {
    let node = null;
    const prefix = this.rootMoves;
    if (this.root && komi === this.komi && moves.length >= prefix.length && prefix.every((m, i) => m === moves[i])) {
      node = this.root;
      for (let i = prefix.length; i < moves.length && node; i++) {
        const target = moves[i] < 0 ? PASS_POS : moves[i];
        node = node.children?.find((c) => c.move === target && c.state) ?? null;
      }
    }
    if (node) {
      node.parent = null;
      this.root = node;
    } else {
      this.root = new Node(null, -1, 1);
      this.root.state = NnState.fromMoves(moves, komi);
    }
    this.rootMoves = moves.slice();
    this.komi = komi;
  }

  /**
   * 根節點：用 8 種對稱的平均評估，並以它重新設定子節點的先驗（延用的子樹保留統計）。
   * 對手剛停一手時，另外評估去掉停一手的盤面，作為判定死子的依據
   */
  async prepareRoot() {
    const root = this.root;
    if (root.state.isOver) return;
    const requests = [];
    if (!root.symmetric) requests.push({ state: root.state, syms: ALL_SYMMETRIES });
    const judged = root.state.passes > 0 && !root.judge
      ? NnState.fromMoves(withoutTrailingPasses(this.rootMoves), this.komi) : null;
    if (judged) requests.push({ state: judged, syms: ALL_SYMMETRIES });
    if (!requests.length) return;
    const results = await this.evaluate(requests);
    if (root !== this.root) return;
    if (judged) root.judge = blackOwnership(results.pop().ownership, judged.pla);
    if (root.symmetric) return;
    const [result] = results;
    root.symmetric = true;
    const first = !root.eval;
    root.eval = result;
    if (first) {
      this.#expand(root);
      this.#backup([root], result.winrate, result.lead);
    } else {
      for (const c of root.children) c.prior = result.policy[c.move];
      root.children.sort((a, b) => b.prior - a.prior);
    }
  }

  /** 判定死子用的 ownership（黑方視角）：往上找到沒有停一手的盤面，用它的評估 */
  #judgement(node) {
    let a = node;
    while (a.state.passes > 0 && a.parent) a = a.parent;
    return a.state.passes > 0 ? a.judge : blackOwnership(a.eval.ownership, a.state.pla);
  }

  #expand(node) {
    const { policy } = node.eval;
    const legal = node.state.legalMask();
    const children = [];
    for (let m = 0; m <= PASS_POS; m++) if (legal[m]) children.push(new Node(node, m, policy[m]));
    children.sort((a, b) => b.prior - a.prior);
    node.children = children;
  }

  /** 由葉節點往上更新：winrate、lead 為葉節點輪到下的一方的視角 */
  #backup(path, winrate, lead) {
    let u = utility(winrate, lead);
    let w = winrate;
    let l = lead;
    for (let i = path.length - 1; i >= 0; i--) {
      // 這個節點「下這一手的人」是葉節點輪到下的一方的對手（隔一層換一次）
      u = -u;
      w = 1 - w;
      l = -l;
      const node = path[i];
      node.n++;
      node.sumU += u;
      node.sumW += w;
      node.sumL += l;
    }
  }

  /** PUCT 選擇子節點（含 virtual loss：進行中的評估先當作輸棋） */
  #select(node) {
    let visited = 0;
    let visitedPolicy = 0;
    for (const c of node.children) {
      const n = c.n + c.virtual;
      visited += n;
      if (n > 0) visitedPolicy += c.prior;
    }
    const parentQ = node.n > 0 ? -node.q : 0;
    const reduction = node === this.root ? ROOT_FPU_REDUCTION : FPU_REDUCTION;
    const fpu = parentQ - reduction * Math.sqrt(visitedPolicy);
    const c = CPUCT + CPUCT_LOG * Math.log((visited + CPUCT_BASE) / CPUCT_BASE);
    const explore = c * Math.sqrt(visited + 0.01);
    let best = null;
    let bestScore = -Infinity;
    for (const child of node.children) {
      const n = child.n + child.virtual;
      const q = n > 0 ? (child.sumU - child.virtual) / n : fpu;
      const score = q + explore * child.prior / (1 + n);
      if (score > bestScore) {
        bestScore = score;
        best = child;
      }
    }
    return best;
  }

  /** 從根走到葉節點；回傳路徑（終局或已排隊的葉節點也會回傳，由呼叫端處理） */
  #descend() {
    const path = [this.root];
    let node = this.root;
    while (node.children && !node.terminal) {
      const child = this.#select(node);
      if (!child) break;
      if (!child.state) {
        child.state = node.state.play(child.move === PASS_POS ? PASS_LOC : posToLoc(child.move));
        if (child.state.isOver) {
          const lead = areaLead(child.state, this.#judgement(node));
          child.terminal = { winrate: lead > 0 ? 1 : lead < 0 ? 0 : 0.5, lead };
        }
      }
      child.virtual++;
      path.push(child);
      node = child;
    }
    return path;
  }

  #releaseVirtual(path) {
    for (let i = 1; i < path.length; i++) path[i].virtual--;
  }

  /**
   * 搜尋到時間用完、訪問數達到上限，或最佳手已不可能被超越為止
   * @param {{deadline:number, maxVisits:number, batchSize:number, isStopped:()=>boolean, onBatch?:()=>void}} options
   */
  async run({ deadline, maxVisits, batchSize, isStopped, onBatch }) {
    const root = this.root;
    if (root.state.isOver) return;
    await this.prepareRoot();
    const started = performance.now();
    const startVisits = root.n;
    while (root === this.root && !isStopped()) {
      const now = performance.now();
      const done = root.n - startVisits;
      if (now >= deadline || done >= maxVisits) break;
      // 提早結束：剩下的時間（依目前速度估計）不夠讓第二名追上第一名
      if (done >= 16) {
        const rate = done / (now - started);
        const remaining = Math.min(maxVisits - done, rate * (deadline - now));
        const [a, b] = this.#topTwo();
        if (a && a.n - (b ? b.n : 0) > remaining) break;
      }
      await this.#iterate(batchSize);
      onBatch?.();
    }
  }

  #topTwo() {
    let a = null;
    let b = null;
    for (const c of this.root.children ?? []) {
      if (!a || c.n > a.n) {
        b = a;
        a = c;
      } else if (!b || c.n > b.n) b = c;
    }
    return [a, b];
  }

  /** 一批：挑出最多 batchSize 個葉節點一起評估 */
  async #iterate(batchSize) {
    const leaves = [];
    let collisions = 0;
    while (leaves.length < batchSize && collisions < batchSize) {
      const path = this.#descend();
      const leaf = path[path.length - 1];
      if (leaf.terminal) {
        this.#releaseVirtual(path);
        this.#backup(path, leaf.terminal.winrate, leaf.terminal.lead);
        continue;
      }
      if (leaf.pending || leaf.eval) {
        // 和這一批已選的葉節點撞在一起：撤銷 virtual loss，少評估幾個就好
        this.#releaseVirtual(path);
        collisions++;
        continue;
      }
      leaf.pending = true;
      leaves.push(path);
    }
    if (!leaves.length) return;
    const results = await this.evaluate(leaves.map((path) => ({
      state: path[path.length - 1].state,
      syms: [(Math.random() * 8) | 0],
    })));
    leaves.forEach((path, i) => {
      const leaf = path[path.length - 1];
      leaf.pending = false;
      leaf.eval = results[i];
      this.#expand(leaf);
      this.#releaseVirtual(path);
      this.#backup(path, results[i].winrate, results[i].lead);
    });
  }

  /** 根節點的整體評估（輪到下的一方的視角）與候選手 */
  summary(count = 3) {
    const root = this.root;
    const n = Math.max(1, root.n);
    const visits = (root.children ?? []).reduce((s, c) => s + c.n, 0);
    const ownership = root.eval ? this.#judgement(root) : new Float32Array(AREA);
    const ranked = (root.children ?? []).slice().sort((a, b) => b.n - a.n || b.prior - a.prior);
    return {
      visits,
      winrate: root.n ? 1 - root.sumW / n : 0.5,
      lead: root.n ? -root.sumL / n : 0,
      ownership,  // +1 必屬黑、-1 必屬白
      top: ranked.slice(0, count).map((c) => ({
        move: c.move === PASS_POS ? -1 : c.move,
        prior: c.prior,
        share: visits ? c.n / visits : c.prior,
        winrate: c.n ? c.sumW / c.n : null,
      })),
    };
  }

  /**
   * 決定這一手（-1 為停一手）：訪問數最多的子節點；完全沒有搜尋時用 policy 最高的點。
   * 停一手的條件：對手停一手後自己依 ownership 數子已經贏了，或 policy／搜尋最高的是停一手；
   * 但數子沒有贏時一律不停（改下最好的非停一手），避免停一手就輸掉
   */
  decide() {
    const root = this.root;
    const children = root.children ?? [];
    const most = (list) => list.reduce((a, c) => (!a || c.n > a.n || (c.n === a.n && c.prior > a.prior) ? c : a), null);
    const best = most(children);
    let move = best ? best.move : PASS_POS;
    let reason = 'search';
    if (!root.eval) return { move: -1, reason, ownershipLead: 0 };
    const lead = areaLead(root.state, this.#judgement(root));
    if (root.state.passes > 0 && lead > 0) {
      move = PASS_POS;
      reason = 'opponent-passed-winning';
    } else if (children[0]?.move === PASS_POS) {
      move = PASS_POS;
      reason = 'policy-pass';
    }
    if (move === PASS_POS && lead <= 0) {
      const alt = most(children.filter((c) => c.move !== PASS_POS));
      if (alt) {
        move = alt.move;
        reason = 'avoid-losing-pass';
      }
    }
    return { move: move === PASS_POS ? -1 : move, reason, ownershipLead: lead };
  }
}
