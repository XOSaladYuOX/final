/**
 * nn-worker.js — 「變態」電腦對手的 Web Worker：KataGo 神經網路推論（onnxruntime-web）＋ PUCT 搜尋
 *
 * 主執行緒只負責畫面；模型下載、推論與搜尋都在這裡進行。
 *  - 模型：models/kata9x9-b18c384nbt.onnx，用 Cache API 快取，第二次開啟不必重新下載
 *  - 後端：優先 WebGPU；不支援（或只有軟體模擬的 GPU、速度太慢）時改用 WASM（多執行緒＋SIMD）。
 *    多執行緒需要 cross-origin isolation（由根目錄的 coi-serviceworker.js 提供），沒有時用單執行緒
 *  - 推論一律排隊執行，同一時間只有一批在跑
 *
 * 訊息：
 *  主執行緒 → { type: 'init', id, backend }               載入模型（backend：auto / webgpu / wasm）
 *           → { type: 'think', id, moves, komi, timeMs }  思考下一手
 *           → { type: 'stop', id }                        取消
 *           → { type: 'ownership', id, moves, komi }      終局：依 ownership 判定死子
 *           → { type: 'evaluate', id, positions }         單純推論（tests/nn-test.html 比對參考值用）
 *  Worker   → { type: 'progress', id, ... }               下載進度／思考進度
 *           → { type: 'result' | 'error', id, ... }
 */
import * as ort from '../vendor/onnxruntime-web/ort.webgpu.min.mjs';
import { NnState, rawFeatures, writeSymmetric, decodeOutput, NUM_BIN, NUM_GLOBAL, AREA } from './nn-features.js';
import { PuctSearch, boardCells } from './puct.js';
import { Board, scoreArea, BLACK, WHITE, EMPTY } from './rules.js';

const MODEL_URL = new URL('../models/kata9x9-b18c384nbt.onnx', import.meta.url).href;
const MODEL_BYTES = 29650096;             // 無法從標頭得知檔案大小時用來顯示進度
const CACHE_PREFIX = 'go9-1142927-model';
const CACHE_NAME = `${CACHE_PREFIX}-v1`;  // 換模型時改版本號，舊的快取會被刪除
const BATCH = { webgpu: 16, wasm: 8 };    // 每批推論的盤面數
const MAX_VISITS = { webgpu: 800, wasm: 400 };
const DEAD_THRESHOLD = 0.6;               // ownership 絕對值超過這個值才算確定歸屬
const PROGRESS_MS = 150;

let loading = null;   // 載入模型的 Promise（只載入一次）
let session = null;
let backend = null;
let queue = Promise.resolve();
let job = null;       // 進行中的思考
const stats = { evals: 0, ms: 0 };
const search = new PuctSearch(evaluate);

const post = (message) => self.postMessage(message);

/* ---------------- 模型下載與快取 ---------------- */

async function openCache() {
  try {
    const names = await caches.keys();
    await Promise.all(names.filter((n) => n.startsWith(CACHE_PREFIX) && n !== CACHE_NAME).map((n) => caches.delete(n)));
    return await caches.open(CACHE_NAME);
  } catch {
    return null; // 不支援 Cache API（例如部分無痕模式）：每次都重新下載
  }
}

/** 下載模型並回報進度（MB）；有快取時直接讀快取 */
async function fetchModel(cache, onProgress) {
  let response = cache ? await cache.match(MODEL_URL) : null;
  const cached = Boolean(response);
  if (!response) {
    response = await fetch(MODEL_URL);
    if (!response.ok) throw new Error(`模型下載失敗（HTTP ${response.status}）`);
  }
  // 伺服器有壓縮傳輸時 Content-Length 是壓縮後的大小，改用已知的檔案大小顯示進度
  const compressed = Boolean(response.headers.get('content-encoding'));
  const total = (!compressed && Number(response.headers.get('content-length'))) || MODEL_BYTES;
  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;
  let lastReport = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    const now = performance.now();
    if (now - lastReport > 100) {
      lastReport = now;
      onProgress(loaded, Math.max(total, loaded), cached);
    }
  }
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    bytes.set(c, offset);
    offset += c.length;
  }
  onProgress(loaded, loaded, cached);
  return { bytes, cached };
}

/* ---------------- 推論後端 ---------------- */

/** 有沒有真正的 GPU（軟體模擬的 SwiftShader 比 WASM 慢上百倍，不使用） */
async function hardwareGpu() {
  if (!navigator.gpu) return false;
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return false;
    const info = adapter.info ?? {};
    if (adapter.isFallbackAdapter || info.isFallbackAdapter) return false;
    return !/swiftshader/i.test(`${info.vendor} ${info.architecture} ${info.description}`);
  } catch {
    return false;
  }
}

/** 用空棋盤跑一批，回傳毫秒數（第一次執行含初始化，所以呼叫端會跑兩次） */
async function timeBatch(s, rows) {
  const state = new NnState(7);
  const features = rawFeatures(state);
  const bin = new Float32Array(rows * NUM_BIN * AREA);
  const glob = new Float32Array(rows * NUM_GLOBAL);
  for (let i = 0; i < rows; i++) writeSymmetric(features, i % 8, bin, glob, i);
  const start = performance.now();
  await s.run(feeds(s, bin, glob, rows));
  return performance.now() - start;
}

function feeds(s, bin, glob, rows) {
  return {
    [s.inputNames[0]]: new ort.Tensor('float32', bin, [rows, NUM_BIN, 9, 9]),
    [s.inputNames[1]]: new ort.Tensor('float32', glob, [rows, NUM_GLOBAL]),
  };
}

async function createSession(bytes, ep) {
  const s = await ort.InferenceSession.create(bytes, { executionProviders: [ep], graphOptimizationLevel: 'all' });
  await timeBatch(s, BATCH[ep]);
  const ms = await timeBatch(s, BATCH[ep]);
  return { s, rate: BATCH[ep] / (ms / 1000) };
}

async function load(id, prefer) {
  const start = performance.now();
  const cache = await openCache();
  const report = (phase) => (loaded, total, cached) => post({ type: 'progress', id, phase, loaded, total, cached });
  let { bytes, cached } = await fetchModel(cache, report('download'));
  ort.env.wasm.wasmPaths = new URL('../vendor/onnxruntime-web/', import.meta.url).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4) - 1)) : 1;
  post({ type: 'progress', id, phase: 'init' });

  let created = null;
  if (prefer !== 'wasm' && (prefer === 'webgpu' || await hardwareGpu())) {
    try {
      created = await createSession(bytes, 'webgpu');
      backend = 'webgpu';
      // 自動選擇時，太慢的 GPU（例如很舊的內顯）不如 WASM
      if (prefer === 'auto' && created.rate < 8) {
        await created.s.release();
        created = null;
      }
    } catch (error) {
      console.warn('WebGPU 無法使用，改用 WASM：', error);
      created = null;
    }
  }
  if (!created) {
    try {
      created = await createSession(bytes, 'wasm');
    } catch (error) {
      if (!cached) throw error;
      // 快取的檔案可能不完整：刪掉快取重新下載一次
      await cache.delete(MODEL_URL);
      ({ bytes, cached } = await fetchModel(null, report('download')));
      created = await createSession(bytes, 'wasm');
    }
    backend = 'wasm';
  }
  if (cache && !cached) {
    await cache.put(MODEL_URL, new Response(bytes, { headers: { 'Content-Type': 'application/octet-stream' } }))
      .catch(() => { /* 空間不足等情況：下次重新下載 */ });
  }
  session = created.s;
  return {
    backend,
    threads: backend === 'wasm' ? ort.env.wasm.numThreads : 0,
    evalsPerSec: created.rate,
    loadMs: performance.now() - start,
    cached,
    modelMB: bytes.length / 1048576,
  };
}

/* ---------------- 批次推論 ---------------- */

/** 推論一批盤面，每個盤面可指定多種對稱，回傳平均後的結果；所有推論排隊依序執行 */
function evaluate(requests) {
  const run = queue.then(() => runBatch(requests));
  queue = run.catch(() => {});
  return run;
}

async function runBatch(requests) {
  const rows = requests.reduce((n, r) => n + r.syms.length, 0);
  // WebGPU 固定批次大小（避免每種大小都要重新編譯），多出來的列是空的
  const padded = backend === 'webgpu' ? Math.max(rows, BATCH.webgpu) : rows;
  const bin = new Float32Array(padded * NUM_BIN * AREA);
  const glob = new Float32Array(padded * NUM_GLOBAL);
  let row = 0;
  for (const r of requests) {
    const features = rawFeatures(r.state);
    for (const sym of r.syms) writeSymmetric(features, sym, bin, glob, row++);
  }
  const start = performance.now();
  const out = await session.run(feeds(session, bin, glob, padded));
  stats.ms += performance.now() - start;
  stats.evals += rows;
  const data = {
    policy: out.policy.data,
    value: out.value.data,
    miscvalue: out.miscvalue.data,
    miscSize: out.miscvalue.dims[1],
    ownership: out.ownership.data,
  };
  row = 0;
  return requests.map((r) => {
    const legal = r.state.legalMask();
    const policy = new Float32Array(AREA + 1);
    const ownership = new Float32Array(AREA);
    let winrate = 0;
    let lead = 0;
    for (const sym of r.syms) {
      const d = decodeOutput(data, row++, sym, legal);
      for (let p = 0; p <= AREA; p++) policy[p] += d.policy[p] / r.syms.length;
      for (let p = 0; p < AREA; p++) ownership[p] += d.ownership[p] / r.syms.length;
      winrate += d.winrate / r.syms.length;
      lead += d.lead / r.syms.length;
    }
    return { policy, winrate, lead, ownership };
  });
}

/* ---------------- 終局判斷 ---------------- */

/** 依 ownership（+1 必屬黑）找出死子：整串棋的平均歸屬確定（> 0.6）屬於對方 */
function deadStones(cells, ownBlack) {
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

/** 依 ownership 判定死子後數子：輪到下的一方領先幾目（與遊戲的計分完全相同） */
function ownershipLead(state, ownBlack) {
  const cells = boardCells(state.board);
  const board = new Board(9);
  board.cells.set(cells);
  const s = scoreArea(board, deadStones(cells, ownBlack), state.komi);
  const blackLead = s.black.total - s.white.total;
  return state.pla === BLACK ? blackLead : -blackLead;
}

/* ---------------- 訊息處理 ---------------- */

async function think({ id, moves, komi, timeMs }) {
  if (job) job.stopped = true;
  const current = { id, stopped: false };
  job = current;
  const start = performance.now();
  const evalsBefore = stats.evals;
  const msBefore = stats.ms;
  search.setPosition(moves, komi);
  const maxVisits = MAX_VISITS[backend];
  const snapshot = () => ({
    ...search.summary(3),
    maxVisits,
    elapsed: performance.now() - start,
    total: timeMs,
    backend,
  });
  let lastReport = 0;
  await search.run({
    deadline: start + timeMs,
    maxVisits,
    batchSize: BATCH[backend],
    isStopped: () => current.stopped,
    onBatch: () => {
      const now = performance.now();
      if (now - lastReport < PROGRESS_MS) return;
      lastReport = now;
      post({ type: 'progress', id, ...snapshot() });
    },
  });
  if (current.stopped) return;
  job = null;
  const summary = snapshot();
  const state = search.root.state;
  const decision = search.decide(ownershipLead(state, summary.ownership));
  post({
    type: 'result',
    id,
    ...summary,
    ...decision,
    nnEvals: stats.evals - evalsBefore,
    nnMs: stats.ms - msBefore,
  });
}

async function ownership({ id, moves, komi }) {
  const state = NnState.fromMoves(moves, komi);
  const [r] = await evaluate([{ state, syms: [0, 1, 2, 3, 4, 5, 6, 7] }]);
  const ownBlack = r.ownership.map((o) => (state.pla === BLACK ? o : -o));
  post({ type: 'result', id, ownership: ownBlack, dead: deadStones(boardCells(state.board), ownBlack) });
}

/** 測試用：每個盤面用恆等對稱推論一次，回傳後處理後的輸出 */
async function evaluatePositions({ id, positions }) {
  const states = positions.map((p) => NnState.fromMoves(p.moves, p.komi));
  const results = [];
  for (let i = 0; i < states.length; i += BATCH[backend]) {
    const chunk = states.slice(i, i + BATCH[backend]).map((state) => ({ state, syms: [0] }));
    results.push(...await evaluate(chunk));
  }
  post({
    type: 'result',
    id,
    results: results.map((r) => ({ ...r, policy: Array.from(r.policy), ownership: Array.from(r.ownership) })),
    evals: stats.evals,
    ms: stats.ms,
  });
}

const HANDLERS = { think, ownership, evaluate: evaluatePositions };

self.onmessage = async ({ data }) => {
  const { type, id } = data;
  try {
    if (type === 'stop') {
      if (job && job.id === id) job.stopped = true;
      return;
    }
    if (type === 'init') {
      loading ??= load(id, data.backend ?? 'auto');
      post({ type: 'result', id, ...await loading });
      return;
    }
    if (!loading) throw new Error('模型尚未載入');
    await loading;
    await HANDLERS[type](data);
  } catch (error) {
    if (type === 'init') loading = null;
    post({ type: 'error', id, message: error?.message ?? String(error) });
  }
};
