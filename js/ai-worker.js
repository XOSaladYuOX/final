/**
 * ai-worker.js — 「困難」電腦對手的 Web Worker：在背景執行 mcts.js 的搜尋，主執行緒只負責畫面
 *
 * 訊息：
 *  主執行緒 → { type: 'think', id, moves, komi, timeMs }    思考下一手
 *           → { type: 'stop', id }                          取消
 *           → { type: 'ownership', id, moves, komi }         終局估計每點歸屬與死子
 *  Worker   → { type: 'progress', id, ... }                  每 0.12 秒回報進度
 *           → { type: 'result', id, ... }                    思考結果
 *           → { type: 'ownership', id, ownership, dead }     歸屬與死子
 */
import { MctsEngine } from './mcts.js';

const engine = new MctsEngine();
let job = null;

const finish = () => {
  const j = job;
  job = null;
  const decision = engine.decide();
  self.postMessage({
    type: 'result',
    id: j.id,
    ...decision,
    ...engine.summary(),
    elapsed: performance.now() - j.start,
    ownership: engine.ownership(),
  });
};

const step = () => {
  if (!job) return;
  if (job.cancelled) {
    job = null;
    return;
  }
  const sliceEnd = Math.min(job.deadline, performance.now() + 40);
  while (performance.now() < sliceEnd) for (let i = 0; i < 16; i++) engine.iterate();
  const now = performance.now();
  if (now >= job.deadline) {
    finish();
    return;
  }
  if (now - job.lastReport > 120) {
    job.lastReport = now;
    self.postMessage({
      type: 'progress',
      id: job.id,
      ...engine.summary(),
      ownership: engine.ownership(),
      elapsed: now - job.start,
      total: job.deadline - job.start,
    });
  }
  setTimeout(step, 0);
};

self.onmessage = ({ data }) => {
  if (data.type === 'think') {
    engine.setPosition(data.moves, data.komi);
    const start = performance.now();
    const opening = engine.openingMove(data.moves);
    if (opening !== null) {
      self.postMessage({ type: 'result', id: data.id, move: opening, winrate: 0.5, playouts: 0, searched: 0, top: [], elapsed: 0, opening: true });
      return;
    }
    job = { id: data.id, start, deadline: start + data.timeMs, lastReport: start, cancelled: false };
    step();
  } else if (data.type === 'stop') {
    if (job && job.id === data.id) job.cancelled = true;
  } else if (data.type === 'ownership') {
    self.postMessage({ type: 'ownership', id: data.id, ...engine.estimateOwnership(data.moves, data.komi) });
  }
};
