/**
 * tween.js — 自寫的補間動畫工具
 *
 * 所有補間共用一個 requestAnimationFrame 迴圈；每個 tween 回傳 Promise，
 * 方便以 async/await 串接動畫，並在動畫期間鎖定輸入。
 * motion.enabled 為 false（設定關閉動畫或 prefers-reduced-motion）時，tween 會立即跳到終點。
 */

/** 緩動函式：輸入 0–1 的時間進度，回傳 0–1（outBack 會短暫超過 1 形成回彈） */
export const ease = {
  linear: (t) => t,
  outQuad: (t) => 1 - (1 - t) * (1 - t),
  outCubic: (t) => 1 - (1 - t) ** 3,
  inCubic: (t) => t ** 3,
  inOutCubic: (t) => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2),
  outBack: (t) => {
    const c1 = 1.70158;
    const c3 = c1 + 1;
    return 1 + c3 * (t - 1) ** 3 + c1 * (t - 1) ** 2;
  },
};

/** 全域動畫開關 */
export const motion = { enabled: true };

const active = new Set();
let running = false;

function tick(now) {
  for (const tw of active) {
    const elapsed = now - tw.start;
    if (elapsed < 0) continue; // 還在延遲中
    const progress = Math.min(1, elapsed / tw.duration);
    tw.onUpdate?.(tw.from + (tw.to - tw.from) * tw.easing(progress));
    if (progress >= 1) {
      active.delete(tw);
      tw.resolve();
    }
  }
  if (active.size) requestAnimationFrame(tick);
  else running = false;
}

/**
 * 建立一個補間動畫。
 * @param {{from?:number, to?:number, duration?:number, delay?:number, easing?:(t:number)=>number, onUpdate?:(value:number)=>void}} options
 * @returns {Promise<void>} 動畫結束時 resolve
 */
export function tween({ from = 0, to = 1, duration = 300, delay = 0, easing = ease.outCubic, onUpdate } = {}) {
  if (!motion.enabled) {
    onUpdate?.(to);
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    active.add({ from, to, duration: Math.max(1, duration), easing, onUpdate, resolve, start: performance.now() + delay });
    if (!running) {
      running = true;
      requestAnimationFrame(tick);
    }
  });
}

/** 以動畫時鐘等待指定毫秒（關閉動畫時立即結束） */
export function wait(ms) {
  return tween({ duration: ms });
}
