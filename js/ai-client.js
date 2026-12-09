/**
 * ai-client.js — 主執行緒與電腦對手 Web Worker 之間的橋梁
 *
 * 每次思考都有編號，取消（悔棋、新局、回主選單）後舊的結果會被丟棄。
 * Worker 第一次用到時才建立，之後一直沿用（引擎可以重用上一手的搜尋樹）。
 */

/** 手機、平板或記憶體 4 GB 以下的裝置：「變態」的神經網路用省記憶體的方式載入 */
export function lowMemoryDevice() {
  const ua = navigator.userAgent;
  const touchMac = /Macintosh/.test(ua) && navigator.maxTouchPoints > 1; // iPadOS 的 Safari 自稱 Mac
  return /Android|iPhone|iPad|iPod|Mobile/i.test(ua) || touchMac || (navigator.deviceMemory ?? 8) <= 4;
}

export class WorkerAi {
  /** @param {string|URL} url Worker 模組的網址 */
  constructor(url) {
    this.url = url;
    this.worker = null;
    this.seq = 0;
    this.jobs = new Map(); // id → { resolve, reject, onProgress }
    this.current = 0;      // 進行中的思考編號
  }

  #ensure() {
    if (this.worker) return this.worker;
    const worker = new Worker(this.url, { type: 'module' });
    worker.onmessage = ({ data }) => {
      const job = this.jobs.get(data.id);
      if (!job) return;
      if (data.type === 'progress') {
        job.onProgress?.(data);
        return;
      }
      this.jobs.delete(data.id);
      if (data.type === 'error') job.reject(new Error(data.message));
      else job.resolve(data);
    };
    worker.onerror = (e) => {
      e.preventDefault();
      this.#failAll(new Error(e.message || 'Worker 發生錯誤'));
    };
    this.worker = worker;
    return worker;
  }

  #failAll(error) {
    for (const job of this.jobs.values()) job.reject(error);
    this.jobs.clear();
    this.worker?.terminate();
    this.worker = null;
  }

  /** 送出一個請求，回傳結果的 Promise */
  request(type, payload = {}, onProgress = null) {
    const id = ++this.seq;
    const worker = this.#ensure();
    return new Promise((resolve, reject) => {
      this.jobs.set(id, { resolve, reject, onProgress });
      worker.postMessage({ type, id, ...payload });
      if (type === 'think') this.current = id;
    });
  }

  /**
   * 思考下一手。被取消時 Promise 回傳 null。
   * @param {{moves:number[], komi:number, timeMs:number, onProgress?:(p:Object)=>void}} options
   */
  think({ onProgress, ...options }) {
    return this.request('think', options, onProgress);
  }

  /** 取消進行中的思考 */
  cancel() {
    const id = this.current;
    const job = this.jobs.get(id);
    if (!job) return;
    this.jobs.delete(id);
    this.worker?.postMessage({ type: 'stop', id });
    job.resolve(null);
  }

  /** 終局：估計每點歸屬與死子 */
  ownership({ moves, komi }) {
    return this.request('ownership', { moves, komi });
  }
}
