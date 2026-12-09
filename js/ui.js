/**
 * ui.js — HUD、選單、對話框、提示訊息與規則說明圖（只處理 DOM，不含遊戲規則）
 *
 * 按鈕以 data-action 屬性宣告動作，設定項目以 data-setting 宣告，
 * 由 main.js 傳入的 onAction / onSetting 統一處理。
 */
import { BLACK, WHITE } from './rules.js';
import { tween, ease } from './tween.js';

const $ = (selector) => document.querySelector(selector);
const SVG_NS = 'http://www.w3.org/2000/svg';
const COLOR_KEY = { [BLACK]: 'black', [WHITE]: 'white' };

/**
 * 規則說明圖：每個字元代表一個交叉點
 *  X／O 黑白子　B／W 剛下的黑白子（加圈）　x／o 被提走（半透明）的黑白子
 *  + 氣　* 禁著點（紅色 ✕）　b／w 黑白方的地
 */
const DIAGRAMS = {
  liberty: ['.....', '..+..', '.+X+.', '..+..', '.....'],
  libertyGroup: ['.....', '.++..', '+XX+.', '.++..', '.....'],
  libertyEdge: ['.....', '.....', '.....', '+....', 'X+...'],
  captureBefore: ['.....', '..X..', '.XO..', '..X..', '.....'],
  captureAfter: ['.....', '..X..', '.XoB.', '..X..', '.....'],
  suicide: ['.....', '..X..', '.X*X.', '..X..', '.....'],
  suicideCapture: ['.OxO.', '.XWX.', '..X..', '.....', '.....'],
  koTake: ['.....', '.XO..', 'XoBO.', '.XO..', '.....'],
  koBan: ['.....', '.XO..', 'X*XO.', '.XO..', '.....'],
  score: ['bbXOw', 'bXXOw', 'bXOOw', 'XXOww', 'bXOww'],
};

/** 建立 SVG 元素並設定屬性 */
function svg(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
}

/** 文件中只放一份說明圖共用的漸層定義 */
function createDiagramDefs() {
  const root = svg('svg', { width: 0, height: 0, 'aria-hidden': 'true' });
  root.style.position = 'absolute';
  const defs = svg('defs');
  const radial = (id, stops) => {
    const g = svg('radialGradient', { id, cx: '35%', cy: '30%', r: '75%' });
    stops.forEach(([offset, color]) => g.append(svg('stop', { offset, 'stop-color': color })));
    defs.append(g);
  };
  radial('dg-black', [['0', '#6a6b70'], ['0.5', '#1d1e21'], ['1', '#050505']]);
  radial('dg-white', [['0', '#ffffff'], ['0.55', '#f1ebdf'], ['1', '#cdc2aa']]);
  const wood = svg('linearGradient', { id: 'dg-wood', x1: '0', y1: '0', x2: '1', y2: '1' });
  wood.append(svg('stop', { offset: '0', 'stop-color': '#f1cd86' }), svg('stop', { offset: '1', 'stop-color': '#d6a157' }));
  defs.append(wood);
  root.append(defs);
  document.body.append(root);
}

/** 依文字盤面產生一張 SVG 說明圖 */
function diagramSVG(rows) {
  const cell = 30;
  const pad = 20;
  const cols = rows[0].length;
  const w = pad * 2 + cell * (cols - 1);
  const h = pad * 2 + cell * (rows.length - 1);
  const root = svg('svg', { viewBox: `0 0 ${w} ${h}`, role: 'img' });
  root.append(svg('rect', { width: w, height: h, rx: 6, fill: 'url(#dg-wood)' }));

  const lines = svg('g', { stroke: 'rgba(40,24,8,0.8)', 'stroke-width': 1.2 });
  for (let i = 0; i < rows.length; i++) {
    lines.append(svg('line', { x1: pad, y1: pad + i * cell, x2: w - pad, y2: pad + i * cell }));
  }
  for (let j = 0; j < cols; j++) {
    lines.append(svg('line', { x1: pad + j * cell, y1: pad, x2: pad + j * cell, y2: h - pad }));
  }
  root.append(lines);

  const r = cell * 0.46;
  rows.forEach((row, y) => {
    [...row].forEach((ch, x) => {
      const cx = pad + x * cell;
      const cy = pad + y * cell;
      if ('XOBWxo'.includes(ch)) {
        const black = 'XBx'.includes(ch);
        root.append(svg('circle', {
          cx, cy, r,
          fill: black ? 'url(#dg-black)' : 'url(#dg-white)',
          stroke: black ? 'none' : '#bfb39a',
          'stroke-width': 0.6,
          opacity: 'xo'.includes(ch) ? 0.3 : 1,
        }));
        if ('BW'.includes(ch)) {
          root.append(svg('circle', { cx, cy, r: r * 0.42, fill: 'none', stroke: ch === 'B' ? '#ffd27a' : '#c0392b', 'stroke-width': 2.2 }));
        }
      } else if (ch === '+') {
        root.append(svg('circle', { cx, cy, r: cell * 0.15, fill: '#2bb07a', stroke: '#fff', 'stroke-width': 1.4 }));
      } else if (ch === '*') {
        const k = cell * 0.22;
        root.append(svg('path', { d: `M${cx - k} ${cy - k}L${cx + k} ${cy + k}M${cx + k} ${cy - k}L${cx - k} ${cy + k}`, stroke: '#e0362c', 'stroke-width': 3.2, 'stroke-linecap': 'round' }));
      } else if (ch === 'b' || ch === 'w') {
        const s = cell * 0.36;
        root.append(svg('rect', { x: cx - s / 2, y: cy - s / 2, width: s, height: s, rx: 2.5, fill: ch === 'b' ? '#151515' : '#fbf8ef', stroke: ch === 'b' ? 'none' : '#a59a83', 'stroke-width': 0.8 }));
      }
    });
  });
  return root;
}

export class UI {
  /**
   * @param {{onAction:(name:string)=>void, onSetting:(key:string, value:boolean|number)=>void}} handlers
   */
  constructor({ onAction, onSetting }) {
    this.modalStack = [];
    this.confirmResolve = null;
    this.toastTimer = 0;
    this.el = {
      splash: $('#splash'),
      menu: $('#menu'),
      menuContinue: $('#menu-continue'),
      menuKomi: $('#menu-komi'),
      status: $('#status'),
      statMoves: $('#stat-moves'),
      statKomi: $('#stat-komi'),
      statLast: $('#stat-last'),
      actionsPlay: $('#actions-play'),
      actionsScore: $('#actions-score'),
      komiOutput: $('#komi-output'),
      toast: $('#toast'),
      confirmTitle: $('#confirm-title'),
      confirmText: $('#confirm-text'),
      confirmOk: $('#confirm-ok'),
    };

    // 所有 data-action 按鈕
    document.addEventListener('click', (e) => {
      const target = e.target.closest('[data-action]');
      if (target && !target.disabled) onAction(target.dataset.action);
    });

    // 對話框：關閉鈕、點背景關閉（data-static 的對話框不能點背景或按 Esc 關閉）
    document.querySelectorAll('.modal').forEach((modal) => {
      modal.inert = true;
      modal.addEventListener('click', (e) => {
        if ((e.target === modal && !modal.hasAttribute('data-static')) || e.target.closest('[data-close]')) this.closeModal(modal.id);
      });
    });
    $('#confirm-ok').addEventListener('click', () => this.#resolveConfirm(true));
    $('#confirm-cancel').addEventListener('click', () => this.#resolveConfirm(false));

    // 設定開關與音量滑桿
    document.querySelectorAll('[data-setting]').forEach((input) => {
      input.addEventListener('change', () => onSetting(input.dataset.setting, input.checked));
    });
    document.querySelectorAll('[data-volume]').forEach((input) => {
      input.addEventListener('input', () => onSetting(input.dataset.volume, Number(input.value) / 100));
    });
    // 數值滑桿（電腦思考秒數）
    document.querySelectorAll('[data-range]').forEach((input) => {
      input.addEventListener('input', () => {
        this.#showRange(input.dataset.range, Number(input.value));
        onSetting(input.dataset.range, Number(input.value));
      });
    });
    // 對電腦的難度與執子（執子以 BLACK / WHITE 數值儲存）；選「變態」時跳出「你確定嗎？」提示
    document.querySelectorAll('.segmented input').forEach((input) => {
      input.addEventListener('change', () => {
        if (input.name === 'aiLevel') $('#level-warn').hidden = input.value !== 'insane';
        onSetting(input.name, input.name === 'aiHuman' ? Number(input.value) : input.value);
      });
    });

    createDiagramDefs();
    document.querySelectorAll('[data-diagram]').forEach((holder) => {
      holder.append(diagramSVG(DIAGRAMS[holder.dataset.diagram]));
    });
  }

  /* ---------------- 點擊開始與主選單 ---------------- */

  hideSplash() {
    this.el.splash.classList.add('is-hidden');
    this.el.splash.inert = true;
  }

  showMenu({ canContinue }) {
    this.el.menuContinue.hidden = !canContinue;
    this.el.menu.classList.remove('is-hidden');
    this.el.menu.inert = false;
  }

  hideMenu() {
    this.el.menu.classList.add('is-hidden');
    this.el.menu.inert = true;
  }

  /* ---------------- 對話框 ---------------- */

  get isModalOpen() {
    return this.modalStack.length > 0;
  }

  openModal(id) {
    const modal = document.getElementById(id);
    if (this.modalStack.includes(id)) return;
    // 疊在其他對話框上時，把下面那一層淡出
    if (this.modalStack.length) document.getElementById(this.modalStack[this.modalStack.length - 1]).classList.add('behind');
    this.modalStack.push(id);
    modal.inert = false;
    modal.classList.add('open');
    modal.querySelector('.btn.primary, .btn, .icon-btn')?.focus({ preventScroll: true });
  }

  closeModal(id) {
    const index = this.modalStack.indexOf(id);
    if (index < 0) return;
    this.modalStack.splice(index, 1);
    const modal = document.getElementById(id);
    modal.classList.remove('open', 'behind');
    modal.inert = true;
    const top = this.modalStack[this.modalStack.length - 1];
    if (top) document.getElementById(top).classList.remove('behind');
    if (id === 'modal-confirm') this.#resolveConfirm(false);
  }

  /** 關閉最上層的對話框（Esc）；沒有可關閉的對話框時回傳 false */
  closeTopModal() {
    const top = this.modalStack[this.modalStack.length - 1];
    if (!top || document.getElementById(top).hasAttribute('data-static')) return false;
    this.closeModal(top);
    return true;
  }

  closeAllModals() {
    while (this.modalStack.length) this.closeModal(this.modalStack[this.modalStack.length - 1]);
  }

  /** 確認對話框，回傳使用者是否按下確定 */
  confirm({ title, message, okText = '確定' }) {
    this.#resolveConfirm(false);
    this.el.confirmTitle.textContent = title;
    this.el.confirmText.textContent = message;
    this.el.confirmOk.textContent = okText;
    this.openModal('modal-confirm');
    return new Promise((resolve) => { this.confirmResolve = resolve; });
  }

  #resolveConfirm(value) {
    const resolve = this.confirmResolve;
    if (!resolve) return;
    this.confirmResolve = null;
    this.closeModal('modal-confirm');
    resolve(value);
  }

  /* ---------------- 提示訊息 ---------------- */

  toast(text, type = 'info') {
    const t = this.el.toast;
    t.textContent = text;
    t.classList.toggle('error', type === 'error');
    t.classList.add('show');
    clearTimeout(this.toastTimer);
    this.toastTimer = setTimeout(() => t.classList.remove('show'), 2400);
  }

  /* ---------------- 對局面板 ---------------- */

  /** 輪到誰：切換指示器位置與背景光暈色調；null 表示不在對局中 */
  setTurn(color) {
    document.body.dataset.turn = color === WHITE ? 'white' : 'black';
    document.body.classList.toggle('no-turn', color === null);
  }

  setNames(names) {
    $('#name-black').textContent = names[BLACK];
    $('#name-white').textContent = names[WHITE];
  }

  setCaptures(color, value) {
    $(`#caps-${COLOR_KEY[color]}`).textContent = value;
  }

  /** 提子粒子抵達：更新數字並讓計數器跳動一下 */
  bumpCaptures(color, value) {
    const el = $(`#caps-${COLOR_KEY[color]}`);
    el.textContent = value;
    el.classList.remove('bump');
    void el.offsetWidth; // 重新觸發 CSS 動畫
    el.classList.add('bump');
  }

  /** 提子計數器在畫面上的中心點（粒子飛行的終點） */
  captureTarget(color) {
    const rect = $(`#caps-${COLOR_KEY[color]}`).getBoundingClientRect();
    return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
  }

  setClock(color, ms) {
    const s = Math.floor(ms / 1000);
    $(`#clock-${COLOR_KEY[color]}`).textContent = `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
  }

  setStats({ moves, komi, last }) {
    this.el.statMoves.textContent = moves;
    this.el.statKomi.textContent = komi;
    this.el.statLast.textContent = last;
  }

  /** 狀態列文字；thinking 為正在思考的電腦一方，會顯示旋轉圈並讓它的名牌閃爍 */
  setStatus(text, thinking = null) {
    this.el.status.textContent = text;
    this.el.status.classList.toggle('thinking', thinking !== null);
    document.querySelectorAll('.player').forEach((el) => {
      el.classList.toggle('thinking', el.dataset.color === COLOR_KEY[thinking]);
    });
  }

  /**
   * 電腦思考面板：勝率、細節文字與進度條。傳入 null 隱藏。
   * @param {{winrate:number|null, detail:string, progress:number, thinking:boolean, insane?:boolean}|null} meter
   */
  setAiMeter(meter) {
    const el = $('#ai-meter');
    el.hidden = !meter;
    if (!meter) return;
    el.classList.toggle('idle', !meter.thinking);
    el.classList.toggle('insane', Boolean(meter.insane));
    $('#ai-winrate').textContent = meter.winrate === null ? 'AI 勝率 —' : `AI 勝率 ${Math.round(meter.winrate * 100)}%`;
    $('#ai-detail').textContent = meter.detail;
    const pct = Math.round(Math.min(1, Math.max(0, meter.progress)) * 100);
    $('#ai-bar-fill').style.width = `${pct}%`;
    el.querySelector('.ai-bar').setAttribute('aria-valuenow', String(pct));
  }

  /** 依對局階段切換按鈕組與可用狀態 */
  setControls({ phase, canUndo, canAct }) {
    const scoring = phase === 'scoring';
    this.el.actionsPlay.hidden = scoring;
    this.el.actionsScore.hidden = !scoring;
    const playing = phase === 'playing';
    this.el.actionsPlay.querySelector('[data-action="pass"]').disabled = !(playing && canAct);
    this.el.actionsPlay.querySelector('[data-action="resign"]').disabled = !playing;
    this.el.actionsPlay.querySelector('[data-action="undo"]').disabled = !canUndo;
  }

  /**
   * 「變態」模型載入視窗：下載進度（MB）、建立推論引擎、失敗訊息
   * @param {{phase:'start'|'download'|'init'|'error', loaded?:number, total?:number, cached?:boolean, message?:string}} p
   */
  showNnLoading(p) {
    const mb = (bytes) => (bytes / 1048576).toFixed(1);
    const failed = p.phase === 'error';
    let text = p.retry
      ? '上次載入時頁面被重新整理了（多半是裝置記憶體不足），這次改用 WASM 再試一次…'
      : '準備下載 KataGo 神經網路模型…';
    let detail = '';
    let progress = 0;
    if (p.phase === 'download') {
      text = p.cached ? '從瀏覽器快取讀取模型…' : '下載 KataGo 神經網路模型（只有第一次需要下載）…';
      detail = `${mb(p.loaded)} / ${mb(p.total)} MB`;
      progress = p.loaded / p.total;
    } else if (p.phase === 'init') {
      text = `建立推論引擎（${p.backend === 'webgpu' ? 'WebGPU' : 'WASM'}）…`;
      detail = p.retry ? '上次載入時頁面被重新整理了，這次改用 WASM' : '模型已就緒，正在初始化（手機可能需要十幾秒）';
      progress = 1;
    } else if (failed && p.crashed) {
      text = '這台裝置上次載入神經網路時頁面被重新整理了（多半是記憶體不足），所以這局改用「困難」（MCTS）。';
      detail = '想再試一次：回主選單，在「對電腦」重新選「變態」開新局。';
    } else if (failed) {
      text = '無法載入神經網路（網路中斷，或瀏覽器不支援 WebAssembly／Web Worker）。已自動改用「困難」（MCTS）。';
      detail = p.message;
    }
    $('#modal-nn').classList.toggle('failed', failed);
    $('#nn-text').textContent = text;
    $('#nn-detail').textContent = detail;
    $('#nn-cancel').hidden = failed;
    $('#nn-continue').hidden = !failed;
    const pct = Math.round(Math.min(1, progress) * 100);
    $('#nn-bar-fill').style.width = `${pct}%`;
    $('#modal-nn .ai-bar').setAttribute('aria-valuenow', String(pct));
  }

  /* ---------------- 設定 ---------------- */

  fillSettings(settings) {
    document.querySelectorAll('[data-setting]').forEach((input) => {
      input.checked = Boolean(settings[input.dataset.setting]);
    });
    document.querySelectorAll('.segmented input').forEach((input) => {
      input.checked = String(settings[input.name]) === input.value;
    });
    document.querySelectorAll('[data-range]').forEach((input) => {
      input.value = settings[input.dataset.range];
      this.#showRange(input.dataset.range, settings[input.dataset.range]);
    });
    this.setKomi(settings.komi);
  }

  #showRange(key, value) {
    const out = document.querySelector(`[data-range-output="${key}"]`);
    if (out) out.textContent = `${value} 秒`;
  }

  /** 同步音量滑桿與各個靜音鈕的狀態 */
  setAudioState(levels) {
    document.querySelectorAll('[data-volume]').forEach((input) => {
      input.value = Math.round(levels[input.dataset.volume] * 100);
    });
    document.querySelectorAll('[data-mute]').forEach((btn) => {
      btn.setAttribute('aria-pressed', String(levels[btn.dataset.mute]));
    });
    document.querySelector('[data-action="toggle-mute"]').setAttribute('aria-pressed', String(levels.bgmMuted && levels.sfxMuted));
  }

  setKomi(komi) {
    this.el.komiOutput.textContent = komi;
    this.el.menuKomi.textContent = komi;
  }

  /* ---------------- 終局結果 ---------------- */

  /**
   * 結果視窗中的「電腦這局的表現」：統計數字、勝率折線圖、玩家敗著。傳入 null 隱藏。
   * @param {{stats:[string,string][], points:{move:number, winrate:number}[], blunders:{move:number, label:string}[]}|null} report
   *   points：電腦每一手思考後的勝率（move 為手數）；blunders：讓電腦勝率跳升最多的玩家著手
   */
  showAiReport(report) {
    const section = $('#ai-report');
    section.hidden = !report;
    $('#modal-result .result-card').classList.toggle('has-report', Boolean(report));
    if (!report) return;
    const stats = $('#ai-report-stats');
    stats.replaceChildren(...report.stats.map(([label, value]) => {
      const div = document.createElement('div');
      const dt = document.createElement('dt');
      const dd = document.createElement('dd');
      dt.textContent = label;
      dd.textContent = value;
      div.append(dt, dd);
      return div;
    }));

    const chart = $('#ai-chart');
    const W = 480;
    const H = 100;
    const pad = { l: 34, r: 8, t: 8, b: 16 };
    const pts = report.points;
    const maxMove = Math.max(10, ...pts.map((p) => p.move));
    const x = (m) => pad.l + ((W - pad.l - pad.r) * m) / maxMove;
    const y = (w) => pad.t + (H - pad.t - pad.b) * (1 - w);
    const nodes = [];
    for (const w of [0, 0.5, 1]) {
      nodes.push(svg('line', { x1: pad.l, x2: W - pad.r, y1: y(w), y2: y(w), class: w === 0.5 ? 'half' : 'grid' }));
      const label = svg('text', { x: pad.l - 4, y: y(w) + 3, 'text-anchor': 'end' });
      label.textContent = `${w * 100}%`;
      nodes.push(label);
    }
    const end = svg('text', { x: W - pad.r, y: H - 3, 'text-anchor': 'end' });
    end.textContent = `第 ${maxMove} 手`;
    nodes.push(end);
    if (pts.length) {
      const line = pts.map((p, i) => `${i ? 'L' : 'M'}${x(p.move).toFixed(1)} ${y(p.winrate).toFixed(1)}`).join('');
      nodes.push(svg('path', { d: `${line}L${x(pts[pts.length - 1].move).toFixed(1)} ${y(0)}L${x(pts[0].move).toFixed(1)} ${y(0)}Z`, class: 'area' }));
      nodes.push(svg('path', { d: line, class: 'line' }));
    }
    for (const b of report.blunders) {
      const p = pts.find((q) => q.move === b.move + 1);
      if (!p) continue;
      nodes.push(svg('circle', { cx: x(p.move), cy: y(p.winrate), r: 4, class: 'blunder' }));
    }
    chart.replaceChildren(...nodes);

    const text = $('#ai-blunders');
    text.replaceChildren();
    if (report.blunders.length) {
      text.append('你的敗著（電腦勝率跳升最多）：');
      report.blunders.forEach((b, i) => {
        if (i) text.append('、');
        const strong = document.createElement('b');
        strong.textContent = b.label;
        text.append(strong);
      });
    } else {
      text.textContent = '這局沒有明顯的敗著。';
    }
  }

  /**
   * 顯示終局結果：分數以數字滾動呈現，結束後浮現勝負文字。
   * @param {{title:string, subtitle:string, winner:number, names:Object, score?:Object}} data
   * @returns {Promise<void>} 勝負文字出現時 resolve
   */
  async showResult({ title, subtitle, winner, names, score }) {
    const card = $('#modal-result .result-card');
    card.classList.remove('revealed');
    $('#result-title').textContent = title;
    $('#result-sub').textContent = subtitle;
    const table = $('#score-table');
    table.hidden = !score;
    for (const color of [BLACK, WHITE]) {
      const key = COLOR_KEY[color];
      $(`#score-name-${key}`).textContent = names[color];
      table.querySelector(`[data-color="${key}"]`).classList.toggle('winner', winner === color);
    }
    const rolls = [];
    if (score) {
      const values = [
        ['#score-black-stones', score.black.stones, 0],
        ['#score-black-territory', score.black.territory, 120],
        ['#score-black-total', score.black.total, 420],
        ['#score-white-stones', score.white.stones, 0],
        ['#score-white-territory', score.white.territory, 120],
        ['#score-white-komi', score.white.komi, 240],
        ['#score-white-total', score.white.total, 420],
      ];
      for (const [selector, value, delay] of values) {
        const el = $(selector);
        const decimals = Number.isInteger(value) ? 0 : 1;
        el.textContent = (0).toFixed(decimals);
        rolls.push(tween({
          to: value,
          delay: 250 + delay,
          duration: selector.endsWith('total') ? 1300 : 700,
          easing: ease.outCubic,
          onUpdate: (v) => { el.textContent = v.toFixed(decimals); },
        }));
      }
    }
    this.openModal('modal-result');
    await Promise.all(rolls);
    card.classList.add('revealed');
  }
}
