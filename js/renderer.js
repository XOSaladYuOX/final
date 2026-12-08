/**
 * renderer.js — 以 Canvas 2D 繪製棋盤與棋子
 *
 * - 依 devicePixelRatio 調整畫布實際像素，確保高解析度螢幕上線條清晰
 * - 棋墩（木紋、厚度、陰影、網格、星位、座標）先畫到離屏畫布快取，每幀只需貼圖
 * - 黑子、白子（蛤碁石紋理）與陰影預先繪製成貼圖，落子時直接貼上
 */
import { BLACK, WHITE, EMPTY, COLUMN_LABELS } from './rules.js';

const TAU = Math.PI * 2;

/** 固定種子的亂數（0–1），讓木紋與白子紋理每次重繪都一樣 */
function seededRandom(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 建立指定大小的離屏畫布 */
function makeCanvas(width, height = width) {
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.ceil(width));
  c.height = Math.max(1, Math.ceil(height));
  return c;
}

/** 圓角矩形路徑 */
function roundRectPath(g, x, y, w, h, r) {
  g.beginPath();
  g.moveTo(x + r, y);
  g.arcTo(x + w, y, x + w, y + h, r);
  g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r);
  g.arcTo(x, y, x + w, y, r);
  g.closePath();
}

/** 讓線條落在實體像素上：奇數寬度要對齊 .5 */
function snap(v, lineWidth) {
  return lineWidth % 2 ? Math.floor(v) + 0.5 : Math.round(v);
}

/** 九路盤星位（三三與天元）；其他路數依常見位置計算 */
function starPoints(size) {
  if (size < 9) return [];
  const edge = size >= 13 ? 3 : 2;
  const far = size - 1 - edge;
  const mid = (size - 1) / 2;
  return [[edge, edge], [far, edge], [mid, mid], [edge, far], [far, far]];
}

export class BoardRenderer {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {number} size 路數
   */
  constructor(canvas, size = 9) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.size = size;
    this.cells = new Uint8Array(size * size);
    this.lastMove = -1;
    this.atari = new Set();      // 只剩一氣的棋子
    this.dead = new Set();       // 點死子模式中被標記的死子
    this.owner = null;           // 地盤歸屬（點死子與終局時顯示）
    this.hover = null;           // 游標預覽 { point, color, legal }
    this.options = { showCoords: true, atariWarning: true };
    this.layout = null;
    this.staticLayer = makeCanvas(1);

    new ResizeObserver(() => this.resize()).observe(canvas);
    window.addEventListener('resize', () => this.resize());
    this.resize();
    requestAnimationFrame(this.#frame);
  }

  /** 更新顯示選項；座標開關會重建靜態圖層 */
  setOptions(options) {
    const coordsChanged = 'showCoords' in options && options.showCoords !== this.options.showCoords;
    Object.assign(this.options, options);
    if (coordsChanged && this.layout) this.#buildStatic();
  }

  /**
   * 更新要顯示的局面（只更新有傳入的欄位）
   * @param {{cells?:Uint8Array, lastMove?:number, atari?:Set<number>, dead?:Set<number>, owner?:Uint8Array|null}} state
   */
  update(state) {
    if (state.cells) this.cells = Uint8Array.from(state.cells);
    if ('lastMove' in state) this.lastMove = state.lastMove;
    if (state.atari) this.atari = state.atari;
    if (state.dead) this.dead = state.dead;
    if ('owner' in state) this.owner = state.owner;
  }

  /** 設定游標預覽；傳入 null 清除 */
  setHover(hover) {
    this.hover = hover;
  }

  /** 由畫面座標找出最接近的交叉點；不在棋盤上回傳 -1 */
  pointAt(clientX, clientY) {
    const L = this.layout;
    if (!L) return -1;
    const rect = this.canvas.getBoundingClientRect();
    const scale = L.px / rect.width;
    const x = (clientX - rect.left) * scale;
    const y = (clientY - rect.top) * scale;
    const gx = Math.round((x - L.ox) / L.cell);
    const gy = Math.round((y - L.oy) / L.cell);
    if (gx < 0 || gy < 0 || gx >= this.size || gy >= this.size) return -1;
    if (Math.hypot(x - L.xs[gx], y - L.ys[gy]) > L.cell * 0.6) return -1;
    return gy * this.size + gx;
  }

  /** 交叉點在畫面上的位置（CSS 像素，相對於視窗），r 為棋子半徑 */
  pointToClient(point) {
    const L = this.layout;
    const rect = this.canvas.getBoundingClientRect();
    const scale = rect.width / L.px;
    return {
      x: rect.left + L.xs[point % this.size] * scale,
      y: rect.top + L.ys[Math.floor(point / this.size)] * scale,
      r: L.r * scale,
    };
  }

  /** 依畫布的 CSS 大小與 devicePixelRatio 重新計算版面 */
  resize() {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width < 10) return;
    const dpr = window.devicePixelRatio || 1;
    const px = Math.round(rect.width * dpr);
    if (this.layout && this.layout.px === px) return;
    this.canvas.width = px;
    this.canvas.height = px;

    const n = this.size;
    const pad = px * 0.03;                  // 留給棋墩陰影的空間
    const thick = px * 0.018;               // 棋墩厚度（看得到的前緣）
    const face = px - pad * 2 - thick;      // 棋盤正面邊長
    const x0 = (px - face) / 2;
    const y0 = pad * 0.6;
    const margin = face * 0.08;             // 網格到盤緣的距離（放座標）
    const cell = (face - margin * 2) / (n - 1);
    const lineWidth = Math.max(1, Math.round(cell * 0.02));
    const ox = x0 + margin;
    const oy = y0 + margin;
    // 每條線（也就是交叉點）對齊實體像素後的位置
    const xs = Array.from({ length: n }, (_, i) => snap(ox + i * cell, lineWidth));
    const ys = Array.from({ length: n }, (_, i) => snap(oy + i * cell, lineWidth));

    this.layout = { dpr, px, x0, y0, face, thick, margin, cell, ox, oy, lineWidth, xs, ys, r: cell * 0.476 };
    this.#buildStatic();
    this.#buildSprites();
  }

  /* ---------------------------------------------------------------- */
  /* 靜態圖層：棋墩                                                    */
  /* ---------------------------------------------------------------- */

  #buildStatic() {
    const L = this.layout;
    const c = makeCanvas(L.px);
    const g = c.getContext('2d');
    const radius = L.face * 0.012;

    // 1. 棋墩投影
    g.save();
    g.shadowColor = 'rgba(0, 0, 0, 0.6)';
    g.shadowBlur = L.px * 0.045;
    g.shadowOffsetY = L.px * 0.02;
    g.fillStyle = '#5a3a14';
    roundRectPath(g, L.x0, L.y0, L.face, L.face + L.thick, radius);
    g.fill();
    g.restore();

    // 2. 棋墩前緣（厚度）
    const side = g.createLinearGradient(0, L.y0 + L.face - radius, 0, L.y0 + L.face + L.thick);
    side.addColorStop(0, '#b98443');
    side.addColorStop(0.35, '#96652c');
    side.addColorStop(1, '#5e3c15');
    g.fillStyle = side;
    roundRectPath(g, L.x0, L.y0, L.face, L.face + L.thick, radius);
    g.fill();

    // 3. 正面木紋
    g.save();
    roundRectPath(g, L.x0, L.y0, L.face, L.face, radius);
    g.clip();
    this.#drawWood(g, L.x0, L.y0, L.face);
    g.restore();

    // 4. 盤緣倒角的亮線與暗線
    g.lineWidth = Math.max(1, L.dpr);
    g.strokeStyle = 'rgba(255, 238, 205, 0.45)';
    g.beginPath();
    g.moveTo(L.x0 + radius, L.y0 + g.lineWidth / 2);
    g.lineTo(L.x0 + L.face - radius, L.y0 + g.lineWidth / 2);
    g.stroke();
    g.strokeStyle = 'rgba(70, 40, 10, 0.5)';
    g.beginPath();
    g.moveTo(L.x0, L.y0 + L.face);
    g.lineTo(L.x0 + L.face, L.y0 + L.face);
    g.stroke();

    // 5. 網格、星位、座標
    this.#drawGrid(g);
    this.staticLayer = c;
  }

  /** 以程式繪製榧木紋理：底色漸層 + 色帶 + 略帶波動的縱向細紋（柾目）+ 光影 */
  #drawWood(g, x, y, s) {
    const rand = seededRandom(1142927);

    const base = g.createLinearGradient(x, y, x + s, y + s);
    base.addColorStop(0, '#f3cf86');
    base.addColorStop(0.5, '#e6b465');
    base.addColorStop(1, '#d7a155');
    g.fillStyle = base;
    g.fillRect(x, y, s, s);

    // 寬色帶：深淺不一的縱向條紋
    for (let i = 0; i < 30; i++) {
      const bx = x + rand() * s;
      const bw = s * (0.01 + rand() * 0.07);
      g.fillStyle = rand() < 0.55
        ? `rgba(196, 132, 58, ${0.04 + rand() * 0.08})`
        : `rgba(255, 232, 186, ${0.04 + rand() * 0.08})`;
      g.fillRect(bx, y, bw, s);
    }

    // 細木紋
    g.lineCap = 'round';
    const segments = 40;
    let gx = x - s * 0.02;
    while (gx < x + s * 1.02) {
      gx += s * (0.0025 + rand() * 0.012);
      const amp = s * (0.002 + rand() * 0.006);
      const freq = ((1.5 + rand() * 3) * TAU) / s;
      const phase = rand() * TAU;
      const drift = (rand() - 0.5) * s * 0.03;
      g.strokeStyle = `rgba(${105 + Math.floor(rand() * 45)}, ${58 + Math.floor(rand() * 28)}, 22, ${0.06 + rand() * 0.17})`;
      g.lineWidth = Math.max(0.6, s * (0.0005 + rand() * 0.0016));
      g.beginPath();
      for (let k = 0; k <= segments; k++) {
        const t = k / segments;
        const yy = y + t * s;
        const xx = gx + Math.sin(yy * freq + phase) * amp + drift * t;
        if (k === 0) g.moveTo(xx, yy);
        else g.lineTo(xx, yy);
      }
      g.stroke();
    }

    // 細微顆粒：小張雜訊貼圖重複鋪滿
    const tile = makeCanvas(128);
    const tg = tile.getContext('2d');
    const img = tg.createImageData(128, 128);
    for (let i = 0; i < img.data.length; i += 4) {
      const v = Math.floor(rand() * 255);
      img.data[i] = 120 + v * 0.3;
      img.data[i + 1] = 70 + v * 0.2;
      img.data[i + 2] = 30;
      img.data[i + 3] = Math.floor(rand() * 26);
    }
    tg.putImageData(img, 0, 0);
    g.fillStyle = g.createPattern(tile, 'repeat');
    g.fillRect(x, y, s, s);

    // 光影：左上方的柔光與四周的暗角
    const light = g.createRadialGradient(x + s * 0.25, y + s * 0.2, 0, x + s * 0.25, y + s * 0.2, s * 0.9);
    light.addColorStop(0, 'rgba(255, 246, 225, 0.28)');
    light.addColorStop(1, 'rgba(255, 246, 225, 0)');
    g.fillStyle = light;
    g.fillRect(x, y, s, s);
    const vignette = g.createRadialGradient(x + s / 2, y + s / 2, s * 0.45, x + s / 2, y + s / 2, s * 0.75);
    vignette.addColorStop(0, 'rgba(80, 45, 10, 0)');
    vignette.addColorStop(1, 'rgba(80, 45, 10, 0.22)');
    g.fillStyle = vignette;
    g.fillRect(x, y, s, s);
  }

  /** 網格線、星位與座標 */
  #drawGrid(g) {
    const L = this.layout;
    const n = this.size;
    const first = 0;
    const last = n - 1;

    g.strokeStyle = 'rgba(38, 22, 8, 0.82)';
    g.lineCap = 'butt';
    for (let i = 0; i < n; i++) {
      // 外框線較粗
      const edge = i === first || i === last;
      g.lineWidth = edge ? L.lineWidth * 2 : L.lineWidth;
      const half = edge ? L.lineWidth : 0;
      g.beginPath();
      g.moveTo(L.xs[first] - half, L.ys[i]);
      g.lineTo(L.xs[last] + half, L.ys[i]);
      g.moveTo(L.xs[i], L.ys[first] - half);
      g.lineTo(L.xs[i], L.ys[last] + half);
      g.stroke();
    }

    g.fillStyle = 'rgba(38, 22, 8, 0.9)';
    for (const [sx, sy] of starPoints(n)) {
      g.beginPath();
      g.arc(L.xs[sx], L.ys[sy], Math.max(2, L.cell * 0.085), 0, TAU);
      g.fill();
    }

    if (!this.options.showCoords) return;
    g.fillStyle = 'rgba(70, 40, 12, 0.72)';
    g.font = `600 ${Math.round(L.cell * 0.25)}px "Noto Sans TC", "Microsoft JhengHei", sans-serif`;
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    const near = L.margin * 0.42;
    for (let i = 0; i < n; i++) {
      const letter = COLUMN_LABELS[i];
      const number = String(n - i);
      g.fillText(letter, L.xs[i], L.y0 + near);
      g.fillText(letter, L.xs[i], L.y0 + L.face - near);
      g.fillText(number, L.x0 + near, L.ys[i]);
      g.fillText(number, L.x0 + L.face - near, L.ys[i]);
    }
  }

  /* ---------------------------------------------------------------- */
  /* 棋子貼圖                                                          */
  /* ---------------------------------------------------------------- */

  #buildSprites() {
    const r = this.layout.r;
    this.sprites = {
      [BLACK]: [this.#makeBlackStone(r)],
      [WHITE]: Array.from({ length: 6 }, (_, v) => this.#makeWhiteStone(r, v)),
      shadow: this.#makeShadow(r),
    };
  }

  /** 黑子：徑向漸層 + 左上柔和高光 + 下緣微弱反光 */
  #makeBlackStone(r) {
    const c = makeCanvas(r * 2 + 4);
    const g = c.getContext('2d');
    const m = c.width / 2;
    const circle = () => { g.beginPath(); g.arc(m, m, r, 0, TAU); };

    const body = g.createRadialGradient(m - r * 0.35, m - r * 0.4, r * 0.05, m, m, r);
    body.addColorStop(0, '#5f6064');
    body.addColorStop(0.2, '#3a3b3f');
    body.addColorStop(0.6, '#18191b');
    body.addColorStop(1, '#060607');
    g.fillStyle = body;
    circle();
    g.fill();

    const highlight = g.createRadialGradient(m - r * 0.38, m - r * 0.45, 0, m - r * 0.38, m - r * 0.45, r * 0.5);
    highlight.addColorStop(0, 'rgba(255, 255, 255, 0.3)');
    highlight.addColorStop(1, 'rgba(255, 255, 255, 0)');
    g.fillStyle = highlight;
    circle();
    g.fill();

    const rim = g.createRadialGradient(m - r * 0.2, m - r * 0.25, r * 0.7, m, m, r);
    rim.addColorStop(0, 'rgba(150, 165, 190, 0)');
    rim.addColorStop(1, 'rgba(150, 165, 190, 0.14)');
    g.fillStyle = rim;
    circle();
    g.fill();
    return c;
  }

  /** 白子（蛤碁石）：偏暖的白、弧形生長紋、邊緣陰影與高光 */
  #makeWhiteStone(r, variant) {
    const rand = seededRandom(97 + variant * 131);
    const c = makeCanvas(r * 2 + 4);
    const g = c.getContext('2d');
    const m = c.width / 2;
    const circle = (radius = r) => { g.beginPath(); g.arc(m, m, radius, 0, TAU); };

    const body = g.createRadialGradient(m - r * 0.3, m - r * 0.38, r * 0.05, m, m, r);
    body.addColorStop(0, '#fffefb');
    body.addColorStop(0.45, '#f6f1e6');
    body.addColorStop(0.85, '#e6decd');
    body.addColorStop(1, '#cfc4ad');
    g.fillStyle = body;
    circle();
    g.fill();

    // 弧形紋理：圓心位在棋子外的一組同心圓弧
    g.save();
    circle(r * 0.97);
    g.clip();
    const angle = rand() * TAU;
    const dist = r * (1.6 + rand() * 0.9);
    const cx = m + Math.cos(angle) * dist;
    const cy = m + Math.sin(angle) * dist;
    for (let rr = dist - r; rr < dist + r; rr += r * (0.035 + rand() * 0.05)) {
      g.strokeStyle = `rgba(168, 152, 124, ${0.05 + rand() * 0.12})`;
      g.lineWidth = r * (0.008 + rand() * 0.02);
      g.beginPath();
      g.arc(cx, cy, rr, 0, TAU);
      g.stroke();
    }
    g.restore();

    const edge = g.createRadialGradient(m - r * 0.15, m - r * 0.2, r * 0.6, m, m, r);
    edge.addColorStop(0, 'rgba(120, 100, 70, 0)');
    edge.addColorStop(1, 'rgba(120, 100, 70, 0.2)');
    g.fillStyle = edge;
    circle();
    g.fill();

    const highlight = g.createRadialGradient(m - r * 0.35, m - r * 0.42, 0, m - r * 0.35, m - r * 0.42, r * 0.45);
    highlight.addColorStop(0, 'rgba(255, 255, 255, 0.85)');
    highlight.addColorStop(1, 'rgba(255, 255, 255, 0)');
    g.fillStyle = highlight;
    circle();
    g.fill();
    return c;
  }

  /** 棋子投影：柔和的徑向漸層 */
  #makeShadow(r) {
    const c = makeCanvas(r * 2.8);
    const g = c.getContext('2d');
    const m = c.width / 2;
    const grad = g.createRadialGradient(m, m, r * 0.55, m, m, r * 1.3);
    grad.addColorStop(0, 'rgba(0, 0, 0, 0.42)');
    grad.addColorStop(0.55, 'rgba(0, 0, 0, 0.2)');
    grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    g.fillStyle = grad;
    g.fillRect(0, 0, c.width, c.height);
    return c;
  }

  /* ---------------------------------------------------------------- */
  /* 每幀繪製                                                          */
  /* ---------------------------------------------------------------- */

  #frame = (now) => {
    if (this.layout) this.#draw(now / 1000);
    requestAnimationFrame(this.#frame);
  };

  /** 交叉點中心座標（裝置像素） */
  #center(point) {
    return [this.layout.xs[point % this.size], this.layout.ys[Math.floor(point / this.size)]];
  }

  /** 白子依位置選用不同紋理，讓盤上每顆白子看起來不一樣 */
  #sprite(color, point) {
    const list = this.sprites[color];
    return list[(point * 7 + 3) % list.length];
  }

  /** 在 (x, y) 畫一顆棋子（含投影），可指定縮放與透明度 */
  #drawStone(g, color, point, x, y, scale = 1, alpha = 1) {
    const r = this.layout.r;
    const shadow = this.sprites.shadow;
    const sprite = this.#sprite(color, point);
    g.globalAlpha = alpha;
    const sw = shadow.width * scale;
    g.drawImage(shadow, x - sw / 2 + r * 0.1, y - sw / 2 + r * 0.16, sw, sw);
    const s = sprite.width * scale;
    g.drawImage(sprite, x - s / 2, y - s / 2, s, s);
    g.globalAlpha = 1;
  }

  #draw(t) {
    const g = this.ctx;
    const L = this.layout;
    g.clearRect(0, 0, L.px, L.px);
    g.drawImage(this.staticLayer, 0, 0);

    // 地盤（空點上的小方塊）
    if (this.owner) {
      for (let p = 0; p < this.cells.length; p++) {
        if (this.owner[p] !== EMPTY && this.cells[p] === EMPTY) this.#drawTerritory(g, p, this.owner[p]);
      }
    }

    // 棋子
    for (let p = 0; p < this.cells.length; p++) {
      const color = this.cells[p];
      if (color === EMPTY) continue;
      const [x, y] = this.#center(p);
      const isDead = this.dead.has(p);
      this.#drawStone(g, color, p, x, y, 1, isDead ? 0.45 : 1);
      if (isDead && this.owner && this.owner[p] !== EMPTY) this.#drawTerritory(g, p, this.owner[p]);
    }

    if (this.options.atariWarning) this.#drawAtari(g, t);
    if (this.lastMove >= 0 && this.cells[this.lastMove] !== EMPTY) this.#drawLastMove(g, t);
    if (this.hover) this.#drawHover(g);
  }

  /** 地盤標記：圓角小方塊 */
  #drawTerritory(g, point, owner) {
    const [x, y] = this.#center(point);
    const s = this.layout.cell * 0.3;
    g.fillStyle = owner === BLACK ? 'rgba(18, 18, 20, 0.78)' : 'rgba(252, 249, 240, 0.9)';
    g.strokeStyle = owner === BLACK ? 'rgba(255, 255, 255, 0.12)' : 'rgba(0, 0, 0, 0.18)';
    g.lineWidth = Math.max(1, this.layout.dpr * 0.75);
    roundRectPath(g, x - s / 2, y - s / 2, s, s, s * 0.22);
    g.fill();
    g.stroke();
  }

  /** 叫吃警示：只剩一氣的棋子外圍微微閃爍的紅光 */
  #drawAtari(g, t) {
    if (!this.atari.size) return;
    const r = this.layout.r;
    const pulse = 0.5 + 0.5 * Math.sin(t * 5);
    for (const p of this.atari) {
      if (this.cells[p] === EMPTY || this.dead.has(p)) continue;
      const [x, y] = this.#center(p);
      g.strokeStyle = `rgba(255, 82, 64, ${0.18 + pulse * 0.32})`;
      g.lineWidth = r * 0.22;
      g.beginPath();
      g.arc(x, y, r * 1.1, 0, TAU);
      g.stroke();
      g.strokeStyle = `rgba(255, 140, 110, ${0.35 + pulse * 0.4})`;
      g.lineWidth = Math.max(1, r * 0.06);
      g.beginPath();
      g.arc(x, y, r * 1.02, 0, TAU);
      g.stroke();
    }
  }

  /** 最後一手：棋子上的小圓環，加上向外擴散的脈動光環 */
  #drawLastMove(g, t) {
    const p = this.lastMove;
    const [x, y] = this.#center(p);
    const r = this.layout.r;
    const onBlack = this.cells[p] === BLACK;
    g.strokeStyle = onBlack ? 'rgba(255, 255, 255, 0.85)' : 'rgba(20, 20, 20, 0.7)';
    g.lineWidth = r * 0.1;
    g.beginPath();
    g.arc(x, y, r * 0.38, 0, TAU);
    g.stroke();

    const phase = (t * 0.8) % 1;
    g.strokeStyle = `rgba(255, 204, 120, ${0.55 * (1 - phase)})`;
    g.lineWidth = r * 0.08 * (1 - phase) + 1;
    g.beginPath();
    g.arc(x, y, r * (1.02 + phase * 0.35), 0, TAU);
    g.stroke();
  }

  /** 游標預覽：合法點顯示半透明棋子，非法點顯示紅色 × */
  #drawHover(g) {
    const { point, color, legal } = this.hover;
    const [x, y] = this.#center(point);
    const r = this.layout.r;
    if (legal) {
      this.#drawStone(g, color, point, x, y, 1, 0.5);
      return;
    }
    const k = r * 0.42;
    g.strokeStyle = 'rgba(230, 48, 40, 0.9)';
    g.lineWidth = r * 0.16;
    g.lineCap = 'round';
    g.beginPath();
    g.moveTo(x - k, y - k);
    g.lineTo(x + k, y + k);
    g.moveTo(x + k, y - k);
    g.lineTo(x - k, y + k);
    g.stroke();
  }
}
