/**
 * renderer.js — 以 Canvas 2D 繪製棋盤、棋子與所有下棋動畫
 *
 * - 依 devicePixelRatio 調整畫布實際像素，確保高解析度螢幕上線條清晰
 * - 棋墩（木紋、厚度、陰影）、網格、座標先畫到離屏畫布快取，每幀只需貼圖
 * - 黑子、白子（蛤碁石紋理）與陰影預先繪製成貼圖
 * - 動畫（落子回彈與漣漪、提子飄散、非法手閃紅、開局、地盤浮現）以 tween.js 驅動
 * - FxLayer：全螢幕的粒子圖層（提子粒子飛向計數器、勝利彩帶）
 */
import { BLACK, WHITE, EMPTY, COLUMN_LABELS } from './rules.js';
import { tween, ease, motion } from './tween.js';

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

/** 星位（九路盤為四個三三與天元） */
function starPoints(size) {
  if (size < 9) return [];
  const edge = size >= 13 ? 3 : 2;
  const far = size - 1 - edge;
  const mid = (size - 1) / 2;
  return [[edge, edge], [far, edge], [mid, mid], [edge, far], [far, far]];
}

/** 從陣列中移除某個元素 */
function removeItem(list, item) {
  const i = list.indexOf(item);
  if (i >= 0) list.splice(i, 1);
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
    this.analysis = null;        // 電腦思考中的分析：{ candidates:[{point,label}], ownership } 
    this.options = { showCoords: true, atariWarning: true };
    this.layout = null;

    // 動畫狀態
    this.stoneFx = new Map();    // 正在落下的棋子：point → { scale, alpha, lift }
    this.ghosts = [];            // 被提走、正在消失的棋子
    this.ripples = [];           // 落子漣漪
    this.flashes = [];           // 非法手閃紅
    this.territoryScale = null;  // 地盤小方塊浮現的縮放
    this.intro = null;           // 開局動畫進度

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

  /**
   * 電腦的分析（AI 視角）：候選點與每點歸屬預測；傳入 null 清除。
   * @param {{candidates:{point:number,label:string}[], ownership:Float32Array|null}|null} analysis
   *   ownership：+1 必屬黑、-1 必屬白
   */
  setAnalysis(analysis) {
    this.analysis = analysis;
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
  /* 動畫                                                              */
  /* ---------------------------------------------------------------- */

  /** 開局：棋墩浮現 → 網格線依序由中央向兩端畫出 → 星位彈出、座標與棋子淡入 */
  playIntro() {
    const n = this.size;
    const st = { slab: 0, lines: new Float32Array(n * 2), stars: 0, coords: 0, stones: 0 };
    this.intro = st;
    const jobs = [tween({ duration: 520, onUpdate: (v) => { st.slab = v; } })];
    for (let i = 0; i < n; i++) {
      for (const k of [i * 2, i * 2 + 1]) {
        jobs.push(tween({ delay: 220 + i * 45, duration: 420, easing: ease.inOutCubic, onUpdate: (v) => { st.lines[k] = v; } }));
      }
    }
    const after = 220 + n * 45 + 120;
    jobs.push(tween({ delay: after, duration: 420, easing: ease.outBack, onUpdate: (v) => { st.stars = v; } }));
    jobs.push(tween({ delay: after, duration: 480, onUpdate: (v) => { st.coords = v; } }));
    jobs.push(tween({ delay: after + 80, duration: 420, onUpdate: (v) => { st.stones = v; } }));
    return Promise.all(jobs).then(() => {
      if (this.intro === st) this.intro = null;
    });
  }

  /** 落子：從稍大、半透明的狀態落下，ease-out-back 回彈，並泛起一圈漣漪 */
  placeStone(point) {
    const fx = { scale: 1.3, alpha: 0.35, lift: 1 };
    this.stoneFx.set(point, fx);
    const ripple = { point, p: -1 };
    this.ripples.push(ripple);
    tween({ delay: 120, duration: 700, onUpdate: (v) => { ripple.p = v; } }).then(() => removeItem(this.ripples, ripple));
    tween({ duration: 180, onUpdate: (v) => { fx.alpha = 0.35 + 0.65 * v; } });
    return tween({
      duration: 340,
      easing: ease.outBack,
      onUpdate: (v) => {
        fx.scale = 1.3 - 0.3 * v;
        fx.lift = Math.max(0, 1 - v);
      },
    }).then(() => {
      if (this.stoneFx.get(point) === fx) this.stoneFx.delete(point);
    });
  }

  /**
   * 提子：被提的子依序（間隔 60ms）縮小、淡出、往上飄。
   * 每顆子消失時以它最後的畫面位置呼叫 onEach（用來產生飛向計數器的粒子）。
   */
  captureStones(points, color, onEach) {
    const r = this.layout.r;
    return Promise.all(points.map((point, i) => {
      const ghost = { point, color, scale: 1, alpha: 1, dy: 0 };
      this.ghosts.push(ghost);
      return tween({
        delay: 140 + i * 60,
        duration: 420,
        easing: ease.outQuad,
        onUpdate: (v) => {
          ghost.scale = 1 - 0.4 * v;
          ghost.alpha = 1 - v;
          ghost.dy = -v * r * 1.1;
        },
      }).then(() => {
        removeItem(this.ghosts, ghost);
        const pos = this.pointToClient(point);
        onEach({ x: pos.x, y: pos.y - pos.r * 1.1 });
      });
    }));
  }

  /** 非法手：該點閃紅三下（關閉動畫時改為短暫顯示靜態紅圈） */
  flashIllegal(point) {
    const flash = { point, p: 1 / 6 };
    this.flashes.push(flash);
    if (!motion.enabled) {
      setTimeout(() => removeItem(this.flashes, flash), 600);
      return;
    }
    tween({ duration: 650, easing: ease.linear, onUpdate: (v) => { flash.p = v; } }).then(() => removeItem(this.flashes, flash));
  }

  /** 終局：地盤以小方塊從棋盤中央向外逐格浮現 */
  revealTerritory() {
    const n = this.size;
    const center = (n - 1) / 2;
    const scale = new Float32Array(n * n).fill(1);
    const jobs = [];
    for (let p = 0; p < n * n; p++) {
      if (!this.owner || this.owner[p] === EMPTY) continue;
      if (this.cells[p] !== EMPTY && !this.dead.has(p)) continue;
      scale[p] = 0;
      const dist = Math.hypot((p % n) - center, Math.floor(p / n) - center);
      jobs.push(tween({ delay: dist * 110, duration: 420, easing: ease.outBack, onUpdate: (v) => { scale[p] = v; } }));
    }
    this.territoryScale = scale;
    return Promise.all(jobs).then(() => {
      if (this.territoryScale === scale) this.territoryScale = null;
    });
  }

  /* ---------------------------------------------------------------- */
  /* 靜態圖層：棋墩、網格、星位、座標                                  */
  /* ---------------------------------------------------------------- */

  #buildStatic() {
    const L = this.layout;
    this.slabLayer = makeCanvas(L.px);
    this.#drawSlab(this.slabLayer.getContext('2d'));
    this.coordsLayer = makeCanvas(L.px);
    if (this.options.showCoords) this.#drawCoords(this.coordsLayer.getContext('2d'));

    const c = makeCanvas(L.px);
    const g = c.getContext('2d');
    g.drawImage(this.slabLayer, 0, 0);
    this.#drawLines(g, null);
    this.#drawStars(g, 1);
    g.drawImage(this.coordsLayer, 0, 0);
    this.staticLayer = c;
  }

  /** 棋墩：投影、前緣厚度、木紋正面、倒角 */
  #drawSlab(g) {
    const L = this.layout;
    const radius = L.face * 0.012;

    g.save();
    g.shadowColor = 'rgba(0, 0, 0, 0.6)';
    g.shadowBlur = L.px * 0.045;
    g.shadowOffsetY = L.px * 0.02;
    g.fillStyle = '#5a3a14';
    roundRectPath(g, L.x0, L.y0, L.face, L.face + L.thick, radius);
    g.fill();
    g.restore();

    const side = g.createLinearGradient(0, L.y0 + L.face - radius, 0, L.y0 + L.face + L.thick);
    side.addColorStop(0, '#b98443');
    side.addColorStop(0.35, '#96652c');
    side.addColorStop(1, '#5e3c15');
    g.fillStyle = side;
    roundRectPath(g, L.x0, L.y0, L.face, L.face + L.thick, radius);
    g.fill();

    g.save();
    roundRectPath(g, L.x0, L.y0, L.face, L.face, radius);
    g.clip();
    this.#drawWood(g, L.x0, L.y0, L.face);
    g.restore();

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

  /**
   * 網格線；progress 為每條線的完成度（開局動畫用，線由中央向兩端延伸），null 表示全部畫完。
   * 第 i 條橫線的進度在 progress[2i]，第 i 條直線在 progress[2i + 1]。
   */
  #drawLines(g, progress) {
    const L = this.layout;
    const n = this.size;
    const last = n - 1;
    g.strokeStyle = 'rgba(38, 22, 8, 0.82)';
    g.lineCap = 'butt';
    for (let i = 0; i < n; i++) {
      const edge = i === 0 || i === last;          // 外框線較粗
      g.lineWidth = edge ? L.lineWidth * 2 : L.lineWidth;
      const half = edge ? L.lineWidth : 0;
      const x1 = L.xs[0] - half;
      const x2 = L.xs[last] + half;
      const y1 = L.ys[0] - half;
      const y2 = L.ys[last] + half;
      const mx = (x1 + x2) / 2;
      const my = (y1 + y2) / 2;
      const ph = progress ? progress[i * 2] : 1;
      const pv = progress ? progress[i * 2 + 1] : 1;
      g.beginPath();
      if (ph > 0) {
        g.moveTo(mx - (mx - x1) * ph, L.ys[i]);
        g.lineTo(mx + (x2 - mx) * ph, L.ys[i]);
      }
      if (pv > 0) {
        g.moveTo(L.xs[i], my - (my - y1) * pv);
        g.lineTo(L.xs[i], my + (y2 - my) * pv);
      }
      g.stroke();
    }
  }

  /** 星位（scale 供開局動畫彈出使用） */
  #drawStars(g, scale) {
    const L = this.layout;
    if (scale <= 0) return;
    g.fillStyle = 'rgba(38, 22, 8, 0.9)';
    for (const [sx, sy] of starPoints(this.size)) {
      g.beginPath();
      g.arc(L.xs[sx], L.ys[sy], Math.max(2, L.cell * 0.085) * scale, 0, TAU);
      g.fill();
    }
  }

  /** 座標：上下為 A–J（跳過 I），左右為 1–9 */
  #drawCoords(g) {
    const L = this.layout;
    const n = this.size;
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

  /**
   * 在 (x, y) 畫一顆棋子與投影。
   * lift 表示離盤面的高度（0–1）：越高投影越遠、越淡。
   */
  #drawStone(g, color, point, x, y, scale = 1, alpha = 1, lift = 0) {
    const r = this.layout.r;
    const shadow = this.sprites.shadow;
    const sprite = this.#sprite(color, point);
    const offset = 1 + lift * 2.2;
    const sw = shadow.width * scale * (1 + lift * 0.25);
    g.globalAlpha = alpha * (1 - lift * 0.5);
    g.drawImage(shadow, x - sw / 2 + r * 0.1 * offset, y - sw / 2 + r * 0.16 * offset, sw, sw);
    g.globalAlpha = alpha;
    const s = sprite.width * scale;
    g.drawImage(sprite, x - s / 2, y - s / 2, s, s);
    g.globalAlpha = 1;
  }

  #draw(t) {
    const g = this.ctx;
    const L = this.layout;
    g.clearRect(0, 0, L.px, L.px);

    const intro = this.intro;
    if (intro) {
      // 開局動畫：整塊棋盤由略小、略低處浮現
      const s = 0.96 + 0.04 * intro.slab;
      const c = L.px / 2;
      g.save();
      g.translate(c, c + (1 - intro.slab) * L.px * 0.02);
      g.scale(s, s);
      g.translate(-c, -c);
      g.globalAlpha = intro.slab;
      g.drawImage(this.slabLayer, 0, 0);
      g.globalAlpha = 1;
      this.#drawLines(g, intro.lines);
      this.#drawStars(g, intro.stars);
      g.globalAlpha = intro.coords;
      g.drawImage(this.coordsLayer, 0, 0);
      g.globalAlpha = 1;
    } else {
      g.drawImage(this.staticLayer, 0, 0);
    }
    const stonesAlpha = intro ? intro.stones : 1;

    // 地盤（空點上的小方塊）
    if (this.owner) {
      for (let p = 0; p < this.cells.length; p++) {
        if (this.owner[p] !== EMPTY && this.cells[p] === EMPTY) this.#drawTerritory(g, p, this.owner[p]);
      }
    }

    // AI 視角：空點上的地盤預測（漸層色）
    if (this.analysis?.ownership && !intro) this.#drawOwnership(g, this.analysis.ownership, false);

    // 棋子（含落下中的動畫），死子半透明並在上方畫地盤標記
    for (let p = 0; p < this.cells.length; p++) {
      const color = this.cells[p];
      if (color === EMPTY) continue;
      const [x, y] = this.#center(p);
      const fx = this.stoneFx.get(p);
      const isDead = this.dead.has(p);
      const alpha = (isDead ? 0.45 : 1) * stonesAlpha * (fx ? fx.alpha : 1);
      this.#drawStone(g, color, p, x, y, fx ? fx.scale : 1, alpha, fx ? fx.lift : 0);
      if (isDead && this.owner && this.owner[p] !== EMPTY) this.#drawTerritory(g, p, this.owner[p]);
    }

    // 被提走、正在消失的棋子
    for (const ghost of this.ghosts) {
      const [x, y] = this.#center(ghost.point);
      this.#drawStone(g, ghost.color, ghost.point, x, y + ghost.dy, ghost.scale, ghost.alpha);
    }

    if (intro) {
      g.restore();
      return;
    }
    if (this.analysis) {
      // 預測會被吃掉的棋子：上方畫對方顏色的小方塊
      if (this.analysis.ownership) this.#drawOwnership(g, this.analysis.ownership, true);
      this.#drawCandidates(g, this.analysis.candidates);
    }
    if (this.options.atariWarning) this.#drawAtari(g, t);
    if (this.lastMove >= 0 && this.cells[this.lastMove] !== EMPTY) this.#drawLastMove(g, t);
    if (this.hover) this.#drawHover(g);
    for (const ripple of this.ripples) if (ripple.p >= 0) this.#drawRipple(g, ripple);
    for (const flash of this.flashes) this.#drawFlash(g, flash);
  }

  /** 地盤標記：圓角小方塊（浮現動畫時依 territoryScale 縮放） */
  #drawTerritory(g, point, owner) {
    const scale = this.territoryScale ? this.territoryScale[point] : 1;
    if (scale <= 0) return;
    const [x, y] = this.#center(point);
    const s = this.layout.cell * 0.3 * scale;
    g.fillStyle = owner === BLACK ? 'rgba(18, 18, 20, 0.78)' : 'rgba(252, 249, 240, 0.9)';
    g.strokeStyle = owner === BLACK ? 'rgba(255, 255, 255, 0.12)' : 'rgba(0, 0, 0, 0.18)';
    g.lineWidth = Math.max(1, this.layout.dpr * 0.75);
    roundRectPath(g, x - s / 2, y - s / 2, s, s, s * 0.22);
    g.fill();
    g.stroke();
  }

  /**
   * 地盤預測：空點畫柔和的圓形漸層（黑方偏暗、白方偏亮，越確定越明顯）；
   * onStones 為 true 時改為在「預測會被吃」的棋子上畫對方顏色的小方塊
   */
  #drawOwnership(g, ownership, onStones) {
    const cell = this.layout.cell;
    for (let p = 0; p < this.cells.length; p++) {
      const o = ownership[p];
      const color = this.cells[p];
      const [x, y] = this.#center(p);
      if (onStones) {
        if (color === EMPTY || Math.abs(o) < 0.6) continue;
        if ((color === BLACK && o > 0) || (color === WHITE && o < 0)) continue;
        const s = cell * 0.26;
        g.fillStyle = o > 0 ? 'rgba(18, 18, 20, 0.7)' : 'rgba(252, 249, 240, 0.85)';
        roundRectPath(g, x - s / 2, y - s / 2, s, s, s * 0.22);
        g.fill();
        continue;
      }
      if (color !== EMPTY || Math.abs(o) < 0.12) continue;
      const a = Math.min(1, Math.abs(o)) * 0.5;
      const rgb = o > 0 ? '20, 20, 24' : '255, 252, 242';
      const grad = g.createRadialGradient(x, y, 0, x, y, cell * 0.55);
      grad.addColorStop(0, `rgba(${rgb}, ${a})`);
      grad.addColorStop(1, `rgba(${rgb}, 0)`);
      g.fillStyle = grad;
      g.fillRect(x - cell * 0.55, y - cell * 0.55, cell * 1.1, cell * 1.1);
    }
  }

  /** 候選點：淡淡的圓圈與文字（第一名用較明顯的顏色） */
  #drawCandidates(g, candidates) {
    const r = this.layout.r;
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    candidates.forEach(({ point, label }, i) => {
      if (point < 0 || this.cells[point] !== EMPTY) return;
      const [x, y] = this.#center(point);
      const best = i === 0;
      g.fillStyle = best ? 'rgba(70, 190, 255, 0.32)' : 'rgba(180, 225, 255, 0.2)';
      g.strokeStyle = best ? 'rgba(120, 210, 255, 0.85)' : 'rgba(200, 235, 255, 0.55)';
      g.lineWidth = Math.max(1, r * 0.08);
      g.beginPath();
      g.arc(x, y, r * 0.82, 0, TAU);
      g.fill();
      g.stroke();
      g.fillStyle = best ? 'rgba(10, 30, 45, 0.95)' : 'rgba(10, 30, 45, 0.75)';
      g.font = `700 ${Math.round(r * (label.length > 3 ? 0.52 : 0.62))}px system-ui, sans-serif`;
      g.fillText(label, x, y + r * 0.03);
    });
  }

  /** 叫吃警示：只剩一氣的棋子外圍微微閃爍的紅光 */
  #drawAtari(g, t) {
    if (!this.atari.size) return;
    const r = this.layout.r;
    const pulse = motion.enabled ? 0.5 + 0.5 * Math.sin(t * 5) : 0.6;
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
    const fx = this.stoneFx.get(p);
    const scale = fx ? fx.scale : 1;
    g.strokeStyle = this.cells[p] === BLACK ? 'rgba(255, 255, 255, 0.85)' : 'rgba(20, 20, 20, 0.7)';
    g.lineWidth = r * 0.1;
    g.beginPath();
    g.arc(x, y, r * 0.38 * scale, 0, TAU);
    g.stroke();
    if (!motion.enabled) return;

    const phase = (t * 0.8) % 1;
    g.strokeStyle = `rgba(255, 204, 120, ${0.55 * (1 - phase)})`;
    g.lineWidth = r * 0.08 * (1 - phase) + 1;
    g.beginPath();
    g.arc(x, y, r * (1.02 + phase * 0.35) * scale, 0, TAU);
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

  /** 落子漣漪：向外擴散並淡出的光圈 */
  #drawRipple(g, { point, p }) {
    const [x, y] = this.#center(point);
    const r = this.layout.r;
    g.strokeStyle = `rgba(255, 238, 200, ${0.5 * (1 - p)})`;
    g.lineWidth = r * 0.14 * (1 - p) + 1;
    g.beginPath();
    g.arc(x, y, r * (1 + p * 1.5), 0, TAU);
    g.stroke();
  }

  /** 非法手：紅色圓形閃爍三下 */
  #drawFlash(g, { point, p }) {
    const [x, y] = this.#center(point);
    const r = this.layout.r;
    const a = Math.abs(Math.sin(p * Math.PI * 3)) * (1 - p * 0.4);
    g.fillStyle = `rgba(235, 52, 40, ${0.45 * a})`;
    g.strokeStyle = `rgba(255, 90, 70, ${0.9 * a})`;
    g.lineWidth = r * 0.1;
    g.beginPath();
    g.arc(x, y, r * 0.92, 0, TAU);
    g.fill();
    g.stroke();
  }
}

/* ==================================================================== */
/* 全螢幕粒子圖層                                                        */
/* ==================================================================== */

const CONFETTI_COLORS = ['#e6c07b', '#f6ead2', '#d9534f', '#5fb7a8', '#7d9be0', '#f0a35e'];

export class FxLayer {
  /** @param {HTMLCanvasElement} canvas 固定鋪滿視窗、不接收滑鼠事件的畫布 */
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.particles = [];
    this.confettiPieces = [];
    this.running = false;
    this.last = 0;
    window.addEventListener('resize', () => this.#resize());
    this.#resize();
  }

  #resize() {
    this.dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.round(window.innerWidth * this.dpr);
    this.canvas.height = Math.round(window.innerHeight * this.dpr);
  }

  /**
   * 提子粒子：從 from 沿弧線飛向 to（皆為視窗座標），第一顆抵達時呼叫 onArrive。
   * @param {number} color 被提棋子的顏色，決定粒子色調
   */
  burst(from, to, color, onArrive) {
    if (!motion.enabled) {
      onArrive();
      return;
    }
    const now = performance.now();
    const tint = color === WHITE ? '255, 238, 205' : '150, 172, 220';
    for (let i = 0; i < 14; i++) {
      const angle = Math.random() * TAU;
      this.particles.push({
        x0: from.x + Math.cos(angle) * 8,
        y0: from.y + Math.sin(angle) * 8,
        cx: (from.x + to.x) / 2 + Math.cos(angle) * 90,
        cy: Math.min(from.y, to.y) - 60 - Math.random() * 140,
        x1: to.x + (Math.random() - 0.5) * 12,
        y1: to.y + (Math.random() - 0.5) * 12,
        start: now + i * 16,
        duration: i === 0 ? 620 : 640 + Math.random() * 260,
        size: 1.6 + Math.random() * 2.4,
        tint,
        onArrive: i === 0 ? onArrive : null,
      });
    }
    this.#run();
  }

  /** 勝利彩帶：從畫面左右兩側噴出，受重力飄落 */
  confetti() {
    if (!motion.enabled) return;
    const w = window.innerWidth;
    const h = window.innerHeight;
    const now = performance.now();
    for (let i = 0; i < 180; i++) {
      const fromLeft = i % 2 === 0;
      this.confettiPieces.push({
        x: fromLeft ? -10 : w + 10,
        y: h * (0.55 + Math.random() * 0.3),
        vx: (fromLeft ? 1 : -1) * (300 + Math.random() * 560),
        vy: -(620 + Math.random() * 640),
        w: 6 + Math.random() * 6,
        h: 10 + Math.random() * 8,
        rot: Math.random() * TAU,
        vr: (Math.random() - 0.5) * 12,
        flip: Math.random() * TAU,
        vflip: 5 + Math.random() * 8,
        color: CONFETTI_COLORS[i % CONFETTI_COLORS.length],
        born: now + Math.random() * 350,
        life: 3600 + Math.random() * 1400,
      });
    }
    this.#run();
  }

  #run() {
    if (this.running) return;
    this.running = true;
    this.last = performance.now();
    requestAnimationFrame(this.#frame);
  }

  #frame = (now) => {
    const dt = Math.min(0.05, (now - this.last) / 1000);
    this.last = now;
    const g = this.ctx;
    g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    g.clearRect(0, 0, window.innerWidth, window.innerHeight);

    // 提子粒子：二次貝茲曲線路徑，加法混色產生光暈
    g.globalCompositeOperation = 'lighter';
    this.particles = this.particles.filter((pt) => {
      const t = (now - pt.start) / pt.duration;
      if (t < 0) return true;
      if (t >= 1) {
        pt.onArrive?.();
        return false;
      }
      const e = ease.inOutCubic(t);
      const u = 1 - e;
      const x = u * u * pt.x0 + 2 * u * e * pt.cx + e * e * pt.x1;
      const y = u * u * pt.y0 + 2 * u * e * pt.cy + e * e * pt.y1;
      const a = Math.min(1, (1 - t) * 5);
      g.fillStyle = `rgba(${pt.tint}, ${0.18 * a})`;
      g.beginPath();
      g.arc(x, y, pt.size * 3, 0, TAU);
      g.fill();
      g.fillStyle = `rgba(${pt.tint}, ${0.95 * a})`;
      g.beginPath();
      g.arc(x, y, pt.size, 0, TAU);
      g.fill();
      return true;
    });
    g.globalCompositeOperation = 'source-over';

    // 彩帶：重力、空氣阻力、左右飄動與翻面
    this.confettiPieces = this.confettiPieces.filter((c) => {
      const age = now - c.born;
      if (age < 0) return true;
      if (age > c.life) return false;
      c.vy = Math.min(c.vy + 1300 * dt, 240);
      c.vx *= 1 - 1.4 * dt;
      c.flip += c.vflip * dt;
      c.rot += c.vr * dt;
      c.x += (c.vx + Math.sin(c.flip) * 40) * dt;
      c.y += c.vy * dt;
      g.save();
      g.globalAlpha = Math.min(1, (c.life - age) / 600);
      g.translate(c.x, c.y);
      g.rotate(c.rot);
      g.scale(1, Math.cos(c.flip));
      g.fillStyle = c.color;
      g.fillRect(-c.w / 2, -c.h / 2, c.w, c.h);
      g.restore();
      return true;
    });

    if (this.particles.length || this.confettiPieces.length) {
      requestAnimationFrame(this.#frame);
    } else {
      this.running = false;
      g.clearRect(0, 0, window.innerWidth, window.innerHeight);
    }
  };
}
