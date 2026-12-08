/**
 * audio.js — 以 Web Audio API 即時合成所有音效與背景音樂（不使用任何音檔）
 *
 * 訊號流程：
 *   音效 → sfxBus ─┬────────────→ master → 壓縮器 → 喇叭
 *   音樂 → bgmBus ─┤              ↑
 *                  └→ 殘響送出 → ConvolverNode（程式產生的脈衝響應）
 *
 * 瀏覽器規定 AudioContext 必須在使用者第一次互動後才能啟動，因此由 unlock() 建立。
 */

/** 五聲音階：宮、商、角、徵、羽（相對主音的半音數） */
const PENTATONIC = [0, 2, 4, 7, 9];
/** 主音 D4 的 MIDI 編號 */
const TONIC = 62;
const TEMPO = 66;
const BEAT = 60 / TEMPO;

const midiToFreq = (midi) => 440 * 2 ** ((midi - 69) / 12);

/** 五聲音階第 degree 級（0 為 D4，可為負數或跨八度）→ MIDI 編號 */
function scaleNote(degree) {
  const octave = Math.floor(degree / 5);
  return TONIC + octave * 12 + PENTATONIC[degree - octave * 5];
}

/** 固定種子亂數，讓背景音樂每次都是同一首曲子 */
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

/** 和弦進行：每個和弦兩小節，全部由五聲音階內的音組成 */
const CHORDS = [
  { root: 38, pad: [50, 57, 64, 66] }, // D（加九）
  { root: 35, pad: [47, 54, 57, 62] }, // Bm7
  { root: 40, pad: [52, 59, 62, 66] }, // Em7（省略三音）
  { root: 33, pad: [45, 52, 59, 64] }, // Asus2
  { root: 42, pad: [54, 57, 62, 64] }, // D/F#
  { root: 35, pad: [47, 54, 57, 64] }, // Bm11
  { root: 40, pad: [52, 57, 59, 62] }, // Esus4
  { root: 33, pad: [45, 52, 57, 59] }, // Asus2 → 回到 D
];

/** 旋律節奏型（單位：拍，每組合計 8 拍 = 兩小節） */
const RHYTHMS = [
  [1, 1, 2, 1, 1, 2],
  [1.5, 0.5, 1, 1, 2, 2],
  [2, 1, 1, 4],
  [1, 0.5, 0.5, 2, 1, 1, 2],
  [3, 1, 2, 2],
  [0.5, 0.5, 1, 2, 0.5, 0.5, 1, 2],
];
/** 旋律音級的移動方式（以級進為主，偶爾跳進） */
const STEPS = [-2, -1, -1, -1, 0, 1, 1, 1, 2, 3, -3];

export class AudioEngine {
  constructor() {
    this.ctx = null;
    this.levels = { bgmVolume: 0.6, sfxVolume: 0.8, bgmMuted: false, sfxMuted: false };
    this.pluckCache = new Map();
    this.song = null;
    this.musicTimer = 0;
  }

  /** 第一次使用者互動時呼叫：建立 AudioContext 與所有共用節點 */
  unlock() {
    if (this.ctx) {
      this.ctx.resume();
      return;
    }
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;
    const ctx = new Ctx();
    this.ctx = ctx;

    const compressor = ctx.createDynamicsCompressor();
    compressor.threshold.value = -14;
    compressor.ratio.value = 3;
    compressor.connect(ctx.destination);
    this.master = ctx.createGain();
    this.master.gain.value = 0.9;
    this.master.connect(compressor);

    // 殘響
    const reverb = ctx.createConvolver();
    reverb.buffer = this.#impulseResponse(3.2, 2.8);
    const reverbReturn = ctx.createGain();
    reverbReturn.gain.value = 0.8;
    reverb.connect(reverbReturn).connect(this.master);

    // 音樂與音效各自一條匯流排，方便分開調整音量
    this.bgmBus = ctx.createGain();
    this.sfxBus = ctx.createGain();
    this.bgmBus.connect(this.master);
    this.sfxBus.connect(this.master);
    const bgmSend = ctx.createGain();
    bgmSend.gain.value = 0.6;
    this.bgmBus.connect(bgmSend).connect(reverb);
    const sfxSend = ctx.createGain();
    sfxSend.gain.value = 0.18;
    this.sfxBus.connect(sfxSend).connect(reverb);

    // 一秒白噪音，給落子等音效使用
    this.noise = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate);
    const data = this.noise.getChannelData(0);
    for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1;

    this.#applyLevels(0);

    // 切到背景分頁時暫停，回來時無縫繼續
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) ctx.suspend();
      else ctx.resume();
    });
  }

  /** 設定音量與靜音（0–1），會平滑過渡 */
  setLevels(levels) {
    Object.assign(this.levels, levels);
    if (this.ctx) this.#applyLevels(0.08);
  }

  #applyLevels(smoothing) {
    const { bgmVolume, sfxVolume, bgmMuted, sfxMuted } = this.levels;
    const now = this.ctx.currentTime;
    this.bgmBus.gain.setTargetAtTime(bgmMuted ? 0 : bgmVolume * 0.8, now, smoothing || 0.001);
    this.sfxBus.gain.setTargetAtTime(sfxMuted ? 0 : sfxVolume, now, smoothing || 0.001);
  }

  get #sfxOn() {
    return Boolean(this.ctx) && !this.levels.sfxMuted && this.levels.sfxVolume > 0;
  }

  /* ---------------------------------------------------------------- */
  /* 合成用的基本零件                                                  */
  /* ---------------------------------------------------------------- */

  /** 程式產生的殘響脈衝響應：衰減的立體聲雜訊，經一階低通讓尾音較溫暖 */
  #impulseResponse(duration, decay) {
    const ctx = this.ctx;
    const length = Math.floor(ctx.sampleRate * duration);
    const preDelay = Math.floor(ctx.sampleRate * 0.02);
    const buffer = ctx.createBuffer(2, length, ctx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const d = buffer.getChannelData(ch);
      let lp = 0;
      for (let i = preDelay; i < length; i++) {
        lp += (Math.random() * 2 - 1 - lp) * 0.4;
        d[i] = lp * (1 - i / length) ** decay;
      }
    }
    return buffer;
  }

  /**
   * Karplus-Strong 撥弦合成（類似古箏、木琴的撥弦音色）。
   * 以低通雜訊激發一條延遲線，每個週期取相鄰兩點平均並乘上衰減；
   * 延遲長度的小數部分用一階全通濾波器補償，讓高音也準確。
   * @param {number} midi 音高
   * @param {number} t60 衰減到 -60dB 的秒數
   * @param {number} bright 激發雜訊的明亮度（0–1）
   */
  #pluckBuffer(midi, t60 = 2.6, bright = 0.5) {
    const key = `${midi}|${t60}|${bright}`;
    const cached = this.pluckCache.get(key);
    if (cached) return cached;

    const sr = this.ctx.sampleRate;
    const freq = midiToFreq(midi);
    const length = Math.floor(sr * Math.min(t60 + 0.3, 4.5));
    const buffer = this.ctx.createBuffer(1, length, sr);
    const out = buffer.getChannelData(0);

    const period = sr / freq;
    const n = Math.max(2, Math.floor(period - 0.5));
    const frac = period - 0.5 - n;
    const c = (1 - frac) / (1 + frac);
    const loss = 0.001 ** (1 / (freq * t60)); // 每個週期的衰減量

    const line = new Float32Array(n);
    let lp = 0;
    let peak = 0;
    for (let i = 0; i < n; i++) {
      lp += (Math.random() * 2 - 1 - lp) * bright;
      line[i] = lp;
      peak = Math.max(peak, Math.abs(lp));
    }
    for (let i = 0; i < n; i++) line[i] /= peak || 1;

    let idx = 0;
    let prev = 0;
    let apIn = 0;
    let apOut = 0;
    for (let i = 0; i < length; i++) {
      const cur = line[idx];
      out[i] = cur;
      const avg = loss * 0.5 * (cur + prev);
      prev = cur;
      const ap = c * avg + apIn - c * apOut;
      apIn = avg;
      apOut = ap;
      line[idx] = ap;
      idx = idx + 1 === n ? 0 : idx + 1;
    }
    // 結尾 30ms 淡出，避免爆音
    const fade = Math.floor(sr * 0.03);
    for (let i = 0; i < fade; i++) out[length - 1 - i] *= i / fade;

    this.pluckCache.set(key, buffer);
    return buffer;
  }

  /** 播放一個撥弦音 */
  #pluck(midi, time, { gain = 0.3, t60 = 2.6, bright = 0.5, pan = 0, bus = this.bgmBus } = {}) {
    const ctx = this.ctx;
    const src = ctx.createBufferSource();
    src.buffer = this.#pluckBuffer(midi, t60, bright);
    const g = ctx.createGain();
    g.gain.value = gain;
    const p = ctx.createStereoPanner();
    p.pan.value = pan;
    src.connect(g).connect(p).connect(bus);
    src.start(time);
  }

  /** 柔和的 pad：每個音由兩個微失諧的振盪器組成，經低通濾波，慢起慢收 */
  #pad(notes, time, duration) {
    const ctx = this.ctx;
    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.value = 820;
    filter.Q.value = 0.6;
    const env = ctx.createGain();
    const attack = 2.2;
    const release = 2.8;
    env.gain.setValueAtTime(0, time);
    env.gain.linearRampToValueAtTime(0.05, time + attack);
    env.gain.setValueAtTime(0.05, time + duration);
    env.gain.linearRampToValueAtTime(0, time + duration + release);
    filter.connect(env).connect(this.bgmBus);
    for (const midi of notes) {
      for (const [type, detune] of [['sawtooth', -6], ['triangle', 7]]) {
        const osc = ctx.createOscillator();
        osc.type = type;
        osc.frequency.value = midiToFreq(midi);
        osc.detune.value = detune;
        osc.connect(filter);
        osc.start(time);
        osc.stop(time + duration + release + 0.1);
      }
    }
  }

  /** 簡單的包絡：在 time 時快速起音、指數衰減 */
  #envelope(param, time, peak, attack, decay) {
    param.setValueAtTime(0.0001, time);
    param.exponentialRampToValueAtTime(peak, time + attack);
    param.exponentialRampToValueAtTime(0.0001, time + attack + decay);
  }

  /** 清亮的鈴聲（正弦波加上三倍頻泛音） */
  #bell(freq, time, gain, decay = 0.35) {
    const ctx = this.ctx;
    for (const [mult, level] of [[1, 1], [3, 0.25]]) {
      const osc = ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.value = freq * mult;
      const g = ctx.createGain();
      this.#envelope(g.gain, time, gain * level, 0.004, decay / mult);
      osc.connect(g).connect(this.sfxBus);
      osc.start(time);
      osc.stop(time + decay + 0.05);
    }
  }

  /* ---------------------------------------------------------------- */
  /* 音效                                                              */
  /* ---------------------------------------------------------------- */

  /** 落子：帶通噪音脈衝模擬「啪」，加上木頭共鳴與低頻的「咚」，每次音高略有不同 */
  stone() {
    if (!this.#sfxOn) return;
    const ctx = this.ctx;
    const t = ctx.currentTime + 0.005;
    const v = 1 + (Math.random() - 0.5) * 0.14;

    const noise = ctx.createBufferSource();
    noise.buffer = this.noise;
    const click = ctx.createBiquadFilter();
    click.type = 'bandpass';
    click.frequency.value = 2700 * v;
    click.Q.value = 1.4;
    const clickGain = ctx.createGain();
    this.#envelope(clickGain.gain, t, 0.9, 0.0015, 0.05);
    noise.connect(click).connect(clickGain).connect(this.sfxBus);

    const wood = ctx.createBiquadFilter();
    wood.type = 'bandpass';
    wood.frequency.value = 1050 * v;
    wood.Q.value = 9;
    const woodGain = ctx.createGain();
    this.#envelope(woodGain.gain, t, 1.6, 0.002, 0.09);
    noise.connect(wood).connect(woodGain).connect(this.sfxBus);
    noise.start(t, Math.random() * 0.8, 0.2);

    const thump = ctx.createOscillator();
    thump.type = 'sine';
    thump.frequency.setValueAtTime(185 * v, t);
    thump.frequency.exponentialRampToValueAtTime(68 * v, t + 0.09);
    const thumpGain = ctx.createGain();
    this.#envelope(thumpGain.gain, t, 0.55, 0.003, 0.13);
    thump.connect(thumpGain).connect(this.sfxBus);
    thump.start(t);
    thump.stop(t + 0.2);
  }

  /**
   * 提子：連續、清亮的小音符（間隔 60ms，配合提子動畫），音高隨提子數遞增。
   * @param {number} count 提子數
   * @param {number} delay 第一個音延遲的秒數
   */
  capture(count, delay = 0) {
    if (!this.#sfxOn) return;
    const t = this.ctx.currentTime + 0.01 + delay;
    const notes = Math.min(count, 12);
    for (let i = 0; i < notes; i++) {
      this.#bell(midiToFreq(scaleNote(5 + i)), t + i * 0.06, 0.22);
    }
  }

  /** 非法手：低沉短促的兩下提示音 */
  illegal() {
    if (!this.#sfxOn) return;
    const ctx = this.ctx;
    const t = ctx.currentTime + 0.005;
    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.value = 650;
    filter.connect(this.sfxBus);
    [[0, 116], [0.11, 98]].forEach(([offset, freq]) => {
      const osc = ctx.createOscillator();
      osc.type = 'square';
      osc.frequency.value = freq;
      const g = ctx.createGain();
      this.#envelope(g.gain, t + offset, 0.35, 0.006, 0.1);
      osc.connect(g).connect(filter);
      osc.start(t + offset);
      osc.stop(t + offset + 0.15);
    });
  }

  /** 停一手：兩個往下的柔和撥弦音 */
  pass() {
    if (!this.#sfxOn) return;
    const t = this.ctx.currentTime + 0.01;
    this.#pluck(scaleNote(3), t, { gain: 0.45, t60: 1.2, bus: this.sfxBus });
    this.#pluck(scaleNote(1), t + 0.14, { gain: 0.45, t60: 1.4, bus: this.sfxBus });
  }

  /** 按鈕點擊：極短的木質輕響 */
  click() {
    if (!this.#sfxOn) return;
    const ctx = this.ctx;
    const t = ctx.currentTime + 0.003;
    const osc = ctx.createOscillator();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(1500, t);
    osc.frequency.exponentialRampToValueAtTime(900, t + 0.03);
    const g = ctx.createGain();
    this.#envelope(g.gain, t, 0.12, 0.002, 0.04);
    osc.connect(g).connect(this.sfxBus);
    osc.start(t);
    osc.stop(t + 0.06);
  }

  /** 對局開始：往上的撥弦琶音，墊一聲低沉的鑼 */
  gameStart() {
    if (!this.#sfxOn) return;
    const ctx = this.ctx;
    const t = ctx.currentTime + 0.02;
    [0, 2, 3, 5].forEach((deg, i) => {
      this.#pluck(scaleNote(deg), t + i * 0.09, { gain: 0.4, t60: 2.2, pan: -0.3 + i * 0.2, bus: this.sfxBus });
    });
    const gong = ctx.createOscillator();
    gong.type = 'sine';
    gong.frequency.value = midiToFreq(TONIC - 24);
    const g = ctx.createGain();
    this.#envelope(g.gain, t, 0.3, 0.02, 1.8);
    gong.connect(g).connect(this.sfxBus);
    gong.start(t);
    gong.stop(t + 2);
  }

  /** 勝利：五聲音階快速上行，接著一個明亮的和弦與鈴聲 */
  victory() {
    if (!this.#sfxOn) return;
    const t = this.ctx.currentTime + 0.02;
    [5, 6, 7, 8, 9, 10].forEach((deg, i) => {
      this.#pluck(scaleNote(deg), t + i * 0.075, { gain: 0.35, t60: 1.6, pan: -0.4 + i * 0.16, bus: this.sfxBus });
    });
    const chordAt = t + 0.55;
    [5, 8, 10, 12].forEach((deg, i) => {
      this.#pluck(scaleNote(deg), chordAt + i * 0.02, { gain: 0.32, t60: 3, pan: -0.3 + i * 0.2, bus: this.sfxBus });
    });
    this.#bell(midiToFreq(scaleNote(15)), chordAt + 0.1, 0.12, 1.2);
  }

  /** 落敗：五聲音階緩緩下行，最後落在低音的主音上 */
  gameOver() {
    if (!this.#sfxOn) return;
    const t = this.ctx.currentTime + 0.02;
    [7, 6, 4, 3, 1].forEach((deg, i) => {
      this.#pluck(scaleNote(deg), t + i * 0.22, { gain: 0.3, t60: 2.4, bright: 0.35, pan: 0.3 - i * 0.15, bus: this.sfxBus });
    });
    this.#pluck(scaleNote(-5), t + 1.15, { gain: 0.36, t60: 3.2, bright: 0.25, bus: this.sfxBus });
    this.#pluck(scaleNote(0), t + 1.17, { gain: 0.22, t60: 3, bright: 0.3, bus: this.sfxBus });
  }

  /* ---------------------------------------------------------------- */
  /* 背景音樂                                                          */
  /* ---------------------------------------------------------------- */

  /** 開始播放背景音樂（以音訊時鐘預先排程，無縫循環） */
  startMusic() {
    if (!this.ctx || this.musicTimer) return;
    if (!this.song) {
      this.song = this.#compose();
      // 預先產生所有撥弦音的波形，避免播放中途卡頓
      for (const ev of this.song.events) {
        if (ev.kind === 'note' || ev.kind === 'bass' || ev.kind === 'arp') this.#pluckBuffer(ev.note, ev.t60, ev.bright);
        if (ev.grace) this.#pluckBuffer(ev.grace, ev.t60, ev.bright);
      }
    }
    this.loopStart = this.ctx.currentTime + 0.3;
    this.cursor = 0;
    this.musicTimer = setInterval(() => this.#scheduleMusic(), 100);
    this.#scheduleMusic();
  }

  /** 以固定種子產生一首 16 小節的五聲音階曲子 */
  #compose() {
    const rand = seededRandom(1142927);
    const events = [];
    const bar = BEAT * 4;

    // 和聲：pad、低音、輕柔的分解和弦
    CHORDS.forEach((chord, i) => {
      const start = i * 2 * bar;
      events.push({ time: start, kind: 'pad', notes: chord.pad, duration: 2 * bar });
      for (let b = 0; b < 2; b++) {
        events.push({ time: start + b * bar, kind: 'bass', note: chord.root + 12, t60: 4, bright: 0.2, gain: 0.4 });
        events.push({ time: start + b * bar + 2 * BEAT, kind: 'bass', note: chord.root + 19, t60: 3, bright: 0.2, gain: 0.22 });
        for (const beat of [0.5, 1.5, 2.5, 3.5]) {
          if (rand() < 0.35) continue;
          const note = chord.pad[Math.floor(rand() * chord.pad.length)] + 12;
          events.push({ time: start + b * bar + beat * BEAT, kind: 'arp', note, t60: 1.6, bright: 0.45, gain: 0.09, pan: rand() * 0.8 - 0.4 });
        }
      }
    });

    // 旋律：先產生 5 個樂句，再依 A B A C D B A' E 的順序排列，讓動機重複出現
    const phrases = Array.from({ length: 5 }, () => {
      const rhythm = RHYTHMS[Math.floor(rand() * RHYTHMS.length)];
      let degree = 4 + Math.floor(rand() * 4);
      let offset = 0;
      return rhythm.map((length, j) => {
        const note = { offset, degree, rest: j > 0 && j < rhythm.length - 1 && rand() < 0.12, grace: rand() < 0.2 };
        offset += length;
        degree = Math.min(10, Math.max(2, degree + STEPS[Math.floor(rand() * STEPS.length)]));
        return note;
      });
    });
    [0, 1, 0, 2, 3, 1, 0, 4].forEach((p, i) => {
      const chordTones = new Set(CHORDS[i].pad.map((m) => m % 12));
      const phrase = phrases[p];
      phrase.forEach((n, j) => {
        if (n.rest) return;
        let degree = n.degree;
        // 樂句最後一個音落在當下和弦的和弦音上
        if (j === phrase.length - 1) {
          for (const d of [0, -1, 1, -2, 2]) {
            if (chordTones.has(scaleNote(n.degree + d) % 12)) { degree = n.degree + d; break; }
          }
        }
        events.push({
          time: i * 2 * bar + n.offset * BEAT,
          kind: 'note',
          note: scaleNote(degree),
          grace: n.grace ? scaleNote(degree - 1) : 0,
          t60: 2.6,
          bright: 0.55,
          gain: 0.3,
          pan: (degree - 6) * 0.06,
        });
      });
    });

    events.sort((a, b) => a.time - b.time);
    return { events, length: CHORDS.length * 2 * bar };
  }

  /** 每 100ms 排程未來 0.6 秒內要播放的音符；到結尾就把起點往後移一整首，形成無縫循環 */
  #scheduleMusic() {
    const ctx = this.ctx;
    const horizon = ctx.currentTime + 0.6;
    const { events, length } = this.song;
    const audible = !this.levels.bgmMuted && this.levels.bgmVolume > 0;
    for (;;) {
      if (this.cursor >= events.length) {
        this.cursor = 0;
        this.loopStart += length;
      }
      const ev = events[this.cursor];
      const at = this.loopStart + ev.time;
      if (at > horizon) break;
      this.cursor++;
      // 主執行緒忙碌而錯過的音符直接略過，避免一次擠在一起
      if (!audible || at < ctx.currentTime - 0.05) continue;
      const when = Math.max(at, ctx.currentTime);
      if (ev.kind === 'pad') {
        this.#pad(ev.notes, when, ev.duration);
      } else {
        if (ev.grace) this.#pluck(ev.grace, when - 0.07, { gain: ev.gain * 0.35, t60: ev.t60, bright: ev.bright, pan: ev.pan });
        this.#pluck(ev.note, when, { gain: ev.gain, t60: ev.t60, bright: ev.bright, pan: ev.pan ?? 0 });
      }
    }
  }
}
