/**
 * main.js — 進入點：初始化並串接規則、遊戲流程、繪製與介面
 *
 * App 負責：
 *  - 讀寫 localStorage（設定與目前棋局）
 *  - 滑鼠／觸控／鍵盤輸入 → 遊戲動作
 *  - 遊戲狀態 → 棋盤繪製與面板更新
 *  - 計時、點死子、終局結果
 *  - 第一次點擊後啟動音訊，並在各種動作時播放音效
 *  - 串接各種動畫，動畫播放期間鎖定輸入
 *  - 對電腦模式：輪到電腦時顯示「思考中…」並在背景計算下一手；
 *    「困難」（MCTS）與「變態」（KataGo 神經網路）在 Web Worker 中搜尋，顯示進度、勝率與候選點，
 *    終局後顯示勝率曲線；「變態」第一次使用時下載模型，載入失敗就改用「困難」
 */
import { Game, PASS } from './game.js';
import { BLACK, WHITE, EMPTY, opponent, stonesInAtari, toCoord } from './rules.js';
import { BoardRenderer, FxLayer } from './renderer.js';
import { motion } from './tween.js';
import { UI } from './ui.js';
import { AudioEngine } from './audio.js';
import { chooseMove, estimateDead } from './ai.js';
import { WorkerAi, lowMemoryDevice } from './ai-client.js';

const SETTINGS_KEY = 'go9-1142927:settings';
const GAME_KEY = 'go9-1142927:game';
// 「變態」載入中的後端：載入完成（或使用者自己離開頁面）就清掉；重新開啟時還在，代表上次分頁當掉了
const NN_ATTEMPT_KEY = 'go9-1142927:nn-attempt';
const NN_BACKEND_KEY = 'go9-1142927:nn-backend';  // auto → wasm（WebGPU 當掉過）→ off（WASM 也當掉過）
const DEFAULT_SETTINGS = {
  komi: 7,
  atariWarning: true,
  showCoords: true,
  touchConfirm: true,
  bgmVolume: 0.6,
  sfxVolume: 0.8,
  bgmMuted: false,
  sfxMuted: false,
  aiLevel: 'normal',
  aiHuman: BLACK,
  thinkHard: 3,      // 「困難」每手思考秒數
  thinkInsane: 4,    // 「變態」每手思考秒數上限
  aiView: true,      // 思考時在棋盤上顯示候選點與地盤預測
  // 系統設定「減少動態效果」時預設關閉動畫
  motion: !window.matchMedia('(prefers-reduced-motion: reduce)').matches,
};
const AUDIO_KEYS = ['bgmVolume', 'sfxVolume', 'bgmMuted', 'sfxMuted'];
const AI_LEVEL_NAME = { easy: '簡單', normal: '普通', hard: '困難', insane: '變態' };
const AI_TIME = 450; // 簡單、普通每手的推演時間（毫秒）
const WORKER_LEVELS = ['hard', 'insane']; // 在 Web Worker 中搜尋的難度
const RESIGN_WINRATE = 0.03; // 「變態」：勝率連續 3 手低於 3% 就認輸
const RESIGN_STREAK = 3;
const ILLEGAL_MESSAGE = {
  occupied: '這裡已經有棋子了',
  suicide: '禁止自殺：這手下了之後沒有氣，也提不到對方的子',
  ko: '劫：不能立即提回，請先在別處下一手',
  superko: '全局同形：這手會讓盤面回到之前出現過的局面',
};

/** 領先目數：正數加上「+」，取到小數一位 */
function formatLead(lead) {
  const v = Math.round(lead * 10) / 10 || 0; // 避免顯示「-0.0」
  return `${v > 0 ? '+' : ''}${v.toFixed(1)}`;
}

/** 等待指定毫秒（不受動畫設定影響） */
function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, Math.max(0, ms)));
}

/** 讀取 localStorage 中的 JSON；不存在或格式錯誤時回傳 null */
function readJSON(key) {
  try {
    return JSON.parse(localStorage.getItem(key));
  } catch {
    return null;
  }
}

/** 寫入 localStorage；無痕模式等無法儲存的情況直接略過 */
function writeJSON(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* 無法儲存時不影響遊戲進行 */
  }
}

class App {
  constructor() {
    this.settings = { ...DEFAULT_SETTINGS, ...readJSON(SETTINGS_KEY) };
    this.canvas = document.getElementById('board');
    this.renderer = new BoardRenderer(this.canvas);
    this.fx = new FxLayer(document.getElementById('fx'));
    this.audio = new AudioEngine();
    this.started = false;
    this.ui = new UI({
      onAction: (name) => this.#onAction(name),
      onSetting: (key, value) => this.#onSetting(key, value),
    });
    this.mode = { type: 'pvp' };
    this.game = new Game({ komi: this.settings.komi });
    this.screen = 'menu';
    this.pointerType = 'mouse';
    this.touchPreview = -1;
    this.clockLast = performance.now();
    this.clockTicks = 0;
    this.busy = 0;                                       // 進行中的動畫數，> 0 時鎖定輸入
    this.pendingCaptures = { [BLACK]: 0, [WHITE]: 0 };  // 還在飛向計數器的提子粒子
    this.fxGeneration = 0;                               // 悔棋或新局後，舊的粒子回呼不再生效
    this.thinking = false;                               // 電腦是否正在計算（避免重複開始）
    this.aiToken = 0;                                    // 每次思考的編號，用來取消過時的計算
    this.engines = {
      hard: new WorkerAi(new URL('./ai-worker.js', import.meta.url)),
      insane: new WorkerAi(new URL('./nn-worker.js', import.meta.url)),
    };
    this.nnInfo = null;                                  // 「變態」神經網路載入後的資訊（後端、速度）
    this.nnLoading = null;                               // 載入中的 Promise
    this.nnCrashed = false;                              // 上次載入時分頁當掉、這次改用較保守的方式
    this.nnBackend = this.#checkNnCrash();
    this.aiLog = [];                                     // 電腦每手的勝率與模擬次數（終局報告用）
    this.aiEval = null;                                  // 電腦最近一次的評估（面板顯示）

    this.#applyMotion();
    this.renderer.setOptions({ showCoords: this.settings.showCoords, atariWarning: this.settings.atariWarning });
    this.ui.fillSettings(this.settings);
    this.#syncAudio();
    this.#restoreSavedGame();
    this.#bindInput();
    setInterval(() => this.#tickClock(), 250);
    this.#syncAll();
    this.#showMenu();
  }

  /* ---------------------------------------------------------------- */
  /* 存檔                                                              */
  /* ---------------------------------------------------------------- */

  #restoreSavedGame() {
    const saved = readJSON(GAME_KEY);
    if (!saved?.game) return;
    try {
      this.game = Game.deserialize(saved.game);
      this.mode = saved.mode?.type === 'ai' && AI_LEVEL_NAME[saved.mode.level] ? saved.mode : { type: 'pvp' };
      this.aiLog = Array.isArray(saved.aiLog) ? saved.aiLog : [];
      this.aiEval = this.aiLog[this.aiLog.length - 1] ?? null;
    } catch {
      this.game = new Game({ komi: this.settings.komi });
    }
  }

  #save() {
    writeJSON(GAME_KEY, { mode: this.mode, game: this.game.serialize(), aiLog: this.aiLog });
  }

  /* ---------------------------------------------------------------- */
  /* 輸入                                                              */
  /* ---------------------------------------------------------------- */

  #bindInput() {
    // 點擊開始：此時才建立 AudioContext（瀏覽器的自動播放限制）
    document.getElementById('splash').addEventListener('click', () => this.#start());
    // 所有按鈕與開關的點擊音效
    document.addEventListener('click', (e) => {
      if (e.target.closest('button, .switch input')) this.audio.click();
    });

    const c = this.canvas;
    c.addEventListener('pointerdown', (e) => { this.pointerType = e.pointerType; });
    c.addEventListener('pointermove', (e) => {
      if (e.pointerType === 'mouse') this.#updateHover(this.renderer.pointAt(e.clientX, e.clientY));
    });
    c.addEventListener('pointerleave', (e) => {
      if (e.pointerType === 'mouse') this.renderer.setHover(null);
    });
    c.addEventListener('click', (e) => this.#onBoardClick(this.renderer.pointAt(e.clientX, e.clientY)));

    // 右鍵開啟選單
    document.getElementById('game-screen').addEventListener('contextmenu', (e) => {
      e.preventDefault();
      if (this.screen === 'game' && !this.ui.isModalOpen) this.ui.openModal('modal-pause');
    });

    window.addEventListener('keydown', (e) => this.#onKey(e));
    window.addEventListener('pagehide', () => {
      this.#save();
      // 使用者自己重新整理或離開：不算載入失敗（分頁被系統關掉時不會觸發 pagehide）
      writeJSON(NN_ATTEMPT_KEY, null);
    });
    document.addEventListener('visibilitychange', () => {
      this.clockLast = performance.now();
      if (document.hidden) this.#save();
    });
  }

  #start() {
    if (this.started) return;
    this.started = true;
    this.audio.unlock();
    this.audio.startMusic();
    this.audio.click();
    this.ui.hideSplash();
  }

  #onKey(e) {
    if (!this.started) {
      this.#start();
      return;
    }
    const key = e.key.toLowerCase();
    if (key === 'escape') {
      if (this.ui.isModalOpen) this.ui.closeTopModal();
      else if (this.screen === 'game') this.ui.openModal('modal-pause');
      return;
    }
    if (this.ui.isModalOpen || this.screen !== 'game' || e.repeat) return;
    if ((e.ctrlKey || e.metaKey) && key === 'z') {
      e.preventDefault();
      this.#undo();
      return;
    }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (key === 'p') this.#humanPass();
    else if (key === 'u') this.#undo();
    else if (key === 'm') this.#toggleMuteAll();
    else if (key === 'n') this.#confirmNewGame();
  }

  #onAction(name) {
    switch (name) {
      case 'start-pvp': this.ui.closeAllModals(); this.#startGame({ type: 'pvp' }); break;
      case 'open-ai': this.ui.openModal('modal-ai'); break;
      case 'start-ai':
        // 自己再選一次「變態」開新局：即使上次當掉過也再用 WASM 試一次
        if (this.settings.aiLevel === 'insane' && this.nnBackend === 'off') {
          this.nnBackend = 'wasm';
          writeJSON(NN_BACKEND_KEY, 'wasm');
        }
        this.ui.closeAllModals();
        this.#startGame({ type: 'ai', level: this.settings.aiLevel, human: this.settings.aiHuman });
        break;
      case 'continue': this.#enterGame(); break;
      case 'menu': this.ui.openModal('modal-pause'); break;
      case 'pass': this.#humanPass(); break;
      case 'undo': this.#undo(); break;
      case 'resign': this.#resign(); break;
      case 'new-game': this.#confirmNewGame(); break;
      case 'score-confirm': this.#confirmScore(); break;
      case 'score-auto': this.#autoDead(); break;
      case 'score-resume': this.#resumePlay(); break;
      case 'open-settings': this.ui.openModal('modal-settings'); break;
      case 'open-rules': this.ui.openModal('modal-rules'); break;
      case 'to-menu': this.ui.closeAllModals(); this.#showMenu(); break;
      case 'nn-continue': this.ui.closeModal('modal-nn'); break;
      case 'play-again': this.ui.closeAllModals(); this.#startGame(this.mode); break;
      case 'komi-down': this.#setKomi(this.settings.komi - 0.5); break;
      case 'komi-up': this.#setKomi(this.settings.komi + 0.5); break;
      case 'toggle-mute': this.#toggleMuteAll(); break;
      case 'mute-bgm': this.#onSetting('bgmMuted', !this.settings.bgmMuted); break;
      case 'mute-sfx': this.#onSetting('sfxMuted', !this.settings.sfxMuted); break;
      default: break;
    }
  }

  #onSetting(key, value) {
    this.settings[key] = value;
    writeJSON(SETTINGS_KEY, this.settings);
    if (key === 'showCoords' || key === 'atariWarning') this.renderer.setOptions({ [key]: value });
    if (AUDIO_KEYS.includes(key)) this.#syncAudio();
    if (key === 'motion') this.#applyMotion();
    if (key === 'aiView' && !value) this.renderer.setAnalysis(null);
  }

  #applyMotion() {
    motion.enabled = this.settings.motion;
    document.body.classList.toggle('no-motion', !this.settings.motion);
  }

  /** M 鍵：只要有任一項未靜音就全部靜音，否則全部取消靜音 */
  #toggleMuteAll() {
    const mute = !(this.settings.bgmMuted && this.settings.sfxMuted);
    this.settings.bgmMuted = mute;
    this.settings.sfxMuted = mute;
    writeJSON(SETTINGS_KEY, this.settings);
    this.#syncAudio();
    this.ui.toast(mute ? '已靜音' : '已開啟聲音');
  }

  #syncAudio() {
    const levels = Object.fromEntries(AUDIO_KEYS.map((k) => [k, this.settings[k]]));
    this.audio.setLevels(levels);
    this.ui.setAudioState(levels);
  }

  #setKomi(value) {
    const komi = Math.min(15, Math.max(0, Math.round(value * 2) / 2));
    this.settings.komi = komi;
    writeJSON(SETTINGS_KEY, this.settings);
    this.ui.setKomi(komi);
    // 尚未終局的棋局也一併套用新的貼目
    if (this.game.phase !== 'ended') {
      this.game.komi = komi;
      this.#syncAll();
      this.#save();
    }
  }

  /** 目前能否操作棋盤（在對局畫面、沒有對話框、沒有動畫正在播放） */
  #inputReady() {
    return this.screen === 'game' && !this.ui.isModalOpen && this.busy === 0;
  }

  /** 等待動畫結束，期間鎖定輸入，避免連點出錯 */
  async #locked(promise) {
    this.busy++;
    try {
      await promise;
    } finally {
      this.busy--;
    }
  }

  /** 讓還在飛行中的提子粒子失效（悔棋、新局時） */
  #resetFx() {
    this.fxGeneration++;
    this.pendingCaptures = { [BLACK]: 0, [WHITE]: 0 };
  }

  /** 輪到的是不是人類玩家 */
  #isHumanTurn() {
    return this.mode.type === 'pvp' || this.game.toPlay === this.mode.human;
  }

  /** 對電腦模式中，是否輪到電腦下 */
  #isAiTurn() {
    return this.mode.type === 'ai' && this.game.phase === 'playing' && this.game.toPlay !== this.mode.human;
  }

  #updateHover(point) {
    if (point < 0 || !this.#inputReady() || this.game.phase !== 'playing' || !this.#isHumanTurn()) {
      this.renderer.setHover(null);
      return;
    }
    this.renderer.setHover({ point, color: this.game.toPlay, legal: this.game.check(point).ok });
  }

  #clearPreview() {
    this.touchPreview = -1;
    this.renderer.setHover(null);
  }

  #onBoardClick(point) {
    if (!this.#inputReady()) return;
    const { phase } = this.game;

    // 點死子模式：點棋串切換死活
    if (phase === 'scoring') {
      if (point >= 0 && this.game.toggleDead(point)) {
        this.#syncAll();
        this.#save();
      }
      return;
    }
    if (phase !== 'playing' || !this.#isHumanTurn()) return;
    if (point < 0) {
      this.#clearPreview();
      return;
    }

    const check = this.game.check(point);
    if (!check.ok) {
      this.#illegal(check, point);
      return;
    }
    // 觸控：第一次點只顯示預覽，再點同一點才落子
    const isTouch = this.pointerType === 'touch' || this.pointerType === 'pen';
    if (isTouch && this.settings.touchConfirm && this.touchPreview !== point) {
      this.touchPreview = point;
      this.renderer.setHover({ point, color: this.game.toPlay, legal: true });
      this.ui.setStatus(`預覽 ${toCoord(point, this.game.size)}：再點一次確認落子`);
      return;
    }
    this.#play(point);
  }

  /* ---------------------------------------------------------------- */
  /* 遊戲動作                                                          */
  /* ---------------------------------------------------------------- */

  #names() {
    if (this.mode.type !== 'ai') return { [BLACK]: '黑方', [WHITE]: '白方' };
    const { human, level } = this.mode;
    return { [human]: '你', [opponent(human)]: `電腦・${AI_LEVEL_NAME[level]}` };
  }

  /** 這個難度是否在 Web Worker 中搜尋 */
  #usesWorker(level = this.mode.level) {
    return this.mode.type === 'ai' && WORKER_LEVELS.includes(level);
  }

  /** 輪到電腦：計算下一手，並至少等待 0.4～0.8 秒再落子；悔棋、新局或回主選單時取消 */
  async #aiTurn() {
    if (this.thinking || this.screen !== 'game' || !this.#isAiTurn()) return;
    const token = ++this.aiToken;
    const cancelled = () => token !== this.aiToken;
    this.thinking = true;
    const started = performance.now();
    const minDelay = 400 + Math.random() * 400;
    let move;
    if (this.#usesWorker()) {
      const result = await this.#workerThink(cancelled);
      if (!result || cancelled()) return;
      move = result.move;
    } else {
      move = await chooseMove(this.game, this.mode.level, { timeLimit: AI_TIME, isCancelled: cancelled });
    }
    await sleep(minDelay - (performance.now() - started));
    // 對話框開著或動畫還在播放時，等它們結束再下
    while (!cancelled() && !this.#inputReady()) await sleep(120);
    if (cancelled()) return;
    this.thinking = false;
    this.renderer.setAnalysis(null);
    if (move === 'resign') this.#aiResign();
    else if (move === PASS) this.#pass();
    else await this.#play(move);
  }

  /**
   * 交給 Web Worker 思考：期間更新進度條、勝率與候選點；記錄這手的勝率與搜尋量。
   * 「變態」先確定神經網路已載入（失敗時這局改用「困難」），勝率連續 3 手低於 3% 就認輸。
   */
  async #workerThink(cancelled) {
    if (this.mode.level === 'insane') await this.#prepareNn();
    if (cancelled()) return null;
    const g = this.game;
    const level = this.mode.level;
    const insane = level === 'insane';
    const moveNumber = g.moveNumber;
    let result;
    try {
      result = await this.engines[level].think({
        moves: g.moves.map((m) => m.point),
        komi: g.komi,
        timeMs: (insane ? this.settings.thinkInsane : this.settings.thinkHard) * 1000,
        onProgress: (p) => {
          if (!cancelled()) this.#showThinking(p, insane ? Math.max(p.elapsed / p.total, p.visits / p.maxVisits) : p.elapsed / p.total);
        },
      });
    } catch (error) {
      console.error(error);
      if (cancelled()) return null;
      if (insane) {
        // 推論中途出錯（例如 GPU 被重設）：這局改用「困難」，下次選「變態」時重新載入
        this.ui.toast('神經網路發生錯誤，改用「困難」繼續', 'error');
        this.nnInfo = null;
        this.#fallbackToHard();
        return this.#workerThink(cancelled);
      }
      // Worker 無法執行（例如瀏覽器不支援模組 Worker）時，這手改用普通難度的演算法
      this.ui.toast('背景運算無法啟動，這手改用「普通」的演算法', 'error');
      const move = await chooseMove(g, 'normal', { timeLimit: AI_TIME, isCancelled: cancelled });
      return move === null ? null : { move };
    }
    if (!result || cancelled()) return null;
    if (!result.opening) {
      this.aiEval = insane
        ? { move: moveNumber + 1, winrate: result.winrate, lead: result.lead, playouts: result.visits, elapsed: result.elapsed, evalRate: result.nnMs ? result.nnEvals / (result.nnMs / 1000) : 0 }
        : { move: moveNumber + 1, winrate: result.winrate, playouts: result.searched, elapsed: result.elapsed };
      this.aiLog.push(this.aiEval);
    }
    this.#showThinking(result, 1);
    if (insane && this.#nnShouldResign()) return { ...result, move: 'resign' };
    return result;
  }

  /** 「變態」：最近連續 3 手（中間沒有悔棋）的勝率都低於 3% */
  #nnShouldResign() {
    const recent = this.aiLog.slice(-RESIGN_STREAK);
    return recent.length === RESIGN_STREAK
      && recent.every((e, i) => e.winrate < RESIGN_WINRATE && (i === 0 || e.move - recent[i - 1].move === 2));
  }

  /**
   * 上次載入神經網路時分頁當掉（建立推論引擎時記憶體不足，手機瀏覽器會直接重新整理頁面）：
   * WebGPU 當掉過就改用 WASM；WASM 也當掉過就先不載入，「變態」改由「困難」接手，避免一直重新整理
   */
  #checkNnCrash() {
    const attempt = readJSON(NN_ATTEMPT_KEY);
    const saved = readJSON(NN_BACKEND_KEY);
    if (!attempt) return saved === 'wasm' || saved === 'off' ? saved : 'auto';
    const backend = attempt === 'webgpu' ? 'wasm' : 'off';
    writeJSON(NN_BACKEND_KEY, backend);
    writeJSON(NN_ATTEMPT_KEY, null);
    this.nnCrashed = true;
    return backend;
  }

  /** 「變態」：載入神經網路（只載入一次，其他地方呼叫時共用同一個 Promise）；回傳是否成功 */
  #prepareNn() {
    if (this.nnInfo) return Promise.resolve(true);
    this.nnLoading ??= this.#loadNn().finally(() => { this.nnLoading = null; });
    return this.nnLoading;
  }

  /** 顯示下載進度（MB）並等待 Worker 載入模型；失敗時這局改用「困難」並說明原因 */
  async #loadNn() {
    const crashed = this.nnCrashed;
    this.nnCrashed = false;
    if (this.nnBackend === 'off') {
      this.#fallbackToHard();
      this.ui.showNnLoading({ phase: 'error', crashed: true });
      if (this.screen === 'game') this.ui.openModal('modal-nn');
      else this.ui.toast('這台裝置上次載入神經網路時頁面重新整理了，已改用「困難」', 'error');
      return false;
    }
    this.ui.showNnLoading({ phase: 'start', retry: crashed });
    if (this.screen === 'game') this.ui.openModal('modal-nn');
    try {
      // 當掉過一次之後也一律省記憶體
      const lowMemory = lowMemoryDevice() || this.nnBackend !== 'auto';
      this.nnInfo = await this.engines.insane.request('init', { backend: this.nnBackend, lowMemory }, (p) => {
        if (p.phase === 'init') writeJSON(NN_ATTEMPT_KEY, p.backend);
        this.ui.showNnLoading({ ...p, retry: crashed });
      });
      writeJSON(NN_ATTEMPT_KEY, null);
      this.ui.closeModal('modal-nn');
      const { backend, threads } = this.nnInfo;
      this.ui.toast(`神經網路已就緒（${backend === 'webgpu' ? 'WebGPU' : `WASM・${threads} 執行緒`}）`);
      this.#syncPanel();
      return true;
    } catch (error) {
      console.error(error);
      writeJSON(NN_ATTEMPT_KEY, null);
      this.#fallbackToHard();
      this.ui.showNnLoading({ phase: 'error', message: error.message });
      if (this.screen === 'game') this.ui.openModal('modal-nn');
      else this.ui.toast('無法載入神經網路，已改用「困難」', 'error');
      return false;
    }
  }

  /** 神經網路無法使用：目前這局改由「困難」（MCTS）接手 */
  #fallbackToHard() {
    if (this.mode.type !== 'ai' || this.mode.level !== 'insane') return;
    this.mode = { ...this.mode, level: 'hard' };
    this.aiLog = [];
    this.aiEval = null;
    this.#syncAll();
    this.#save();
  }

  /** 思考中的畫面：面板的勝率與進度，棋盤上的候選點與地盤預測（可在設定關閉） */
  #showThinking(p, progress) {
    const insane = this.mode.level === 'insane';
    let detail;
    if (p.opening) detail = '開局：直接下天元或星位';
    else if (insane) detail = `領先 ${formatLead(p.lead)} 目・${p.visits} / ${p.maxVisits} visits`;
    else {
      const rate = p.searched && p.elapsed ? Math.round(p.searched / (p.elapsed / 1000)) : 0;
      detail = `${p.searched.toLocaleString()} 次模擬${rate ? `・每秒 ${rate.toLocaleString()}` : ''}`;
    }
    this.ui.setAiMeter({
      thinking: progress < 1,
      winrate: p.opening ? null : p.winrate,
      progress,
      detail,
      insane,
    });
    if (!this.settings.aiView || progress >= 1) return;
    this.renderer.setAnalysis({
      candidates: p.top.map((c) => ({ point: c.move, label: `${Math.round(c.share * 100)}%` })),
      ownership: p.ownership ?? null,
    });
  }

  /** 取消電腦正在進行的思考 */
  #cancelAi() {
    this.aiToken++;
    this.thinking = false;
    for (const engine of Object.values(this.engines)) engine.cancel();
    this.renderer.setAnalysis(null);
  }

  /** 電腦認輸 */
  #aiResign() {
    this.game.resign(this.game.toPlay);
    this.ui.toast('電腦認輸了');
    this.#syncAll();
    this.#save();
    this.#showResult();
  }

  async #play(point) {
    const result = this.game.play(point);
    if (!result.ok) return;
    this.#clearPreview();
    await this.#locked(this.#animateMove(result));
    this.#afterMove();
  }

  /** 落子回彈與漣漪；被提的子依序消失，化成粒子飛向提子方的計數器 */
  async #animateMove({ color, point, captured }) {
    this.pendingCaptures[color] += captured.length;
    this.#syncAll();
    this.audio.stone();
    const drop = this.renderer.placeStone(point);
    if (captured.length) {
      const generation = this.fxGeneration;
      const target = this.ui.captureTarget(color);
      this.audio.capture(captured.length, 0.14);
      await this.renderer.captureStones(captured, opponent(color), (from) => {
        this.fx.burst(from, target, opponent(color), () => {
          if (generation !== this.fxGeneration) return;
          this.pendingCaptures[color]--;
          this.ui.bumpCaptures(color, this.game.captures[color] - this.pendingCaptures[color]);
        });
      });
    }
    await drop;
  }

  /** 非法手：該點閃紅、播放錯誤音效、提示原因 */
  #illegal(check, point) {
    const key = check.reason === 'ko' && check.superko ? 'superko' : check.reason;
    this.ui.toast(ILLEGAL_MESSAGE[key], 'error');
    this.audio.illegal();
    this.renderer.flashIllegal(point);
  }

  #humanPass() {
    if (!this.#inputReady() || this.game.phase !== 'playing' || !this.#isHumanTurn()) return;
    this.#pass();
  }

  #pass() {
    const color = this.game.toPlay;
    this.game.pass();
    this.audio.pass();
    this.#clearPreview();
    this.ui.toast(`${this.#names()[color]}停一手`);
    this.#afterMove();
  }

  /** 落子或停一手之後：更新畫面、存檔、檢查是否終局，輪到電腦時讓它思考 */
  #afterMove() {
    const scoring = this.game.phase === 'scoring';
    this.#syncAll();
    this.#save();
    if (scoring) {
      if (this.mode.type === 'ai') {
        // 對電腦時由電腦先判斷死子，玩家可再點擊修正
        this.#locked(this.#markDead().then(() => {
          this.ui.toast('雙方連續停一手：已自動標記死子，可點擊棋串修正後確認計分');
          return this.renderer.revealTerritory();
        }));
      } else {
        this.ui.toast('雙方連續停一手，對局結束：請點擊棋串標記死子');
        this.#locked(this.renderer.revealTerritory());
      }
    }
    this.#aiTurn();
  }

  #undo() {
    if (!this.#inputReady()) return;
    const g = this.game;
    const resigned = g.result?.reason === 'resign';
    if (!this.#canUndo() || !g.undo()) {
      this.ui.toast('沒有可以悔的棋');
      return;
    }
    if (this.mode.type === 'ai') {
      // 對電腦時連同電腦的應手一起撤回，直到再次輪到玩家（撤銷認輸則只撤銷認輸）
      this.#cancelAi();
      while (!resigned && g.toPlay !== this.mode.human && g.undo());
      this.aiLog = this.aiLog.filter((e) => e.move <= g.moveNumber);
      this.aiEval = this.aiLog[this.aiLog.length - 1] ?? null;
    }
    this.#resetFx();
    this.#clearPreview();
    this.#syncAll();
    this.#save();
    this.#aiTurn();
  }

  /** 對電腦時，至少要有一手玩家自己的棋才能悔棋 */
  #canUndo() {
    const g = this.game;
    if (g.phase === 'ended') return true;
    if (this.mode.type === 'ai') return g.moves.some((m) => m.color === this.mode.human);
    return g.moveNumber > 0;
  }

  async #resign() {
    if (!this.#inputReady() || this.game.phase !== 'playing') return;
    const vsAi = this.mode.type === 'ai';
    const color = vsAi ? this.mode.human : this.game.toPlay;
    const message = vsAi ? '確定要認輸嗎？' : `確定要讓${this.#names()[color]}認輸嗎？`;
    const ok = await this.ui.confirm({ title: '認輸', message, okText: '認輸' });
    if (!ok || this.game.phase !== 'playing') return;
    this.#cancelAi();
    this.game.resign(color);
    this.#clearPreview();
    this.#syncAll();
    this.#save();
    this.#showResult();
  }

  async #confirmNewGame() {
    if (this.game.moveNumber > 0 && this.game.phase !== 'ended') {
      const ok = await this.ui.confirm({ title: '開始新局', message: '目前的對局將會結束，確定要開始新局嗎？', okText: '開始新局' });
      if (!ok) return;
    }
    this.ui.closeAllModals();
    this.#startGame(this.mode);
  }

  #confirmScore() {
    if (!this.#inputReady() || this.game.phase !== 'scoring') return;
    this.game.finishScoring();
    this.#syncAll();
    this.#save();
    this.#showResult();
  }

  /** 點死子模式：由電腦估計哪些棋子是死子 */
  async #autoDead() {
    if (!this.#inputReady() || this.game.phase !== 'scoring') return;
    await this.#locked(this.#markDead());
    const count = this.game.dead.size;
    this.ui.toast(count ? `已標記 ${count} 顆死子，可點擊棋串修正` : '沒有找到死子');
  }

  /**
   * 估計死子並標記：「困難」用 Worker 的大量模擬統計每點歸屬（超過 70% 歸對方即為死子），
   * 「變態」直接用神經網路的 ownership（整串棋確定歸對方、絕對值 > 0.6 即為死子），
   * 其他模式用 ai.js 的估計
   */
  async #markDead() {
    const g = this.game;
    let dead = null;
    if (this.mode.type === 'ai' && this.mode.level === 'insane') await this.#prepareNn();
    if (this.#usesWorker()) {
      try {
        dead = (await this.engines[this.mode.level].ownership({ moves: g.moves.map((m) => m.point), komi: g.komi })).dead;
      } catch (error) {
        console.error(error);
      }
    }
    if (g !== this.game || g.phase !== 'scoring') return;
    g.setDead(dead ?? estimateDead(g));
    this.#syncAll();
    this.#save();
  }

  #resumePlay() {
    if (!this.#inputReady()) return;
    this.game.resumePlay();
    this.ui.toast('繼續對局');
    this.#syncAll();
    this.#save();
    this.#aiTurn();
  }

  /** 終局結果：數字滾動結束後浮現勝負；有人獲勝時播放勝利音效與彩帶，輸給電腦則是較柔和的音效 */
  async #showResult() {
    const result = this.game.result;
    const names = this.#names();
    const { winner } = result;
    const vsAi = this.mode.type === 'ai';
    const humanLost = vsAi && winner !== EMPTY && winner !== this.mode.human;
    let title = winner === EMPTY ? '和局' : `${names[winner]}勝`;
    if (vsAi && winner !== EMPTY) title = humanLost ? '電腦獲勝' : '你贏了！';
    this.ui.showAiReport(this.#aiReport());
    if (result.reason === 'resign') {
      const humanResigned = vsAi && result.loser === this.mode.human;
      await this.ui.showResult({
        title,
        subtitle: humanResigned ? '你認輸了，再接再厲' : vsAi ? '電腦認輸，你中盤獲勝！' : `${names[result.loser]}認輸，中盤勝`,
        winner,
        names,
      });
    } else {
      const { score, margin } = result;
      const tag = `${winner === BLACK ? 'B' : 'W'}+${margin}`;
      await this.ui.showResult({
        title,
        subtitle: winner === EMPTY ? `雙方同為 ${score.black.total} 分`
          : humanLost ? `${tag}・差 ${margin} 目，再接再厲` : `${tag}・以 ${margin} 目獲勝`,
        winner,
        names,
        score,
      });
    }
    if (humanLost) {
      this.audio.gameOver();
    } else if (winner !== EMPTY) {
      this.audio.victory();
      this.fx.confetti();
    }
  }

  /**
   * 終局報告：電腦每手的勝率曲線、平均模擬次數與思考時間，
   * 並找出讓電腦勝率跳升最多的玩家著手（敗著）
   */
  #aiReport() {
    if (!this.#usesWorker() || !this.aiLog.length) return null;
    const log = this.aiLog;
    const avg = (key) => log.reduce((sum, e) => sum + (e[key] ?? 0), 0) / log.length;
    const insane = this.mode.level === 'insane';
    const blunders = [];
    for (let i = 1; i < log.length; i++) {
      const jump = log[i].winrate - log[i - 1].winrate;
      // 兩次電腦思考之間只隔玩家一手，勝率差就是玩家那一手造成的
      if (log[i].move - log[i - 1].move === 2 && jump >= 0.08) blunders.push({ move: log[i].move - 1, jump });
    }
    blunders.sort((a, b) => b.jump - a.jump);
    const moves = this.game.moves;
    return {
      stats: [
        [insane ? '平均 visits' : '平均模擬次數', Math.round(avg('playouts')).toLocaleString()],
        ['平均思考時間', `${(avg('elapsed') / 1000).toFixed(1)} 秒`],
        ...(insane ? [['每秒推論', `${avg('evalRate').toFixed(1)} 次`]] : []),
        ['平均勝率', `${Math.round(avg('winrate') * 100)}%`],
      ],
      points: log.map((e) => ({ move: e.move, winrate: e.winrate })),
      blunders: blunders.slice(0, 3).map((b) => {
        const point = moves[b.move - 1]?.point;
        const where = point === undefined || point === PASS ? '停一手' : toCoord(point, this.game.size);
        return { move: b.move, label: `第 ${b.move} 手 ${where}（+${Math.round(b.jump * 100)}%）` };
      }),
    };
  }

  /* ---------------------------------------------------------------- */
  /* 畫面切換                                                          */
  /* ---------------------------------------------------------------- */

  #startGame(mode) {
    this.#cancelAi();
    this.mode = mode;
    this.game = new Game({ komi: this.settings.komi });
    this.aiLog = [];
    this.aiEval = null;
    this.#resetFx();
    this.audio.gameStart();
    this.#clearPreview();
    this.#enterGame();
    this.#save();
  }

  /** 進入對局畫面，播放棋盤進場動畫（期間鎖定輸入） */
  #enterGame() {
    this.screen = 'game';
    this.ui.hideMenu();
    this.clockLast = performance.now();
    this.#syncAll();
    this.#locked(this.renderer.playIntro());
    if (this.mode.type === 'ai' && this.mode.level === 'insane') this.#prepareNn();
    this.#aiTurn(); // 電腦執黑或讀取存檔時輪到電腦（會等進場動畫結束才落子）
  }

  #showMenu() {
    this.#cancelAi();
    this.screen = 'menu';
    this.#clearPreview();
    this.#save();
    this.ui.showMenu({ canContinue: this.game.phase !== 'ended' && this.game.moveNumber > 0 });
  }

  /* ---------------------------------------------------------------- */
  /* 狀態同步                                                          */
  /* ---------------------------------------------------------------- */

  #syncAll() {
    this.#syncBoard();
    this.#syncPanel();
  }

  #syncBoard() {
    const g = this.game;
    const showTerritory = g.phase === 'scoring' || g.result?.reason === 'score';
    this.renderer.update({
      cells: g.board.cells,
      lastMove: g.lastMove && g.lastMove.point !== PASS ? g.lastMove.point : -1,
      atari: g.phase === 'playing' ? stonesInAtari(g.board) : new Set(),
      dead: g.dead,
      owner: showTerritory ? g.score().owner : null,
    });
  }

  #syncPanel() {
    const g = this.game;
    const names = this.#names();
    const last = g.lastMove;
    this.ui.setNames(names);
    this.ui.setTurn(g.phase === 'playing' ? g.toPlay : null);
    this.ui.setCaptures(BLACK, g.captures[BLACK] - this.pendingCaptures[BLACK]);
    this.ui.setCaptures(WHITE, g.captures[WHITE] - this.pendingCaptures[WHITE]);
    this.ui.setClock(BLACK, g.times[BLACK]);
    this.ui.setClock(WHITE, g.times[WHITE]);
    this.ui.setStats({
      moves: g.moveNumber,
      komi: g.komi,
      last: !last ? '—' : `${last.color === BLACK ? '黑' : '白'} ${last.point === PASS ? '停一手' : toCoord(last.point, g.size)}`,
    });
    this.ui.setStatus(this.#statusText(), this.#isAiTurn() ? g.toPlay : null);
    this.ui.setControls({ phase: g.phase, canUndo: this.#canUndo(), canAct: this.#isHumanTurn() });
    if (!this.#usesWorker()) this.ui.setAiMeter(null);
    else if (!this.thinking) {
      const e = this.aiEval;
      const insane = this.mode.level === 'insane';
      let detail = insane ? `每手最多思考 ${this.settings.thinkInsane} 秒` : `每手思考 ${this.settings.thinkHard} 秒`;
      if (e) detail = insane ? `上一手 ${e.playouts} visits・領先 ${formatLead(e.lead)} 目` : `上一手 ${e.playouts.toLocaleString()} 次模擬`;
      this.ui.setAiMeter({ thinking: false, winrate: e ? e.winrate : null, progress: e ? 1 : 0, detail, insane });
    }
  }

  #statusText() {
    const g = this.game;
    const names = this.#names();
    if (g.phase === 'scoring') {
      const s = g.score();
      return `點擊棋串標記死子・目前 黑 ${s.black.total}：白 ${s.white.total}`;
    }
    if (g.phase === 'ended') {
      const r = g.result;
      if (r.reason === 'resign') return `${names[r.loser]}認輸，${names[r.winner]}中盤勝`;
      return r.winner === EMPTY ? '和局' : `${names[r.winner]}勝 ${r.margin} 目（${r.winner === BLACK ? 'B' : 'W'}+${r.margin}）`;
    }
    if (this.#isAiTurn()) return `${names[g.toPlay]}思考中…`;
    const last = g.lastMove;
    if (last && last.point === PASS) return `${names[last.color]}停一手，輪到${names[g.toPlay]}`;
    return `輪到${names[g.toPlay]}落子`;
  }

  /** 每 250ms：累計輪到的一方的用時（暫停、選單、背景分頁時不計） */
  #tickClock() {
    const now = performance.now();
    const dt = now - this.clockLast;
    this.clockLast = now;
    if (this.screen !== 'game' || this.game.phase !== 'playing' || this.ui.isModalOpen || document.hidden) return;
    const color = this.game.toPlay;
    this.game.times[color] += dt;
    this.ui.setClock(color, this.game.times[color]);
    this.clockTicks = (this.clockTicks + 1) % 20;
    if (this.clockTicks === 0) this.#save();
  }
}

new App();
window.__go9Ready = true;
