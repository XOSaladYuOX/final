/**
 * main.js — 進入點：初始化並串接規則、遊戲流程與繪製
 */
import { Game } from './game.js';
import { stonesInAtari } from './rules.js';
import { BoardRenderer } from './renderer.js';

const game = new Game();
const renderer = new BoardRenderer(document.getElementById('board'));
const canvas = document.getElementById('board');

/** 把遊戲狀態同步到畫面 */
function sync() {
  renderer.update({
    cells: game.board.cells,
    lastMove: game.lastMove ? game.lastMove.point : -1,
    atari: stonesInAtari(game.board),
  });
}

canvas.addEventListener('pointermove', (e) => {
  const p = renderer.pointAt(e.clientX, e.clientY);
  renderer.setHover(p < 0 ? null : { point: p, color: game.toPlay, legal: game.check(p).ok });
});
canvas.addEventListener('pointerleave', () => renderer.setHover(null));
canvas.addEventListener('click', (e) => {
  const p = renderer.pointAt(e.clientX, e.clientY);
  if (p >= 0 && game.play(p).ok) {
    renderer.setHover(null);
    sync();
  }
});
sync();
