/**
 * ai-tactics.js — 電腦對手的戰術測試題（ai-benchmark.html 使用）
 *
 * 每題用 9×9 的文字盤面表示（第一列是第 9 路），X 黑、O 白、. 空點。
 * 題目會轉成一串著手（雙方輪流擺子，子數不同時少的一方在開頭停一手），
 * 最後一手一定是對方的棋子，讓電腦面對的是正常的對局狀態。
 */
import { Board, BLACK, WHITE, fromCoord, toCoord } from '../js/rules.js';
import { PASS } from '../js/game.js';

const at = (c) => fromCoord(c, 9);

export const TACTICS = [
  {
    type: 'capture',
    name: '提掉想連回去的斷子',
    toPlay: BLACK,
    diagram: [
      '....XO...',
      '....XO...',
      '....XO...',
      '...XXO...',
      '..XO.O...',
      '...XXO...',
      '....XO...',
      '....XO...',
      '....XO...',
    ],
    answers: ['E5'],
  },
  {
    type: 'capture',
    name: '提掉兩顆斷子',
    toPlay: BLACK,
    diagram: [
      '.........',
      '.........',
      '.........',
      '...X.....',
      '..XOX....',
      '..XOX....',
      '.O...O...',
      '.........',
      '.........',
    ],
    answers: ['D3'],
  },
  {
    type: 'escape',
    name: '兩子被叫吃，長出逃跑',
    toPlay: BLACK,
    diagram: [
      '.........',
      '.........',
      '....O....',
      '...OXO...',
      '...OXO...',
      '.........',
      '..X...X..',
      '.........',
      '.........',
    ],
    target: 'E5',
    minLibs: 3,
  },
  {
    type: 'escape',
    name: '角上被叫吃，提子做活',
    toPlay: BLACK,
    diagram: [
      '....OX...',
      '....OX...',
      '....OX...',
      '....OX...',
      '....OX...',
      'OOOOOX...',
      'XXOXXX...',
      '.XOX.....',
      'XO.X.....',
    ],
    target: 'B2',
    minLibs: 2,
  },
  {
    type: 'eye',
    name: '收官時不填自己的眼（左右分界）',
    toPlay: BLACK,
    diagram: [
      'XXXXX.OOO',
      'XXXXX.OOO',
      'X.XXX.O.O',
      'XXXXX.OOO',
      'XXXXX.OOO',
      'XXXXX.OOO',
      'XX.XX.O.O',
      'XXXXX.OOO',
      'XXXXX.OOO',
    ],
    eyes: ['B7', 'C3'],
  },
  {
    type: 'eye',
    name: '收官時不填自己的眼（上下分界）',
    toPlay: BLACK,
    diagram: [
      '.XXXXXXXX',
      'XXXXXXXXX',
      'XXXX.XXXX',
      'XXXXXXXXX',
      'XXXXXXXXX',
      '.........',
      'OOOOOOOOO',
      'OOOO.OOOO',
      'OOOOOOOO.',
    ],
    eyes: ['A9', 'E7'],
  },
  {
    type: 'atari',
    name: '雙叫吃',
    toPlay: BLACK,
    diagram: [
      '.........',
      '.........',
      '.........',
      '...X.X...',
      '..XO.OX..',
      '.........',
      '..O...O..',
      '.........',
      '.........',
    ],
  },
  {
    type: 'atari',
    name: '叫吃把斷子趕到一路',
    toPlay: BLACK,
    diagram: [
      '....XO...',
      '....XO...',
      '....XO...',
      '....XO...',
      '....XO...',
      '....XO...',
      '..XXXO...',
      '..XO.O...',
      '..X..O...',
    ],
    answers: ['E2'],
  },
];

/** 盤面文字 → 規則引擎的著手序列（PASS 為停一手） */
export function tacticMoves(t) {
  const stones = { [BLACK]: [], [WHITE]: [] };
  t.diagram.forEach((row, y) => {
    [...row].forEach((ch, x) => {
      if (ch === 'X') stones[BLACK].push(y * 9 + x);
      else if (ch === 'O') stones[WHITE].push(y * 9 + x);
    });
  });
  // 黑先、雙方輪流；總手數讓最後一手落在對方，下一手輪到 toPlay。
  // 子數較少的一方在開頭停一手補足（不會出現雙方連續停一手）
  const nb = stones[BLACK].length;
  const nw = stones[WHITE].length;
  const k = t.toPlay === BLACK ? Math.max(nb, nw) : Math.max(nb - 1, nw);
  const slots = { [BLACK]: t.toPlay === BLACK ? k : k + 1, [WHITE]: k };
  const queue = (c) => [...Array(slots[c] - stones[c].length).fill(PASS), ...stones[c]];
  const qb = queue(BLACK);
  const qw = queue(WHITE);
  const moves = [];
  for (let i = 0; i < slots[BLACK]; i++) {
    moves.push(qb[i]);
    if (i < slots[WHITE]) moves.push(qw[i]);
  }
  return moves;
}

/** 檢查電腦的答案；回傳 { ok, detail } */
export function checkTactic(t, move) {
  const label = move === PASS ? '停一手' : move === 'resign' ? '認輸' : toCoord(move, 9);
  if (move === 'resign') return { ok: false, detail: label };
  if (t.answers) return { ok: t.answers.map(at).includes(move), detail: `${label}（正解 ${t.answers.join('、')}）` };
  if (t.type === 'eye') return { ok: !t.eyes.map(at).includes(move), detail: `${label}（眼位 ${t.eyes.join('、')}）` };
  if (move === PASS) return { ok: false, detail: label };
  const board = new Board(9);
  t.diagram.forEach((row, y) => [...row].forEach((ch, x) => {
    if (ch !== '.') board.set(y * 9 + x, ch === 'X' ? BLACK : WHITE);
  }));
  const played = board.play(move, t.toPlay);
  if (!played.ok) return { ok: false, detail: `${label}（不合法）` };
  if (t.type === 'escape') {
    const g = board.cells[at(t.target)] === t.toPlay ? board.group(at(t.target)) : null;
    const libs = g ? g.liberties.length : 0;
    return { ok: libs >= t.minLibs, detail: `${label}（之後 ${libs} 氣，需要 ${t.minLibs} 氣以上）` };
  }
  // atari：落子後有對方棋串只剩一氣，且自己不是送吃
  const opp = t.toPlay === BLACK ? WHITE : BLACK;
  const own = board.group(move);
  const atari = board.neighbors(move).some((n) => board.cells[n] === opp && board.group(n).liberties.length === 1);
  return { ok: atari && own.liberties.length >= 2, detail: `${label}${atari ? '（叫吃）' : '（不是叫吃）'}` };
}

