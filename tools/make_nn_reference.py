#!/usr/bin/env python3
"""
make_nn_reference.py — 產生 tests/nn-reference.json，並（選用）和 KataGo 引擎本身的輸出比對

用法：
  python tools/make_nn_reference.py --katago-python <KataGo 原始碼>/python \\
      --model models/kata9x9-b18c384nbt.onnx --out tests/nn-reference.json \\
      [--fp32 kata9x9-fp32.onnx] [--katago <katago 執行檔> --katago-model <模型 .bin.gz>]

1. 以 KataGo 官方 python 程式（katago/game/board.py）的棋盤、征子搜尋與 Benson 活棋判斷，
   依照 cpp/neuralnet/nninputs.cpp 的 fillRowV7 組出 22 個平面特徵與 19 個全域特徵
   （中國規則數子法、貼目 7、禁止自殺、全局同形禁止）。
2. 用 onnxruntime 跑模型，經過與 KataGo（nneval.cpp）相同的後處理後寫入 JSON：
   特徵（值為 1 的位置）、合法手遮罩後的 policy、勝率、領先目數、ownership。
3. 若指定 --katago，會用 KataGo 的 GTP 指令 kata-raw-nn 0 對同一批盤面求值並列出誤差；
   這一步驗證的是「特徵編碼＋模型轉換」整條路徑和 KataGo 本身一致。
"""
import argparse
import json
import math
import random
import subprocess
import sys
import tempfile

import numpy as np

N = 9
KOMI = 7.0
COLS = 'ABCDEFGHJ'
NUM_BIN, NUM_GLOBAL = 22, 19


def load_board_class(katago_python):
    sys.path.insert(0, katago_python)
    from katago.game.board import Board  # noqa: E402

    class RefBoard(Board):
        """和 C++ 一致：多子自殺也不合法（影響征子搜尋中的試下）"""

        def would_be_legal(self, pla, loc):
            if not super().would_be_legal(pla, loc):
                return False
            return loc == Board.PASS_LOC or not self.would_be_suicide(pla, loc)

        def copy(self):
            return RefBoard(self.x_size, copy_other=self)

    return Board, RefBoard


class Position:
    """一局棋的狀態：棋盤、棋譜、每一手之後的盤面與同形紀錄"""

    def __init__(self, Board, RefBoard, komi=KOMI):
        self.Board = Board
        self.komi = komi
        self.board = RefBoard(N)
        self.moves = []                    # (pla, loc)
        self.boards = [self.board.copy()]  # boards[i] = 第 i 手之前的盤面
        self.seen = {self.board.pos_zobrist()}

    @property
    def pla(self):
        return self.Board.BLACK if len(self.moves) % 2 == 0 else self.Board.WHITE

    def loc(self, coord):
        if coord == 'pass':
            return self.Board.PASS_LOC
        return self.board.loc(COLS.index(coord[0]), N - int(coord[1:]))

    def coord(self, loc):
        if loc == self.Board.PASS_LOC:
            return 'pass'
        return f'{COLS[self.board.loc_x(loc)]}{N - self.board.loc_y(loc)}'

    def superko_banned(self, loc):
        b = self.board.copy()
        b.playUnsafe(self.pla, loc)
        return b.pos_zobrist() in self.seen

    def is_legal(self, loc):
        if loc == self.Board.PASS_LOC:
            return True
        if not self.board.would_be_legal(self.pla, loc):
            return False
        return not self.superko_banned(loc)

    def play(self, coord_or_loc):
        loc = self.loc(coord_or_loc) if isinstance(coord_or_loc, str) else coord_or_loc
        assert self.is_legal(loc), f'不合法的著手 {coord_or_loc}（第 {len(self.moves) + 1} 手）'
        pla = self.pla
        self.board.play(pla, loc)
        self.moves.append((pla, loc))
        self.boards.append(self.board.copy())
        self.seen.add(self.board.pos_zobrist())


def iter_ladders(board, f):
    """nninputs.cpp 的 iterLadders：一氣的棋串看能否被征吃；兩氣的棋串看攻方先下能否征吃"""
    Board = type(board)
    solved = {}
    copy = board.copy()
    for y in range(N):
        for x in range(N):
            loc = board.loc(x, y)
            if board.board[loc] not in (Board.BLACK, Board.WHITE):
                continue
            libs = board.num_liberties(loc)
            if libs not in (1, 2):
                continue
            head = board.group_head[loc]
            if head in solved:
                if solved[head]:
                    f(loc, y * N + x, [])
                continue
            if libs == 1:
                working = []
                laddered = copy.searchIsLadderCaptured(loc, True)
            else:
                working = copy.searchIsLadderCapturedAttackerFirst2Libs(loc)
                laddered = len(working) > 0
            solved[head] = laddered
            if laddered:
                f(loc, y * N + x, working)


def features(pos):
    """fillRowV7（中國規則數子法、全局同形禁止、禁止自殺、無讓子）"""
    Board = pos.Board
    board, pla = pos.board, pos.pla
    opp = Board.get_opp(pla)
    bin_ = np.zeros((NUM_BIN, N * N), np.float32)
    glob = np.zeros(NUM_GLOBAL, np.float32)
    idx = lambda loc: board.loc_y(loc) * N + board.loc_x(loc)  # noqa: E731

    for y in range(N):
        for x in range(N):
            p, loc = y * N + x, board.loc(x, y)
            bin_[0, p] = 1
            stone = board.board[loc]
            if stone == pla:
                bin_[1, p] = 1
            elif stone == opp:
                bin_[2, p] = 1
            if stone in (pla, opp):
                libs = board.num_liberties(loc)
                if 1 <= libs <= 3:
                    bin_[2 + libs, p] = 1

    # 6：劫與全局同形禁止的點
    if board.simple_ko_point is not None:
        bin_[6, idx(board.simple_ko_point)] = 1
    for y in range(N):
        for x in range(N):
            loc = board.loc(x, y)
            if board.board[loc] != Board.EMPTY or loc == board.simple_ko_point:
                continue
            if board.would_be_single_stone_suicide(pla, loc) or board.would_be_suicide(pla, loc):
                continue
            if pos.superko_banned(loc):
                bin_[6, idx(loc)] = 1

    # 9–13：最近 5 手（停一手記在全域特徵 0–4）
    history = min(5, len(pos.moves))
    for k in range(history):
        mpla, mloc = pos.moves[-1 - k]
        assert mpla == (opp if k % 2 == 0 else pla)
        if mloc == Board.PASS_LOC:
            glob[k] = 1
        else:
            bin_[9 + k, idx(mloc)] = 1

    # 14–17：征子
    def add_ladder(loc, p, working):
        bin_[14, p] = 1
        if board.board[loc] == opp and board.num_liberties(loc) > 1:
            for w in working:
                bin_[17, idx(w)] = 1
    iter_ladders(board, add_ladder)
    prev = pos.boards[-2] if history >= 1 else board
    prev2 = pos.boards[-3] if history >= 2 else prev

    def mark(ch):
        def f(_loc, p, _working):
            bin_[ch, p] = 1
        return f
    iter_ladders(prev, mark(15))
    iter_ladders(prev2, mark(16))

    # 18–19：Benson 活棋範圍＋其餘棋子（suicide 不合法）
    area = [0] * board.arrsize
    board.calculateArea(area, True, True, True, False)
    for y in range(N):
        for x in range(N):
            a = area[board.loc(x, y)]
            if a == pla:
                bin_[18, y * N + x] = 1
            elif a == opp:
                bin_[19, y * N + x] = 1

    # 全域特徵
    self_komi = pos.komi if pla == Board.WHITE else -pos.komi
    glob[5] = self_komi / 20
    glob[6], glob[7] = 1.0, 0.5             # 全局同形禁止
    if pos.moves and pos.moves[-1][1] == Board.PASS_LOC:
        glob[14] = 1                       # 再停一手就終局
    glob[18] = komi_wave(self_komi)
    return bin_.reshape(NUM_BIN, N, N), glob


def komi_wave(self_komi):
    """nninputs.cpp：依貼目與可能和棋的貼目之差產生三角波（81 點棋盤只有奇數貼目可能和棋）"""
    floor = math.floor((self_komi - 1) / 2) * 2 + 1
    delta = min(2.0, max(0.0, self_komi - floor))
    if delta < 0.5:
        return delta
    if delta < 1.5:
        return 1 - delta
    return delta - 2


def postprocess(pos, out):
    """與 KataGo nneval.cpp 相同的後處理；全部以輪到下的一方為視角"""
    policy, value, misc, own = out
    legal = np.array([pos.is_legal(pos.board.loc(i % N, i // N)) for i in range(N * N)] + [True])
    logits = np.where(legal, policy.astype(np.float64), -np.inf)
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    v = np.exp(value[:2].astype(np.float64) - value[:2].max())  # 全局同形＋數子法：無勝負機率視為 0
    v /= v.sum()
    return {
        'policy': [round(float(x), 6) for x in np.where(legal, probs, -1)],
        'winrate': round(float(v[0]), 6),
        'lead': round(float(misc[2]) * 20, 4),
        'scoreMean': round(float(misc[0]) * 20, 4),
        'ownership': [round(float(x), 6) for x in np.tanh(own.astype(np.float64))],
    }


def evaluate(session, feats):
    bins = np.stack([f[0] for f in feats])
    globs = np.stack([f[1] for f in feats])
    outs = session.run(['policy', 'value', 'miscvalue', 'ownership'], {'bin_input': bins, 'global_input': globs})
    return [[o[i] for o in outs] for i in range(len(feats))]


# ---------------------------------------------------------------- 測試盤面

# 名稱：（棋譜, 貼目）
SCENARIOS = {
    'empty': ('', KOMI),
    'one-move': ('E5', KOMI),
    'opening': ('E5 C4 G5 F3 C6', KOMI),
    'ko': ('E6 F6 D5 G5 E4 F4 F5 E5', KOMI),                  # 白 E5 提劫，黑不能立刻在 F5 提回
    'ko-recapture': ('E6 F6 D5 G5 E4 F4 F5 E5 C3 C7 F5', KOMI),  # 黑找劫材後提回，換白不能立刻提
    'pass-last': ('E5 E3 C3 pass', KOMI),
    'pass-history': ('E5 pass C3 pass G5', KOMI),
    'ladder': ('C3 D3 D4 C4 E3 B3 D2 C2 pass', KOMI),
    'ladder-2libs': ('E5 D5 F4 D4 E3 D3 C6 pass', KOMI),
    'atari': ('E5 E4 D4 F4 pass E6', KOMI),
    'komi-6.5': ('E5 C4 G5', 6.5),
    'komi-0': ('E5 C5', 0.0),
    'komi-7.5-white': ('E5', 7.5),
}


def random_game(Board, RefBoard, seed, length):
    """以固定種子的隨機對局產生中盤／終盤盤面（不填自己的真眼）"""
    rng = random.Random(seed)
    pos = Position(Board, RefBoard)
    for _ in range(length):
        cands = []
        for i in range(N * N):
            loc = pos.board.loc(i % N, i // N)
            if pos.is_legal(loc) and not pos.board.is_simple_eye(pos.pla, loc):
                cands.append(loc)
        if not cands:
            if pos.moves and pos.moves[-1][1] == Board.PASS_LOC:
                break
            pos.play(Board.PASS_LOC)
            continue
        pos.play(rng.choice(cands))
    return pos


def find_superko(Board, RefBoard, seeds):
    """找一個「非單純劫」的同形禁止點，用來驗證特徵 6 的全局同形部分"""
    for seed in seeds:
        rng = random.Random(seed)
        pos = Position(Board, RefBoard)
        for _ in range(400):
            for i in range(N * N):
                loc = pos.board.loc(i % N, i // N)
                if pos.board.board[loc] == Board.EMPTY and loc != pos.board.simple_ko_point \
                        and pos.board.would_be_legal(pos.pla, loc) and pos.superko_banned(loc):
                    return pos
            cands = [pos.board.loc(i % N, i // N) for i in range(N * N)]
            cands = [c for c in cands if pos.is_legal(c) and not pos.board.is_simple_eye(pos.pla, c)]
            if not cands:
                break
            pos.play(rng.choice(cands))
    return None


def build_positions(Board, RefBoard):
    positions = []
    for name, (seq, komi) in SCENARIOS.items():
        pos = Position(Board, RefBoard, komi)
        for c in seq.split():
            pos.play(c)
        positions.append((name, pos))
    for seed, length in [(1, 20), (2, 35), (3, 50), (4, 60), (5, 75), (6, 90), (7, 110), (8, 140)]:
        positions.append((f'random-{seed}-{length}', random_game(Board, RefBoard, seed, length)))
    sk = find_superko(Board, RefBoard, range(100, 400))
    if sk is not None:
        positions.append(('superko', sk))
    return positions


# ---------------------------------------------------------------- 和 KataGo 引擎比對

# KataGo 的規則與求值設定：全局同形禁止、數子法、禁止自殺；策略不加「樂觀」修正（預設 0.2）。
# 本遊戲沒有讓子，計分也不給白方讓子補償，所以 whiteHandicapBonus 設為 0
# （設成 N 時，白方開局停一手會被 KataGo 當成讓子棋而改變貼目特徵）
GTP_CONFIG = '''
koRule = POSITIONAL
scoringRule = AREA
taxRule = NONE
multiStoneSuicideLegal = false
hasButton = false
whiteHandicapBonus = 0
rootPolicyOptimism = 0.0
logToStderr = false
logAllGTPCommunication = false
logSearchInfo = false
logDir = {logdir}
numSearchThreads = 1
nnMaxBatchSize = 1
'''


class KataGoGtp:
    def __init__(self, exe, model):
        self.tmp = tempfile.TemporaryDirectory()
        config = f'{self.tmp.name}/gtp.cfg'
        with open(config, 'w') as f:
            f.write(GTP_CONFIG.format(logdir=self.tmp.name))
        self.proc = subprocess.Popen([exe, 'gtp', '-model', model, '-config', config],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.send(f'boardsize {N}')

    def send(self, cmd):
        self.proc.stdin.write(cmd + '\n')
        self.proc.stdin.flush()
        lines = []
        while True:
            line = self.proc.stdout.readline()
            if line == '':
                raise RuntimeError(f'KataGo 已結束（指令 {cmd}），請檢查執行檔與模型路徑')
            if line.strip() == '' and lines:
                break
            if not lines and not line.startswith(('=', '?')):
                continue  # 回應開始之前的雜訊（例如執行檔包裝層印出的訊息）
            lines.append(line.rstrip('\n'))
        assert lines[0].startswith('='), f'{cmd} → {lines}'
        lines[0] = lines[0][1:].strip()
        return [l for l in lines if l != '']

    def raw_nn(self, pos):
        self.send('clear_board')
        self.send(f'komi {pos.komi}')
        for pla, loc in pos.moves:
            self.send(f'play {"B" if pla == pos.Board.BLACK else "W"} {pos.coord(loc)}')
        lines = self.send('kata-raw-nn 0')
        res, i = {}, 0
        while i < len(lines):
            parts = lines[i].split()
            if parts[0] in ('policy', 'whiteOwnership'):
                vals = [float(x) if x != 'NAN' else -1.0 for row in lines[i + 1:i + 1 + N] for x in row.split()]
                res[parts[0]] = vals
                i += 1 + N
                continue
            if parts[0] == 'policyPass':
                res['policyPass'] = float(parts[1])
            elif len(parts) == 2:
                res[parts[0]] = float(parts[1])
            i += 1
        white = pos.pla == pos.Board.WHITE
        sign = 1 if white else -1
        return {
            'policy': res['policy'] + [res['policyPass']],
            'winrate': res['whiteWin'] if white else res['whiteLoss'],
            'lead': sign * res['whiteLead'],
            'ownership': [sign * x for x in res['whiteOwnership']],
        }


def max_err(a, b):
    return {
        'policy': max(abs(x - y) for x, y in zip(a['policy'], b['policy'])),
        'winrate': abs(a['winrate'] - b['winrate']),
        'lead': abs(a['lead'] - b['lead']),
        'ownership': max(abs(x - y) for x, y in zip(a['ownership'], b['ownership'])),
    }


def report(title, rows):
    print(title)
    worst = {}
    for name, err in rows:
        print(f'  {name:22s} policy {err["policy"]:.2e}  winrate {err["winrate"]:.2e}  '
              f'lead {err["lead"]:.3f}  ownership {err["ownership"]:.2e}')
        for k, v in err.items():
            worst[k] = max(worst.get(k, 0), v)
    print('  最大誤差：' + '，'.join(f'{k} {v:.2e}' for k, v in worst.items()))
    return worst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--katago-python', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fp32')
    ap.add_argument('--katago')
    ap.add_argument('--katago-model')
    args = ap.parse_args()

    import onnxruntime as ort
    Board, RefBoard = load_board_class(args.katago_python)
    positions = build_positions(Board, RefBoard)
    feats = [features(p) for _, p in positions]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1  # 單執行緒結果可重現
    sess = ort.InferenceSession(args.model, opts, providers=['CPUExecutionProvider'])
    results = [postprocess(p, o) for (_, p), o in zip(positions, evaluate(sess, feats))]

    if args.fp32:
        sess32 = ort.InferenceSession(args.fp32, opts, providers=['CPUExecutionProvider'])
        fp32 = [postprocess(p, o) for (_, p), o in zip(positions, evaluate(sess32, feats))]
        report('量化模型 vs fp32 模型', [(n, max_err(a, b)) for (n, _), a, b in zip(positions, results, fp32)])

    if args.katago:
        gtp = KataGoGtp(args.katago, args.katago_model)
        ref = [gtp.raw_nn(p) for _, p in positions]
        if args.fp32:
            report('fp32 模型（本工具的特徵編碼）vs KataGo 引擎', [(n, max_err(a, b)) for (n, _), a, b in zip(positions, fp32, ref)])
        report('量化模型 vs KataGo 引擎', [(n, max_err(a, b)) for (n, _), a, b in zip(positions, results, ref)])

    data = {
        'description': 'KataGo kata9x9 模型的參考輸出（tools/make_nn_reference.py 以 Python + onnxruntime 產生）',
        'model': args.model.split('/')[-1],
        'positions': [],
    }
    for (name, pos), (b, g), r in zip(positions, feats, results):
        flat = b.reshape(NUM_BIN, N * N)
        data['positions'].append({
            'name': name,
            'moves': [pos.coord(loc) for _, loc in pos.moves],
            'komi': pos.komi,
            'binOnes': [[int(i) for i in np.nonzero(flat[c])[0]] for c in range(NUM_BIN)],
            'global': [round(float(x), 6) for x in g],
            **r,
        })
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, separators=(',', ':'))
    print(f'寫入 {args.out}：{len(positions)} 個盤面')


if __name__ == '__main__':
    main()
