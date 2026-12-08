#!/usr/bin/env python3
"""
katago_to_onnx.py — 把 KataGo 的 .bin.gz 模型轉成 ONNX（固定 9×9、NCHW、批次大小可變）

用法：
  python tools/katago_to_onnx.py kata9x9-b18c384nbt-20231025.bin.gz models/kata9x9-fp32.onnx

依照 KataGo 原始碼（cpp/neuralnet/desc.cpp 讀檔、eigenbackend.cpp 前向計算）重建網路：
  - 支援模型版本 8～14 的 ordinary / gpool / nested_bottleneck 殘差區塊與 MISH / RELU 啟用函數
  - 緊接在卷積後的 BatchNorm 併入卷積權重；殘差主幹上的 BatchNorm 以 Mul + Add 表示
  - 全域池化在 9×9 時面積固定為 81，(sqrt(81) − 14) / 10 = −0.5 這類係數直接併入後面的矩陣
  - Mish 拆成基本運算（Exp、Mul、Add、Div、Min），WebGPU 與 WASM 都支援

輸入：bin_input [N,22,9,9]、global_input [N,19]
輸出：policy [N,82]（81 點＋停一手的 logits）、value [N,3]（勝／負／無勝負 logits）、
      miscvalue [N,6]（scoreMean、scoreStdev、lead、varTimeLeft、短期誤差兩項，皆未縮放）、
      ownership [N,81]（未經 tanh）
皆以「輪到下的一方」為視角。
"""
import gzip
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

BOARD = 9
AREA = BOARD * BOARD
POOL_SCALE = (BOARD - 14) / 10          # 全域池化的第二項係數
VALUE_SCALE2 = (BOARD - 14) ** 2 / 100 - 0.1  # 價值頭池化的第三項係數


class Reader:
    """KataGo 的模型格式：以空白分隔的文字欄位，權重是 "@BIN@" 之後的 little-endian float32 區塊"""

    def __init__(self, data):
        self.data = data
        self.pos = 0

    def token(self):
        d, i = self.data, self.pos
        while d[i] in b' \t\r\n':
            i += 1
        j = i
        while d[j] not in b' \t\r\n':
            j += 1
        self.pos = j
        return d[i:j].decode()

    def int(self):
        return int(self.token())

    def float(self):
        return float(self.token())

    def floats(self, count):
        at = self.data.index(b'@', self.pos)
        assert self.data[at:at + 5] == b'@BIN@', '找不到權重區塊'
        start = at + 5
        arr = np.frombuffer(self.data, dtype='<f4', count=count, offset=start).astype(np.float32)
        self.pos = start + count * 4
        # 與 KataGo 相同：極小的次正規數視為 0
        arr[np.abs(arr) < np.finfo(np.float32).tiny] = 0.0
        return arr


def read_conv(r):
    name = r.token()
    ky, kx, ic, oc, dy, dx = (r.int() for _ in range(6))
    assert dy == 1 and dx == 1, f'{name}: 不支援 dilation'
    w = r.floats(ky * kx * ic * oc).reshape(ky, kx, ic, oc).transpose(3, 2, 0, 1)
    return {'name': name, 'w': np.ascontiguousarray(w), 'k': ky}


def read_bn(r):
    name = r.token()
    c = r.int()
    eps = r.float()
    has_scale = r.int()
    has_bias = r.int()
    mean = r.floats(c)
    var = r.floats(c)
    scale = r.floats(c) if has_scale else np.ones(c, np.float32)
    bias = r.floats(c) if has_bias else np.zeros(c, np.float32)
    s = scale / np.sqrt(var + eps)
    return {'name': name, 's': s.astype(np.float32), 'b': (bias - s * mean).astype(np.float32)}


def read_act(r, version):
    r.token()
    if version < 11:
        return 'ACTIVATION_RELU'
    kind = r.token()
    assert kind in ('ACTIVATION_MISH', 'ACTIVATION_RELU', 'ACTIVATION_IDENTITY'), kind
    return kind


def read_matmul(r):
    r.token()
    ic, oc = r.int(), r.int()
    return r.floats(ic * oc).reshape(ic, oc)


def read_bias(r):
    r.token()
    return r.floats(r.int())


def read_block(r, version):
    kind = r.token()
    blk = {'kind': kind, 'name': r.token()}
    if kind == 'ordinary_block':
        blk.update(preBN=read_bn(r), preAct=read_act(r, version), conv1=read_conv(r),
                   midBN=read_bn(r), midAct=read_act(r, version), conv2=read_conv(r))
    elif kind == 'gpool_block':
        blk.update(preBN=read_bn(r), preAct=read_act(r, version), conv1=read_conv(r),
                   gconv=read_conv(r), gBN=read_bn(r), gAct=read_act(r, version),
                   gmul=read_matmul(r), midBN=read_bn(r), midAct=read_act(r, version),
                   conv2=read_conv(r))
    elif kind == 'nested_bottleneck_block':
        n = r.int()
        blk.update(preBN=read_bn(r), preAct=read_act(r, version), preConv=read_conv(r))
        blk['blocks'] = [read_block(r, version) for _ in range(n)]
        blk.update(postBN=read_bn(r), postAct=read_act(r, version), postConv=read_conv(r))
    else:
        raise ValueError(f'不支援的區塊種類 {kind}')
    return blk


def read_model(path):
    with gzip.open(path, 'rb') as f:
        r = Reader(f.read())
    m = {'name': r.token(), 'version': r.int(), 'nbin': r.int(), 'nglobal': r.int()}
    v = m['version']
    assert 8 <= v <= 14, f'只支援模型版本 8～14，這個檔案是 {v}'
    if v >= 13:
        m['postprocess'] = [r.float() for _ in range(7)]
    r.token()  # trunk
    nblocks = r.int()
    for _ in range(5):  # trunk / mid / regular / dilated / gpool 通道數
        r.int()
    m['initConv'] = read_conv(r)
    m['initMul'] = read_matmul(r)
    m['blocks'] = [read_block(r, v) for _ in range(nblocks)]
    m['tipBN'] = read_bn(r)
    m['tipAct'] = read_act(r, v)
    r.token()  # policy head
    m['p1Conv'] = read_conv(r)
    m['g1Conv'] = read_conv(r)
    m['g1BN'] = read_bn(r)
    m['g1Act'] = read_act(r, v)
    m['gpoolToBias'] = read_matmul(r)
    m['p1BN'] = read_bn(r)
    m['p1Act'] = read_act(r, v)
    m['p2Conv'] = read_conv(r)
    m['gpoolToPass'] = read_matmul(r)
    r.token()  # value head
    m['v1Conv'] = read_conv(r)
    m['v1BN'] = read_bn(r)
    m['v1Act'] = read_act(r, v)
    m['v2Mul'] = read_matmul(r)
    m['v2Bias'] = read_bias(r)
    m['v2Act'] = read_act(r, v)
    m['v3Mul'] = read_matmul(r)
    m['v3Bias'] = read_bias(r)
    m['sv3Mul'] = read_matmul(r)
    m['sv3Bias'] = read_bias(r)
    m['ownConv'] = read_conv(r)
    return m


class Graph:
    """逐步產生 ONNX 節點的小工具"""

    def __init__(self):
        self.nodes, self.inits, self.count = [], [], 0

    def uid(self, base):
        self.count += 1
        return f'{base}_{self.count}'

    def const(self, arr, base='c'):
        name = self.uid(base)
        self.inits.append(numpy_helper.from_array(np.asarray(arr, np.float32), name))
        return name

    def const_i64(self, arr, base='shape'):
        name = self.uid(base)
        self.inits.append(numpy_helper.from_array(np.asarray(arr, np.int64), name))
        return name

    def op(self, op_type, inputs, base=None, **attrs):
        out = self.uid(base or op_type.lower())
        self.nodes.append(helper.make_node(op_type, inputs, [out], name=out, **attrs))
        return out

    def act(self, x, kind):
        if kind == 'ACTIVATION_IDENTITY':
            return x
        if kind == 'ACTIVATION_RELU':
            return self.op('Relu', [x])
        # Mish(x) = x·tanh(softplus(x))；令 e = exp(x)，tanh(log(1+e)) = n / (n + 2)，n = e(e + 2)
        # x 先截在 20 以下避免 exp 溢位（x ≥ 20 時 n/(n+2) 在 float32 下就是 1）
        e = self.op('Exp', [self.op('Min', [x, self.const(20.0)])])
        n = self.op('Mul', [e, self.op('Add', [e, self.const(2.0)])])
        ratio = self.op('Div', [n, self.op('Add', [n, self.const(2.0)])])
        return self.op('Mul', [x, ratio], 'mish')

    def conv(self, x, conv, bn=None):
        """卷積；若緊接 BatchNorm 就把它併進權重與偏差"""
        w, k = conv['w'], conv['k']
        inputs = [x]
        if bn is not None:
            w = w * bn['s'][:, None, None, None]
            inputs += [self.const(w, 'w'), self.const(bn['b'], 'b')]
        else:
            inputs += [self.const(w, 'w')]
        return self.op('Conv', inputs, 'conv', kernel_shape=[k, k], pads=[k // 2] * 4)

    def affine(self, x, bn):
        c = len(bn['s'])
        mul = self.op('Mul', [x, self.const(bn['s'].reshape(1, c, 1, 1), 's')])
        return self.op('Add', [mul, self.const(bn['b'].reshape(1, c, 1, 1), 'b')])

    def pool_mean_max(self, x):
        """全域池化 → [N,C] 的平均與最大值（棋盤全滿 9×9，不需要遮罩）"""
        mean = self.op('Flatten', [self.op('GlobalAveragePool', [x])], axis=1)
        mx = self.op('Flatten', [self.op('GlobalMaxPool', [x])], axis=1)
        return mean, mx

    def channel_bias(self, x, vec):
        """把 [N,C] 加到 [N,C,9,9] 的每個點"""
        return self.op('Add', [x, self.op('Reshape', [vec, self.const_i64([-1, 0, 1, 1])])])

    def gpool_bias(self, g, mul, bn):
        """KataGo 的 gpool：[mean, mean·(−0.5), max] × 矩陣，再接 BatchNorm（縮放併入矩陣，偏差成為 Gemm 的 bias）"""
        c = mul.shape[0] // 3
        m1, m2, m3 = mul[:c], mul[c:2 * c], mul[2 * c:]
        folded = np.concatenate([m1 + POOL_SCALE * m2, m3], axis=0) * bn['s'][None, :]
        mean, mx = self.pool_mean_max(g)
        cat = self.op('Concat', [mean, mx], axis=1)
        return self.op('Gemm', [cat, self.const(folded, 'w'), self.const(bn['b'], 'b')])

    def block(self, x, blk):
        kind = blk['kind']
        if kind == 'ordinary_block':
            h = self.act(self.affine(x, blk['preBN']), blk['preAct'])
            h = self.act(self.conv(h, blk['conv1'], blk['midBN']), blk['midAct'])
            return self.op('Add', [x, self.conv(h, blk['conv2'])], 'res')
        if kind == 'gpool_block':
            h = self.act(self.affine(x, blk['preBN']), blk['preAct'])
            g = self.act(self.conv(h, blk['gconv'], blk['gBN']), blk['gAct'])
            bias = self.gpool_bias(g, blk['gmul'], blk['midBN'])
            reg = self.conv(h, {**blk['conv1'], 'w': blk['conv1']['w'] * blk['midBN']['s'][:, None, None, None]})
            h = self.act(self.channel_bias(reg, bias), blk['midAct'])
            return self.op('Add', [x, self.conv(h, blk['conv2'])], 'res')
        h = self.act(self.affine(x, blk['preBN']), blk['preAct'])
        h = self.conv(h, blk['preConv'])
        for inner in blk['blocks']:
            h = self.block(h, inner)
        h = self.act(self.affine(h, blk['postBN']), blk['postAct'])
        return self.op('Add', [x, self.conv(h, blk['postConv'])], 'res')


def build(m):
    g = Graph()
    x = g.conv('bin_input', m['initConv'])
    x = g.channel_bias(x, g.op('MatMul', ['global_input', g.const(m['initMul'], 'w')]))
    for blk in m['blocks']:
        x = g.block(x, blk)
    trunk = g.act(g.affine(x, m['tipBN']), m['tipAct'])

    # 策略頭：只保留第 0 個通道（一般策略），樂觀策略通道用不到
    g1 = g.act(g.conv(trunk, m['g1Conv'], m['g1BN']), m['g1Act'])
    bias = g.gpool_bias(g1, m['gpoolToBias'], m['p1BN'])
    p1w = m['p1Conv']['w'] * m['p1BN']['s'][:, None, None, None]
    p1 = g.act(g.channel_bias(g.conv(trunk, {**m['p1Conv'], 'w': p1w}), bias), m['p1Act'])
    p2 = g.conv(p1, {**m['p2Conv'], 'w': m['p2Conv']['w'][:1]})
    spatial = g.op('Reshape', [p2, g.const_i64([-1, AREA])])
    c = m['gpoolToPass'].shape[0] // 3
    pm = m['gpoolToPass'][:, :1]
    pass_w = np.concatenate([pm[:c] + POOL_SCALE * pm[c:2 * c], pm[2 * c:]], axis=0)
    gmean, gmax = g.pool_mean_max(g1)
    pass_logit = g.op('MatMul', [g.op('Concat', [gmean, gmax], axis=1), g.const(pass_w, 'w')])
    g.nodes.append(helper.make_node('Concat', [spatial, pass_logit], ['policy'], name='policy', axis=1))

    # 價值頭：池化只有平均值的三種縮放，直接併成一個矩陣
    v1 = g.act(g.conv(trunk, m['v1Conv'], m['v1BN']), m['v1Act'])
    vmean, _ = g.pool_mean_max(v1)
    cv = m['v2Mul'].shape[0] // 3
    v2w = m['v2Mul'][:cv] + POOL_SCALE * m['v2Mul'][cv:2 * cv] + VALUE_SCALE2 * m['v2Mul'][2 * cv:]
    v2 = g.act(g.op('Gemm', [vmean, g.const(v2w, 'w'), g.const(m['v2Bias'], 'b')]), m['v2Act'])
    g.nodes.append(helper.make_node('Gemm', [v2, g.const(m['v3Mul'], 'w'), g.const(m['v3Bias'], 'b')], ['value'], name='value'))
    g.nodes.append(helper.make_node('Gemm', [v2, g.const(m['sv3Mul'], 'w'), g.const(m['sv3Bias'], 'b')], ['miscvalue'], name='miscvalue'))
    own = g.conv(v1, m['ownConv'])
    g.nodes.append(helper.make_node('Reshape', [own, g.const_i64([-1, AREA])], ['ownership'], name='ownership'))

    nmisc = m['sv3Mul'].shape[1]
    graph = helper.make_graph(
        g.nodes, m['name'],
        [helper.make_tensor_value_info('bin_input', TensorProto.FLOAT, ['N', m['nbin'], BOARD, BOARD]),
         helper.make_tensor_value_info('global_input', TensorProto.FLOAT, ['N', m['nglobal']])],
        [helper.make_tensor_value_info('policy', TensorProto.FLOAT, ['N', AREA + 1]),
         helper.make_tensor_value_info('value', TensorProto.FLOAT, ['N', 3]),
         helper.make_tensor_value_info('miscvalue', TensorProto.FLOAT, ['N', nmisc]),
         helper.make_tensor_value_info('ownership', TensorProto.FLOAT, ['N', AREA])],
        g.inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], producer_name='katago_to_onnx.py')
    model.ir_version = 8
    meta = {'katago.name': m['name'], 'katago.version': str(m['version'])}
    for k, v in meta.items():
        model.metadata_props.append(onnx.StringStringEntryProto(key=k, value=v))
    onnx.checker.check_model(model)
    return model


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    m = read_model(sys.argv[1])
    model = build(m)
    onnx.save(model, sys.argv[2])
    print(f'{m["name"]}（版本 {m["version"]}）→ {sys.argv[2]}，{len(model.graph.node)} 個節點')


if __name__ == '__main__':
    main()
