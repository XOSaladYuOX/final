#!/usr/bin/env python3
"""
quantize_weights.py — 主幹卷積權重的 uint8 分組量化（運算仍是 float32）

用法：
  python tools/quantize_weights.py kata9x9-fp32.onnx models/kata9x9-b18c384nbt.onnx

殘差主幹裡的卷積（佔全部權重的 99%）改存成 uint8：每個輸出通道的權重攤平後每 32 個一組，
各組有自己的 scale（float16）與 zero point（uint8）。還原用的是 Cast → Sub → Mul → Reshape
這些一般運算，輸入全是常數，onnxruntime 建立 session 時就會做常數摺疊、換回 float32 權重，
所以 WebGPU 與 WASM 都照常以 float32 計算。輸入層、策略頭、價值頭等少量權重維持 float32。

為什麼不用 quantize_dynamic：它把每一層的「激發值」也動態量化成 uint8，18 個殘差區塊後誤差
累積到勝率差 9%、領先目數差 20 目；而且 ConvInteger 無法在 WebGPU 上執行。比較見 README。
"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

GROUP = 32


def quantize(w):
    """w：[oc, ic, k, k] → q [oc, groups, GROUP] uint8、scale [oc, groups, 1] float16、zero 同形狀 uint8"""
    flat = w.reshape(w.shape[0], -1, GROUP)
    lo = np.minimum(flat.min(axis=2, keepdims=True), 0.0)
    hi = np.maximum(flat.max(axis=2, keepdims=True), 0.0)
    scale = np.where(hi > lo, (hi - lo) / 255.0, 1.0).astype(np.float16)
    s32 = scale.astype(np.float32)
    zero = np.clip(np.round(-lo / s32), 0, 255).astype(np.uint8)
    q = np.clip(np.round(flat / s32) + zero, 0, 255).astype(np.uint8)
    return q, scale, zero


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    model = onnx.load(sys.argv[1])
    graph = model.graph
    inits = {t.name: t for t in graph.initializer}
    nodes, count, before, after = [], 0, 0, 0
    for node in graph.node:
        name = node.input[1] if node.op_type == 'Conv' else None
        w = numpy_helper.to_array(inits[name]) if name in inits else None
        # 只量化主幹：輸出通道 64 以上、不是直接吃棋盤特徵的第一層
        if w is not None and w.shape[0] >= 64 and node.input[0] != 'bin_input' and w[0].size % GROUP == 0:
            q, scale, zero = quantize(w)
            graph.initializer.remove(inits[name])
            graph.initializer.extend([
                numpy_helper.from_array(q, name + '_q'),
                numpy_helper.from_array(scale, name + '_scale'),
                numpy_helper.from_array(zero, name + '_zero'),
                numpy_helper.from_array(np.array(w.shape, np.int64), name + '_shape'),
            ])
            f = lambda suffix: f'{name}_{suffix}'  # noqa: E731
            nodes += [
                helper.make_node('Cast', [f('q')], [f('qf')], name=f('qf'), to=TensorProto.FLOAT),
                helper.make_node('Cast', [f('zero')], [f('zf')], name=f('zf'), to=TensorProto.FLOAT),
                helper.make_node('Cast', [f('scale')], [f('sf')], name=f('sf'), to=TensorProto.FLOAT),
                helper.make_node('Sub', [f('qf'), f('zf')], [f('centered')], name=f('centered')),
                helper.make_node('Mul', [f('centered'), f('sf')], [f('deq')], name=f('deq')),
                helper.make_node('Reshape', [f('deq'), f('shape')], [name], name=name + '_restore'),
            ]
            count += 1
            before += w.nbytes
            after += q.nbytes + scale.nbytes + zero.nbytes
        nodes.append(node)
    graph.ClearField('node')
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, sys.argv[2])
    print(f'量化 {count} 個卷積權重：{before / 1e6:.1f} MB → {after / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
