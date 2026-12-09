#!/usr/bin/env python3
"""
quantize_weights.py — 主幹卷積權重的 uint8 分組量化（運算仍是 float32）

用法：
  python tools/quantize_weights.py kata9x9-fp32.onnx models/kata9x9-b18c384nbt.onnx

殘差主幹裡的卷積（佔全部權重的 99%）改存成 uint8：每個輸出通道的權重攤平後每 32 個一組，
各組有自己的 scale 與 zero point（uint8）。scale 先取 float16 精度再存成 float32
（DequantizeLinear 的輸出型別和 scale 相同，要輸出 float32 權重）。輸入層、策略頭、價值頭等
少量權重維持 float32。

還原用一個 DequantizeLinear（opset 21 的分塊量化，block_size=32）再 Reshape 成卷積權重。
onnxruntime 預設不會對 DequantizeLinear 做常數摺疊，所以每次推論才把權重還原成 float32
（WebGPU 與 WASM 都照常以 float32 計算），記憶體裡只放 uint8 權重。早先的版本用
Cast → Sub → Mul → Reshape 還原，會在建立 session 時被常數摺疊，瀏覽器記憶體高峰約 850 MB，
在 iPhone 上實際遇過分頁當掉、自動重新整理；改成 DequantizeLinear 後約 450 MB。
桌機用 WASM 時，js/nn-worker.js 會設定 session.disable_quant_qdq 讓它在建立 session 時
摺疊成 float32（高峰約 590 MB，推論較快）；手機、平板維持每次推論才還原。

為什麼不用 quantize_dynamic：它把每一層的「激發值」也動態量化成 uint8，18 個殘差區塊後誤差
累積到勝率差 9%、領先目數差 20 目；而且 ConvInteger 無法在 WebGPU 上執行。比較見 README。
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

GROUP = 32


def quantize(w):
    """w：[oc, ic, k, k] → q [oc, groups·GROUP] uint8、scale [oc, groups] float32、zero 同形狀 uint8"""
    flat = w.reshape(w.shape[0], -1, GROUP)
    lo = np.minimum(flat.min(axis=2, keepdims=True), 0.0)
    hi = np.maximum(flat.max(axis=2, keepdims=True), 0.0)
    scale = np.where(hi > lo, (hi - lo) / 255.0, 1.0).astype(np.float16).astype(np.float32)
    zero = np.clip(np.round(-lo / scale), 0, 255).astype(np.uint8)
    q = np.clip(np.round(flat / scale) + zero, 0, 255).astype(np.uint8)
    return q.reshape(w.shape[0], -1), scale[..., 0], zero[..., 0]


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
                helper.make_node('DequantizeLinear', [f('q'), f('scale'), f('zero')], [f('deq')],
                                 name=f('deq'), axis=1, block_size=GROUP),
                helper.make_node('Reshape', [f('deq'), f('shape')], [name], name=name + '_restore'),
            ]
            count += 1
            before += w.nbytes
            after += q.nbytes + scale.nbytes + zero.nbytes
        nodes.append(node)
    graph.ClearField('node')
    graph.node.extend(nodes)
    for opset in model.opset_import:
        if opset.domain in ('', 'ai.onnx'):
            opset.version = max(opset.version, 21)  # DequantizeLinear 的 block_size 從 opset 21 開始
    onnx.checker.check_model(model)
    onnx.save(model, sys.argv[2])
    print(f'量化 {count} 個卷積權重：{before / 1e6:.1f} MB → {after / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
