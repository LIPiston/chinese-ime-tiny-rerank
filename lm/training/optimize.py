# SPDX-License-Identifier: LGPL-2.1-or-later
"""Portable adaptation of the v1/v2 same-weight graph partitioner.

Run after pipeline export. Requires the named manual Step graph exported by
this package. Frontier quantization is retained before deferred head batching.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as H, numpy_helper as N


def prune(source, nodes, outputs, boundary=None, output_shape=None):
    boundary = boundary or {}
    needed, kept = set(outputs), []
    for node in reversed(list(nodes)):
        if any(x in needed and x not in boundary for x in node.output):
            kept.append(copy.deepcopy(node))
            needed.update(node.input)
    inputs = [copy.deepcopy(x) for x in source.graph.input if x.name in needed]
    inputs += list(boundary.values())
    initial = [copy.deepcopy(x) for x in source.graph.initializer if x.name in needed]
    known = {x.name: x for x in source.graph.output}
    out = [copy.deepcopy(known[x]) if x in known else H.make_tensor_value_info(x, T.FLOAT, output_shape) for x in outputs]
    graph = H.make_graph(list(reversed(kept)), "same-weight-partition", inputs, out, initial)
    model = H.make_model(graph, opset_imports=copy.deepcopy(source.opset_import))
    model.ir_version = source.ir_version
    return model


def optimize(model_path: Path, output: Path, width: int):
    if output.exists():
        raise FileExistsError(output)
    source = onnx.load(model_path)
    weights = {x.name: x for x in source.graph.initializer}
    core = prune(source, source.graph.node, ["next_state"])
    slices = {}
    for node in core.graph.node:
        if node.op_type == "Slice":
            slices.setdefault(node.input[0], []).append(node)
    if len(slices) != 6 or any(len(x) != 3 for x in slices.values()):
        raise ValueError("unsupported gate graph; use this package's manual three-layer Step export")
    core.graph.initializer.append(N.from_array(np.array([width] * 3, np.int64), "fixed_gate_sizes"))
    seen, nodes = set(), []
    for node in core.graph.node:
        if node.op_type == "Slice":
            key = node.input[0]
            if key not in seen:
                seen.add(key)
                nodes.append(H.make_node("Split", [key, "fixed_gate_sizes"], [n.output[0] for n in slices[key]], axis=1))
        else:
            nodes.append(copy.deepcopy(node))
    static = prune(core, nodes, ["next_state"])
    projection = "/inputs.0/Gemm_output_0"
    if projection not in {x for node in static.graph.node for x in node.output}:
        raise ValueError("input projection not found")
    projected = prune(static, static.graph.node, ["next_state"],
                      {projection: H.make_tensor_value_info(projection, T.FLOAT, ["batch", 3 * width])})
    linear = prune(static, static.graph.node, [projection], output_shape=["batch", 3 * width])
    graph = H.make_graph([H.make_node("DynamicQuantizeLinear", ["h"], ["q", "scale", "zero"])], "original-frontier",
                        [H.make_tensor_value_info("h", T.FLOAT, ["batch", width])],
                        [H.make_tensor_value_info("q", T.UINT8, ["batch", width]),
                         H.make_tensor_value_info("scale", T.FLOAT, []), H.make_tensor_value_info("zero", T.UINT8, [])])
    quant = H.make_model(graph, opset_imports=[H.make_opsetid("", 17)])
    quant.ir_version = source.ir_version
    head = next(n for n in source.graph.node if n.name == "/head/Gemm_MatMul_quant")
    bname, bzero = head.input[1], head.input[3]
    b = N.to_array(weights[bname])
    if b.shape[0] != width or not np.all(N.to_array(weights[bzero]) == 0):
        raise ValueError("width mismatch or nonsymmetric head")
    scale = "head.weight_Transposed_scale"
    initial = [copy.deepcopy(weights[k]) for k in [bname, bzero, scale, "head.bias"]]
    initial += [N.from_array(np.array(0, np.uint8), "a_zero"),
                N.from_array(b.astype(np.int32).sum(0, dtype=np.int32), "column_sum"),
                N.from_array(np.array([1], np.int64), "axis1")]
    nodes = [H.make_node("MatMulInteger", ["q", bname, "a_zero", bzero], ["raw"]),
             H.make_node("Cast", ["zeros"], ["z32"], to=T.INT32), H.make_node("Unsqueeze", ["z32", "axis1"], ["z2"]),
             H.make_node("Mul", ["z2", "column_sum"], ["offset"]), H.make_node("Sub", ["raw", "offset"], ["centered"]),
             H.make_node("Cast", ["centered"], ["float_product"], to=T.FLOAT),
             H.make_node("Unsqueeze", ["scales", "axis1"], ["scale2"]), H.make_node("Mul", ["scale2", scale], ["combined_scale"]),
             H.make_node("Mul", ["float_product", "combined_scale"], ["scaled"]), H.make_node("Add", ["scaled", "head.bias"], ["logits"]),
             H.make_node("LogSoftmax", ["logits"], ["lp"], axis=-1), H.make_node("GatherND", ["lp", "edges"], ["edge_logp"])]
    graph = H.make_graph(nodes, "deferred-head-original-quantization",
                        [H.make_tensor_value_info("q", T.UINT8, ["batch", width]), H.make_tensor_value_info("scales", T.FLOAT, ["batch"]),
                         H.make_tensor_value_info("zeros", T.UINT8, ["batch"]), H.make_tensor_value_info("edges", T.INT64, ["edges", 2])],
                        [H.make_tensor_value_info("edge_logp", T.FLOAT, ["edges"])], initial)
    head_model = H.make_model(graph, opset_imports=[H.make_opsetid("", 17)])
    head_model.ir_version = source.ir_version
    models = {"core-projected.onnx": projected, "input-projection.onnx": linear,
              "frontier-quant.onnx": quant, "batched-head-softmax.onnx": head_model}
    copies = 0
    for model in models.values():
        onnx.checker.check_model(model)
        for tensor in model.graph.initializer:
            if tensor.name in weights:
                if tensor.SerializeToString() != weights[tensor.name].SerializeToString():
                    raise ValueError("changed initializer " + tensor.name)
                copies += 1
    output.mkdir(parents=True)
    files = {}
    for name, model in models.items():
        path = output / name
        onnx.save(model, path)
        files[name] = {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    result = {"width": width, "vocab_size": int(b.shape[1]), "initializer_copies_verified": copies, "files": files,
              "source_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
              "scope": "same-weight transform; validate frontier scores and order on your data/platform before using"}
    (output / "graphs.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, choices=[192, 256, 320], required=True)
    args = parser.parse_args()
    optimize(args.model, args.output, args.width)
