"""Pack the existing grayscale hand detector without changing its convolution values."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import onnxruntime as ort
import torch

from train import HERE
from ultralytics import YOLO


V5 = HERE.parent
YOLO_LIMIT = 2_000_000
TOTAL_LIMIT = 4_000_000
FLOAT32, FLOAT16 = 1, 10
INT_ATTRIBUTE = 2


from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

def onnx_messages():
    # The field numbers and scalar encodings follow the ONNX ModelProto schema.
    # Protobuf preserves all fields outside this projection during serialization.
    d = descriptor_pb2.FileDescriptorProto(name="compact_onnx.proto", package="compact", syntax="proto2")
    field = descriptor_pb2.FieldDescriptorProto
    O, R = field.LABEL_OPTIONAL, field.LABEL_REPEATED
    I, L, S, B, M = field.TYPE_INT32, field.TYPE_INT64, field.TYPE_STRING, field.TYPE_BYTES, field.TYPE_MESSAGE
    fields = {
        "ModelProto": (("graph", 7, O, M, "GraphProto"),),
        "GraphProto": (("node", 1, R, M, "NodeProto"), ("initializer", 5, R, M, "TensorProto"),
                       ("input", 11, R, M, "ValueInfoProto"), ("output", 12, R, M, "ValueInfoProto")),
        "ValueInfoProto": (("name", 1, O, S), ("type", 2, O, M, "TypeProto")),
        "TypeProto": (("tensor_type", 1, O, M, "TensorTypeProto"),),
        "TensorTypeProto": (("elem_type", 1, O, I), ("shape", 2, O, M, "ShapeProto")),
        "ShapeProto": (("dim", 1, R, M, "DimensionProto"),),
        "DimensionProto": (("dim_value", 1, O, L), ("dim_param", 2, O, S)),
        "NodeProto": (("input", 1, R, S), ("output", 2, R, S), ("name", 3, O, S),
                      ("op_type", 4, O, S), ("attribute", 5, R, M, "AttributeProto"), ("domain", 7, O, S)),
        "TensorProto": (("dims", 1, R, L), ("data_type", 2, O, I), ("name", 8, O, S), ("raw_data", 9, O, B)),
        "AttributeProto": (("name", 1, O, S), ("i", 3, O, L), ("type", 20, O, I)),
    }
    for name, specs in fields.items():
        msg = d.message_type.add(name=name)
        for key, number, label, kind, *typ in specs:
            f = msg.field.add(name=key, number=number, label=label, type=kind)
            if typ:
                f.type_name = f".compact.{typ[0]}"
    pool = descriptor_pool.DescriptorPool()
    pool.Add(d)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("compact.ModelProto"))


def compact_graph(model, checkpoint):
    trained = YOLO(str(checkpoint)).model.float().cpu().eval()
    modules = dict(trained.named_modules())
    graph = model.graph
    conv_weights = {node.input[1] for node in graph.node if node.op_type == "Conv"}
    original_nodes = list(graph.node)
    inserted = []
    names = {arg for node in graph.node for arg in (*node.input, *node.output)}
    names.update(value.name for value in (*graph.input, *graph.output, *graph.initializer))

    candidates = sorted((weight for weight in graph.initializer
                         if weight.name in conv_weights and weight.data_type == FLOAT32
                         and weight.raw_data), key=lambda weight: len(weight.raw_data), reverse=True)
    selected = []
    for weight in candidates:
        original_name = weight.name
        module_name = original_name.removesuffix(".weight")
        convolution = modules[module_name]
        if not isinstance(convolution, torch.nn.Conv2d):
            continue
        parent = modules[module_name.rsplit(".", 1)[0]]
        batchnorm = getattr(parent, "bn", None) if module_name.endswith(".conv") else None
        values = convolution.weight.detach().numpy()
        packed = values.astype("<f2")
        expanded = packed.astype("<f4")
        scale = None
        if isinstance(batchnorm, torch.nn.BatchNorm2d):
            scale = (batchnorm.weight.detach() * torch.rsqrt(batchnorm.running_var + batchnorm.eps))
            scale = scale.numpy().reshape((-1, 1, 1, 1)).astype("<f4", copy=False)
            expanded *= scale
        reference = np.frombuffer(weight.raw_data, dtype="<f4").reshape(weight.dims)
        if not np.array_equal(expanded.view("<u4"), reference.view("<u4")):
            continue

        packed_name = f"{original_name}.stored_fp16"
        cast_name = original_name if scale is None else f"{original_name}.cast_fp32"
        scale_name = f"{original_name}.fusion_scale"
        if ({packed_name, cast_name, scale_name} - {original_name}) & names:
            raise ValueError(f"Value name already exists for {original_name}")

        weight.name = packed_name
        weight.data_type = FLOAT16
        weight.raw_data = packed.tobytes()
        cast = graph.node.add(op_type="Cast", input=[packed_name], output=[cast_name])
        cast.attribute.add(name="to", i=FLOAT32, type=INT_ATTRIBUTE)
        inserted.append(cast)
        if scale is not None:
            graph.initializer.add(name=scale_name, data_type=FLOAT32,
                                  dims=scale.shape, raw_data=scale.tobytes())
            multiply = graph.node.add(op_type="Mul", input=[cast_name, scale_name], output=[original_name])
            inserted.append(multiply)
        names.update((packed_name, cast_name, scale_name))
        selected.append(original_name)
        if model.ByteSize() <= YOLO_LIMIT:
            break
    del graph.node[:]
    graph.node.extend(inserted)
    graph.node.extend(original_nodes)
    if model.ByteSize() > YOLO_LIMIT:
        raise ValueError("Exact weight packing cannot meet the requested detector file limit")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", type=Path, default=HERE / "output-monochrome")
    parser.add_argument("--classifier", type=Path, default=V5 / "output-mobilenetv4")
    parser.add_argument("--checkpoint", type=Path,
                        default=HERE / "runs" / "hand-monochrome" / "weights" / "best.pt")
    parser.add_argument("--output", type=Path, default=V5 / "deploy-4mb")
    args = parser.parse_args()
    detector_folder = args.detector
    detector_path = detector_folder / "hand-yolo.onnx"
    classifier_folder = args.classifier
    classifier_path = classifier_folder / "pinch-v5-image.onnx"
    model = onnx_messages().FromString(detector_path.read_bytes())
    selected = compact_graph(model, args.checkpoint)
    packed = model.SerializeToString()
    if len(packed) + classifier_path.stat().st_size > TOTAL_LIMIT:
        raise ValueError("The deployed models exceed the combined budget")

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    baseline = ort.InferenceSession(detector_path.read_bytes(), sess_options=options,
                                    providers=["CPUExecutionProvider"])
    compact = ort.InferenceSession(packed, sess_options=options, providers=["CPUExecutionProvider"])
    generator = np.random.default_rng(0)
    for size in (192, 256, 320):
        image = generator.random((1, 1, size, size), dtype=np.float32)
        outputs = baseline.run(None, {"images": image})
        for before, after in zip(outputs, compact.run(None, {"images": image}), strict=True):
            np.testing.assert_array_equal(after, before)

    destination = args.output
    destination.mkdir(exist_ok=True)
    paths = (detector_folder / "hand-yolo.json", classifier_path,
             classifier_folder / "pinch-v5-image.json")
    (destination / "hand-yolo.onnx").write_bytes(packed)
    for source in paths:
        shutil.copyfile(source, destination / source.name)
    print(json.dumps({
        "output": str(destination), "packed_convolutions": len(selected),
        "yolo_bytes": len(packed), "v5_bytes": classifier_path.stat().st_size,
        "total_model_bytes": len(packed) + classifier_path.stat().st_size,
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
