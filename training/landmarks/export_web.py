"""Build the offline browser model bundle from the existing local weights."""
from pathlib import Path
import argparse
import io
import json
import numpy as np
import onnx
from onnx import helper,numpy_helper
import onnxruntime as ort
import torch
from student_net import Student,Deploy

here=Path(__file__).resolve().parent
out=here/"web/models"


def store_fp16(model, weights=None):
    """Store selected parameters in FP16 and cast them back before FP32 inference."""
    casts = []
    for init in model.graph.initializer:
        if weights is not None and init.name not in weights:
            continue
        value = numpy_helper.to_array(init)
        if value.dtype != np.float32 or (weights is None and value.size < 8):
            continue
        with np.errstate(over="ignore"):
            half = value.astype(np.float16)
        if weights is None:
            # Palm weights originally came from TFLite. Pack only exact FP16 values.
            if not np.array_equal(value, half.astype(np.float32)):
                continue
        elif not np.isfinite(half).all():
            raise ValueError(f"Invalid FP16 parameter: {init.name}")
        name = init.name
        init.CopyFrom(numpy_helper.from_array(half, name + "_f16"))
        casts.append(helper.make_node("Cast", [init.name], [name], to=onnx.TensorProto.FLOAT))
    nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(casts + nodes)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def export_student(model, keep_fp32=(), size=128):
    deploy = Deploy(model.cpu()).eval()
    buffer = io.BytesIO()
    channels = model.s32[0][0].in_channels
    input_name = "gray" if channels == 1 else "rgb"
    torch.onnx.export(deploy, torch.zeros(1,channels,size,size), buffer, opset_version=17,
                      input_names=[input_name], output_names=["xy"], dynamo=False)
    student = onnx.load_model_from_string(buffer.getvalue())
    convolutions = [node for node in student.graph.node if node.op_type == "Conv"]
    if any(not any(node.name.startswith(prefix) for node in convolutions) for prefix in keep_fp32):
        raise ValueError("FP32 prefix did not match an exported convolution")
    conv_parameters = {name for node in convolutions if not node.name.startswith(keep_fp32) for name in node.input[1:]}
    student_bytes = store_fp16(student, conv_parameters)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(student_bytes, opts, providers=["CPUExecutionProvider"])
    if channels == 1:
        # Near-tied heatmap peaks can switch after FP16 rounding. Check the float
        # graph separately and measure the deployed coordinate error on gray crops.
        from train_upright import make_crop

        reference = ort.InferenceSession(buffer.getvalue(), opts, providers=["CPUExecutionProvider"])
        exact_errors, storage_errors = [], []
        with torch.inference_mode():
            for shard in sorted((here/"student-data").glob("batch-*.npz")):
                with np.load(shard) as data:
                    for row, points in zip(map(json.loads,data["meta"]), data["xy"]):
                        if row["mode"] != "gray" or row["split"] != "validation":
                            continue
                        crop, _ = make_crop((row, points),size)
                        x = np.ascontiguousarray(crop[:,:,0][None,None], np.float32)/255
                        source, = reference.run(None, {"gray":x})
                        packed, = session.run(None, {"gray":x})
                        exact_errors.append(abs(deploy(torch.from_numpy(x)).numpy()-source).max())
                        storage_errors.append(abs(source-packed))
        errors = np.stack(storage_errors)
        p99 = np.percentile(errors,99)
        print("grayscale validation crops",len(errors),"FP32 max",max(exact_errors),
              "FP16 P99 / max",p99,errors.max())
        if not np.isfinite(errors).all() or max(exact_errors) > .1 or p99 > .1 or errors.max() > 4:
            raise ValueError("Grayscale ONNX coordinate mismatch")
        return student_bytes
    errors = []
    with np.load(next((here/"student-data").glob("batch-*.npz"))) as data, torch.inference_mode():
        for crop in data["img"][:24]:
            if crop.shape[:2] != (size,size):
                import cv2
                crop = cv2.resize(crop,(size,size),interpolation=cv2.INTER_LINEAR)
            x = np.ascontiguousarray(crop[:,:,::-1].transpose(2,0,1)[None], np.float32)/255
            errors.append(abs(deploy(torch.from_numpy(x)).numpy()-session.run(None, {input_name:x})[0]).max())
    print("max coordinate error (crop pixels)", max(errors))
    if not np.isfinite(errors).all() or max(errors) > .1:
        raise ValueError("FP16 ONNX coordinate mismatch")
    return student_bytes


def load_student(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return Student.from_state_dict(state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=here/"web-upright.pt")
    parser.add_argument("--student-output", type=Path, help="Export only the student into this file.")
    parser.add_argument("--size", type=int, choices=(128,192), default=128)
    parser.add_argument("--keep-fp32", action="append", default=[], metavar="PREFIX",
                        help="Keep weights of ONNX convolutions with this name prefix in FP32.")
    args = parser.parse_args()
    student_bytes = export_student(load_student(args.checkpoint),tuple(args.keep_fp32),args.size)
    if args.student_output is not None:
        args.student_output.write_bytes(student_bytes)
        print("student bytes", len(student_bytes))
        return
    src = here.parent/"image/demo/assets/palm-detector.onnx"
    palm = onnx.load_model_from_string(src.read_bytes())
    palm_bytes = store_fp16(palm)
    g = json.loads((here/"web-upright-rule.json").read_text("utf8"))
    rule_bytes = json.dumps(g, separators=(",",":")).encode("utf8")
    size = sum(map(len, (palm_bytes, student_bytes, rule_bytes)))
    print("bundle bytes", size)
    if size > 4_000_000:
        raise ValueError("Model budget exceeded")
    out.mkdir(parents=True, exist_ok=True)
    (out/"student.onnx").write_bytes(student_bytes)
    (out/"palm.onnx").write_bytes(palm_bytes)
    (out/"pinch.json").write_bytes(rule_bytes)


if __name__ == "__main__":
    main()
