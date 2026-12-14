"""Expose tracking confidence on an exported landmark graph without retraining."""
import argparse
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    model = onnx.load(str(args.source))
    if any(x.name == 'peaks' for x in model.graph.output):
        parser.error('The input already exposes peaks.')
    # One spatial softmax per heatmap, flattened to [1, 21, 2304].
    softmax, = [n for n in model.graph.node if n.op_type == 'Softmax']
    model.graph.node.append(helper.make_node('ReduceMax', [softmax.output[0]],
                                             ['peaks'], axes=[2], keepdims=0))
    model.graph.output.append(helper.make_tensor_value_info('peaks', TensorProto.FLOAT, [1, 21]))
    onnx.checker.check_model(model)
    with args.destination.open('xb') as f:
        f.write(model.SerializeToString())


if __name__ == '__main__':
    main()

