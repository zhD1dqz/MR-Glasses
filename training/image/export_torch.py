"""Export standard ONNX operators from the local PyTorch installation."""

from importlib.util import find_spec
from unittest.mock import patch

import torch


def export_model(model, inputs, path, **options):
    if find_spec("onnx") is not None:
        import onnx

        torch.onnx.export(model, inputs, str(path), dynamo=False, **options)
        onnx.checker.check_model(str(path))
        return

    from torch.onnx._internal.torchscript_exporter import onnx_proto_utils

    def standard_operators_only(model_bytes, custom_opsets):
        if custom_opsets:
            raise ValueError("Exporting custom ONNX operators requires the onnx package")
        return model_bytes

    # The native exporter supplies the graph. The skipped step only adds custom functions.
    # Both training exporters load and numerically check the resulting file in ONNX Runtime.
    with patch.object(onnx_proto_utils, "_add_onnxscript_fn", standard_operators_only):
        torch.onnx.export(model, inputs, str(path), dynamo=False, **options)
