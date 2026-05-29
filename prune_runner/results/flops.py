from __future__ import annotations

import torch.nn as nn
from torch_pruning.utils import count_ops_and_params


def measure_compute(model: nn.Module, example_inputs) -> dict[str, float | int]:
    flops, params = count_ops_and_params(model, example_inputs)
    return {"flops": float(flops), "params": int(params)}
