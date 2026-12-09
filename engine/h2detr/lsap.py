
"""
H2-DETR: Hierarchical Hybrid Vision Transformer for Real-Time Object Detection
Copyright (c) 2026 The H2-DETR Authors. All Rights Reserved.
"""
import torch
from scipy.optimize import linear_sum_assignment

try:
    from torch_linear_assignment._triton import \
        batch_linear_assignment as _gpu_batch_lap
    HAS_GPU_LAP = True
except Exception:
    HAS_GPU_LAP = False


_PAD_COST = 1e6


class SizeStager:
    """Stage a per-image target-count list so the H2D copy does not block.
    """

    def __init__(self, capacity):
        self._offsets = torch.zeros(capacity + 1, dtype=torch.int64).pin_memory()
        self.capacity = capacity
        self._key = None
        self._value = None
        self._event = None

    def offsets(self, sizes, device):

        key = (tuple(sizes), device)
        if self._key == key:
            return self._value

        if self._event is not None:
            self._event.synchronize()

        if len(sizes) + 1 > self._offsets.numel():
            self._offsets = torch.zeros(len(sizes) + 1, dtype=torch.int64).pin_memory()
        host = self._offsets[: len(sizes) + 1]
        host[0] = 0
        torch.cumsum(torch.as_tensor(sizes, dtype=torch.int64), 0, out=host[1:])

        self._value = host.to(device, non_blocking=True)
        self._event = torch.cuda.Event()
        self._event.record()
        self._key = key
        return self._value


def solve_scipy(cost, sizes):
    """Reference path. One blocking D2H per call, as before."""
    cost_cpu = cost.cpu()
    return [
        (torch.as_tensor(row, dtype=torch.int64), torch.as_tensor(col, dtype=torch.int64))
        for row, col in (
            linear_sum_assignment(chunk[i])
            for i, chunk in enumerate(cost_cpu.split(sizes, -1))
        )
    ]


def solve_gpu(cost, sizes, offsets):
    """Solve every image on the GPU; returned indices stay on the device.

    ``offsets`` is the exclusive prefix sum of ``sizes`` already on the device.
    """
    batch, num_queries, _ = cost.shape
    width = max(sizes)

    positions = torch.arange(width, device=cost.device)
    valid = positions.unsqueeze(0) < (offsets[1:] - offsets[:-1]).unsqueeze(1)

    gather_index = (offsets[:-1].unsqueeze(1) + positions.unsqueeze(0)).clamp(max=cost.shape[2] - 1)

    padded = torch.gather(cost, 2, gather_index[:, None, :].expand(batch, num_queries, width))
    padded = torch.where(valid[:, None, :], padded, _PAD_COST).contiguous()

    assignment = _gpu_batch_lap(padded, validation="off")      # [B, W], -1 unmatched
    columns = assignment.clamp(min=0)
    keep = (assignment >= 0) & valid.gather(1, columns)

    flat = batch * num_queries
    order = torch.argsort(
        (~keep).to(torch.int64).reshape(-1) * flat
        + torch.arange(flat, device=cost.device)
    )
    selected = order[: sum(sizes)]

    rows = selected % num_queries
    cols = columns.reshape(-1).gather(0, selected)
    return list(zip(torch.split(rows, sizes), torch.split(cols, sizes)))
