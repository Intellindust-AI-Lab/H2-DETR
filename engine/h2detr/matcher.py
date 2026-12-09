"""
H2-DETR: Hierarchical Hybrid Vision Transformer for Real-Time Object Detection
Copyright (c) 2026 The H2-DETR Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from Edgecrafter (https://github.com/Intellindust-AI-Lab/EdgeCrafter)
---------------------------------------------------------------------------------
Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
Modules to compute the matching cost and solve the corresponding LSAP.

Copyright (c) 2024 The D-FINE Authors All Rights Reserved.
"""

import warnings
from numbers import Integral
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import register
from .box_ops import (batch_dice_loss, batch_sigmoid_ce_loss,
                      box_cxcywh_to_xyxy, generalized_box_iou)
from .lsap import HAS_GPU_LAP, SizeStager, solve_gpu, solve_scipy
from .segmentation_head import point_sample


@register()
class HungarianMatcher(nn.Module):
    """This class computes an assignment between the targets and the predictions of the network

    For efficiency reasons, the targets don't include the no_object. Because of this, in general,
    there are more predictions than targets. In this case, we do a 1-to-1 matching of the best predictions,
    while the others are un-matched (and thus treated as non-objects).
    """

    __share__ = [
        "use_focal_loss",
    ]

    def __init__(self, weight_dict, use_focal_loss=False, alpha=0.25, gamma=2.0,
                 mask_point_sample_ratio=None, lap_backend="auto", **kwargs):
        """Creates the matcher

        Params:
            cost_class: This is the relative weight of the classification error in the matching cost
            cost_bbox: This is the relative weight of the L1 error of the bounding box coordinates in the matching cost
            cost_giou: This is the relative weight of the giou loss of the bounding box in the matching cost
            lap_backend: "auto" | "gpu" | "scipy". Selects the batched GPU solver
                for the assignment and keeps the returned indices on the device.
        """
        super().__init__()

        self.cost_class = weight_dict["cost_class"]
        self.cost_bbox = weight_dict["cost_bbox"]
        self.cost_giou = weight_dict["cost_giou"]

        self.use_focal_loss = use_focal_loss
        self.alpha = alpha
        self.gamma = gamma
        
        self.mask_point_sample_ratio = mask_point_sample_ratio
        if self.mask_point_sample_ratio is not None:
            self.cost_mask_ce = weight_dict["cost_mask_ce"]
            self.cost_mask_dice = weight_dict["cost_mask_dice"]

        if lap_backend not in ("auto", "gpu", "scipy"):
            raise ValueError(f"Unknown lap_backend {lap_backend!r}; expected 'auto', 'gpu', or 'scipy'")
        if lap_backend == "gpu" and not HAS_GPU_LAP:
            raise RuntimeError(
                "lap_backend='gpu' requires torch_linear_assignment._triton; "
                "install torch-linear-assignment or choose 'auto'/'scipy'"
            )
        self.lap_backend = lap_backend
        self._stager = None
        self._warned_lap_fallback = False

        assert (
            self.cost_class != 0 or self.cost_bbox != 0 or self.cost_giou != 0
        ), "all costs cant be 0"

    @torch.no_grad()
    def forward(self, outputs: Dict[str, torch.Tensor], targets):
        """Performs the matching

        Params:
            outputs: This is a dict that contains at least these entries:
                 "pred_logits": Tensor of dim [batch_size, num_queries, num_classes] with the classification logits
                 "pred_boxes": Tensor of dim [batch_size, num_queries, 4] with the predicted box coordinates

            targets: This is a list of targets (len(targets) = batch_size), where each target is a dict containing:
                 "labels": Tensor of dim [num_target_boxes] (where num_target_boxes is the number of ground-truth
                           objects in the target) containing the class labels
                 "boxes": Tensor of dim [num_target_boxes, 4] containing the target box coordinates

        Returns:
            A list of size batch_size, containing tuples of (index_i, index_j) where:
                - index_i is the indices of the selected predictions (in order)
                - index_j is the indices of the corresponding selected targets (in order)
            For each batch element, it holds:
                len(index_i) = len(index_j) = min(num_queries, num_target_boxes)
        """
        bs, num_queries = outputs["pred_logits"].shape[:2]

        # We flatten to compute the cost matrices in a batch
        if self.use_focal_loss:
            out_prob = F.sigmoid(outputs["pred_logits"].flatten(0, 1))
        else:
            out_prob = (
                outputs["pred_logits"].flatten(0, 1).softmax(-1)
            )  # [batch_size * num_queries, num_classes]

        out_bbox = outputs["pred_boxes"].flatten(0, 1)  # [batch_size * num_queries, 4]

        # Also concat the target labels and boxes
        tgt_ids = torch.cat([v["labels"] for v in targets])
        tgt_bbox = torch.cat([v["boxes"] for v in targets])

        # Compute the classification cost. Contrary to the loss, we don't use the NLL,
        # but approximate it in 1 - proba[target class].
        # The 1 is a constant that doesn't change the matching, it can be ommitted.
        if self.use_focal_loss:
            out_prob = out_prob[:, tgt_ids]
            neg_cost_class = (
                (1 - self.alpha) * (out_prob**self.gamma) * (-(1 - out_prob + 1e-8).log())
            )
            pos_cost_class = (
                self.alpha * ((1 - out_prob) ** self.gamma) * (-(out_prob + 1e-8).log())
            )
            cost_class = pos_cost_class - neg_cost_class
        else:
            cost_class = -out_prob[:, tgt_ids]

        # Compute the L1 cost between boxes
        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)

        # Compute the giou cost betwen boxes
        cost_giou = -generalized_box_iou(box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_bbox))
        
        masks_present = "masks" in targets[0] and 'pred_masks' in outputs
        if masks_present:
            tgt_masks = torch.cat([v["masks"] for v in targets])
            out_masks = outputs["pred_masks"].flatten(0, 1)

            num_points = out_masks.shape[-2] * out_masks.shape[-1] // self.mask_point_sample_ratio

            tgt_masks = tgt_masks.to(out_masks.dtype)

            point_coords = torch.rand(1, num_points, 2, device=out_masks.device)
            pred_masks_logits = point_sample(out_masks.unsqueeze(1), point_coords.repeat(out_masks.shape[0], 1, 1), align_corners=False).squeeze(1)
            tgt_masks_flat = point_sample(tgt_masks.unsqueeze(1), point_coords.repeat(tgt_masks.shape[0], 1, 1), align_corners=False, mode="nearest").squeeze(1)

            # Binary cross-entropy with logits cost (mean over pixels), computed pairwise efficiently
            cost_mask_ce = batch_sigmoid_ce_loss(pred_masks_logits, tgt_masks_flat)

            # Dice loss cost (1 - dice coefficient)
            cost_mask_dice = batch_dice_loss(pred_masks_logits, tgt_masks_flat)
            
        # Final cost matrix 3 * self.cost_bbox + 2 * self.cost_class + self.cost_giou
        C = self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou
        if masks_present:
            C = C + self.cost_mask_ce * cost_mask_ce + self.cost_mask_dice * cost_mask_dice
        C = C.view(bs, num_queries, -1)
        C = torch.nan_to_num(C.float(), nan=1e6, posinf=1e6, neginf=1e6)

        sizes = [len(v["boxes"]) for v in targets]


        return {"indices": self._solve(C, sizes, num_queries)}

    def _solve(self, cost, sizes, num_queries):
        """Solve the matching cost with the selected backend."""
        if sum(sizes) == 0:
            empty = torch.zeros(0, dtype=torch.int64, device=cost.device)
            return [(empty, empty) for _ in sizes]

        if self.lap_backend == "scipy":
            return solve_scipy(cost, sizes)

        if HAS_GPU_LAP and cost.is_cuda and max(sizes) <= num_queries:
            if self._stager is None or self._stager.capacity < len(sizes):
                self._stager = SizeStager(len(sizes))
            return solve_gpu(cost, sizes, self._stager.offsets(sizes, cost.device))

        if not HAS_GPU_LAP:
            reason = "torch_linear_assignment._triton is unavailable"
        elif not cost.is_cuda:
            reason = f"cost tensor is on {cost.device}, not CUDA"
        else:
            reason = f"max targets ({max(sizes)}) exceeds queries ({num_queries})"

        if self.lap_backend == "gpu":
            raise RuntimeError(f"lap_backend='gpu' cannot run: {reason}")
        if not self._warned_lap_fallback:
            warnings.warn(f"LAP auto backend falling back to SciPy: {reason}", RuntimeWarning, stacklevel=2)
            self._warned_lap_fallback = True
        return solve_scipy(cost, sizes)
