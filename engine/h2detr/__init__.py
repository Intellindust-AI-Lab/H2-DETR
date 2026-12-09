"""
H2-DETR: Hierarchical Hybrid Vision Transformer for Real-Time Object Detection
Copyright (c) 2026 The H2-DETR Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from Edgecrafter (https://github.com/Intellindust-AI-Lab/EdgeCrafter)
---------------------------------------------------------------------------------
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""


from .backbone import HierarchicalHybridViTAdapter
from .criterion import H2DETRCriterion
from .decoder import H2DETRTransformer
from .encoder import Encoder
from .matcher import HungarianMatcher
from .modeling import H2DETR, H2DETRSeg
from .postprocessor import PostProcessor
