"""
Copied from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

from typing import Dict

from ._solver import BaseSolver
from .h2detr_solver import H2DETRSolver

TASKS :Dict[str, BaseSolver] = {
    'detection': H2DETRSolver,
    'segmentation': H2DETRSolver
}
