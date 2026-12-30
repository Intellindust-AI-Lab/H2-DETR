<h3 align="center">
  H2-DETR: Hierarchical Hybrid Vision Transformer for Real-Time Object Detection
</h3>

<p align="center">
  <a href="https://intellindust-ai-lab.github.io/projects/H2-DETR"><img src="https://img.shields.io/badge/Webpage-H2--DETR-blue.svg" alt="Webpage"></a>
  <a href="https://arxiv.org/pdf/2612.14489"><img src="https://img.shields.io/badge/arXiv-paper-orange.svg" alt="arXiv"></a>
  <a href="./LICENSE.md"><img src="https://img.shields.io/badge/License-H2--DETR%20License-green.svg" alt="License"></a>
</p>

<p align="center">
  <a href="https://github.com/capsule2077">Longfei Liu</a><sup>1*</sup>, <a href="https://github.com/YutingLi0606">Yuting Li</a><sup>2,3*</sup>, <a href="https://fengzheai.com/">Zhe Feng</a><sup>1,4</sup>, <a href="https://openreview.net/profile?id=~Ke_Ye2">Ke Ye</a><sup>3</sup>, <a href="https://openreview.net/profile?id=~Shixiong_Kai1">Shixiong Kai</a><sup>3</sup>,   &nbsp; <br> <a href="https://dexiong.me/">Dexiong Chen</a><sup>5</sup>, <a href="https://mifa.sjtu.edu.cn/~weiranhuang/">Weiran Huang</a><sup>2</sup>, <a href="https://xuanlong-yu.github.io/">Xuanlong Yu</a><sup>1</sup>, <a href="https://xishen0220.github.io/">Xi Shen</a><sup>1†</sup>
</p>

<p align="center">
  <sup>1</sup> <a href="https://github.com/Intellindust-AI-Lab">Intellindust AI Lab</a>　<sup>2</sup> Shanghai Jiao Tong University　<sup>3</sup> Huawei Noah's Ark Lab　  &nbsp; <br> <sup>4</sup> Institute of Automation, Chinese Academy of Sciences　&nbsp; <br> <sup>5</sup> The Hong Kong University of Science and Technology (Guangzhou)
</p>

<p align="center">
  <sup>*</sup> Equal contribution. <sup>†</sup> Corresponding author.
</p>


<p align="center">
  <img src=".github/teaser.png" width="100%" alt="H2-DETR compared with state-of-the-art real-time detectors on COCO val2017 and VisDrone2019 val">
</p>

## Updates

- **[2026-12-23]** We release H2-DETR-N (Nano), achieving 48.0 AP with 4M parameters.
- **[2026-12-10]** Initial release of H2-DETR

## Table of Contents
- [Model Zoo](#1-model-zoo)
- [Installation](#2-installation)
- [Dataset Preparation](#3-dataset-preparation)
- [Model Configuration](#4-model-configuration)
- [Usage](#5-usage)
- [Tools](#6-tools)
- [Acknowledgments](#7-acknowledgments)
- [Citation](#8-citation)

---

## 1. Model Zoo

### COCO2017 Validation Results

> **Note**: Latency is measured on an NVIDIA T4 GPU with batch size 1 under FP16 precision using TensorRT (v10.6).
> `--` denotes COCO-only training, and `O365` denotes additional Objects365 pretraining. For instance segmentation, the `O365` results are obtained by directly transferring the detection model pretrained on Objects365. Instance segmentation reports mask AP.

### Object Detection

| Model | Extra Sup. | Size | AP<sub>50:95</sub> | #Params | GFLOPs | Latency (ms) | Config | Log | Checkpoint |
|:-----:|:----------:|:----:|:------------------:|:-------:|:------:|:------------:|:------:|:---:|:----------:|
| **H2-DETR-N** | -- | 640 | 48.0 | 4 | 23 | 3.31 | [config](./configs/h2detr/h2detr_n.yml) | - | [Weights](https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_n.pth) |
| **H2-DETR-S** | -- | 640 | 53.1 | 10 | 55 | 5.20 | [config](./configs/h2detr/h2detr_s.yml) | - | [Weights](https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_s.pth) |
| **H2-DETR-S** | O365 | 640 | 55.1 | 10 | 55 | 5.20 | - | - | - |
| **H2-DETR-M** | -- | 640 | 56.0 | 20 | 99 | 7.71 | [config](./configs/h2detr/h2detr_m.yml) | - | [Weights](https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_m.pth) |
| **H2-DETR-M** | O365 | 640 | 58.0 | 20 | 99 | 7.71 | - | - | - |
| **H2-DETR-L** | -- | 640 | 57.9 | 33 | 152 | 10.28 | [config](./configs/h2detr/h2detr_l.yml) | - | [Weights](https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_l.pth) |
| **H2-DETR-L** | O365 | 640 | 60.0 | 33 | 152 | 10.28 | - | - | - |
| **H2-DETR-X** | -- | 640 | 59.0 | 52 | 261 | 13.91 | [config](./configs/h2detr/h2detr_x.yml) | - | [Weights](https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_x.pth) |
| **H2-DETR-X** | O365 | 640 | 61.0 | 52 | 261 | 13.91 | - | - | - |

**Note**: Due to certain restrictions, we are currently unable to release the Objects365 pretrained weights. We are retraining the models to work around these restrictions, and will release the checkpoints as soon as the retraining is complete.

### Instance Segmentation

| Model | Extra Sup. | Size | AP<sub>50:95</sub> | #Params | GFLOPs | Latency (ms) | Config | Log | Checkpoint |
|:-----:|:----------:|:----:|:------------------:|:-------:|:------:|:------------:|:------:|:---:|:----------:|
| **H2-DETR-S** | -- | 640 | 44.4 | 9.8 | 63.6 | 6.93 | [config](./configs/h2detr_seg/h2detr_seg_s.yml) | - | [Weights](https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_seg_s.pth) |
| **H2-DETR-S** | O365 | 640 | 45.8 | 9.8 | 63.6 | 6.93 | - | - | - |
| **H2-DETR-M** | -- | 640 | 46.9 | 19.1 | 112.9 | 9.79 | [config](./configs/h2detr_seg/h2detr_seg_m.yml) | - | [Weights](https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_seg_m.pth) |
| **H2-DETR-M** | O365 | 640 | 48.2 | 19.1 | 112.9 | 9.79 | - | - | - |
| **H2-DETR-L** | -- | 640 | 48.8 | 32.5 | 165.8 | 12.41 | [config](./configs/h2detr_seg/h2detr_seg_l.yml) | - | [Weights](https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_seg_l.pth) |
| **H2-DETR-L** | O365 | 640 | 50.2 | 32.5 | 165.8 | 12.41 | - | - | - |
| **H2-DETR-X** | -- | 640 | 50.1 | 51.1 | 274.2 | 15.50 | [config](./configs/h2detr_seg/h2detr_seg_x.yml) | - | [Weights](https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_seg_x.pth) |
| **H2-DETR-X** | O365 | 640 | 51.1 | 51.1 | 274.2 | 15.50 | - | - | - |

### VisDrone2019-DET Validation Results

> **Note**: All models use 640 x 640 input and the same training strategy.

| Model | #Params | AP<sub>50:95</sub> | AP<sub>50</sub> | Config | Log | Checkpoint |
|:-----:|:-------:|:------------------:|:--------------:|:------:|:---:|:----------:|
| ECDet-S | 9.8 | 27.0 | 46.4 | - | - | - |
| **H2-DETR-S** | 9.9 | 30.0 | 50.2 | [config](./configs/visdrone/h2detr_s_visdrone.yml) | - | [Weights](https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_visdrone_s.pth) |
| ECDet-M | 19.2 | 28.7 | 48.7 | - | - | - |
| **H2-DETR-M** | 19.5 | 32.3 | 53.4 | [config](./configs/visdrone/h2detr_m_visdrone.yml) | - | [Weights](https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_visdrone_m.pth) |

---

## 2. Installation

```bash
# Create conda environment
conda create -n h2detr python=3.11 -y
conda activate h2detr
# Install dependencies
pip install -r requirements.txt
```


### Quick Start (Inference)
The easiest way to test H2-DETR is to run inference on a sample image using a trained checkpoint.
```bash
# Run PyTorch inference
# Make sure to replace `path/to/your/image.jpg` with an actual image path
# Add the "-d cuda / cpu" option to select the device
python tools/inference/torch_inf.py -c configs/h2detr/h2detr_l.yml -r path/to/h2detr_l.pth -i path/to/your/image.jpg
```


### Ascend NPU (single device, experimental)

For Ascend NPU evaluation, prepare a compatible CANN, PyTorch and TorchNPU
(`torch-npu`) environment first. TorchNPU is optional and is loaded explicitly
only when `-d npu:0` is selected. Existing CPU, CUDA and XPU commands are unchanged.

Tested with H2-DETR-N on Ascend A3, CANN 9.2.2, PyTorch 2.10.0,
TorchNPU 2.10.0.post7 and Python 3.12.

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python tools/inference/torch_inf.py \
  -c configs/h2detr/h2detr_n.yml -r path/to/h2detr_n.pth \
  -i path/to/image.jpg -d npu:0
```

For single-device FP32 fine-tuning, configure the dataset paths as described
below and use the existing SciPy matcher instead of the CUDA/Triton matcher:

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python train.py \
  -c configs/h2detr/h2detr_n.yml -t path/to/h2detr_n.pth -d npu:0 \
  -u H2DETRCriterion.matcher.lap_backend=scipy \
     train_dataloader.total_batch_size=2 val_dataloader.total_batch_size=2
```

The matching cost is copied to the CPU for SciPy's linear assignment; the
model forward and backward run on the NPU. The optional CUDA/Triton
`torch-linear-assignment` backend is not required for this SciPy path.
Do not use `--use-amp` or
`torchrun` for this experimental path. Distributed training, AMP and
TensorRT deployment are outside its validated scope.

All use of H2-DETR remains subject to the project's [license](LICENSE.md).


---

## 3. Dataset Preparation

### Custom Dataset

<details>
  <summary><strong>Object Detection</strong></summary>
  
  To train on your custom detection dataset in the COCO format, modify the <a href="./configs/dataset/custom.yml">custom.yml</a> configuration file:

<pre><code class="language-yaml">task: detection

evaluator:
  type: CocoEvaluator
  iou_types: ['bbox']
  verbose: False  # Set to True to output per-category AP

num_classes: 80  # Number of classes in your dataset
remap_mscoco_category: False  # Set to False to prevent automatic remapping of category IDs

train_dataloader:
  type: DataLoader
  dataset:
    type: CocoDetection
    img_folder: /path/to/your/dataset/train
    ann_file: /path/to/your/dataset/train/annotations.json
    ...
val_dataloader:
  type: DataLoader
  dataset:
    type: CocoDetection
    img_folder: /path/to/your/dataset/val
    ann_file: /path/to/your/dataset/val/annotations.json
    ...
</code></pre>

  <strong>Optional</strong>: To output per-category AP during evaluation, set <code>verbose: True</code> in your dataset configuration:

<pre><code class="language-yaml">evaluator:
  type: CocoEvaluator
  iou_types: ['bbox']
  verbose: True  # Output per-category AP
</code></pre>

</details>

<details close>
  <summary><strong>Instance Segmentation</strong></summary>
To train on a custom segmentation dataset in COCO format, simply follow the detection and update the <strong>img_folder</strong> and <strong>ann_file</strong> paths.
</details>

### COCO2017 Dataset

To reproduce our results on COCO2017, follow these steps:

> **Note**: Due to the non-deterministic nature of grid_sample during backward operations, results may vary slightly (approx. 0.2 AP). For further details, refer to this [PyTorch discussion](https://discuss.pytorch.org/t/f-grid-sample-non-deterministic-backward-results/27566).

1. **Download COCO2017** from [OpenDataLab](https://opendatalab.com/OpenDataLab/COCO_2017) or the [official COCO website](https://cocodataset.org/#download).

2. **Organize the dataset** as follows:
   ```
   /path/to/COCO2017/
   ├── annotations/
   │   ├── instances_train2017.json
   │   └── instances_val2017.json
   ├── train2017/
   └── val2017/
   ```

3. **Update paths** in [coco.yml](./configs/dataset/coco.yml):
   ```yaml
   train_dataloader:
     dataset:
       img_folder: /path/to/COCO2017/train2017/
       ann_file: /path/to/COCO2017/annotations/instances_train2017.json
   
   val_dataloader:
     dataset:
       img_folder: /path/to/COCO2017/val2017/
       ann_file: /path/to/COCO2017/annotations/instances_val2017.json
   ```

### VisDrone2019-DET Dataset

To reproduce our results on VisDrone2019-DET, follow these steps:

1. **Download VisDrone2019-DET** (VisDrone-DET trainset and valset) from the [official VisDrone repository](https://github.com/VisDrone/VisDrone-Dataset).

2. **Convert annotations to COCO format.** The original annotations are provided as per-image `.txt` files. Convert them into a single COCO-style `.json` file for each split. We exclude category 0 (ignored regions) and category 11 (others), retaining the 10 object categories for training and evaluation.

3. **Organize the dataset** as follows:
   ```
   /path/to/visdrone/
   ├── annotations/
   │   ├── train.json
   │   └── val.json
   ├── train/
   └── val/
   ```

4. **Update paths** in [visdrone.yml](./configs/dataset/visdrone.yml):
   ```yaml
   train_dataloader:
     dataset:
       img_folder: /path/to/visdrone/train2017/
       ann_file: /path/to/visdrone/annotations/train.json

   val_dataloader:
     dataset:
       img_folder: /path/to/visdrone/val2017/
       ann_file: /path/to/visdrone/annotations/val.json
   ```

---

## 4. Model Configuration

### Object Detection

Model configuration files are located in [configs/h2detr](./configs/h2detr/). Choose the appropriate configuration based on your computational budget and accuracy requirements.

For custom datasets, you may need to adjust specific parameters in your configuration file (e.g. **[h2detr_s.yml](./configs/h2detr/h2detr_s.yml)**):

```yaml
__include__: [
  '../dataset/coco.yml',  # Base dataset configuration. Replace with custom.yml when using a custom dataset
  'h2detr.yml',
]

HierarchicalHybridViTAdapter:
  name: h2vit_tiny                     # h2vit_nano | h2vit_tiny | h2vit_tinyplus | h2vit_small | h2vit_smallplus
  embed_dims: [192, 192, 192]
  depths: [4, 6, 2]
  num_heads: [1, 3, 3]
  proj_dim: 192
  ffn_ratio: 4
  weights_path: h2vits/h2vit_tiny.pth  # Distilled backbone weights. Automatically downloaded on first use if the file does not exist
  expansion: 1
  conv_act: relu

optimizer:
  type: AdamW
  params: 
    - # Backbone parameters excluding normalization layers and bias
      params: '^(?=.*.backbone)(?!.*(?:norm|bn|bias)).*$'
      lr: 0.000025

    - # Backbone normalization layers (norm/bn) and bias parameters
      params: '^(?=.*.backbone)(?=.*(?:norm|bn|bias)).*$'
      lr: 0.000025
      weight_decay: 0.

    - # Non-backbone normalization layers and bias parameters
      params: '^(?!.*\.backbone)(?=.*(?:norm|bn|bias)).*$'
      weight_decay: 0.

  lr: 0.0005                # Base learning rate for non-backbone parameters
  betas: [0.9, 0.999]      # AdamW beta coefficients
  weight_decay: 0.0001     # Weight decay applied to parameters except norm/bias

epochs: 74                 # Total training epochs
warmup_iter: 2000         # Number of iterations used for learning rate warmup
lr_gamma: 0.5             # Learning rate decay factor during LR scheduling

eval_spatial_size: [640, 640]  # Input resolution for training/evaluation (height, width)

train_dataloader:
  total_batch_size: 32      # Global batch size across all GPUs (inherited from h2detr.yml, adjust depending on GPU memory)
  dataset:
    transforms:
      mosaic_epoch: 36        # Apply Mosaic augmentation until this epoch
      mosaic_prob: 0.75       # Probability of applying Mosaic augmentation
      stop_epoch: 72          # Disable all augmentations after this epoch

  collate_fn:
    mixup_prob: 0.75          # Probability of applying MixUp augmentation
    mixup_epoch: 36           # Apply MixUp augmentation until this epoch
```

### Instance Segmentation

Model configuration files are located in [configs/h2detr_seg](./configs/h2detr_seg/). The configuration structure is identical to detection, but inherits from the detection config and adds segmentation-specific settings. 

For custom datasets, you may need to adjust the following settings in your config file(e.g. **[h2detr_seg_s.yml](./configs/h2detr_seg/h2detr_seg_s.yml)**):

```yaml
__include__: [
  '../dataset/coco.yml',  # Base dataset configuration. Replace with custom.yml when using a custom dataset
  '../h2detr/h2detr_s.yml',           # Inherit detection model configuration
  'h2detr_seg.yml',                      # Segmentation-specific configuration
]

train_dataloader:  # Add only the parameters you wish to override
...
```


---

## 5. Usage

### Training

Train from scratch using 4 GPUs:

```bash
# Detection
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  train.py -c configs/h2detr/h2detr_{SIZE}.yml --use-amp --seed=0

# Segmentation
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  train.py -c configs/h2detr_seg/h2detr_seg_{SIZE}.yml --use-amp --seed=0
```

For object detection, replace `{SIZE}` with `n`, `s`, `m`, `l`, or `x`. For instance segmentation, use `s`, `m`, `l`, or `x`.

### Evaluation

Evaluate a trained model:

```bash
# Detection
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  train.py -c configs/h2detr/h2detr_{SIZE}.yml --test-only -r /path/to/model.pth

# Segmentation
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  train.py -c configs/h2detr_seg/h2detr_seg_{SIZE}.yml --test-only -r /path/to/model.pth
```

### Fine-tuning

Fine-tune from a pre-trained checkpoint:

```bash
# Detection
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  train.py -c configs/h2detr/h2detr_{SIZE}.yml --use-amp --seed=0 -t /path/to/model.pth

# Segmentation
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  train.py -c configs/h2detr_seg/h2detr_seg_{SIZE}.yml --use-amp --seed=0 -t /path/to/model.pth
```

---

## 6. Tools

Additional utilities and tools can be found in the [tools](./tools/) directory:

- **Visualization Tools**

  PyTorch inference:
  ```bash
  # Detection
  python tools/inference/torch_inf.py -c configs/h2detr/h2detr_{SIZE}.yml -r h2detr_{SIZE}.pth -i example.jpg

  # Segmentation
  python tools/inference/torch_inf.py -c configs/h2detr_seg/h2detr_seg_{SIZE}.yml -r h2detr_seg_{SIZE}.pth -i example.jpg
  ```

  ONNX inference:
  ```bash
  # Detection
  python tools/inference/onnx_inf.py -o h2detr_{SIZE}.onnx -i example.jpg

  # Segmentation
  python tools/inference/onnx_inf.py -o h2detr_seg_{SIZE}.onnx -i example.jpg
  ```

- **Export Tools**

  Export to ONNX format:
  ```bash
  # Detection
  python tools/deployment/export_onnx.py -c configs/h2detr/h2detr_{SIZE}.yml -r h2detr_{SIZE}.pth

  # Segmentation
  python tools/deployment/export_onnx.py -c configs/h2detr_seg/h2detr_seg_{SIZE}.yml -r h2detr_seg_{SIZE}.pth
  ```

## 7. Acknowledgments

We built H2-DETR on [EdgeCrafter](https://github.com/Intellindust-AI-Lab/EdgeCrafter). We thank the teams behind EdgeCrafter, [DINOv3](https://github.com/facebookresearch/dinov3), and [LingBot-Vision](https://github.com/Robbyant/lingbot-vision) for sharing their work with the community.

## 8. Citation
If you find H2-DETR useful in your research, please consider citing:

```bibtex
@article{liu2026h2detr,
  title={{H2-DETR}: Hierarchical Hybrid Vision Transformer for Real-Time Object Detection},
  author={Liu, Longfei and Li, Yuting and Feng, Zhe and Ye, Ke and Kai, Shixiong and Chen, Dexiong and Huang, Weiran and Yu, Xuanlong and Shen, Xi},
  journal={arXiv preprint arXiv:2612.14489},
  year={2026}
}
```
