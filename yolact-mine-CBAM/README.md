# Material Bag State Detection Based on Improved YOLACT

Corresponding paper: *Research on Material Bag State Detection Methods Based on Deep Learning*

## Overview

This project implements an improved YOLACT instance segmentation method for detecting and recognizing the placement states of material bags in industrial palletizing scenarios. Three improvements are made over the original YOLACT:

1. **Cosine-annealing learning-rate scheduler** (replacing the stepwise decay) — implemented in `train.py`
2. **CBAM attention mechanism** (embedded after the C1 and C3–C5 layers of the ResNet-101 backbone) — implemented in `backbone_se.py` (`ChannelAttention` / `SpatialAttention` / `CBAM`)
3. **Duplicate detection-box elimination mechanism** (NMS post-processing to remove duplicate classification errors) — implemented in `camera_dector4.py` (`remove_duplicate_detections()`)

Main results: Box mAP 96.14%, Mask mAP 92.16% (3.82 and 1.02 percentage points higher than the original YOLACT, respectively).

## Directory Structure

```
├── README.md
├── yolact.py           # Improved YOLACT instance segmentation model
├── backbone_se.py      # CBAM-equipped ResNet-101 backbone + config (Config / set_cfg / set_dataset)
├── train.py            # Training script (with cosine-annealing LR schedule)
├── eval.py             # Evaluation / inference script (outputs Box mAP, Mask mAP)
├── run_coco_eval.py    # Helper script for the official COCO cocoeval
├── camera_dector4.py   # Detection application entry (real-time detection + duplicate-box elimination + visualization)
├── environment.yml     # conda environment
├── data/
│   ├── config.py       # Main config (classes, backbone, data paths, learning rate, etc.)
│   ├── coco.py         # COCODetection data loader
│   ├── grid.npy        # Mask prototype grid
│   ├── yolact_example_*.png   # Example images (for quick verification)
│   ├── scripts/        # Data preparation scripts (COCO.sh / COCO_test.sh / mix_sets.py)
│   └── coco/           # Dataset directory (not included; place data here, see below)
├── layers/             # YOLACT custom layers (Detect, box_utils, output_utils, modules, etc.)
├── utils/              # Utilities (augmentations, functions, logger, timer, etc.)
└── _removed/           # Unrelated files moved out during cleanup
```

## Dataset

**The dataset is not included in this repository** (internal/confidential material, not publicly available). To obtain it, please contact the corresponding author.

- **Classes (3)**: `Tile` (normal), `Overturn` (sideways-tilted), `Overturn2` (upright-tilted); `num_classes = 4` (including background)
- **Annotation format**: COCO
- **Data augmentation**: mirroring, flipping, random noise, brightness, blurring, saturation, contrast, etc. (900 original images expanded to 7,200 in the paper)
- **Split ratio**: train / validation / test = 8:1:1

After obtaining the data, place it in the following structure (consistent with the paths in `data/config.py`):

```
data/coco/
├── annotations/
│   ├── instances_train2017.json
│   ├── instances_val2017.json
│   └── instances_test2017.json
└── images/
    ├── train2017/
    ├── val2017/
    └── test2017/
```

## Environment

```bash
conda env create -f environment.yml
conda activate yolact-env
```

Main dependencies: PyTorch ≥ 1.0.1, torchvision, opencv-python, pycocotools, matplotlib, numpy, PyQt5, etc.

> Note: `environment.yml` follows the original YOLACT environment (Python 3.7 / CUDA 10.0); the actual training environment in the paper was PyTorch + RTX 4060 + CUDA 11.6, so upgrade as needed.

## Training and Evaluation

Training example:

```bash
python train.py --config=yolact_base_config --batch_size=4 --num_epochs=101
```

Single-image evaluation:

```bash
python eval.py --trained_model=weights/yolact_base_101_66000.pth --score_threshold=0.4 --top_k=15 --image=color_640x400_204.png
```

## Notes

1. **Dataset**: the material-bag dataset is not included (not publicly available); contact the corresponding author and place it under `data/coco/` as described above.
2. **Model weights**: the `weights/` directory is not included; place the trained weights (e.g., `yolact_base_101_66000.pth`) into `weights/` before evaluation.
3. **`_removed/`**: non-core files moved out during cleanup (robot hand-eye calibration, depth positioning, detection GUI, point-cloud processing, test scripts, and documents); delete them if no longer needed.

## Acknowledgments

ChatGPT assisted with the typesetting of this article.
