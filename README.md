# GRASP

**Room for Supervision: Training-Free Dataset Distillation for Object Detection**

GRASP (Geometry-guided Resolution Allocation and Scene Packing) constructs
compact detection datasets from real images and native bounding boxes without
training or querying a detector during construction.

This package provides the complete method, COCO generation at three budgets,
and Faster R-CNN-R50 / ViTDet-B/16 evaluation. The supplementary package includes
`datasets/coco_025/`: **297 lossless PNG images and 15,000 boxes**, ready for
training. You can skip generation and start with the evaluation commands below.

## 1. Set up the environment

```bash
python scripts/install_requirements.py -r requirements.txt
```

## 2. Choose a reproduction workflow

Run the commands from the extracted `code/` directory. Replace
`/absolute/path/to/...` with your paths directly in the command-line arguments.
Evaluation trains a detector on the distilled data and reports AP on COCO val2017.

### A. Generate a dataset, then evaluate it

This workflow needs COCO `train2017/`, `val2017/`, and their annotations under
`annotations/instances_train2017.json` and `annotations/instances_val2017.json`.
Use an empty directory for `--output`, then pass that same directory to `--data`:

```bash
# Generate COCO 0.25%.
bash scripts/generate_coco.sh \
  --coco-root /absolute/path/to/COCO --budget 0.25 \
  --output /absolute/path/to/generated-data/coco_025

# Evaluate the generated dataset with Faster R-CNN.
bash scripts/evaluate_coco.sh \
  --model frcnn --budget 0.25 --coco-root /absolute/path/to/COCO \
  --data /absolute/path/to/generated-data/coco_025 \
  --work-dir /absolute/path/to/grasp-runs/generated_frcnn_025

# Download the MAE backbone, then evaluate with ViTDet.
bash scripts/download_backbones.sh
bash scripts/evaluate_coco.sh \
  --model vitdet --budget 0.25 --coco-root /absolute/path/to/COCO \
  --data /absolute/path/to/generated-data/coco_025 \
  --work-dir /absolute/path/to/grasp-runs/generated_vitdet_025
```

### B. Evaluate the supplied COCO 0.25% dataset

Skip generation and use `datasets/coco_025/` directly. Only original COCO
`val2017/` and `annotations/instances_val2017.json` are needed; `train2017/`
is unnecessary. If you move the supplied dataset, change `--data` to its new path.

```bash
# Evaluate the supplied dataset with Faster R-CNN.
bash scripts/evaluate_coco.sh \
  --model frcnn --budget 0.25 --coco-root /absolute/path/to/COCO \
  --data datasets/coco_025 \
  --work-dir /absolute/path/to/grasp-runs/supplied_frcnn_025

# Download the MAE backbone, then evaluate with ViTDet.
bash scripts/download_backbones.sh
bash scripts/evaluate_coco.sh \
  --model vitdet --budget 0.25 --coco-root /absolute/path/to/COCO \
  --data datasets/coco_025 \
  --work-dir /absolute/path/to/grasp-runs/supplied_vitdet_025
```

Faster R-CNN downloads its ImageNet backbone automatically. For either model,
use `--backbone-checkpoint /absolute/path/to/backbone.pth` to supply local
initialization weights. Final results are written to `metrics.json` under
`--work-dir`; multiply AP values by 100 for percentage points.

## 3. Other budgets and options

| COCO budget | Images | Native boxes | Canvas width × height |
| --- | ---: | ---: | --- |
| 0.25% | 297 | 15,000 | 484 × 578 |
| 0.5% | 593 | 30,000 | 484 × 578 |
| 1% | 1,185 | 60,000 | 484 × 578 |

For 0.5% or 1%, follow workflow A with `--budget 0.5` or `--budget 1` in both
generation and evaluation commands. Choose separate output/work directories
and point evaluation's `--data` to generation's `--output`.

- Add `--replay` to generation to reconstruct the paper's stored layouts without
  repeating search; this still needs the original train2017 images.
- Add `--resume` to evaluation to continue a run in the same `--work-dir`.
- Add `--checkpoint /absolute/path/to/epoch_264.pth` to evaluation to test a
  trained detector directly, skipping training.

## Acknowledgements

GRASP is developed on the OD3 experimental codebase.
