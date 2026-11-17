# GRASP

**Room for Supervision: Training-Free Dataset Distillation for Object Detection**

GRASP (Geometry-guided Resolution Allocation and Scene Packing) constructs
compact detection datasets from real images and native bounding boxes without
training or querying a detector during construction.

This package provides the complete method, COCO generation at three budgets,
and Faster R-CNN-R50 / ViTDet-B/16 evaluation. Prebuilt COCO datasets at
**0.25%, 0.5%, and 1%** are available in the
[data release](https://github.com/tade1s/GRASP/releases/tag/coco-prebuilt-v1).
Download the lossless PNG images and annotations to skip generation and start
with the evaluation commands below.

## 1. Set up the environment

```bash
python scripts/install_requirements.py -r requirements.txt
```

## 2. Choose a reproduction workflow

Run the commands from the repository root. Replace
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

### B. Download a prebuilt dataset, then evaluate it

Download a dataset into `datasets/`. Only original COCO
`val2017/` and `annotations/instances_val2017.json` are needed; `train2017/`
is unnecessary. Each archive contains images, annotations, and the metadata
required by the dataset validator. Downloads are verified against `SHA256SUMS`.

| COCO budget | Download | Evaluation entry point |
| --- | --- | --- |
| 0.25% | [coco_025.tar.gz](https://github.com/tade1s/GRASP/releases/download/coco-prebuilt-v1/coco_025.tar.gz) | `scripts/evaluate_prebuilt_025.sh` |
| 0.5% | [coco_050.tar.gz](https://github.com/tade1s/GRASP/releases/download/coco-prebuilt-v1/coco_050.tar.gz) | `scripts/evaluate_prebuilt_050.sh` |
| 1% | [coco_100.tar.gz](https://github.com/tade1s/GRASP/releases/download/coco-prebuilt-v1/coco_100.tar.gz) | `scripts/evaluate_prebuilt_100.sh` |

```bash
# Download one budget (025, 050, or 100); use "all" to download all three.
bash scripts/download_prebuilt.sh 025

# Train Faster R-CNN on the downloaded data, then evaluate on COCO val2017.
bash scripts/evaluate_prebuilt_025.sh \
  --model frcnn --coco-root /absolute/path/to/COCO \
  --work-dir /absolute/path/to/grasp-runs/supplied_frcnn_025

# Download the MAE backbone, then evaluate with ViTDet.
bash scripts/download_backbones.sh
bash scripts/evaluate_prebuilt_025.sh \
  --model vitdet --coco-root /absolute/path/to/COCO \
  --work-dir /absolute/path/to/grasp-runs/supplied_vitdet_025
```

For 0.5% or 1%, download `050` or `100`, use the matching evaluation entry
point, and choose a separate `--work-dir`. These entry points train a detector
on the downloaded data before evaluation; trained detector weights are not
included. If you move a dataset, use `scripts/evaluate_coco.sh` with explicit
`--budget` and `--data` arguments as in workflow A.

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

For generation at 0.5% or 1%, follow workflow A with `--budget 0.5` or
`--budget 1` in both generation and evaluation commands. Alternatively, use
the matching prebuilt dataset in workflow B.

- Add `--replay` to generation to reconstruct the paper's stored layouts without
  repeating search; this still needs the original train2017 images.
- Add `--resume` to evaluation to continue a run in the same `--work-dir`.
- Add `--checkpoint /absolute/path/to/epoch_264.pth` to evaluation to test a
  trained detector directly, skipping training.

## Acknowledgements

GRASP is developed on the OD3 experimental codebase.


##  Citation

If you find our work useful, please cite it:

```bibtex
@misc{gan2026roomsupervisiontrainingfreedataset,
      title={Room for Supervision: Training-Free Dataset Distillation for Object Detection}, 
      author={Ziang Gan and Qi Zhu and Libao Zhang},
      year={2026},
      eprint={2611.20680},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.20680}, 
}
