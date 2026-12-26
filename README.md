# Search and Rescue Person Detection

YOLOv8s and SAHI for small-person detection in high-resolution aerial imagery.

[Live application on Hugging Face Spaces](https://huggingface.co/spaces/Sumitraut2003/PersonDetection)

## Overview

People in drone photographs can occupy very few pixels. Resizing an entire image to a standard detector input size can erase important visual details. This project fine-tunes a COCO-pretrained YOLOv8s detector on overlapping image tiles and uses Slicing Aided Hyper Inference (SAHI) to detect people in full-resolution photographs. The objective is to prioritize recall while providing confidence scores and zoomed crops for human review.

## Features

- Drone image upload, bounding boxes, confidence scores and person count.
- Zoomed crops of detected people.
- Adjustable confidence threshold without repeating inference.
- ZeroGPU-compatible Gradio deployment and response-time display.
- Comparison of full-image and sliced inference using the same trained model.

## Dataset

HERIDAL — [dataset download and attribution](https://zenodo.org/records/5662351). The training report identifies the dataset license as CC BY 3.0; retain original attribution and verify redistribution terms before publishing images.

| Split | Original photos |
|---|---:|
| Training | 1,152 |
| Validation | 330 |
| Test | 165 |
| Total | 1,647 |

Original photographs were randomly split approximately 70/20/10 before tiling, using seed 42. Training and validation images were tiled separately; test photographs remained whole for evaluation. This prevents tiles from the same original image crossing splits, though near-duplicate scenes were not independently audited.

## Methodology

```mermaid
flowchart TD
 A[HERIDAL photos and VOC annotations] --> B[Split original photographs]
 B --> C[Tile training and validation images]
 C --> D[Fine-tune YOLOv8s]
 D --> E[Best model weights]
 E --> F[Full-image baseline]
 E --> G[SAHI overlapping slices]
 F --> H[Held-out test evaluation]
 G --> H
 E --> I[Gradio application with SAHI]
```

| Training setting | Value |
|---|---|
| Model | YOLOv8s, COCO pretrained |
| Classes | 1 (person) |
| Epoch limit | 30 |
| Early stopping patience | 10 |
| Batch size | 16 |
| Image / tile size | 640 × 640 |
| Tile overlap | 20% |
| Tile stride | 512 pixels |
| Seed | 42 |
| Training environment | Google Colab T4 GPU (reported) |
| Inference merging | NMS, IoU threshold 0.5 |

The preprocessing retains boxes with at least 50% of their original area inside a tile and samples background tiles to reduce imbalance. SAHI merges overlapping predictions back into original-image coordinates.

## Test results

The same tile-trained model was evaluated with and without sliced inference on 165 held-out photos containing 373 annotated people. The notebook computes single-class AP at IoU 0.5 using a precision envelope, with predictions collected at confidence 0.01.

| Metric | Full-image inference | SAHI inference |
|---|---:|---:|
| mAP@50 | 3.30% | **86.60%** |
| Recall at 0.15 | 6.17% | **93.03%** |
| Precision at 0.15 | 22.33% | **46.27%** |
| True positives | 23 | 347 |
| Missed people | 350 | 26 |
| False alarms | 80 | 403 |
| Average time/photo (Colab GPU) | 0.21 s | 0.76 s |

SAHI improved recall by 86.86 percentage points and mAP@50 by 83.30 percentage points, at approximately 3.6 times the inference time. This comparison isolates the inference slicing method, not separate training strategies. Hosted response time can differ from the Colab benchmark.

### Confidence threshold analysis (SAHI)

| Confidence | Recall | Precision | Found | Missed | False alarms |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 94.91% | 28.90% | 354 | 19 | 871 |
| 0.10 | 93.57% | 39.13% | 349 | 24 | 543 |
| **0.15** | **93.03%** | **46.27%** | **347** | **26** | **403** |
| 0.25 | 90.88% | 57.56% | 339 | 34 | 250 |
| 0.40 | 87.67% | 69.72% | 327 | 46 | 142 |
| 0.50 | 86.06% | 75.89% | 321 | 52 | 102 |

The configured threshold is 0.15. It prioritizes recall while reducing false alarms relative to 0.05 and 0.10. Higher thresholds may help reviewers manage workload, but can miss additional people. The notebook includes a validation threshold sweep before test evaluation.

See [training report](training_report.md) for the full results.

## Error analysis and limitations

The notebook exports up to ten randomly sampled missed-person crops and ten false-alarm crops at the selected threshold, along with a prediction montage from test photographs. The `new_photos/` workflow supports testing external images.

- [Missed detections](missed/)
- [False alarms](false_alarm/)
- [External photo predictions](new_photos/)
- [Test prediction montage](val_predictions.jpg)

Individual crop explanations and external-image findings still require manual verification and documentation. Potential failure modes include occlusion, low contrast, tiny people and background objects resembling people; these are hypotheses, not verified observations of the individual crops. The reported precision means substantial human review is necessary. This is a research prototype, not a validated emergency-response system.

## Repository structure

```text
.
├── app.py
├── best.pt
├── requirements.txt
├── sar_person_detection.ipynb
├── split.json
├── training_report.md
├── val_predictions.jpg
├── run/                 # Training plots and logs (exclude duplicate weights)
├── missed/
├── false_alarm/
├── new_photos/
├── .gitignore
└── README.md
```

## Reproduce training

Open `sar_person_detection.ipynb` in Google Colab, select a GPU runtime, and run the cells in order. The notebook downloads HERIDAL, prepares tiles, trains the model, evaluates both inference methods and exports artifacts to Google Drive. The notebook's original application export predates the ZeroGPU deployment changes; use the latest repository `app.py` for hosting.

## Live application

Open the [Hugging Face Space](https://huggingface.co/spaces/Sumitraut2003/PersonDetection), upload a drone photo, click **Find People**, inspect the annotated image and zoomed crops, and adjust the confidence slider as needed. GPU allocation and model loading may affect response time. Free hosting is subject to resource quotas and availability.

## Local setup

Use Python in a virtual environment with compatible PyTorch and dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The current hosted implementation targets ZeroGPU and explicitly selects CUDA during detection. Local execution may require adapting the GPU decorator and selecting an available CPU or CUDA device. The original notebook also contains a local FastAPI/Gradio server implementation.

## Prediction API status

The source includes a FastAPI `POST /predict` handler accepting a multipart image (`file`) and confidence threshold (`conf`), returning detection boxes, scores and count. The current Gradio-only launch does not expose that custom route publicly. Live FastAPI deployment and verification remain pending.

## License and credits

Project license: AGPL-3.0 (add the full LICENSE file to the repository). Ultralytics YOLOv8 is used under its applicable open-source license. HERIDAL is separately licensed; credit the dataset creators and comply with its terms. SAHI, Gradio, PyTorch and FastAPI are third-party dependencies under their respective licenses.

## Author

Sumit Raut
