# Person Detection Using YOLOv8 — Step-by-Step Execution Guide

This guide explains the workflow of the notebook **`Final03_Person_detection_(1)_(1)_(1).ipynb`** and provides **clear instructions** to set up, train, and run person detection models on images and videos.

---

## 📌 Project Overview

This notebook demonstrates **Person Detection** using **YOLOv8 (Ultralytics)**.  
The pipeline covers:

| Step | Stage | Description |
|-----|-------|-------------|
| 1 | Setup | Install required packages and import dependencies |
| 2 | Data Preparation | Download, extract, load and organize dataset |
| 3 | Preprocessing | Augment, resize, normalize images |
| 4 | Split Dataset | Train / Test dataset creation |
| 5 | Model Training | Train YOLOv8 model using `.yaml` data config |
| 6 | Inference (Images) | Detect persons in single image inputs |
| 7 | Inference (Videos) | Detect and annotate persons in video frames |

---

## ✅ Requirements

| Requirement | Recommended |
|------------|-------------|
| Python | 3.8 or higher |
| GPU | **Recommended for training** |
| CUDA (optional) | If training on GPU |
| OS | Windows / Linux / MacOS |

Install dependencies:
```bash
pip install -r requirements.txt
```

---

## 🛠 1. Environment Setup

Launch Jupyter:
```bash
jupyter lab
```
or
```bash
jupyter notebook
```

Then open:
```
Final03_Person_detection_(1)_(1)_(1).ipynb
```

At the top of the notebook, the following libraries are imported:

```python
import cv2
import os
import numpy as np
import random
import zipfile
import albumentations as A
from sklearn.model_selection import train_test_split
from ultralytics import YOLO
```

---

## 📦 2. Dataset Preparation

The notebook downloads dataset from Google Drive, then extracts and organizes it:

```python
!gdown "https://drive.google.com/uc?id=<DATASET_URL_ID>"
zip_ref = zipfile.ZipFile("dataset.zip", 'r')
zip_ref.extractall("Dataset")
```

Dataset folder structure expected:

```
Dataset/
 ├── images/
 │    ├── img001.jpg
 │    ├── img002.jpg
 │    └── ...
 └── labels/
      ├── img001.txt
      ├── img002.txt
      └── ...
```

Each `.txt` label file follows YOLO format:
```
<class_id> <x_center> <y_center> <width> <height>
```

---

## 🎨 3. Data Augmentation & Preprocessing

Albumentations is used to create training variation:

```python
transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.Blur(blur_limit=3, p=0.2),
])
```

This helps the model **generalize better** and avoid overfitting.

---

## ✂️ 4. Train-Test Split

Dataset is split so that training and evaluation are separate:

```python
train_images, test_images = train_test_split(images, test_size=0.2, random_state=42)
```

Visualization tip:  
Check sample augmented images to validate transformation quality.

---

## 🤖 5. YOLOv8 Model Training

```python
model = YOLO('yolov8m.pt')  # pretrained model
model.train(data='dataset.yaml', epochs=20, imgsz=640)
```

`dataset.yaml` example:

```yaml
train: path/to/train/images
val: path/to/test/images
names:
  0: person
```

### 📉 Output Training Graphs
The training process generates:
- `loss.png`
- `PR_curve.png`
- `confusion_matrix.png`
- `mAP.png`

These graphs are essential for evaluating model performance.

---

## 🖼 6. Person Detection on Single Images

```python
model = YOLO("runs/detect/train/weights/best.pt")
result = model("sample_image.jpg")
result.show()
```

This displays:
- Bounding box
- Class prediction (person)
- Confidence score

---

## 🎥 7. Person Detection in Videos

```python
def perform_detections_on_video(model, input_video_path, output_video_path):
    video_capture = cv2.VideoCapture(input_video_path)
    ...
```

The function handles:
- Reading video frames
- Running YOLO detection
- Drawing bounding boxes
- Saving processed video

Run it:
```bash
perform_detections_on_video(model, "input.mp4", "output.mp4")
```

---

## ⚠️ Troubleshooting

| Issue | Recommended Fix |
|------|----------------|
| `ModuleNotFoundError` | Install missing package: `pip install <package>` |
| GPU not being used | Ensure `torch.cuda.is_available()` returns True |
| Slow training | Reduce `epochs` or use smaller `imgsz=320` |
| Output video not saving | Check `cv2.VideoWriter` codec support |

---

## 🎯 Summary
This notebook demonstrates:
- Complete **person detection pipeline** using YOLOv8
- **Dataset loading, augmentation, and preprocessing**
- **Model training + evaluation** workflows
- **Real-time inference** on images and videos

You can now train and use the model for real-world surveillance, safety analytics, and automation systems.

