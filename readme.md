# Person Detection using YOLOv8

This repository demonstrates a full end-to-end **Person Detection** pipeline using **YOLOv8 (Ultralytics)**. The project includes steps such as dataset setup, preprocessing, model training, evaluation, and performing inference on both images and video streams.

---

## 🚀 Features

- Person detection using **YOLOv8m**
- Trainable on custom datasets
- Image & Video inference supported
- Modular training and inference pipeline
- Easily extendable for different object classes

---

## 📁 Repository Structure

```
person-detection-notebook/
├── Final03_Person_detection_(1)_(1)_(1).ipynb   # Main Notebook
├── NOTEBOOK_EXECUTION.md                       # Step-by-step execution guide
├── requirements.txt                             # Python dependencies
├── run_inference.py                             # (Added) Run detection from script
├── data.yaml                                     # (Added) YOLO dataset config
├── sample_media/                                 # (Added Placeholder) Example images/videos
│   ├── sample1.jpg
│   └── sample2.jpg
└── README.md                                     # This file
```

---

## 📦 Setup

```bash
git clone <your-repo-url>
cd person-detection-notebook
python -m venv venv
source venv/bin/activate   # MacOS / Linux
venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

---

## 🧑‍🏫 Training the Model

Edit dataset paths in `data.yaml`, then run inside the notebook:

```python
from ultralytics import YOLO
model = YOLO('yolov8m.pt')
model.train(data='data.yaml', epochs=20, imgsz=640)
```

Training outputs will appear under `runs/detect/train/`.

---

## 🖼️ Inference on Images

```bash
python run_inference.py --source sample_media/sample1.jpg
```

---

## 🎥 Inference on Videos

```bash
python run_inference.py --source sample_media/video.mp4
```

Result will save inside `runs/detect/pred/`.

---

## 📊 Model Performance & Graphs
The notebook auto-generates:

| File | Insight |
|------|---------|
| `loss.png` | Model loss over epochs |
| `confusion_matrix.png` | Class confusion behavior |
| `mAP.png` | Model precision/recall performance |

---

## 🏷 GitHub Badges
(Add these once repo is pushed)

```
![Python](https://img.shields.io/badge/Python-3.8+-blue)
![YOLOv8](https://img.shields.io/badge/Model-YOLOv8m-orange)
![License](https://img.shields.io/badge/License-MIT-green)
```

---

## 📝 License
This project is licensed under the MIT License.

---

## 🤝 Contributions
Pull requests are welcome! For major changes, please open an issue first to discuss your idea.

---

## ⭐ Show Support
If this helped you, please consider **starring** the repository!

