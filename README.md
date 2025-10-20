# ✍️ Handwritten Recognition

An end‑to‑end project for **handwritten character/digit recognition** using **classical ML** and **deep learning**.  
The repository covers data preprocessing, augmentation, model training (k‑NN, SVM, CNN), rigorous evaluation, and exportable models for inference.

---

## 📖 Overview
This project demonstrates how to build a robust handwriting recognizer with a clean, reproducible pipeline.  
It includes:
- Input normalization and augmentation
- Baselines with classical ML (k‑NN, SVM) on HOG/PIX features
- **Convolutional Neural Networks (CNN)** with modern tricks (BatchNorm/Dropout)
- Clear evaluation with accuracy/F1 and confusion matrices
- Saved artifacts (weights, label encoders) for deployment

> Works with **MNIST** (digits) or **Fashion‑MNIST** by toggling a flag or path.

---

## 🗂️ Dataset
- **Default**: MNIST 28×28 grayscale digits (60k train / 10k test)  
- **Alternative**: Fashion‑MNIST (same shape/size)  
- **Custom**: Place images in `data/custom/label/filename.png`

The pipeline normalizes images to `[0,1]` (or z‑score) and can apply augmentation (random shifts/rotations).

---

## 🔧 Feature Engineering (for classical ML)
- **Flattened Pixels** or **HOG descriptors** (cell size configurable)
- Optional PCA for dimensionality reduction before SVM/k‑NN

---

## 🧠 Models
- **k‑NN**: strong non‑parametric baseline with Euclidean distance
- **Linear/RBF SVM**: max‑margin on HOG/PIX features
- **CNN**: 3–5 conv blocks → global pooling → dense head (softmax)

**Suggested CNN (example):**
```
Conv(32,3) → BN → ReLU → MaxPool
Conv(64,3) → BN → ReLU → MaxPool
Conv(128,3) → BN → ReLU → Dropout
GlobalAvgPool → Dense(10, softmax)
```

---

## 📈 Results (replace with your real numbers)
| Model | Accuracy | F1‑macro |
|------|---------:|---------:|
| k‑NN (HOG) | 0.97 | 0.97 |
| SVM (HOG) | 0.98 | 0.98 |
| **CNN** | **0.99** | **0.99** |

Include:
- Confusion matrix (10×10)
- Example predictions (correct vs misclassified)
- Learning curves (train/val accuracy & loss)

---

## 🧩 Repository Structure (suggested)
```
Handwritten-Recognition/
├─ notebooks/
│  ├─ 01_eda.ipynb
│  ├─ 02_ml_baselines.ipynb        # HOG + kNN/SVM
│  ├─ 03_cnn_training.ipynb
├─ src/
│  ├─ data.py        # loaders, transforms, augmentation
│  ├─ features.py    # HOG, PCA helpers
│  ├─ models.py      # CNN model definitions
│  ├─ train.py       # training loops (ML & DL)
│  ├─ eval.py        # metrics, confusion matrix
│  ├─ infer.py       # single image inference
├─ models/           # saved weights/artifacts (gitignored)
├─ reports/figures/  # plots & sample predictions
├─ data/             # datasets (gitignored)
├─ requirements.txt
├─ .gitignore
└─ README.md
```

---

## ⚙️ Setup & Usage
1) **Clone**
```bash
git clone https://github.com/ziaee-mohammad/Handwritten-Recognition.git
cd Handwritten-Recognition
```

2) **Install**
```bash
pip install -r requirements.txt
```

3) **Train (ML baselines)**
```bash
python -m src.train --task ml --features hog --model svm --pca 64
```

4) **Train (CNN)**
```bash
python -m src.train --task cnn --epochs 20 --batch 128 --augment
```

5) **Evaluate**
```bash
python -m src.eval --checkpoint models/cnn_best.pt
```

6) **Single‑image inference**
```bash
python -m src.infer --image path/to/img.png --checkpoint models/cnn_best.pt
```

---

## 📦 Requirements (example)
```
numpy
pandas
scikit-learn
opencv-python
matplotlib
seaborn
torch           # or tensorflow (choose one)
torchvision
scikit-image    # for HOG
```

> Pin versions for reproducibility (e.g., `torch==2.3.1`).

---

## ✅ Reproducibility & Good Practices
- Fix seeds across numpy/torch; enable `cudnn.deterministic=True` for fair comparisons
- Keep preprocessing **inside** pipelines to avoid leakage (for ML tracks)
- Log configs & metrics; save confusion matrices and curves in `reports/figures/`
- Export label encoder & model weights alongside the README

---

## 🧑‍💻 Author
**Mohammad Ziaee** — Computer Engineer | AI & Data Science  
📧 moha2012zia@gmail.com  
🔗 https://github.com/ziaee-mohammad
👉 Instagram: [@ziaee_mohammad](https://www.instagram.com/ziaee_mohammad/)

---

## 🏷 Tags
```
data-science
machine-learning
deep-learning
computer-vision
image-classification
handwriting-recognition
mnist
hog
svm
cnn
python
jupyter-notebook
```
