# Facial Age Estimation Using a Hybrid EfficientNet-LSTM Network with Texture-Aware Feature Fusion

Repository for the journal paper:
**"Facial Age Estimation Using a Hybrid EfficientNet-LSTM Network with Texture-Aware Feature Fusion"**

### Authors
Young-Long Chen <sup>a, b</sup>, Hsin-I Huang <sup>a</sup>, Yen-Su Pan <sup>a</sup>, Po-An Chen <sup>a</sup>, Ling-Wei Lin <sup>b,*</sup>

<sup>a</sup> *Department of Computer Science and Information Engineering, National Taichung University of Science and Technology, No. 129, Sec. 3, Sanmin Rd., North Dist., Taichung 404, Taiwan*  
<sup>b</sup> *College of Information and Distribution Science, National Taichung University of Science and Technology, No. 129, Sec. 3, Sanmin Rd., North Dist., Taichung 404, Taiwan*  
<sup>*</sup> *Corresponding Author*

---

## 📌 Project Overview
This repository contains the official PyTorch implementation for our proposed facial age estimation framework. The model integrates deep spatial feature representation, texture details, and sequential multi-scale features to estimate human facial ages accurately.

### Key Architecture Components:
1. **Facial Alignment (MTCNN)**: Preprocessing pipeline to detect, crop, and align faces based on eye landmarks.
2. **Deep Spatial Feature Backbone**: Leveraging pretrained **EfficientNet** architectures (from `timm`) for high-fidelity spatial feature extraction.
3. **Sequence & Temporal Modeling (BiLSTM / Attention-BiLSTM)**: Bidirectional LSTM layers combined with a custom **Attention Mechanism** to model multi-scale sequential features.
4. **Texture-Aware Feature Fusion**:
   * **Gabor Conv2D**: A custom convolutional layer constrained by Gabor wavelets to capture scale and orientation-sensitive texture features.
   * **Local Binary Patterns (LBP)**: LBP transformation to encode local skin texture details for age progression signs.
5. **Ranger Optimizer**: Combines RAdam (Rectified Adam) and Lookahead to ensure stable training and faster convergence.

---

## 📂 Codebase Structure

```
code/
├── Eff_LSTM.ipynb              # Main Jupyter notebook containing training and evaluation loops
├── preprocess.ipynb            # Preprocessing notebook for MTCNN face cropping and alignment
├── my_dataloader.py            # Base dataset class for facial images
├── my_dataloader_adience.py    # PyTorch dataset implementation for the Adience dataset
├── my_dataloader_appa.py       # PyTorch dataset implementation for the APPA-REAL dataset
├── my_utils.py                 # Utility helpers (LBP transforms, directory setup, etc.)
├── ranger.py                   # Ranger optimizer implementation
└── .gitignore                  # Git configuration file (ignoring weights and temporary checkpoints)
```

---

## 🔧 Installation & Requirements

Ensure you have Python 3.8+ installed. You can install the required packages using pip:

```bash
pip install torch torchvision timm facenet-pytorch opencv-python scikit-image scikit-learn xgboost pandas numpy tqdm
```

---

## 🚀 How to Run

### Step 1: Preprocessing & Alignment
Run the `preprocess.ipynb` notebook to prepare your datasets. The script will:
- Detect faces using MTCNN.
- Compute eye coordinates and rotate the face to perform horizontal eye alignment.
- Crop and resize the face to a unified resolution (e.g., $255 \times 255$).
- Output the aligned datasets inside `../datasets/dataset_meta/`.

### Step 2: Training and Evaluation
Run the `Eff_LSTM.ipynb` notebook to train and evaluate the models. The notebook supports:
- Loading datasets (`Adience` or `APPA-REAL`) using relative paths from `../datasets/`.
- Compiling hybrid CNN-BiLSTM, Attention-LSTM, and Gabor-fused models.
- Training with the `Ranger` optimizer and standard Cross-Entropy / Mean-Variance Loss functions.
- Evaluating model metrics (Accuracy, One-off Accuracy, and Mean Absolute Error (MAE)).

---

## 📊 Datasets Supported
The dataloaders are configured to work with:
- **Adience Dataset**: Age classification into 8 categories (0-2, 4-6, 8-13, 15-20, 25-32, 38-43, 48-53, 60+).
- **APPA-REAL Dataset**: Real and apparent age estimation.

*Ensure the datasets are placed in the `../datasets` directory at the same level as the `code` directory.*

---

## ✉️ Citation & Contact
For questions regarding the paper or implementation, please contact **Ling-Wei Lin** (Corresponding Author).
