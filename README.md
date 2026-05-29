<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
</p>

# 🧠 EEG Speech Decoder

**Decoding imagined speech from EEG signals using deep learning and ensemble ML**

> A brain–computer interface (BCI) pipeline that classifies **imagined speech** (thinking of words) from 14-channel EEG recordings using the [FEIS dataset](https://www.isca-archive.org/interspeech_2020/) (INTERSPEECH 2020). Combines a **DeepEEGNet** (residual CNN) with an **SVM + XGBoost + Random Forest ensemble** to achieve **73.7% test accuracy** on binary phonetic tasks and **71.4% accuracy** on multi-class phoneme decoding — a real-time "thought → text" decoder.

---

## 📊 Demo Results

### EEG Epoch Visualisation — Resting vs Thinking (Channel F3, Subject 01)
<p align="center">
  <img src="results/eeg_epoch_visualisation.png" width="90%" alt="EEG Epoch Visualisation" />
</p>

### DeepEEGNet Training Curves (Loss & Accuracy)
<p align="center">
  <img src="results/training_history.png" width="80%" alt="Training History" />
</p>

### Confusion Matrix — ±u Classification
<p align="center">
  <img src="results/confusion_matrix.png" width="40%" alt="Confusion Matrix" />
</p>

### 🎯 Live Demo — Thought → Text Decoder (Real Model Output)

```
══════════════════════════════════════════════════════════════════════
            LIVE DEMO | THOUGHT → TEXT DECODER (REAL MODEL)           
══════════════════════════════════════════════════════════════════════
   #  ACTUAL             DECODED             CONF  RESULT
──────────────────────────────────────────────────────────────────────
   1  AE                 AE                  97%  ✓ MATCH
   2  U                  U                   96%  ✓ MATCH
   3  OH                 OH                  98%  ✓ MATCH
   4  U                  U                   63%  ✓ MATCH
   5  U                  AE                  44%  ✗ MISS 
   6  OH                 OH                  59%  ✓ MATCH
   7  U                  U                   44%  ✓ MATCH
   8  AE                 OH                  94%  ✗ MISS 
   9  AE                 U                   61%  ✗ MISS 
  10  AE                 OH                  99%  ✗ MISS 
  11  U                  U                   89%  ✓ MATCH
  12  OH                 OH                  94%  ✓ MATCH
  13  AE                 AE                  79%  ✓ MATCH
  14  OH                 OH                  69%  ✓ MATCH
──────────────────────────────────────────────────────────────────────

  OVERALL  : 10/14 correct  →  71.4% accuracy

  CLASS         CORRECT  TOTAL      ACC
  ────────────────────────────────────
  AE                        2/5      40.0%
  OH                        4/4     100.0%
  U                         4/5      80.0%
══════════════════════════════════════════════════════════════════════
```

---

## 🏗️ Architecture

```
                    ┌──────────────────────┐
                    │   14-ch EEG Input     │
                    │   (256 Hz, ~5 sec)    │
                    └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │    Preprocessing      │
                    │  • 50Hz Notch Filter  │
                    │  • 0.5–100Hz Bandpass │
                    │  • Robust Z-Score     │
                    └──────────┬───────────┘
                               │
              ┌────────────────┼────────────────┐
              │                                 │
    ┌─────────▼──────────┐           ┌──────────▼──────────┐
    │   ML Ensemble       │           │   DeepEEGNet (CNN)   │
    │  ┌─────────────┐   │           │  ┌────────────────┐  │
    │  │ Feature Ext. │   │           │  │ Temporal Conv   │  │
    │  │ • Band Power │   │           │  │ Depthwise Conv  │  │
    │  │ • Hjorth     │   │           │  │ Residual Block  │  │
    │  │ • DWT (db4)  │   │           │  │ Separable Conv  │  │
    │  │ • PLV        │   │           │  │ Avg Pooling     │  │
    │  │ • CSP        │   │           │  │ FC Layers       │  │
    │  └──────┬──────┘   │           │  └───────┬────────┘  │
    │  ┌──────▼──────┐   │           │          │           │
    │  │  SVM + XGB  │   │           │  ┌───────▼────────┐  │
    │  │  + RF + GBM │   │           │  │  TTA (12-pass) │  │
    │  │  Soft Vote  │   │           │  └───────┬────────┘  │
    │  └──────┬──────┘   │           │          │           │
    └─────────┼──────────┘           └──────────┼──────────┘
              │                                 │
              └────────────┬────────────────────┘
                           │
                ┌──────────▼───────────┐
                │   Phoneme Prediction  │
                │   "Thought → Text"    │
                └──────────────────────┘
```

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **Within-Subject Models** | Train & test on the same subject — the single biggest accuracy improvement |
| **Rich Feature Extraction** | Band power (6 bands), Hjorth parameters, Wavelet (DWT db4), PLV connectivity, differential asymmetry, spectral entropy |
| **Common Spatial Patterns (CSP)** | Spatial filters optimised for each subject's EEG |
| **Data Augmentation** | Gaussian noise, channel dropout, time shift, amplitude scaling, feature-space mixup |
| **DeepEEGNet** | EEGNet with residual skip connections, 3-stage convolution |
| **ML Ensemble** | Calibrated SVM + XGBoost + Random Forest + GBM (soft voting) |
| **Label Smoothing + Mixup** | Regularisation during CNN training |
| **SMOTE Oversampling** | Handles class imbalance |
| **Test-Time Augmentation** | Averages logits over 12 augmented copies at inference |
| **Live Demo** | Real-time "Thought → Text" decoder with confidence scores |

---

## 📁 Project Structure

```
EEG-Speech-Decoder/
├── eeg-final.ipynb          # Main notebook (full pipeline)
├── results/
│   ├── eeg_epoch_visualisation.png
│   ├── training_history.png
│   └── confusion_matrix.png
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

---

## 📦 Dataset

**FEIS (Frequency EEG Imagined Speech) Dataset** — [INTERSPEECH 2020](https://www.isca-archive.org/interspeech_2020/)

| Property | Value |
|----------|-------|
| Subjects | 21 |
| Channels | 14 (Emotiv EPOC+) — F3, FC5, AF3, F7, T7, P7, O1, O2, P8, T8, F8, AF4, FC6, F4 |
| Sampling Rate | 256 Hz |
| Speech Types | Resting, Thinking (imagined) |
| Words | ~50 English words (pat, tap, see, boot, fan, zoo, ...) |
| Phonemes | 16 classes (p, t, k, f, s, sh, v, z, zh, m, n, ng, i, u, ae, oh) |
| Tasks | Binary — consonant vs vowel, voiced vs voiceless, u vs non-u |

**Kaggle**: [durgaprasad9530/eeg-feis](https://www.kaggle.com/datasets/durgaprasad9530/eeg-feis)

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/kalvaharshith/EEG-Speech-Decoder.git
cd EEG-Speech-Decoder
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Download the [FEIS dataset from Kaggle](https://www.kaggle.com/datasets/durgaprasad9530/eeg-feis) and place it so the path matches:
```
data_eeg/{01..21}/resting/resting.csv
data_eeg/{01..21}/thinking/thinking.csv
```
Or update `BASE_DIR` in the notebook to point to your data location.

### 4. Run the notebook
```bash
jupyter notebook eeg-final.ipynb
```
Or run directly on [Kaggle](https://www.kaggle.com/) with GPU acceleration (Tesla T4).

---

## 📈 Results Summary

| Model | Task | Accuracy |
|-------|------|----------|
| ML Ensemble (5-fold CV) | ±u (Binary) | 46.7% |
| **DeepEEGNet + TTA** | **±u (Binary)** | **73.7%** |
| DeepEEGNet + TTA | Multi-class Phoneme (Live Demo) | 71.4% |

### Classification Report (±u Task)

```
              precision    recall  f1-score   support

       non-u       1.00      0.62      0.76        13
           u       0.55      1.00      0.71         6

    accuracy                           0.74        19
   macro avg       0.77      0.81      0.73        19
weighted avg       0.86      0.74      0.74        19
```

---

## 🔧 Technical Details

### Preprocessing Pipeline
1. **50 Hz Notch Filter** — removes power-line noise
2. **Bandpass Filter** — 0.5–100 Hz (5th order Butterworth)
3. **Robust Z-Score** — normalisation using median/IQR per channel

### Feature Engineering (538+ features per epoch)
- **Per-channel (×14)**: mean, std, variance, peak-to-peak, quartiles, IQR, skewness, kurtosis, RMS, MAV, differential stats, Hjorth parameters (activity, mobility, complexity), spectral entropy, 6 band powers (δ, θ, α, β, γ, high-γ), DWT sub-band energies (db4, 4 levels)
- **Cross-channel**: PLV connectivity (F3–T7, F4–T8 in α and β bands), differential asymmetry (left vs right hemispheres)
- **Spatial**: CSP (6 components) per subject

### DeepEEGNet Architecture
- Temporal convolution → Depthwise convolution → Residual block → Separable convolutions → Average pooling → FC layers
- **Regularisation**: Dropout (0.3–0.4), label smoothing (0.05), mixup, weight decay
- **Training**: AdamW optimiser, OneCycleLR scheduler, early stopping (patience=40)
- **Inference**: Test-Time Augmentation (12 augmented copies)

---

## 🛠️ Dependencies

- Python ≥ 3.10
- PyTorch ≥ 2.0 (CUDA recommended)
- scikit-learn ≥ 1.3
- NumPy, Pandas, SciPy, Matplotlib
- PyWavelets
- XGBoost
- imbalanced-learn

See [requirements.txt](requirements.txt) for full list.

---

## 📜 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

- **FEIS Dataset**: [INTERSPEECH 2020](https://www.isca-archive.org/interspeech_2020/) — EEG Imagined Speech dataset
- **EEGNet**: Lawhern et al. (2018) — [EEGNet: A Compact Convolutional Neural Network for EEG-based Brain-Computer Interfaces](https://arxiv.org/abs/1611.05397)
- **Kaggle**: Dataset hosted by [durgaprasad9530](https://www.kaggle.com/datasets/durgaprasad9530/eeg-feis)

---

<p align="center">
  <b>⭐ Star this repo if you find it useful!</b>
</p>
