# 🔢 PRCP-1002: Handwritten Digits Recognition

An end-to-end Computer Vision and Machine Learning benchmark pipeline classifying handwritten digits ($0$–$9$) from the MNIST dataset using classical machine learning, non-linear kernel methods, and deep learning architectures (ANN & CNN).

---

## 📌 Project Overview
* **Project:** HandwrittenDigits
* **Domain:** Computer Vision & Pattern Recognition
* **Problem Type:** Multi-Class Image Classification ($10$ classes: digits `0` through `9`)
* **Primary Objective:** Build, evaluate, and benchmark diverse machine learning and deep learning classifiers, identify error patterns across confusing handwriting styles, and recommend the optimal model for production deployment.

---

## 📊 Dataset Overview
The project benchmarks the classic **MNIST dataset**:
* **Total Samples:** $70,000$ grayscale handwritten digit images
  * **Training Partition:** $60,000$ images
  * **Test Partition:** $10,000$ images
* **Dimensions:** $28 \times 28$ pixels ($784$ features per flattened sample)
* **Pixel Values:** Grayscale intensity ranging from $0$ (pure black background) to $255$ (pure white stroke)
* **Class Distribution:** Uniformly balanced across all $10$ digits ($\sim 10\%$ per digit, zero class imbalance distortion)

---

## 🛠️ Project Architecture & Pipeline

```
MNIST Image Dataset (70,000 Samples)
       │
       ▼
[1. Data Validation & Structural Integrity] ➔ 0 duplicates, 0 missing/NaN/infinite values
       │
       ▼
[2. Exploratory Data Analysis (Task 1)] ➔ Class balance, pixel distributions, archetypal templates, PCA vs t-SNE
       │
       ▼
[3. Preprocessing & Feature Engineering] ➔ Min-Max pixel scaling [0, 1], PCA (95% variance = 154 components)
       │
       ▼
[4. Model Development & Hyperparameter Tuning (Task 2)]
       ├── Naive Dummy Baseline (Stratified)
       ├── Multinomial Logistic Regression
       ├── K-Nearest Neighbors (KNN, k=3)
       ├── Random Forest Classifier (100 Trees + Feature Importance)
       ├── Support Vector Machine (RBF Kernel + GridSearchCV tuned C=2.0, gamma='scale')
       ├── Deep Learning: Multi-Layer Perceptron (ANN with Dropout & BatchNorm)
       └── Deep Learning: 2D Convolutional Neural Network (CNN with Conv2D, MaxPool, Dropout)
       │
       ▼
[5. Benchmarking & Multi-Objective Evaluation (Task 3)] ➔ Accuracy, Macro F1, Precision, Recall, Latency
       │
       ▼
[6. Deep Dive Error & Subgroup Slice Analysis] ➔ Confusion matrices, per-digit slices, 66 failure cases
       │
       ▼
[7. Production Recommendation & Challenges Reports]
```

---

## 🏆 Model Benchmarking & Performance Comparison

Evaluated on the official **10,000-image holdout test partition**:

| Rank | Model | Category | Accuracy (%) | Macro F1 | Macro Precision | Macro Recall | Training Time (s) | Inference Latency (ms/sample) | Lift over Baseline (% pts) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **Convolutional Neural Network (CNN)** | Deep Learning | **99.34%** | **0.9934** | **0.9935** | **0.9933** | 81.56 s | 0.326 ms | **+87.99%** |
| 🥈 | **Multi-Layer Perceptron (ANN)** | Deep Learning | **97.88%** | **0.9787** | **0.9788** | **0.9786** | 27.16 s | **0.088 ms** | +86.53% |
| 🥉 | **Support Vector Machine (RBF - Tuned)** | Kernel Method | 97.61% | 0.9760 | 0.9761 | 0.9759 | 5.51 s | 1.271 ms | +86.26% |
| 4 | **Random Forest** | Bagging Ensemble | 96.82% | 0.9680 | 0.9681 | 0.9680 | 29.76 s | **0.020 ms** | +85.47% |
| 5 | **K-Nearest Neighbors (KNN, k=3)** | Instance-Based | 95.84% | 0.9583 | 0.9592 | 0.9580 | **0.00 s** | 0.184 ms | +84.49% |
| 6 | **Logistic Regression** | Linear Baseline | 92.12% | 0.9201 | 0.9203 | 0.9201 | 4.78 s | **0.006 ms** | +80.77% |
| 7 | **Naive Baseline (Dummy)** | Baseline | 11.35% | 0.0204 | 0.0114 | 0.1000 | 0.00 s | 0.000 ms | 0.00% |

---

## 🚀 Production Deployment Recommendation

### 1. Primary Recommendation: **Convolutional Neural Network (CNN)**
* **Unrivaled Accuracy:** Achieved **99.34% accuracy** (only $66$ errors across $10,000$ unseen images), delivering an **+87.99%** statistical lift over baseline.
* **Spatial Invariance:** 2D convolutional kernels (`Conv2D`) preserve the local 2D grid topology of pixel strokes, making the model robust against digit slant, translation offsets, and stroke thickness variations.
* **Feasible Latency:** Executes in **0.326 ms per digit** ($\sim 3,000$ predictions/sec on CPU), easily satisfying production OCR SLAs.

### 2. Edge / Ultra-Low-Latency Alternate: **Multi-Layer Perceptron (ANN)**
* **High Efficiency:** Achieved **97.88% accuracy** with an ultra-low inference latency of **0.088 ms/sample** ($3.7\times$ faster than CNN).
* **Ideal Use Case:** Embedded systems, IoT microcontrollers, or high-throughput batch scanners with limited compute.

---

## 🔍 Key Findings & Qualitative Error Analysis

1. **Pixel Sparsity & Spatial Distribution:**
   * Outer margin pixels have near-zero variance; digit strokes are concentrated in the central $20 \times 20$ grid bounding box.
   * Applying PCA retains **95% of total cumulative variance with only 154 components** (an $80.4\%$ dimensionality reduction from 784).
2. **Failure Mode Analysis (The 66 CNN Errors):**
   * The primary failure modes involve ambiguous, non-standard handwriting:
     * Digit `4` misclassified as `9` (unclosed top loop)
     * Digit `7` misclassified as `2` (European-style cross-stroke)
     * Digit `3` misclassified as `5` (broken loop)
   * The model outputs well-calibrated probabilities, allowing low-confidence predictions ($< 85\%$) to be automatically flagged for human review.

---

## 💡 Challenges Faced & Mitigation Techniques

1. **High Dimensionality & The Curse of Dimensionality ($784$ features):**
   * *Mitigation:* Deployed PCA for distance-based classical models (reducing input dimensions from $784$ to $154$) while using 2D spatial convolution (`Conv2D`) for deep architectures.
2. **Computational Complexity on Non-Parametric Models (KNN & SVM):**
   * *Mitigation:* Utilized a statistically representative 15,000-sample training subset for $O(N^2)$ kernel methods, with maximum class discrepancy $< 0.0033\%$.
3. **Overfitting in Deep Parameter Spaces ($469\text{K}$ CNN weights):**
   * *Mitigation:* Combined Batch Normalization, Dropout ($0.25 - 0.40$), and `EarlyStopping` (patience=4, restoring best weights) to halt training at validation loss plateau.
4. **Digit Stroke Ambiguity:**
   * *Mitigation:* Softmax confidence score thresholds to safely route ambiguous handwriting to fallback queues.

---

## 📁 Repository Structure

```
├── Final_PRCP_1002_HandwrittenDigitsRecognition.ipynb   # Complete executed notebook (all models & outputs)
├── PRCP-1002-HandwrittenDigits.docx                     # Official project problem statement
├── README.md                                            # Comprehensive project documentation
└── .gitignore                                           # Excludes temporary, virtual env, and backup files
```

---

## 💻 How to Run the Project

### Option 1: Google Colab (Recommended)
1. Open [Google Colab](https://colab.research.google.com/).
2. Click **Upload Notebook** and select `HandwrittenDigitsRecognition.ipynb`.
3. Set runtime to **GPU** or **CPU** (**Runtime → Change runtime type**).
4. Run all cells (**Runtime → Run All**). The notebook will automatically fetch the MNIST dataset via `tf.keras.datasets.mnist`.

### Option 2: Local Jupyter Notebook
```bash
# Clone the repository
git clone <https://github.com/Am4al/Handwritten-Digits-Recognition.git>
cd <Handwritten-Digits-Recognition>

# Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow

# Launch Jupyter Notebook
jupyter notebook HandwrittenDigitsRecognition.ipynb
```

---
