# Binary Classification of Authentic and Forged Banknotes Using Logistic Regression

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ease-up/ACTIVITY-2-BINARY-CLASSIFICATION-ACTIVITY/blob/main/2nd_activity.ipynb)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2%2B-orange.svg)](https://scikit-learn.org/)
[![Status](https://img.shields.io/badge/Status-Completed-success.svg)]()

> **Academic Coursework:** Continuous Internal Evaluation (CIE) 2 – Activity 2  
> **Course:** Regression and Classification Algorithms &bull; Unit II: Classification Models & Decision Theory  
> **Target Audience:** Third Year B.Tech (Artificial Intelligence & Data Science)  

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Problem Statement & Domain Context](#problem-statement--domain-context)
3. [Dataset Description](#dataset-description)
4. [Technologies Used](#technologies-used)
5. [End-to-End Methodology](#end-to-end-methodology)
6. [Evaluation Results & Empirical Findings](#evaluation-results--empirical-findings)
7. [Repository Structure](#repository-structure)
8. [How to Run the Project](#how-to-run-the-project)
9. [Key Takeaways & Conclusion](#key-takeaways--conclusion)

---

## Project Overview

This project implements a complete, leak-free, and explainable **supervised binary classification pipeline** using **Logistic Regression** to distinguish genuine legal banknotes from counterfeit specimens. The model utilizes continuous numerical features extracted via continuous **Wavelet Transform (WT)** from digitized images of genuine and forged banknotes.

The project emphasizes academic rigor, sound statistical methodology, and practical risk governance:
* **Leak-Free Architecture:** Integrating feature standardization within a Scikit-learn `Pipeline` to prevent test-set distribution leakage.
* **Baseline Benchmarking:** Comparing model performance against a `DummyClassifier` majority-class baseline.
* **Empirical Threshold Tuning:** Evaluating classification outcomes under varying decision thresholds ($t \in \{0.3, 0.5, 0.7\}$).
* **Comprehensive Metrics:** Quantifying performance via Confusion Matrix, Accuracy, Precision, Recall (Sensitivity), Specificity, F1-Score, and ROC-AUC.

---

## Problem Statement & Domain Context

Currency counterfeiting presents severe economic and reputational risks to financial institutions, automated banking networks (ATMs / CDMs), and retail point-of-sale (POS) terminals. Rapid, non-destructive, and automated verification systems are necessary to evaluate currency authenticity in real time.

### Mathematical Formulation
* **Authentic Banknote:** Genuine legal currency, designated as the **Negative Class ($y = 0$)**.
* **Forged Banknote:** Counterfeit currency, designated as the **Positive Class ($y = 1$)**.
* **Mapping Function:** $f: \mathcal{X} \subset \mathbb{R}^4 \to \{0, 1\}$, predicting whether a given feature vector represents genuine ($0$) or counterfeit ($1$) currency.

### Stakeholder Risk Analysis
* **False Negative (Type II Error):** Accepting a counterfeit banknote as genuine. In banking, this represents an intolerable risk leading to financial loss, fraud circulation, and regulatory sanctions.
* **False Positive (Type I Error):** Flagging a genuine banknote as counterfeit. This causes minor operational inconvenience (manual teller inspection), but preserves system security.
* **Design Priority:** The classifier must maximize **Recall** for the positive class (counterfeits) to minimize or eliminate False Negatives.

---

## Dataset Description

The project utilizes the benchmark **Banknote Authentication Dataset** hosted by the **UCI Machine Learning Repository**.

* **Source URL:** [UCI Machine Learning Repository - Banknote Authentication](https://archive.ics.uci.edu/ml/datasets/banknote+authentication)
* **Raw Instances:** $1,372$ observations $\times$ $5$ attributes
* **Cleaned Instances:** $1,348$ observations (after removing $24$ duplicate rows)
* **Missing Values:** $0$ missing or null entries across all features
* **Class Balance:**
  * Authentic ($y = 0$): $762$ samples ($55.54\%$) &bull; Cleaned: $738$ samples ($54.75\%$)
  * Forged ($y = 1$): $610$ samples ($44.46\%$) &bull; Cleaned: $610$ samples ($45.25\%$)

### Attribute Information

| Feature Name | Data Type | Physical / Mathematical Interpretation |
| :--- | :---: | :--- |
| **`variance`** | `float64` | Variance of continuous Wavelet Transformed image ($400 \times 400$ px). Measures signal energy and high-frequency texture dispersion. |
| **`skewness`** | `float64` | Skewness of Wavelet Transformed image. Quantifies distribution asymmetry in wavelet sub-bands. |
| **`curtosis`** | `float64` | Kurtosis of Wavelet Transformed image. Measures tail heaviness and peakedness of frequency components. |
| **`entropy`** | `float64` | Shannon entropy of the image signal. Quantifies surface information randomness. |
| **`class`** *(Target)* | `int64` | Ground truth label: `0` for Authentic, `1` for Forged. |

---

## Technologies Used

* **Language:** Python 3.8+
* **Data Manipulation:** [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/)
* **Machine Learning:** [Scikit-learn](https://scikit-learn.org/) (`StandardScaler`, `Pipeline`, `LogisticRegression`, `DummyClassifier`, `metrics`)
* **Data Visualization:** [Matplotlib](https://matplotlib.org/), [Seaborn](https://seaborn.pydata.org/)
* **Interactive Environments:** Google Colab, Jupyter Notebook

---

## End-to-End Methodology

```text
1. Data Ingestion & Schema Audit
   └── Direct download from UCI ML Repository, verify data types and 0 null values.
2. Exploratory Data Analysis (EDA)
   └── Class balance countplot, 2x2 KDE density plots, Variance vs Skewness scatterplot, Correlation heatmap.
3. Data Cleaning & Stratification
   └── Eliminate 24 duplicate rows (1,348 clean rows).
   └── Stratified 80/20 train/test split (Train: 1,078 samples; Test: 270 samples; random_state=42).
4. Leak-Free Pipeline Integration
   └── StandardScaler + LogisticRegression(random_state=42) encapsulated in Scikit-learn Pipeline.
5. Baseline Comparison
   └── DummyClassifier(strategy="most_frequent") establishes the naive majority benchmark (54.81%).
6. Model Training & Parameter Analysis
   └── Fit pipeline strictly on X_train. Extract intercept (-1.0423) and standardized feature weights.
7. Posterior Probability & Threshold Sensitivity Analysis
   └── Evaluate predicted probabilities across decision thresholds t in {0.3, 0.5, 0.7}.
8. Multi-Metric Evaluation & Error Analysis
   └── Confusion Matrix, Accuracy, Precision, Recall, Specificity, F1-Score, and ROC-AUC (1.0000).
9. Generalization Check & Real-Time Sample Inference
   └── Train vs. Test metric comparison; single-vector real-time prediction demonstration.
```

### Mathematical Formulation of Logistic Regression

Logistic Regression computes a linear combination of standardized features $z$, known as the **log-odds (logit)**:

$$z = \beta_0 + \sum_{j=1}^p \beta_j X_j = \beta_0 + \beta_1 X_{\text{variance}} + \beta_2 X_{\text{skewness}} + \beta_3 X_{\text{curtosis}} + \beta_4 X_{\text{entropy}}$$

This linear logit is passed into the standard **logistic (sigmoid) activation function**:

$$P(y=1 \mid X) = \sigma(z) = \frac{1}{1 + e^{-z}}$$

Where:
* If $P(y=1 \mid X) \ge t$, the sample is classified as **Forged ($1$)**.
* If $P(y=1 \mid X) < t$, the sample is classified as **Authentic ($0$)**.
* At the standard decision threshold ($t = 0.5$), the decision boundary corresponds to $z = 0$.

---

## Evaluation Results & Empirical Findings

All reported values correspond strictly to the actual outputs produced by the executed notebook:

### 1. Learned Model Parameters
* **Intercept ($\beta_0$):** **`-1.042330`**
* **Standardized Feature Weights ($\beta_j$):**
  * `skewness`: **`-4.738573`** (largest absolute coefficient magnitude; higher values strongly associate with lower forgery log-odds)
  * `variance`: **`-4.634709`** (strong negative association with forgery log-odds)
  * `curtosis`: **`-4.397133`** (strong negative association with forgery log-odds)
  * `entropy`: **`+0.235465`** (modest positive contribution when other features are held constant)

> **Statistical Interpretation:** Among the standardized attributes, `skewness` exhibits the largest absolute coefficient magnitude ($|-4.738573|$), followed closely by `variance` ($|-4.634709|$) and `curtosis` ($|-4.397133|$). These weights indicate statistical associations within the fitted model rather than causal relationships.

### 2. Confusion Matrix Breakdown ($t = 0.5$)
On the held-out stratified test set of $270$ samples ($148$ Authentic, $122$ Forged):

| | Predicted Authentic ($0$) | Predicted Forged ($1$) | Total |
| :--- | :---: | :---: | :---: |
| **Actual Authentic ($0$)** | **$144$ (TN)** | $4$ (FP) | $148$ |
| **Actual Forged ($1$)** | **$0$ (FN)** | **$122$ (TP)** | $122$ |
| **Total** | $144$ | $126$ | **$270$** |

* **Zero False Negatives:** The model successfully intercepted **$100.00\%$** of all counterfeit notes in the test set.

### 3. Quantitative Performance Summary

| Metric | Mathematical Formula | Actual Test Result | Baseline (`DummyClassifier`) |
| :--- | :---: | :---: | :---: |
| **Accuracy** | $\frac{TP + TN}{Total}$ | **`98.52%`** ($0.985185$) | $54.81\%$ ($0.548148$) |
| **Precision** | $\frac{TP}{TP + FP}$ | **`96.83%`** ($0.968254$) | $0.00\%$ |
| **Recall (Sensitivity)** | $\frac{TP}{TP + FN}$ | **`100.00%`** ($1.000000$) | $0.00\%$ |
| **Specificity** | $\frac{TN}{TN + FP}$ | **`97.30%`** ($0.972973$) | $100.00\%$ |
| **F1-Score** | $2 \cdot \frac{P \cdot R}{P + R}$ | **`98.39%`** ($0.983871$) | $0.00\%$ |
| **ROC-AUC** | $\int_0^1 \text{TPR} \, d(\text{FPR})$ | **`1.0000`** ($1.000000$) | $0.5000$ |

### 4. Decision Threshold Experimentation ($t \in \{0.3, 0.5, 0.7\}$)

| Threshold ($t$) | Predicted Positives | Accuracy | Precision | Recall | F1-Score |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0.3** *(Conservative)* | $127$ | $98.15\%$ | $96.06\%$ | **$100.00\%$** | $97.99\%$ |
| **0.5** *(Standard)* | $126$ | $98.52\%$ | $96.83\%$ | **$100.00\%$** | $98.39\%$ |
| **0.7** *(Strict)* | $125$ | **$98.89\%$** | **$97.60\%$** | **$100.00\%$** | **$98.79\%$** |

> **Empirical Observation:** Because the model achieves strong margin separation, all $122$ forged banknotes received predicted probabilities exceeding $0.70$. Consequently, Recall remained at $100.0\%$ across all three tested thresholds. Raising the threshold to $0.7$ reduced false alarms from $4$ to $3$, improving precision. However, for real-world banking deployment, maintaining a conservative threshold ($t \le 0.5$) is recommended to provide a safety buffer against physical currency wear.

### 5. Generalization Assessment (Train vs. Test)
* **Training Set ($n=1,078$):** Accuracy = $99.44\%$, Precision = $98.98\%$, Recall = $99.80\%$, F1 = $99.39\%$
* **Testing Set ($n=270$):** Accuracy = $98.52\%$, Precision = $96.83\%$, Recall = $100.00\%$, F1 = $98.39\%$
* **Generalization Gap:** Less than $1.0\%$ difference across all metrics confirms robust generalization without overfitting.

---

## Repository Structure

```text
ACTIVITY-2-BINARY-CLASSIFICATION-ACTIVITY/
├── .gitignore                                      # Standard Git ignore rules for Python & Jupyter
├── README.md                                       # Comprehensive project documentation (this file)
├── requirements.txt                                # Pinned Python dependencies for reproducibility
├── 2nd_activity.ipynb                              # Polished submission notebook (with verified documentation corrections)
├── original/
│   └── 2nd_activity.ipynb                          # Preserved identical backup copy of the original notebook
└── binary_classification_banknote_analysis.ipynb   # Companion notebook (fully formatted with separate Markdown explanations)
```

---

## How to Run the Project

### Option A: Open Directly in Google Colab (Recommended)
Click the badge below to run the submission notebook in your browser with zero local configuration:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ease-up/ACTIVITY-2-BINARY-CLASSIFICATION-ACTIVITY/blob/main/2nd_activity.ipynb)

### Option B: Run Locally via Git & Jupyter

1. **Clone the repository:**
   ```bash
   git clone https://github.com/ease-up/ACTIVITY-2-BINARY-CLASSIFICATION-ACTIVITY.git
   cd ACTIVITY-2-BINARY-CLASSIFICATION-ACTIVITY
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   # Windows (PowerShell)
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   ```cmd
   # Windows (Command Prompt)
   python -m venv .venv
   .venv\Scripts\activate.bat
   ```
   ```bash
   # Linux / macOS
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook 2nd_activity.ipynb
   ```

---

## Key Takeaways & Conclusion

1. **High Predictive Performance:** The Logistic Regression pipeline achieved **$98.52\%$ test accuracy** and **$100.00\%$ recall** ($0$ false negatives), vastly outperforming the majority baseline ($54.81\%$).
2. **Key Predictive Features:** Standardized `skewness` ($-4.738573$), `variance` ($-4.634709$), and `curtosis` ($-4.397133$) exhibit the largest negative coefficients in the model, indicating that higher wavelet energy, skewness, and kurtosis strongly associate with authentic banknotes.
3. **Leakage-Free Standard:** Combining `StandardScaler` and `LogisticRegression` inside a Scikit-learn `Pipeline` provides a reproducible and robust template for real-world tabular classification.
4. **Model Limitations:** The model assumes stationary printing standards and optical scanner invariance. If currency substrate materials change (e.g., polymer notes), model recalibration is required.

---

## Faculty Reference

* [Faculty GitHub Profile](https://github.com/complexiota)
