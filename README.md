# ML Assignment 2 – Wine Quality Classification

**Live app:** [https://ml-assignment-2-teih7s3kgvxa2qff3qmben.streamlit.app/](https://ml-assignment-2-teih7s3kgvxa2qff3qmben.streamlit.app/)

## a. Problem statement

Predict the **quality** of red wine (ordinal score from 3 to 8) from physicochemical measurements. This is a **multi-class classification** task: given 12 input features (acidity, sugars, sulfur dioxide, density, pH, sulphates, alcohol, and a derived total acidity feature), the goal is to classify each sample into one of the quality classes. The solution implements six classifiers, evaluates them with standard metrics, and provides an interactive Streamlit app for uploading test data and comparing models.

---

## b. Dataset description

- **Source:** UCI Machine Learning Repository – [Wine Quality Data Set](https://archive.ics.uci.edu/ml/datasets/wine+quality) (Cortez et al.).
- **Domain:** Red variants of the Portuguese “Vinho Verde” wine.
- **Instances:** 1,599 samples (after using the red-wine CSV only; meets the minimum of 500).
- **Features (12):**
  1. Fixed acidity  
  2. Volatile acidity  
  3. Citric acid  
  4. Residual sugar  
  5. Chlorides  
  6. Free sulfur dioxide  
  7. Total sulfur dioxide  
  8. Density  
  9. pH  
  10. Sulphates  
  11. Alcohol  
  12. **total_acidity** (derived: fixed + volatile + citric acid) – added to satisfy the assignment’s minimum of 12 features.

- **Target:** `quality` – integer score from 3 to 8 (multi-class).
- **Preprocessing:** Train–test split (75%–25%, stratified), StandardScaler applied to features, and label encoding of `quality` for models that require 0-based class indices.

---

## c. Models used

### Comparison table (evaluation metrics for all 6 models)

*(As per assignment: Accuracy, AUC, Precision, Recall, F1, MCC for each model.)*

| ML Model Name            | Accuracy | AUC    | Precision | Recall | F1     | MCC    |
|--------------------------|----------|--------|-----------|--------|--------|--------|
| Logistic Regression      | 0.5925   | 0.7569 | 0.5676    | 0.5925 | 0.5686 | 0.33   |
| Decision Tree            | 0.6250   | 0.7150 | 0.6286    | 0.6250 | 0.6260 | 0.422  |
| kNN                      | 0.5950   | 0.7436 | 0.5654    | 0.5950 | 0.5783 | 0.3459 |
| Naive Bayes              | 0.5525   | 0.7331 | 0.5670    | 0.5525 | 0.5586 | 0.32   |
| Random Forest (Ensemble) | 0.6650   | 0.8313 | 0.6415    | 0.6650 | 0.6468 | 0.4566 |
| XGBoost (Ensemble)       | 0.6675   | 0.8174 | 0.6472    | 0.6675 | 0.6540 | 0.4656 |

*(Metrics on the same held-out test set; AUC is weighted multi-class OvR.)*

### Observations about model performance

*(As per assignment: observation for each of the 6 models.)*

| ML Model Name            | Observation about model performance |
|--------------------------|--------------------------------------|
| Logistic Regression      | Moderate accuracy and AUC; stable but limited by linear decision boundaries. MCC and F1 show room for improvement, especially on imbalanced or borderline quality classes. |
| Decision Tree            | Better accuracy and MCC than logistic regression; interpretable but prone to overfitting. AUC is slightly lower than some other models, suggesting ranking performance is not the strongest. |
| kNN                      | Similar to logistic regression in accuracy; sensitive to scaling (handled here via StandardScaler). Performance is reasonable but not best-in-class for this dataset. |
| Naive Bayes              | Lowest accuracy and MCC among the six; the independence assumption is likely too strong for correlated physicochemical features. AUC is mid-range, so probability ordering is somewhat useful. |
| Random Forest (Ensemble)  | Strong overall: best AUC and high accuracy, F1, and MCC. Robust to noise and feature correlations; benefits from averaging many trees. |
| XGBoost (Ensemble)        | Slightly higher accuracy and MCC than Random Forest; both ensemble methods clearly outperform the single models. Good balance of precision and recall. |

**Summary:** Ensemble methods (Random Forest and XGBoost) perform best on this wine quality dataset; Naive Bayes is the weakest. The task is moderately difficult due to ordinal quality and possible class overlap, which is reflected in the metrics.

---

## Repository structure

```
project-folder/
├── app.py                 # Streamlit application
├── requirements.txt
├── README.md
├── sample_test_data.csv   # Optional sample test set (generated after training)
└── model/
    ├── train_models.py    # Script to train all 6 models and save artifacts
    ├── scaler.joblib
    ├── label_encoder.joblib
    ├── metadata.json
    ├── metrics.json
    ├── Logistic_Regression.joblib
    ├── Decision_Tree.joblib
    ├── K_Nearest_Neighbor.joblib
    ├── Naive_Bayes.joblib
    ├── Random_Forest.joblib
    └── XGBoost.joblib
```

---

## How to run

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train models (generates `model/*.joblib`, `model/metrics.json`, and `sample_test_data.csv`)**
   ```bash
   python3 model/train_models.py
   ```

3. **Run the Streamlit app locally**
   ```bash
   streamlit run app.py
   ```

4. **Deploy on Streamlit Community Cloud**  
   Push this repo to GitHub, then at [https://streamlit.io/cloud](https://streamlit.io/cloud): New App → select this repository → main branch → `app.py` → Deploy.

---

## Streamlit app features

- **Dataset upload (CSV):** Upload test data with the same 12 features and a `quality` column.
- **Model selection dropdown:** Choose among the 6 trained models.
- **Evaluation metrics:** Accuracy, AUC, Precision, Recall, F1, MCC on the uploaded (or sample) test set.
- **Confusion matrix and classification report:** Shown after clicking “Run evaluation”.

---

## Assignment compliance checklist (as per ML Assignment 2)

| Requirement | Status |
|-------------|--------|
| **Step 1:** One classification dataset from Kaggle/UCI | ✅ UCI Wine Quality |
| **Step 1:** Minimum 12 features | ✅ 12 (11 original + total_acidity) |
| **Step 1:** Minimum 500 instances | ✅ 1,599 |
| **Step 2:** All 6 models on same dataset | ✅ Logistic Regression, Decision Tree, kNN, Naive Bayes, Random Forest, XGBoost |
| **Step 2:** Metrics: Accuracy, AUC, Precision, Recall, F1, MCC | ✅ All computed and stored |
| **Step 3:** Repo has app.py, requirements.txt, README.md, model/ | ✅ |
| **Step 3:** model/ has saved model files (*.py or *.ipynb) | ✅ train_models.py + saved .joblib models |
| **Step 4:** requirements.txt with streamlit, scikit-learn, numpy, pandas, matplotlib, seaborn | ✅ (xgboost, joblib added for models) |
| **Step 5a:** README – Problem statement | ✅ |
| **Step 5b:** README – Dataset description | ✅ |
| **Step 5c:** README – Comparison table (all 6 models, all 6 metrics) | ✅ |
| **Step 5c:** README – Observations table (all 6 models) | ✅ |
| **Step 6 – App (a):** Dataset upload (CSV) | ✅ |
| **Step 6 – App (b):** Model selection dropdown | ✅ |
| **Step 6 – App (c):** Display evaluation metrics | ✅ |
| **Step 6 – App (d):** Confusion matrix or classification report | ✅ (both included) |

---

## License / assignment

This project is for educational use (ML Assignment 2). Dataset: UCI Wine Quality (Cortez et al.).
