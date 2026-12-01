# Predicting the Best E-commerce Product (Olist Dataset)

## Problem
Predict whether a product on the Olist marketplace will be a **"best product"**,
meaning its average customer rating is **4 or more out of 5**, using product,
price, seller, payment and delivery information.

- **Type:** Supervised learning, binary classification
- **Target:** `is_best_product` (1 = best, 0 = not best)
- **Size:** 32,951 products, 25 input features
- **Class balance:** 70.9% best, 29.1% not best (imbalanced)

### Project questions
1. Can product, price, seller and delivery information predict a best product?
2. Which machine learning model performs best?
3. Which features are most important?

## Folder structure
```
GroupXX_ML_Project/
├── Code/
│   ├── ML_Project.ipynb              # full notebook, with outputs
│   └── requirements.txt              # Python libraries
├── Report/
│   └── ML_Project_Report.pdf
├── Presentation/
│   └── ML_Project_Presentation.pptx
├── Dataset/
│   └── Dataset_Information.txt
├── README.md
└── Links.txt                         # dataset, presentation and other links
```

## 1. Dataset source
Brazilian E-Commerce Public Dataset by Olist (Kaggle):
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

- 9 original CSV files merged into `olist_merged_all_9_files.csv`
  (112,650 rows × 43 columns, one row per item sold).
- The notebook groups this into one row per product (32,951 products).
- The CSV files are not included in the ZIP because of their size.
  See `Dataset/Dataset_Information.txt`.
- The data is anonymised by Olist, so products are identified by IDs, not names.

## 2. Source code and Jupyter Notebook
All code is in `Code/ML_Project.ipynb`. The notebook is saved with its outputs,
so tables and graphs can be viewed without running it.

### How to run
1. Install Python 3.10 or newer.
2. Install the libraries:
   ```
   pip install -r Code/requirements.txt
   ```
3. Put `olist_merged_all_9_files.csv` in the same folder as the notebook.
4. Open the notebook:
   ```
   jupyter notebook Code/ML_Project.ipynb
   ```
5. Run all cells: **Kernel → Restart & Run All** (about 5–10 minutes).

## 3. Required Python libraries
| Library | Used for |
|---|---|
| pandas, numpy | Loading, grouping and transforming data |
| matplotlib, seaborn | Graphs |
| scikit-learn | Pipeline, preprocessing, split, models, cross-validation, tuning, metrics |
| xgboost | XGBoost model |

Exact list: `Code/requirements.txt`.

## 4. Notebook workflow
| Step | Cells | What it does |
|---|---|---|
| 1. Load | 1–3 | Install and import libraries, load the merged CSV, parse 3 date columns |
| 2. Build features | 4 | Delivery days, delay vs promised date, late rate; group sales into one row per product; create the target |
| 3. Understand | 5–6 | Choose 25 features; check types, missing values, duplicates, statistics |
| 4. EDA | 7–12 | Target balance, histograms, box plots, category and delivery analysis, correlation heatmap, IQR outliers |
| 5. Preprocessing | 13 | Pipeline with three feature groups |
| 6. Split | 14 | 70% train / 30% test, stratified |
| 7. Models | 15–17 | Baseline + 6 models, 5-fold cross-validation, tuning |
| 8. Evaluation | 18–24 | Test metrics, charts, confusion matrices, ROC/PR curves, feature importance, top products, answers |

### Features (25)
- **8 original:** product name length, description length, photos, weight, length, height, width, category
- **17 engineered:** total orders, units sold, average price, average freight, freight-to-price ratio, number of sellers, main seller state, number of customer states, same-state ratio, average delivery days, average delay days, late-delivery rate, cancel rate, average installments, credit-card ratio, first sale month, product volume

`product_id` (identifier) and `avg_review_score` (used to build the target) are
removed from the features to avoid data leakage.

## 5. Preprocessing steps
All steps are inside a scikit-learn `Pipeline` / `ColumnTransformer`, so they are
fitted on the training data only (no data leakage).

| Feature group | Count | Steps |
|---|---|---|
| Skewed numeric | 17 | Median imputation → `log1p` transform → `StandardScaler` |
| Plain numeric (ranges, rates, negative values) | 6 | Median imputation → `StandardScaler` |
| Categorical (category, seller state) | 2 | Most-frequent imputation → `OneHotEncoder` (categories under 50 products grouped) |

- Missing values: under 2.3% per column, imputed (not deleted).
- Duplicates: none found.
- Outliers: 5–15% in some features (IQR method); kept because they are real products, reduced by the log transform.
- Class imbalance: stratified split, `class_weight="balanced"`, XGBoost `scale_pos_weight`.

## 6. Model parameters
**Baseline:** `DummyClassifier(strategy="most_frequent")` (always predicts "best").

**Models:**
| Model | Main parameters |
|---|---|
| Logistic Regression | `max_iter=2000`, `class_weight="balanced"` |
| Decision Tree | `max_depth=8`, `class_weight="balanced"` |
| Random Forest | `n_estimators=300`, `class_weight="balanced"` |
| KNN | `n_neighbors=25` |
| Gaussian Naive Bayes | defaults |
| XGBoost | `n_estimators=400`, `learning_rate=0.05`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`, `scale_pos_weight` = #class 0 / #class 1 |

**Tuned with `RandomizedSearchCV` (3-fold CV, scoring = ROC-AUC):**
| Model | Best parameters | CV ROC-AUC before → after |
|---|---|---|
| XGBoost (tuned) | `n_estimators=800`, `learning_rate=0.02`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.6`, `min_child_weight=5` | 0.7236 → 0.7246 |
| Random Forest (tuned) | `n_estimators=300`, `max_depth=None`, `min_samples_leaf=5`, `max_features=0.3` | 0.7238 → 0.722 |

## 7. Evaluation procedure
1. 70/30 stratified train-test split (`random_state=42`).
2. 5-fold stratified cross-validation on the training set (F1, ROC-AUC, balanced accuracy).
3. Hyperparameter tuning of the two best models (Random Forest, XGBoost).
4. Final evaluation of all 9 models on the unseen 30% test set.
5. Metrics: Accuracy, Precision, Recall, **Specificity**, F1-score, ROC-AUC, PR-AUC.
6. Graphs: model comparison chart, confusion matrices, ROC and precision-recall curves.
7. Permutation feature importance on the best model (drop in ROC-AUC, 5 repeats).

Accuracy alone is not used, because the baseline already reaches 71% accuracy
by predicting "best" for every product.

## 8. Results (test set, 30%)
| Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| **XGBoost (tuned)** | 0.7390 | 0.8157 | 0.8164 | 0.5503 | 0.8161 | **0.7404** | **0.8459** |
| Random Forest | 0.7743 | 0.7973 | 0.9143 | 0.4330 | 0.8518 | 0.7377 | 0.8442 |
| Random Forest (tuned) | 0.7613 | 0.8050 | 0.8755 | 0.4828 | 0.8388 | 0.7365 | 0.8404 |
| XGBoost | 0.7370 | 0.8116 | 0.8193 | 0.5363 | 0.8154 | 0.7357 | 0.8425 |
| Decision Tree | 0.7505 | 0.7910 | 0.8809 | 0.4323 | 0.8335 | 0.7043 | 0.8066 |
| Logistic Regression | 0.6838 | 0.8030 | 0.7343 | 0.5607 | 0.7671 | 0.7011 | 0.8235 |
| KNN | 0.7546 | 0.7557 | 0.9665 | 0.2379 | 0.8482 | 0.6703 | 0.7978 |
| Naive Bayes | 0.7000 | 0.7643 | 0.8341 | 0.3729 | 0.7977 | 0.6455 | 0.7873 |
| Baseline (Dummy) | 0.7092 | 0.7092 | 1.0000 | 0.0000 | 0.8299 | 0.5000 | 0.7092 |

### Answers to the project questions
1. **Yes, to a useful degree.** The best model reaches ROC-AUC 0.74 vs 0.50 for the baseline, and all six models beat the baseline.
2. **Tuned XGBoost** is the best model: highest ROC-AUC (0.740) and PR-AUC (0.846), with F1 0.816 and specificity 0.550. Random Forest has a higher F1 but a lower specificity (0.433), so it labels more non-best products as best.
3. **Delivery features matter most:** average delivery days, delay vs promised date and late-delivery rate, followed by units sold, product category and freight. Price and photos have very little effect.

**Key finding:** products delivered 15+ days early are 77% best, but products delivered 7+ days late are only 14% best.

## 9. Presentation
- Slides: `Presentation/ML_Project_Presentation.pptx`
- Presentation / video link: see `Links.txt`

The slides follow the notebook step by step and show the cell numbers for each part.

## Reproducibility
`random_state = 42` is used for the split, cross-validation, tuning, permutation
importance and all models. Results may differ slightly with other library versions.

## Dataset
Olist Brazilian E-Commerce (Kaggle): https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
Full dataset (Google Drive): https://drive.google.com/file/d/1fs41rAlHwWmpyhlwzeEkCV0woGl8atuX/view?usp=drive_link

## Video
https://drive.google.com/file/d/19YB8JLoeFiOSPShMSB9Ok31czeqMLZq5/view?usp=drive_link
