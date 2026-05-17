# Ad Click-Through Rate (CTR) Prediction

A machine learning project that builds an end-to-end pipeline to predict whether a given
ad impression will result in a click, using real-world data from the Avazu CTR Prediction
Kaggle competition.

**Author:** Muhammad Fiaz  
**Dataset:** Avazu CTR Prediction — Kaggle Competition  
**Environment:** Google Colab  

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Methodology](#methodology)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Model Training and Results](#model-training-and-results)
- [Feature Importance](#feature-importance)
- [Project Summary](#project-summary)

---

## Project Overview

Click-Through Rate (CTR) prediction is one of the most critical problems in computational
advertising. When a user visits a webpage, the ad platform must decide in milliseconds which
ad to display. The probability that a user will click on a displayed ad is the CTR, and
predicting it accurately determines the revenue of the advertiser and the platform.

This project demonstrates the full machine learning lifecycle including data ingestion,
memory optimization, exploratory analysis, feature engineering, model training, and
comparative evaluation of multiple gradient boosting frameworks on 5 million real-world
ad impression records.

## Dataset

| Attribute | Details |
|-----------|---------|
| Source | Avazu CTR Prediction — Kaggle Competition |
| Competition Link | https://www.kaggle.com/competitions/avazu-ctr-prediction |
| Training Set | 10 days of click-through data (~40 million records) |
| Sample Used | 5,000,000 records |
| Test Set | 1 day of ad impressions |
| Target Variable | click (1 = clicked, 0 = not clicked) |
| Overall CTR | 17.38% |
| Features | 21 (after preprocessing) |
| Missing Values | None |

### Feature Description

| Feature | Type | Description |
|---------|------|-------------|
| click | int8 | Target variable: 1 = clicked, 0 = not clicked |
| hour | int32 | Timestamp in YYMMDDHH format |
| C1 | int16 | Anonymized categorical variable |
| banner_pos | int8 | Ad banner position on the page |
| site_id | category | Hashed site identifier |
| site_domain | category | Hashed site domain |
| site_category | category | Hashed site category |
| app_id | category | Hashed app identifier |
| app_domain | category | Hashed app domain |
| app_category | category | Hashed app category |
| device_model | category | Hashed device model |
| device_type | int8 | Device type (0=Mobile, 1=PC, 2=Tablet, etc.) |
| device_conn_type | int8 | Connection type |
| C14 - C21 | int | Anonymized categorical variables |

---

## Project Structure

```
ad-ctr-prediction/
│
├── Ad_Click_Through_Rate_CTR_Prediction.ipynb   # Main Google Colab notebook
├── README.md                                     # Project documentation
│
└── outputs/
    ├── ctr_distribution.png                      # Class distribution chart
    ├── ctr_by_hour.png                           # CTR by hour of day
    ├── ctr_by_banner.png                         # CTR by banner position
    ├── ctr_by_device.png                         # CTR by device type
    ├── ctr_by_site_category.png                  # CTR by site category
    ├── correlation_heatmap.png                   # Feature correlation matrix
    ├── model_comparison.png                      # Model comparison bar charts
    ├── roc_curve.png                             # ROC curve for final model
    ├── confusion_matrix.png                      # Confusion matrix
    └── feature_importance.png                    # Feature importance plots
```

---

## Installation and Setup

### Prerequisites

- Google account with Google Colab access
- Kaggle account with API token

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/ad-ctr-prediction.git
cd ad-ctr-prediction
```

### Step 2: Open the Notebook in Google Colab

Upload the notebook file to Google Colab or open directly via GitHub integration.

### Step 3: Configure Kaggle API

1. Go to your Kaggle account settings at https://www.kaggle.com/settings
2. Scroll to the API section and click "Create New Token"
3. A file named kaggle.json will be downloaded to your computer
4. Upload it when the notebook cell prompts you

### Step 4: Install Dependencies

The first notebook cell installs all required libraries automatically:

```python
pip install kaggle lightgbm xgboost catboost scikit-learn pandas numpy matplotlib seaborn
```

### Step 5: Run All Cells in Order

Execute all cells sequentially from top to bottom. Total runtime on Google Colab
is approximately 30 to 40 minutes depending on hardware allocation.

---

## Methodology

### Data Loading

5 million rows are loaded from the compressed training file with explicit data type
specifications to minimize memory usage from the start.

### Memory Optimization

| Step | Memory Usage |
|------|-------------|
| After loading | 2,910 MB |
| After dropping id columns | Reduced |
| After category conversion | 196 MB |
| Final reduction | 93% |

Three high-cardinality identifier columns (id, device_id, device_ip) were dropped.
String columns were converted to the category dtype. This reduced memory from
2,910 MB to 196 MB.

### Feature Engineering

Two time-based features were extracted from the hour column (format YYMMDDHH):

- hour_of_day: hour within the day (0 to 23)
- day: day of month

Seven categorical columns with hashed string identifiers were label-encoded into
integer codes using scikit-learn LabelEncoder.

### Train-Test Split

| Split | Records | Click Rate |
|-------|---------|-----------|
| Training | 4,000,000 | 17.38% |
| Test | 1,000,000 | 17.38% |

Stratified splitting was used to preserve the class distribution in both sets.

---

## Exploratory Data Analysis

### Key Findings

**Class Distribution**

The target variable has significant class imbalance: 82.62% not clicked and 17.38%
clicked. This is typical in real-world CTR datasets and reflects the scarcity of
consumer attention in digital advertising.

**CTR by Hour of Day**

CTR peaks at hours 11 and 14 UTC (approximately 0.203 and 0.202) and is lowest at
hour 5 UTC (0.148). This aligns with consumer activity cycles where midday hours
capture higher attention.

**CTR by Banner Position**

| Banner Position | CTR |
|----------------|-----|
| 7 | 0.440 |
| 1 | 0.191 |
| 0 | 0.168 |
| 4 | 0.143 |
| 2 | 0.114 |
| 5 | 0.096 |
| 3 | 0.000 |

Position 7 achieves a CTR of 0.440, more than 2.5 times the dataset average.

**CTR by Device Type**

| Device | CTR |
|--------|-----|
| Mobile | 0.238 |
| PC | 0.173 |
| Set-top Box | 0.099 |
| Other | 0.080 |

Mobile devices generate the highest CTR, confirming the importance of mobile-first
advertising strategies.

**Correlation Analysis**

Two notable multicollinearities were identified: C1 and device_type (0.89 correlation),
and C14 and C17 (0.98 correlation). Most features show low linear correlation with
the target variable, confirming the non-linear nature of CTR prediction.

---

## Model Training and Results

Three gradient boosting models were trained and compared on the same held-out test set.

### Model Comparison

| Model | Log Loss | AUC-ROC | Training Time |
|-------|----------|---------|---------------|
| LightGBM | 0.3961 | 0.7592 | Fastest |
| XGBoost | 0.4009 | 0.7508 | 178.8s |
| CatBoost | 0.4067 | 0.7399 | 328.9s |

LightGBM achieved the best performance on both evaluation metrics while also being
the fastest model to train.

### LightGBM Configuration

```python
params = {
    'objective': 'binary',
    'metric': ['binary_logloss', 'auc'],
    'learning_rate': 0.05,
    'num_leaves': 63,
    'min_child_samples': 100,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'lambda_l1': 0.1,
    'lambda_l2': 0.1,
    'num_boost_round': 1000
}
```

### Confusion Matrix (LightGBM at 0.5 threshold)

| | Predicted: Not Clicked | Predicted: Clicked |
|--|----------------------|------------------|
| Actual: Not Clicked | 813,177 (98%) | 13,022 (2%) |
| Actual: Clicked | 154,990 (89%) | 18,811 (11%) |

The model correctly identifies 98% of non-clicked impressions but captures only 11%
of actual clicks due to class imbalance.

---

## Feature Importance

### Top 10 Features by Gain

| Rank | Feature | Importance (Gain) | Split Count |
|------|---------|------------------|-------------|
| 1 | C21 | 571,055 | 2,582 |
| 2 | site_domain | 452,208 | 5,389 |
| 3 | site_id | 447,992 | 5,738 |
| 4 | C18 | 430,274 | 1,014 |
| 5 | C19 | 363,322 | 2,610 |
| 6 | app_id | 351,155 | 6,319 |
| 7 | C14 | 289,341 | 5,501 |
| 8 | C16 | 248,213 | 590 |
| 9 | site_category | 212,088 | 1,634 |
| 10 | device_model | 209,682 | 10,462 |

Site-level features (site_domain, site_id, site_category) consistently appear in
both gain and split importance metrics, confirming that content context is the
strongest driver of click behavior.

## Project Summary

| Metric | Value |
|--------|-------|
| Dataset | Avazu CTR Prediction (Kaggle) |
| Sample Size | 5,000,000 impressions |
| Overall CTR | 17.38% |
| Memory After Optimization | 196 MB (from 2,910 MB) |
| Train Set | 4,000,000 records |
| Test Set | 1,000,000 records |
| Best Model | LightGBM |
| Best AUC-ROC | 0.7592 |
| Best Log Loss | 0.3961 |
| Best Iteration | 1,000 boosting rounds |
| Top Feature by Gain | C21, site_domain, site_id |
| Top Feature by Split | device_model, app_id, site_id |

This project demonstrates that gradient boosting with LightGBM can effectively model
consumer click behavior at scale using contextual, device, and temporal features derived
from ad impression logs. The findings provide a foundation for further research in
computational advertising, consumer behavior modeling, and real-time bidding system design.

---

## Technologies Used

- Python 3
- Google Colab
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- LightGBM
- XGBoost
- CatBoost

---

## License

This project is intended for academic and research purposes. The dataset is owned by
Avazu and accessed through the Kaggle competition platform under their respective terms
of use.
