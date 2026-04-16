# Amazon Electronics Sales Prediction

## Project Overview

This project analyzes Amazon electronics product data and builds regression models to predict monthly product demand, represented by `purchased_last_month`. The workflow covers data cleaning, exploratory data analysis, feature engineering, model comparison, and model interpretability.

The final modeling pipeline compares five regression approaches:

- Linear Regression
- Random Forest
- Gradient Boosting
- LightGBM
- XGBoost

Based on a weighted multi-metric ranking system, LightGBM is selected as the recommended model.

## Business Objective

The project is designed to estimate product sales volume from product-level attributes such as rating, price, discount behavior, product category, promotion status, best-seller status, and buy-box availability.

The analysis supports questions such as:

- Which product attributes are most associated with higher monthly sales?
- How do promotions, discounts, best-seller status, and buy-box availability relate to sales volume?
- Which regression model provides the strongest balance of predictive accuracy, stability, and generalization?
- Which features drive the selected model's predictions?

## Dataset

The repository contains two CSV files under `data/`:

| File | Description | Rows | Columns |
| --- | --- | ---: | ---: |
| `amazon_products_sales_data_cleaned.csv` | Product-level source dataset used as the input to the cleaning notebook | 42,675 | 17 |
| `amazon_products_cleaned.csv` | Final modeling dataset produced by the cleaning workflow | 32,164 | 11 |

The final modeling dataset contains:

- Numerical variables: `product_rating`, `total_reviews`, `purchased_last_month`, `discounted_price`, `original_price`, `discount_percentage`
- Binary variables: `is_best_seller`, `is_sponsored`, `has_coupon`, `buy_box_availability`
- Categorical variable: `product_category`

`purchased_last_month` is the prediction target.

## Methodology

### 1. Data Cleaning

The cleaning workflow is implemented in `notebooks/clean_data.ipynb`.

Main operations:

- Removes non-modeling fields such as product title, image URL, product URL, delivery date, sustainability tags, and data collection timestamp.
- Converts price, rating, review, sales, and discount fields to numeric types.
- Fills missing price and rating values using median values.
- Fills missing review counts with zero.
- Drops rows with missing target values.
- Converts text-based product flags into binary variables.
- Removes invalid values, including negative prices, invalid ratings, negative reviews, and negative sales.
- Saves the cleaned modeling dataset to `data/amazon_products_cleaned.csv`.

Cleaning summary:

| Metric | Value |
| --- | ---: |
| Original rows | 42,675 |
| Final rows | 32,164 |
| Rows removed | 10,511 |
| Retention rate | 75.37% |
| Original columns | 17 |
| Final columns | 11 |

### 2. Exploratory Data Analysis

The EDA workflow is implemented in `notebooks/EDA.ipynb`.

Key findings from the generated outputs:

- Sales are highly right-skewed, with a mean of 1,294 units and a median of 200 units.
- The target variable has skewness of 10.72, so log transformation is relevant during modeling analysis.
- Sponsored products show substantially higher average sales than non-sponsored products.
- Buy-box availability and best-seller status are strongly associated with higher average sales.
- Power & Batteries has the highest average sales among product categories.
- Best-seller products represent approximately 5.3% of products.
- `total_reviews` is excluded from predictive modeling because it is treated as target leakage: reviews are downstream of purchases rather than a pre-purchase predictor.

EDA charts are stored in `outputs/eda/`.

### 3. Feature Engineering

The modeling workflow creates additional features before training:

- One-hot encoded product categories
- Price savings and price ratio
- Log-transformed price features
- Discount indicator and discount tiers
- Rating tiers
- Price-rating, discount-coupon, discount-sponsored, and rating-discount interactions
- Promotion score and full-promotion indicator
- Category-relative price, rating, and discount features

After feature engineering and dropping leakage-prone `total_reviews`, the modeling dataset contains 50 model features.

### 4. Model Training and Evaluation

The modeling workflow is implemented in `notebooks/model.ipynb`.

The data is split into an 80% training set and a 20% test set. Numerical features are standardized after the split to avoid leakage. Tree-based models are tuned using `GridSearchCV`.

Model performance:

| Model | Train R2 | Test R2 | Test RMSE | Test MAE | Mean CV R2 | Overfit Gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear Regression | 0.2525 | 0.2914 | 4,826.49 | 1,696.28 | 0.2511 | -0.0389 |
| Random Forest | 0.9488 | 0.9169 | 1,653.03 | 395.89 | 0.8479 | 0.0319 |
| Gradient Boosting | 0.9187 | 0.9215 | 1,606.15 | 438.80 | 0.8436 | -0.0028 |
| LightGBM | 0.9261 | 0.9090 | 1,729.38 | 402.13 | 0.8488 | 0.0171 |
| XGBoost | 0.9784 | 0.9053 | 1,764.71 | 373.02 | 0.8402 | 0.0731 |

The final ranking uses a composite score with the following weights:

| Metric | Weight |
| --- | ---: |
| Test R2 | 30% |
| RMSE score | 25% |
| MAE score | 20% |
| Cross-validation stability | 15% |
| Generalization score | 10% |

Final model ranking:

| Rank | Model | Composite Score |
| ---: | --- | ---: |
| 1 | LightGBM | 0.8216 |
| 2 | Gradient Boosting | 0.8197 |
| 3 | Random Forest | 0.7867 |
| 4 | XGBoost | 0.7300 |
| 5 | Linear Regression | 0.2500 |

Although Gradient Boosting has the highest test R2, LightGBM is recommended because it has the strongest composite score across accuracy, error, stability, and generalization.

### 5. Model Interpretability

SHAP analysis is performed across all five trained models using a 500-row sample.

The most influential features by average SHAP importance across models are:

1. `product_rating`
2. `rating_vs_category_avg`
3. `price_ratio`
4. `discount_percentage`
5. `log_original_price`

Across the tree-based models, several features appear consistently important:

- `price_ratio`
- `category_Power & Batteries`
- `discount_sponsored_interaction`
- `value_score`
- `log_original_price`

Modeling and SHAP outputs are stored in `outputs/modeling/`.

## Project Structure

```text
Amazon-Electronics-Sales-Prediction/
├── README.md
├── requirements.txt
├── eda_key_insights.txt
├── data/
│   ├── amazon_products_sales_data_cleaned.csv
│   └── amazon_products_cleaned.csv
├── notebooks/
│   ├── clean_data.ipynb
│   ├── EDA.ipynb
│   └── model.ipynb
├── outputs/
│   ├── eda/
│   │   └── EDA visualizations
│   └── modeling/
│       ├── model comparison figures
│       ├── SHAP visualizations
│       └── shap_importance_all_models.csv
└── docs/
    └── project reports and presentation files
```

## Environment Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start Jupyter from the project root:

```bash
jupyter notebook
```

Open the notebooks from the `notebooks/` directory. The notebooks assume the current working directory is the project root, so start Jupyter from the repository root before running them.

## Reproducibility Workflow

Run the notebooks in this order:

1. `notebooks/clean_data.ipynb`
   - Reads `data/amazon_products_sales_data_cleaned.csv`
   - Produces `data/amazon_products_cleaned.csv`

2. `notebooks/EDA.ipynb`
   - Reads `data/amazon_products_cleaned.csv`
   - Produces EDA charts under `outputs/eda/`
   - Updates `eda_key_insights.txt`

3. `notebooks/model.ipynb`
   - Reads `data/amazon_products_cleaned.csv`
   - Trains and evaluates the five regression models
   - Produces model comparison and SHAP outputs under `outputs/modeling/`

## Key Outputs

Important generated files include:

- `eda_key_insights.txt`: EDA summary and modeling notes
- `outputs/eda/5_sales_by_category.png`: average sales by category
- `outputs/eda/16_target_correlation.png`: feature correlation with target
- `outputs/modeling/model_performance_overview.png`: model performance overview
- `outputs/modeling/final_ranking.png`: composite model ranking
- `outputs/modeling/shap_importance_all_models.csv`: SHAP importance comparison across models
- `outputs/modeling/shap_heatmap_all_models.png`: SHAP importance heatmap

## Notes and Limitations

- The target variable is highly skewed, which increases the difficulty of predicting high-volume products.
- `total_reviews` is intentionally excluded from modeling because it can introduce target leakage.
- Model performance should be interpreted in the context of the available product attributes. External factors such as advertising budget, seasonality, inventory availability, search ranking, and competitor pricing are not included.
- The recommended model is selected by composite ranking rather than test R2 alone to balance accuracy, error magnitude, cross-validation stability, and overfitting risk.
