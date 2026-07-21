# Predicting Medical Insurance Charges using Multiple Linear Regression

**Author:** Khush N Patel
**Registration Number:** 23BEC10013

## Objective

To build a Multiple Linear Regression model that predicts an individual's medical insurance charges
based on demographic and lifestyle attributes (age, sex, BMI, number of children, smoking status, and
region), and to evaluate how well a linear model captures the relationship between these factors and
insurance cost.

## Dataset Link

[Medical Cost Personal Datasets - Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance)

> The dataset (`insurance.csv`) is **not included in this repository**. Please download it from the
> Kaggle link above and place it in the project's root folder before running the notebook.

## Libraries Used

- `pandas` - data loading and manipulation
- `numpy` - numerical operations
- `matplotlib` - visualization (Actual vs Predicted scatter plot)
- `scikit-learn` - preprocessing (`LabelEncoder`, `train_test_split`), model (`LinearRegression`), and
  evaluation metrics (`mean_absolute_error`, `mean_squared_error`, `r2_score`)

## Methodology

1. **Data Understanding** - Loaded the dataset with Pandas, inspected the first five records, and
   identified feature types:
   - Numerical features: `age`, `bmi`, `children`
   - Categorical features: `sex`, `smoker`, `region`
   - Target variable: `charges`
2. **Data Preprocessing**
   - Checked for missing values (none found).
   - Encoded `sex` and `smoker` using Label Encoding (binary categories).
   - Encoded `region` using One-Hot Encoding (`drop_first=True` to avoid the dummy variable trap).
   - Split the data into 80% training and 20% testing sets (`random_state=42`).
3. **Model Development** - Trained a `LinearRegression` model on the encoded training features
   (age, sex, bmi, children, smoker, region) to predict `charges`, then generated predictions on the
   test set.
4. **Model Evaluation** - Computed MAE, MSE, RMSE, and R² Score, and plotted Actual vs Predicted charges.

## Results

| Metric | Value |
|---|---|
| MAE | 4,181.19 |
| MSE | 33,596,915.85 |
| RMSE | 5,796.28 |
| R² Score | 0.7836 |

**Feature coefficients:**

| Feature | Coefficient |
|---|---|
| age | 256.98 |
| sex | -18.59 |
| bmi | 337.09 |
| children | 425.28 |
| smoker | 23,651.13 |
| region_northwest | -370.68 |
| region_southeast | -657.86 |
| region_southwest | -809.80 |

**Observations:**

1. The model explains about **78% of the variance** in charges (R² = 0.78), but a noticeable amount of
   spread remains around the ideal-fit line, especially at higher charge values.
2. The **`smoker` feature has, by far, the largest coefficient magnitude** (~23,651), confirming it is
   the strongest driver of insurance cost — smokers are billed dramatically more than non-smokers with
   otherwise similar profiles.
3. The scatter plot shows the model **underestimates charges for a cluster of high-cost individuals**
   (mostly smokers with high BMI), suggesting the true relationship is not perfectly linear — an
   interaction effect that plain Linear Regression cannot capture well.

![Actual vs Predicted Charges](actual_vs_predicted.png)

## Conclusion

This assignment applied Multiple Linear Regression to predict medical insurance charges from six
demographic and lifestyle features. The model achieved a reasonably strong fit, with **smoking status**
emerging as the single most influential factor, followed by **age** and **BMI**, while **sex**,
**children**, and **region** had comparatively minor effects. These findings align with real-world
expectations, since smoking and higher BMI are well-known health-risk multipliers that insurers price
into premiums.

However, the relationship between charges and predictors — particularly for smokers with high BMI —
appears non-linear, with charges rising much faster than a straight-line model predicts. This is a key
**limitation of Linear Regression**: it assumes additive, linear relationships between features and the
target, and cannot naturally capture the interaction effect between smoking and BMI or diminishing/
accelerating returns. More flexible models (e.g., polynomial regression, decision trees, or gradient
boosting) would likely model these interactions and non-linearities more accurately.

## How to Run

```bash
pip install pandas numpy matplotlib scikit-learn jupyter
jupyter notebook Assignment-1.ipynb
```

Make sure `insurance.csv` (downloaded from the Kaggle link above) is in the same folder as the notebook.
