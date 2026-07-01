# House Prices: Advanced Regression Techniques (Ames Housing Dataset)

## Project Overview
This project aims to predict house sale prices in Ames, Iowa, using a comprehensive dataset that describes various aspects of residential properties. The goal is to develop a robust regression model capable of accurately estimating housing values, leveraging advanced data preprocessing, feature engineering, and machine learning techniques.

## Dataset
The dataset used is the Ames Housing dataset, which contains 79 explanatory variables describing almost every aspect of residential homes in Ames, Iowa, for the period between 2006 and 2010. The target variable is `SalePrice`.

## Methodology
The project workflow is structured as follows:

1.  **Data Loading and Initial Exploration:**
    *   Loaded the `Ames_Housing_Data.csv` dataset.
    *   Performed initial checks on data shape and displayed the first few rows.
    *   Used `df.info()` and `df.describe()` for a summary of data types and basic statistics.

2.  **Exploratory Data Analysis (EDA):**
    *   **Missing Values Analysis:** Identified and categorized missing values. Handled significant missingness (e.g., `Pool QC`, `Alley`) by imputing 'None' or '0', indicating absence rather than missing data. Other missing values like `Lot Frontage` were handled during preprocessing.
    *   **Target Variable Analysis (`SalePrice`):** Examined the distribution of `SalePrice` using histograms and boxplots. Applied a `log1p` transformation to reduce skewness and kurtosis, making the distribution more Gaussian-like and improving model performance.
    *   **Numerical Features Analysis:** Investigated the relationship between numerical features and `SalePrice` through boxplots for `Overall Qual` and `Overall Cond`.
    *   **Correlation Heatmap:** Visualized correlations between numerical features, identifying highly correlated features with `SalePrice`.
    *   **Scatterplots:** Plotted key numerical features against `SalePrice` to observe trends and identify outliers.
    *   **Outlier Analysis:** Identified and removed outliers in `Gr Liv Area` that significantly deviated from the general trend with `SalePrice`.
    *   **Categorical Features Analysis:** Explored the relationship between categorical features (e.g., `Neighborhood`) and `SalePrice` using boxplots.

3.  **Data Preprocessing and Feature Engineering:**
    *   **`dataframe_preprocessing` function:**
        *   Converted `MS SubClass` and `Mo Sold` to categorical types.
        *   Imputed 'None' for categorical features representing absence (e.g., `Pool QC`, `Alley`).
        *   Imputed '0' for numerical features representing absence (e.g., `Garage Yr Blt`, `Total Bsmt SF`).
        *   Applied ordinal mapping for quality-related features (e.g., `Exter Qual`, `Bsmt Qual`) and `Bsmt Exposure`, `BsmtFin Type`.
    *   **`FeatureEngineering` class (Custom Transformer):** Created new features such as `Total SF`, `Total Bathrooms`, `Total Porch SF`, `HouseAge`, `RemodAge`, `IsRemodeled`, `HasPool`, `Has2ndFloor`, `HasGarage`, `HasBasement`, `HasFireplace`, and interaction terms like `OverallQual_TotalSF`.
    *   **Preprocessing Pipelines:** Utilized `ColumnTransformer` to apply different transformations to numerical, categorical, and ordinal features:
        *   **Numerical:** `SimpleImputer` (median), `RobustScaler`.
        *   **Categorical:** `SimpleImputer` (most frequent), `OneHotEncoder`.
        *   **Ordinal:** `SimpleImputer` (most frequent).
    *   **`create_model_pipeline` function:** Encapsulated feature engineering, preprocessing, and the model into a single `Pipeline`.

4.  **Model Training and Evaluation:**
    *   **Data Splitting:** Divided the data into training, validation, and test sets (`X_train`, `X_val`, `X_test`).
    *   **Baseline Model:** Trained a `LinearRegression` model and evaluated its performance (MAE, RMSE, R2) on the validation set.
    *   **Nonlinear Model Training:** Trained and evaluated several regression models (`Lasso`, `Ridge`, `ElasticNet`, `KNN`, `SVR`, `DecisionTree`, `RandomForest`, `GradientBoosting`, `XGBoost`, `LightGBM`) on the validation set. Compared their performance against the baseline.
    *   **Hyperparameter Tuning with Optuna:** Optimized the best-performing models (`Ridge`, `GradientBoosting`, `LightGBM`) using Optuna to find optimal hyperparameters based on RMSE on the validation set.
    *   **Final Model Selection:** `GradientBoostingRegressor` was chosen as the final model due to its best performance after hyperparameter tuning.

5.  **Final Model Evaluation on Test Set:**
    *   Trained the final `GradientBoostingRegressor` on the combined training and validation data.
    *   Evaluated its performance (MAE, RMSE, R2) on the unseen test set.
    *   **Residual Plot:** Visualized residuals to check for homoscedasticity and unbiased predictions.
    *   **Actual vs. Predicted Plot:** Compared actual vs. predicted values to assess the model's predictive power.
---

# 📈 Model Evaluation

The final model demonstrated excellent predictive performance.

### Actual vs Predicted

![Actual vs Predicted](images/actual_vs_predicted.png)

---

### Residual Analysis

![Residual Plot](images/residual_plot.png)

---

### SHAP Summary Plot

![SHAP Summary](images/shap_summary_plot.png)

---
6.  **Model Interpretation (SHAP):**
    *   Used SHAP (SHapley Additive exPlanations) to interpret the final model, generating a SHAP summary plot to understand global feature importance.

7.  **Model Persistence:**
    *   Saved the trained `final_model` using `joblib` for future deployment.

## Results

The Gradient Boosting Regressor, after hyperparameter tuning with Optuna, achieved the best performance on the test set:

*   **MAE:** 11537.69
*   **RMSE:** 17517.92
*   **R2 Score:** 0.9548

This indicates that the model explains approximately 95.5% of the variance in house sale prices, demonstrating strong predictive capabilities. The residual and actual vs. predicted plots further confirm the model's good fit and lack of significant biases.

## Usage
To run this project:

1.  Clone the repository.
2.  Install the required libraries:
    ```bash
    pip install numpy pandas matplotlib seaborn scikit-learn optuna shap xgboost lightgbm
    ```
3.  Ensure the `Ames_Housing_Data.csv` file is accessible at `/content/drive/MyDrive/DATA/Ames_Housing_Data.csv` (or update the path in the notebook).
4.  Run all cells in the Jupyter/Colab notebook sequentially.

## Files
*   `Ames_Housing_Data.csv`: The raw dataset.
*   `final_model.pkl`: The saved trained Gradient Boosting model.
*   `Ames_Housing.ipynb`: The main Jupyter/Colab notebook containing all the code and analysis.

## Conclusion
This project successfully built and optimized a machine learning model to predict house prices, demonstrating a thorough understanding of the data science lifecycle, from comprehensive EDA to robust model evaluation and interpretation.
