# House Price Prediction: Advanced Regression Techniques

## 📌 Project Overview
This project predicts real estate prices based on property features using the Kaggle "House Prices - Advanced Regression Techniques" dataset. The goal was to build a complete end-to-end machine learning pipeline, from data preprocessing and exploratory data analysis (EDA) to model training and evaluation.

## 🛠️ Data Preprocessing & EDA
* **Imputation:** Handled missing values by applying median imputation for numerical features and mode imputation for categorical features.
* **Encoding:** Applied One-Hot Encoding to categorical variables, expanding the feature space to 245 dimensions to capture granular neighborhood and quality data.
* **Scaling:** Standardized the feature set using `StandardScaler` to ensure uniform model weight distribution.
* **Pattern Recognition:** Visualized the data using correlation heatmaps and scatter plots. Successfully identified critical outliers, specifically spotting anomalous properties with massive above-grade living areas (>4000 sq ft) that sold for disproportionately low prices.

## 🤖 Model Performance
I trained two models to compare a linear baseline against an ensemble method. The models were evaluated using Root Mean Squared Error (RMSE) and Mean Absolute Error (MAE).

| Model | RMSE | MAE |
| :--- | :--- | :--- |
| **Random Forest Regressor** | **$28,379.36** | **$17,494.19** |
| Linear Regression | $51,405.09 | $20,232.18 |

## 📊 Conclusion
The **Random Forest** model significantly outperformed the Linear Regression baseline. By effectively handling the high-dimensionality of the 245 one-hot encoded features and isolating the non-linear outliers identified during EDA, the Random Forest reduced the prediction error (RMSE) by nearly 45%.

---
*Developed by Jeevan George Joseph — Agentic System Builder*