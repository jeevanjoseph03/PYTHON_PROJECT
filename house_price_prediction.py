"""
House Price Prediction: Advanced Regression Techniques
An end-to-end machine learning pipeline for real estate price prediction.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error

def main():
    # Set plotting style
    sns.set_theme(style="whitegrid")

    print("Starting ML Pipeline...\n")

    # ==========================================
    # 1. Data Loading & Basic Information
    # ==========================================
    print("--- Loading Data ---")
    df = pd.read_csv('train.csv')
    print(f"Dataset Shape: {df.shape}")
    print("\n--- Statistical Description ---")
    print(df.describe())

    # ==========================================
    # 2. Handling Missing Values
    # ==========================================
    missing_data = df.isnull().sum()
    missing_data = missing_data[missing_data > 0].sort_values(ascending=False)
    print("\n--- Missing Values Identified ---")
    print(missing_data.head())

    # Imputation: Median for numerical, Mode for categorical
    for col in df.columns:
        if df[col].dtype in ['int64', 'float64']:
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

    # ==========================================
    # 3 & 4. Encoding & Scaling
    # ==========================================
    # One-hot encoding
    df_encoded = pd.get_dummies(df, drop_first=True)

    X = df_encoded.drop('SalePrice', axis=1)
    y = df_encoded['SalePrice']

    # Feature scaling (Standardization)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    
    print(f"\nPreprocessing Complete. Scaled feature matrix shape: {X_scaled.shape}")

    # ==========================================
    # 5 - 9. Exploratory Data Analysis (EDA)
    # ==========================================
    print("\nGenerating EDA Visualizations... (Close each window to continue)")

    # Correlation Heatmap
    plt.figure(figsize=(10, 8))
    numeric_cols = df.select_dtypes(include=['int64', 'float64']) 
    corrmat = numeric_cols.corr()
    top_corr_features = corrmat.index[abs(corrmat["SalePrice"]) > 0.5]
    sns.heatmap(df[top_corr_features].corr(), annot=True, cmap="coolwarm", fmt=".2f", linewidths=.5)
    plt.title("Correlation Heatmap (Top Features)")
    plt.show()

    # Price Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df['SalePrice'], kde=True, color='teal', bins=40)
    plt.title('Distribution of Sale Price')
    plt.xlabel('Sale Price ($)')
    plt.show()

    # Outliers & Anomalies
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    sns.scatterplot(x=df['OverallQual'], y=df['SalePrice'], ax=ax[0], alpha=0.6, color='purple')
    ax[0].set_title('Overall Quality vs Sale Price')

    sns.scatterplot(x=df['GrLivArea'], y=df['SalePrice'], ax=ax[1], alpha=0.5, color='orange')
    ax[1].set_title('Above Grade Living Area vs Sale Price')
    ax[1].axvline(x=4000, color='red', linestyle='--', label='Anomaly Threshold')
    ax[1].legend()
    plt.show()

    # ==========================================
    # 10 & 11. Model Building & Evaluation
    # ==========================================
    print("\n--- Training Models ---")
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # Random Forest
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_predictions = rf_model.predict(X_test)

    # Linear Regression
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_predictions = lr_model.predict(X_test)

    # Evaluation
    def evaluate_model(name, y_true, y_pred):
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        print(f"\n[{name} Performance]")
        print(f"RMSE: ${rmse:,.2f}")
        print(f"MAE:  ${mae:,.2f}")

    evaluate_model("Random Forest", y_test, rf_predictions)
    evaluate_model("Linear Regression", y_test, lr_predictions)
    
    print("\nPipeline execution finished successfully.")

if __name__ == "__main__":
    main()