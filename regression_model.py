import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

def main():
    # 1. Create a dummy dataset (Experience, Test Scores, Role/Degree, Salary)
    data = {
        'experience_years': [1, 3, 5, 2, 8, 10, 4, 6, 7, 9, 2, 1, 15, 12, 11, 4, 6, 8, 10, 14],
        'test_score': [70, 85, 90, 75, 95, 98, 80, 88, 92, 96, 72, 65, 99, 94, 91, 82, 86, 93, 97, 99],
        'degree': ['Bachelors', 'Bachelors', 'Masters', 'Bachelors', 'Masters', 'PhD', 'Bachelors', 'Masters', 'Masters', 'PhD', 'Bachelors', 'Bachelors', 'PhD', 'Masters', 'Bachelors', 'Masters', 'Bachelors', 'Masters', 'PhD', 'PhD'],
        'salary': [50000, 60000, 80000, 55000, 100000, 120000, 65000, 85000, 90000, 110000, 52000, 48000, 150000, 130000, 105000, 70000, 75000, 105000, 125000, 145000]
    }
    df = pd.DataFrame(data)
    print("Dataset Head:")
    print(df.head())
    print("\n")

    # 2. Handle categorical features
    # Convert 'degree' to one-hot encoding
    X = df.drop('salary', axis=1)
    y = df['salary']

    # We will use pandas get_dummies for simplicity
    X_encoded = pd.get_dummies(X, columns=['degree'], drop_first=True)
    
    # 3. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)

    # 4. Train Multiple Linear Regression
    multi_model = LinearRegression()
    multi_model.fit(X_train, y_train)
    
    # Evaluate Multiple Linear Regression
    y_pred_multi = multi_model.predict(X_test)
    rmse_multi = np.sqrt(mean_squared_error(y_test, y_pred_multi))
    r2_multi = r2_score(y_test, y_pred_multi)
    
    print("--- Multiple Linear Regression ---")
    print(f"RMSE: {rmse_multi:.2f}")
    print(f"R2 Score: {r2_multi:.4f}\n")

    # 5. Compare with Single Feature Model (using experience_years)
    X_single = X[['experience_years']]
    X_train_single, X_test_single, y_train_single, y_test_single = train_test_split(X_single, y, test_size=0.2, random_state=42)
    
    single_model = LinearRegression()
    single_model.fit(X_train_single, y_train_single)
    
    y_pred_single = single_model.predict(X_test_single)
    rmse_single = np.sqrt(mean_squared_error(y_test_single, y_pred_single))
    r2_single = r2_score(y_test_single, y_pred_single)
    
    print("--- Single Linear Regression (Experience Only) ---")
    print(f"RMSE: {rmse_single:.2f}")
    print(f"R2 Score: {r2_single:.4f}\n")

    # 6. Compare and Save Best Model
    print("--- Model Comparison ---")
    best_model = None
    best_model_name = ""
    if r2_multi > r2_single:
        print("Multiple Linear Regression performed better.")
        best_model = multi_model
        best_model_name = "multiple_linear_regression.pkl"
    else:
        print("Single Linear Regression performed better.")
        best_model = single_model
        best_model_name = "single_linear_regression.pkl"

    joblib.dump(best_model, best_model_name)
    print(f"Best model saved as '{best_model_name}'")

if __name__ == "__main__":
    main()
