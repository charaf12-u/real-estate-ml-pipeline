from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_squared_error, r2_score

import numpy as np


# --> Train Linear Regression
def train_linear_regression( X_train, y_train ):

    model = LinearRegression()
    model.fit(X_train, y_train)
    print("[ok] Linear Regression trained")
    return model


# -->  Train Random Forest
def train_random_forest( X_train, y_train ):

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    )
    model.fit(X_train, y_train)
    print("[ok] Random Forest trained")
    return model


# --> Evaluate Model
def evaluate_regression_model(model, X_test, y_test):

    # --> Prediction in log scale
    y_pred_log = model.predict(X_test)

    # --> Prevent huge values
    y_pred_log = np.clip(y_pred_log, 0, 20)

    # --> Return to original scale
    y_pred = np.expm1(y_pred_log)
    y_test_real = np.expm1(y_test)

    # --> Metrics
    mae = mean_absolute_error(y_test_real, y_pred)
    mse = mean_squared_error(y_test_real, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test_real, y_pred)

    print("\n===== MODEL EVALUATION =====")
    print(f"MAE  : {mae:.2f}")
    print(f"MSE  : {mse:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"R2   : {r2:.4f}")

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }