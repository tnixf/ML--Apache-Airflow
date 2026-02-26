from sklearn.preprocessing import StandardScaler, PowerTransformer
import pandas as pd
from sklearn.model_selection import train_test_split
import mlflow
from sklearn.linear_model import SGDRegressor
from sklearn.model_selection import GridSearchCV
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from mlflow.models import infer_signature
import joblib
import os

def scale_frame(frame):
    df = frame.copy()
    
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]
    
    scaler = StandardScaler()
    power_trans = PowerTransformer()
    
    X_scale = scaler.fit_transform(X)
    Y_scale = power_trans.fit_transform(y.values.reshape(-1, 1)).flatten()
    
    return X_scale, Y_scale, power_trans

def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2

def train():
    df = pd.read_csv("/home/student/airflow/data/df_clear.csv", header=None)
    
    print(f"Данные загружены. Размер: {df.shape}")
    print(f"Первые 2 строки:")
    print(df.head(2))
    
    X_scaled, Y_scaled, power_trans = scale_frame(df)
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_scaled, Y_scaled,
        test_size=0.3,
        random_state=42
    )
    
    params = {
        'alpha': [0.0001, 0.001, 0.01],
        'l1_ratio': [0.001, 0.01, 0.1],
        "penalty": ["l1", "l2"],
        "loss": ['squared_error', 'huber'],
        "fit_intercept": [True, False],
    }
    
    mlflow.set_experiment("wine_quality_linear_model")
    
    with mlflow.start_run():
        lr = SGDRegressor(random_state=42, max_iter=1000)
        clf = GridSearchCV(lr, params, cv=3, n_jobs=4)
        clf.fit(X_train, y_train)
        
        best = clf.best_estimator_
        
        y_pred_scaled = best.predict(X_val)
        
        y_val_orig = power_trans.inverse_transform(y_val.reshape(-1, 1)).flatten()
        y_pred_orig = power_trans.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
        
        rmse, mae, r2 = eval_metrics(y_val_orig, y_pred_orig)
        
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"R2: {r2:.4f}")
        
        mlflow.log_params(clf.best_params_)
        mlflow.log_metrics({
            "rmse": rmse,
            "mae": mae,
            "r2": r2
        })
        
        predictions = best.predict(X_train[:5])
        signature = infer_signature(X_train[:5], predictions)
        mlflow.sklearn.log_model(best, "model", signature=signature)
        
        with open("/home/student/airflow/data/sgd_wine.pkl", "wb") as file:
            joblib.dump(best, file)
