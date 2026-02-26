import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder, PowerTransformer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import root_mean_squared_error
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from airflow import DAG
from airflow.operators.python import PythonOperator
import requests
from pathlib import Path
import os
from datetime import timedelta
from train_model import train

def download_data():
    url = 'https://raw.githubusercontent.com/jmquintana79/Datasets/refs/heads/master/winequality-white.csv'
    df = pd.read_csv(url, sep=',')
    df.to_csv("/home/student/airflow/data/winequality.csv", index=False)
    print("df: ", df.shape)
    return df

def clear_data():
    df = pd.read_csv("/home/student/airflow/data/winequality.csv")

    # удаление явных дубликатов
    initial_rows = len(df)
    df = df.drop_duplicates()

    # удаление выбросов
    for col in df.columns:
        mean = df[col].mean()
        std = df[col].std()
        df = df[(df[col] > mean - 3*std) & (df[col] < mean + 3*std)]
    after = df.shape[0]

    df.to_csv('/home/student/airflow/data/df_clear.csv', index=False)
    return True


dag_wine = DAG(
    dag_id="wine_quality_pipe",
    start_date=datetime(2025, 2, 3),
    schedule=timedelta(minutes=5),
    max_active_runs=1,
    catchup=False,
)

download_task = PythonOperator(
    python_callable=download_data, 
    task_id = "download_wine", 
    dag = dag_wine
)

clear_task = PythonOperator(
    python_callable=clear_data,
    task_id = "clear_wine", 
    dag = dag_wine
)

train_task = PythonOperator(
    python_callable=train, 
    task_id = "train_wine", 
    dag = dag_wine
)

download_task >> clear_task >> train_task
