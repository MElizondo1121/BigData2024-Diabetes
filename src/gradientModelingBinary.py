import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.ensemble import HistGradientBoostingClassifier
import catboost as cb
import xgboost as xgb
import lightgbm as lgb
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
import time
import logging
import cProfile
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler

logging.basicConfig(filename='program_gradientBinary_log.txt', level=logging.INFO)

def log_time_and_step(step_name):
    logging.info(f"{step_name}: {time.ctime()}")

def load_data():
    log_time_and_step("Loading Data")
    df = pd.read_csv('OASIS/oasis_data/OASIS_CLEANED_binaryEncode.csv')
    return df
"""
def prepare_data(df):
    log_time_and_step("Preparing Data")
    #df = df.sample(frac=0.5, random_state=1)
    X = df.drop(['BENE_ID', 'READMISSION'], axis=1).values
    y = df['READMISSION'].values
    log_time_and_step("Balancing Data")
    class_0, class_1 = df['READMISSION'].value_counts()

    # Balancing dataset using undersampling
    rus = RandomUnderSampler(random_state=42)
    X_balanced, y_balanced = rus.fit_resample(X, y)

    log_time_and_step("Balanced")
    df_balanced = pd.DataFrame(X_balanced, columns=df.drop(['BENE_ID', 'READMISSION'], axis=1).columns)
    df_balanced['READMISSION'] = y_balanced
    df_sampled = df_balanced.sample(frac=0.5, random_state=1)
    X_sampled = df_sampled.drop('READMISSION', axis=1).values
    y_sampled = df_sampled['READMISSION'].values
    log_time_and_step("Splitting Data")
    X_train, X_test, y_train, y_test = train_test_split(X_sampled, y_sampled, test_size=0.2, random_state=42)
    log_time_and_step("Scaling Data")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test
"""
def prepare_data(df):
    log_time_and_step("Preparing Data")
    #df = df.sample(frac=0.5, random_state=1)
    X = df.drop(['BENE_ID', 'READMISSION'], axis=1).values
    y = df['READMISSION'].values
    log_time_and_step("Balancing Data")
    class_0, class_1 = df['READMISSION'].value_counts()

    if class_0 > class_1:
        # If class 0 is the majority, apply undersampling to balance
        rus = RandomUnderSampler(random_state=42)
        X_balanced, y_balanced = rus.fit_resample(X, y)
    else:
        # If class 1 is the majority, apply undersampling to balance
        rus = RandomOverSampler(random_state=42)
        X_balanced, y_balanced = rus.fit_resample(X, y)
    log_time_and_step("Balanced")
    df_balanced = pd.DataFrame(X_balanced, columns=df.drop(['BENE_ID', 'READMISSION'], axis=1).columns)
    df_balanced['READMISSION'] = y_balanced
    #df_sampled = df_balanced.sample(frac=0.5, random_state=1)
    X = df_balanced.drop('READMISSION', axis=1).values
    y = df_balanced['READMISSION'].values
    log_time_and_step("Splitting Data")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    log_time_and_step("Scaling Data")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test


def train_model(model, X_train, X_test, y_train, y_test, model_name):
    log_time_and_step(f"Starting training for {model_name}")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    log_time_and_step(f"Finished training for {model_name}")
    return model_name, y_pred

def evaluate_models(X_train, X_test, y_train, y_test):
    models = {
        'HistGradientBoosting': HistGradientBoostingClassifier(random_state=123),
        'CatBoost': cb.CatBoostClassifier(verbose=0, random_state=123),
        'XGBoost': xgb.XGBClassifier(random_state=123),
        'LightGBM': lgb.LGBMClassifier(random_state=123, force_row_wise=True)
    }

    results = Parallel(n_jobs=-1)(
        delayed(train_model)(model, X_train, X_test, y_train, y_test, name)
        for name, model in models.items()
    )

    return results

def save_results(results, X_train, X_test, y_train, y_test):
    log_time_and_step("Saving Results")
    results_dict = {}
    for model_name, y_pred in results:
        if model_name == 'Ridge Regression':
            metrics = {
                'Training Size': len(X_train),
                'Test Size': len(X_test),
                'Class 0 Count': sum(y_test == 0),
                'Class 1 Count': sum(y_test == 1),
                'MSE': mean_squared_error(y_test, y_pred),
                'R^2': r2_score(y_test, y_pred)
            }
        else:
            metrics = {
                'Training Size': len(X_train),
                'Test Size': len(X_test),
                'Class 0 Count': sum(y_test == 0),
                'Class 1 Count': sum(y_test == 1),
                'Accuracy': accuracy_score(y_test, y_pred),
                'Precision': precision_score(y_test, y_pred),
                'Recall': recall_score(y_test, y_pred),
                'F1 Score': f1_score(y_test, y_pred)
            }

        results_dict[model_name] = metrics

    results_df = pd.DataFrame(results_dict).T
    results_df.to_csv('modeling_gradientBinary_results.csv', index=True)

def main():
    start_time = time.time()
    log_time_and_step("Start Program")

    df = load_data()
    X_train, X_test, y_train, y_test = prepare_data(df)
    results = evaluate_models(X_train, X_test, y_train, y_test)
    save_results(results, X_train, X_test, y_train, y_test)

    log_time_and_step("End Program")
    logging.info(f"Total Time: {time.time() - start_time:.2f} seconds")

# Profile the code
cProfile.run('main()')
