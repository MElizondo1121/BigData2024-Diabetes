import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error, r2_score, confusion_matrix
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
import shap

logging.basicConfig(filename='program_gradient_log.txt', level=logging.INFO)

def log_time_and_step(step_name):
    logging.info(f"{step_name}: {time.ctime()}")

def load_data():
    log_time_and_step("Loading Data")
    df = pd.read_csv('OASIS_CLEANED_frequencyEncode.csv').drop('ASMT_ID', axis=1).drop_duplicates(subset=['BENE_ID'])
    return df

def prepare_data(df):
    log_time_and_step("Preparing Data")
    #df = df.sample(frac=0.5, random_state=1)
    X = df.drop(['BENE_ID','READMISSION'], axis=1).values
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
    df_balanced = pd.DataFrame(X_balanced, columns=df.drop(['BENE_ID','READMISSION'], axis=1).columns)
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

def save_shap_values(model_name, shap_values, X_test, feature_names):
    log_time_and_step(f"Saving SHAP values for {model_name}")

    shap_df = pd.DataFrame(shap_values, columns=feature_names)
    shap_df.to_csv(f'figures/shap_values_{model_name}.csv', index=False)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False)
    plt.title(f'SHAP Summary Plot for {model_name}')
    plt.savefig(f'figures/shap_summary_{model_name}.png')
    plt.close()

def train_model(model, X_train, X_test, y_train, y_test, model_name):
    log_time_and_step(f"Starting training for {model_name}")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    log_time_and_step(f"Finished training for {model_name}")
    #if isinstance(X_test, np.memmap):
    #    X_test = np.array(X_test)
    #    X_train = np.array(X_train)
    # Calculate SHAP values
    #if model_name in ['HistGradientBoosting', 'CatBoost', 'XGBoost', 'LightGBM']:
    #    explainer = shap.TreeExplainer(model)
    #else:
    #    explainer = shap.KernelExplainer(model.predict_proba, X_train)

    #shap_values = explainer.shap_values(X_test)

    # Save SHAP visualizations
    #save_shap_values(model_name, shap_values, X_test, feature_names)
    return model_name, y_pred

def tune_hyperparameters(model, param_grid, X_train, y_train, model_name):
    log_time_and_step(f"Hyperparameter tuning for {model_name}")
    grid_search = GridSearchCV(model, param_grid, cv=5, scoring='f1', n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)
    log_time_and_step(f"Best parameters for {model_name}: {grid_search.best_params_}")
    return grid_search.best_estimator_, grid_search.best_params_

def evaluate_models(X_train, X_test, y_train, y_test):
    models = {
        'HistGradientBoosting': (HistGradientBoostingClassifier(random_state=123),
                                 {'max_iter': [100, 200], 'learning_rate': [0.01, 0.1], 'max_depth': [3, 5, 7]}),
        'CatBoost': (cb.CatBoostClassifier(verbose=0, random_state=123),
                     {'iterations': [200, 500], 'depth': [4, 6, 8], 'learning_rate': [0.01, 0.1]}),
        'XGBoost': (xgb.XGBClassifier(random_state=123),
                    {'n_estimators': [100, 300], 'max_depth': [3, 6, 9], 'learning_rate': [0.01, 0.1]}),
        'LightGBM': (lgb.LGBMClassifier(random_state=123, force_row_wise=True),
                     {'n_estimators': [100, 300], 'num_leaves': [31, 50], 'learning_rate': [0.01, 0.1]})
    }

    results = []
    best_params_dict = {}

    for name, (model, param_grid) in models.items():
        best_model, best_params = tune_hyperparameters(model, param_grid, X_train, y_train, name)
        best_params_dict[name] = best_params
        results.append(train_model(best_model, X_train, X_test, y_train, y_test, name))

    # Save best hyperparameters
    best_params_df = pd.DataFrame.from_dict(best_params_dict, orient='index')
    best_params_df.to_csv('best_hyperparameters.csv', index=True)

    return results

def save_results(results, X_train, X_test, y_train, y_test):
    log_time_and_step("Saving Results")
    results_dict = {}
    #best_params_dict = {}  # Ensure to initialize this dictionary

    for model_name, y_pred in results:
        # Compute confusion matrix
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

        if model_name == 'Ridge Regression':
            metrics = {
                'Training Size': len(X_train),
                'Test Size': len(X_test),
                'Class 0 Count': sum(y_test == 0),
                'Class 1 Count': sum(y_test == 1),
                'MSE': mean_squared_error(y_test, y_pred),
                'R^2': r2_score(y_test, y_pred),
                'TN': tn,
                'FP': fp,
                'FN': fn,
                'TP': tp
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
                'F1 Score': f1_score(y_test, y_pred),
                'TN': tn,
                'FP': fp,
                'FN': fn,
                'TP': tp
            }

        results_dict[model_name] = metrics
#        best_params_dict[model_name] = best_params  # Assuming `best_params` is defined elsewhere

    results_df = pd.DataFrame(results_dict).T
    results_df.to_csv('modeling_gradient_results.csv', index=True)

#    best_params_df = pd.DataFrame.from_dict(best_params_dict, orient='index')
#    best_params_df.to_csv('best_hyperparameters.csv', index=True)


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
