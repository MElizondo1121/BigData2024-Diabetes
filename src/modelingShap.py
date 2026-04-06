import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.linear_model import Ridge
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from joblib import Parallel, delayed
import time
import logging
import cProfile
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler
import shap
from memory_profiler import profile
logging.basicConfig(filename='program_log_shap.txt', level=logging.INFO)
# Load dataset
def log_time_and_step(step_name):
    logging.info(f"{step_name}: {time.ctime()}")

def load_data():
    log_time_and_step("Loading Data")
    df = pd.read_csv('OASIS/oasis_data/OASIS_CLEANED_frequencyEncode.csv').drop('M0032RNA', axis=1)
    return df

def stratified_sample(df, target_column='READMISSION', sample_size=0.1):
    log_time_and_step("Stratified Sampling Data")
    _, df_sampled = train_test_split(df, stratify=df[target_column], test_size=sample_size, random_state=42)
    return df_sampled

def prepare_data(df):
    stratified_sample(df)
    log_time_and_step("Preparing Data")

    X = df.drop(['BENE_ID', 'READMISSION'], axis=1).values
    y = df['READMISSION'].values
    feature_names = df.drop(['BENE_ID', 'READMISSION'], axis=1).columns


    log_time_and_step("Balancing Data")
    rus = RandomUnderSampler(random_state=42)
    X_balanced, y_balanced = rus.fit_resample(X, y)

    log_time_and_step("Balanced")
    X = X_balanced
    y = y_balanced

    log_time_and_step("Splitting Data")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    log_time_and_step("Scaling Data")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_train_scaled = np.array(X_train_scaled)
    X_test_scaled = np.array(X_test_scaled)

    return X_train_scaled, X_test_scaled, y_train, y_test, feature_names

def train_model(model, X_train, X_test, y_train, y_test, model_name, feature_names):
    log_time_and_step(f"Starting training for {model_name}")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    log_time_and_step(f"Finished training for {model_name}")

    # SHAP explanations
    log_time_and_step(f"SHAP for {model_name}")
    if model_name in ['Random Forest', 'Gradient Boosting']:
        explainer = shap.TreeExplainer(model)
    elif model_name in ['Ridge Regression', 'Linear SVM']:
        explainer = shap.LinearExplainer(model, X_train)
    else:
        explainer = shap.KernelExplainer(model.predict, X_train)

    shap_values = explainer.shap_values(X_test)

    shap_values_df = pd.DataFrame(shap_values, columns=feature_names)
    shap_values_df.to_csv(f'figures/shap_values_{model_name}.csv', index=False)
    log_time_and_step(f"Creating SHAP Summary Plot for {model_name}")
    shap.summary_plot(shap_values, X_test, feature_names=feature_names)
    plt.savefig(f'figures/shap_summary_{model_name}.png')
    plt.close()

    return model_name, y_pred

def evaluate_models(X_train, X_test, y_train, y_test, feature_names):
    models = {
        #'Ridge Regression': Ridge(alpha=1.0),
        #'Linear SVM': SVC(kernel='linear', random_state=123),
        'Kernel SVM': SVC(kernel='rbf', gamma='scale', random_state=123),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
        'Random Forest': RandomForestClassifier(criterion='gini', n_estimators=10, random_state=123, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=123)
    }

    results = Parallel(n_jobs=-1)(
        delayed(train_model)(model, X_train, X_test, y_train, y_test, name, feature_names)
        for name, model in models.items()
    )

    return results

def save_results(results, y_test):
    log_time_and_step("Saving Results")
    results_dict = {}
    for model_name, y_pred in results:
        if model_name == 'Ridge Regression':
            results_dict[model_name] = {'MSE': mean_squared_error(y_test, y_pred), 'R^2': r2_score(y_test, y_pred)}
        else:
            results_dict[model_name] = {'Accuracy': accuracy_score(y_test, y_pred)}

    results_df = pd.DataFrame(results_dict).T
    results_df.to_csv('modeling_bl_results_shap.csv', index=True)
@profile
def main():
    start_time = time.time()
    log_time_and_step("Start Program")

    df = load_data()
    X_train, X_test, y_train, y_test, feature_names = prepare_data(df)
    results = evaluate_models(X_train, X_test, y_train, y_test, feature_names)
    save_results(results, y_test)

    log_time_and_step("End Program")
    logging.info(f"Total Time: {time.time() - start_time:.2f} seconds")

# Profile the code
cProfile.run('main()')
