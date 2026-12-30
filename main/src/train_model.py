import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from prepare_ml_data import create_new_ml_dataset
from models.mlr import MultipleLinearRegression, FeatureScaler

def train_and_evaluate(trial_name):
    dataset = create_new_ml_dataset(trial_name)

    # Split the dataset into training and testing samples
    split_index = int(len(dataset.x) * 0.8)
    x_train = dataset.x.iloc[:split_index]
    x_test = dataset.x.iloc[split_index:]
    y_train = dataset.y.iloc[:split_index]
    y_test = dataset.y.iloc[split_index:]

    # Create a linear regression model based off the samples
    model = LinearRegression()
    model.fit(x_train, y_train)

    # Make predictions about what the next value is using previous data
    predictions = model.predict(x_test)
    mae = mean_absolute_error(y_test, predictions)

    # Calculate result accuracy
    results = x_test.copy()
    results["Actual"] = y_test
    results["Predicted"] = predictions
    results["Absolute_Error"] = (results["Actual"] - results["Predicted"]).abs()

    baseline_predictions = x_test["Moisture"]
    baseline_mae = mean_absolute_error(y_test, baseline_predictions)

    xtrain_water_event_count = x_train["Watered_Next_Hour"].sum()
    xtest_water_event_count = x_test["Watered_Next_Hour"].sum()

    model_coefficients = dict(zip(dataset.x.columns, model.coef_))

    return model, mae

def train_and_evaluate_custom(trial_name):
    dataset = create_new_ml_dataset(trial_name)

    split_index = int(len(dataset.x) * 0.8)
    X_train = dataset.x.iloc[:split_index].to_numpy(dtype="float")
    X_test = dataset.x.iloc[split_index:].to_numpy(dtype="float")
    Y_train = dataset.y.iloc[:split_index].to_numpy(dtype="float")
    Y_test = dataset.y.iloc[split_index:].to_numpy(dtype="float")
    
    var_scaler = FeatureScaler()
    var_scaler.fit(X_train)

    X_train_scaled = var_scaler.transform(X_train)
    X_test_scaled = var_scaler.transform(X_test)

    MLR = MultipleLinearRegression(np.zeros(X_train.shape[1]), 0.0)
    loss_history = MLR.fit(X_train_scaled, Y_train, 0.01, 1000)

    test_sample_predictions = MLR.predict(X_test_scaled)
    test_mae = np.mean(np.abs(Y_test - test_sample_predictions))

    baseline_predictions = X_test[:, 2]
    baseline_mae = np.mean(np.abs(Y_test - baseline_predictions))

    return MLR, test_mae, baseline_mae

def compare_models(trial_name):
    custom_mlr, custom_mae, baseline_mae = train_and_evaluate_custom(trial_name)
    scikit_model, scikit_mae = train_and_evaluate(trial_name)

    improvement = (baseline_mae - custom_mae)/baseline_mae * 100
    abs_difference = np.abs(scikit_mae - custom_mae)

    return {
                "Trial" : trial_name,
                "Baseline_MAE" : baseline_mae,
                "Custom_MAE": custom_mae,
                "Sklearn_MAE": scikit_mae,
                "Improvement_Percent": improvement,
                "Model_Difference": abs_difference
           }

def run_experiments():
    trials = {
        "Trial_One_Data",
        "Trial_Two_Data",
        "Trial_Three_Data",
        "Trial_Four_Data"
    }

    results = []
    for trial in trials:
        results.append(compare_models(trial))
    results_df = pd.DataFrame(results)

    results_dir = Path(__file__).resolve().parent.parent / "data" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(
        results_dir / "model_comparison.csv",
        index=False
    )

def analyze_experiments(csv):
    df = pd.read_csv(csv)
    return df.mean(numeric_only=True)

def visualize_experiments(csv, path):
    df = pd.read_csv(csv)

    x = np.arange(len(df))
    width = 0.25

    plt.bar(x - width, df["Baseline_MAE"], width=width, label="Baseline")
    plt.bar(x, df["Custom_MAE"], width=width, label="Custom MLR")
    plt.bar(x + width, df["Sklearn_MAE"], width=width, label="Scikit-learn")

    plt.xticks(x, df["Trial"])

    plt.title("Model Performance Across Simulation Trials")
    plt.xlabel("Simulation Trial")
    plt.ylabel("Mean Absolute Error")

    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()
    
results_path = Path(__file__).resolve().parent.parent / "data" / "results" / "model_comparison.csv"
results_data_path = Path(__file__).resolve().parent.parent / "figures"
results_data_path.mkdir(parents=True, exist_ok=True)

visualize_experiments(
    results_path,
    results_data_path / "model_comparison.png"
)