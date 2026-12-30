
import pandas as pd
import mlflow
import mlflow.sklearn
import joblib
import json
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score

# Set MLflow experiment
mlflow.set_experiment("Healthcare-Provider-Quality")

# Load processed data
X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")

y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# Define model parameters
n_estimators = 100
random_state = 42

# Start MLflow run
with mlflow.start_run():

    # Create model
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state
    )

    # Train model
    model.fit(X_train, y_train)

    # Save model feature columns
    os.makedirs("data/processed", exist_ok=True)

    with open("data/processed/feature_columns.json", "w") as f:
        json.dump(X_train.columns.tolist(), f)
    print("Feature columns saved successfully!")



    # Generate predictions
    predictions = model.predict(X_test)


    # Calculate metrics
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    # Log parameters
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("random_state", random_state)

    # Log metrics
    mlflow.log_metric("MAE", mae)
    mlflow.log_metric("RMSE", rmse)
    mlflow.log_metric("R2", r2)

    # Log trained model
    mlflow.sklearn.log_model(
        sk_model=model,
        name="healthcare-provider-model",
        input_example=X_train.head(5),
        registered_model_name="HealthcareProviderQualityModel",
        skops_trusted_types=["sklearn.tree._tree.Tree"]
)
    mlflow 

    print("MLflow Training Completed!")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2 Score:", r2)

    # Save local model
    joblib.dump(model, "data/processed/model.pkl")

    print("Model saved successfully!")
