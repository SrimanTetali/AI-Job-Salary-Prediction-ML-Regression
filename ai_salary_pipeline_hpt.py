"""
AI Job Salary Prediction - Regression Pipeline with Hyperparameter Tuning
=========================================================================
Same flow as iris_pipeline_hpt.py, but for the regression problem
(target = salary_usd):

    Load -> Clean -> Feature engineering -> Train/Test split
         -> Optuna tuning (5-fold CV, MLflow tracking) for 9 regressors
         -> Final fit -> Test evaluation -> Model comparison -> Save best model

Models: Linear, Ridge, Lasso, ElasticNet, DecisionTree, RandomForest,
        GradientBoosting, KNN, SVR

pip install optuna optuna-integration[mlflow] mlflow scikit-learn pandas numpy matplotlib joblib cloudpickle

Run:
    python ai_salary_pipeline_hpt.py --data ai_job_dataset.csv
    python ai_salary_pipeline_hpt.py --data ai_job_dataset.csv --trials 5   # quick test
"""

import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"  # or 1

import argparse
import time
import warnings

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")  # no GUI needed, plots are saved to files
import matplotlib.pyplot as plt

import mlflow
import mlflow.sklearn
import optuna
# pip install optuna-integration[mlflow]
try:
    from optuna_integration.mlflow import MLflowCallback
except ImportError:  # older optuna versions
    from optuna.integration.mlflow import MLflowCallback

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder
)
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--data", default="ai_job_dataset.csv", help="path to the CSV")
parser.add_argument("--trials", type=int, default=None,
                    help="override number of Optuna trials for every model")
args = parser.parse_args()

DATA_PATH = args.data
SEED = 42
TEST_SIZE = 0.20
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================================================
# 1. Load Dataset
# ==========================================================================
df = pd.read_csv(DATA_PATH)
print("Raw shape:", df.shape)

# ==========================================================================
# 2. Data Cleaning  (same steps as Sprint 1 of the notebook)
# ==========================================================================
df = df.drop_duplicates()

df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Dates -> useful numbers
df["posting_date"] = pd.to_datetime(df["posting_date"])
df["application_deadline"] = pd.to_datetime(df["application_deadline"])
df["posting_month"] = df["posting_date"].dt.month
df["days_to_deadline"] = (df["application_deadline"] - df["posting_date"]).dt.days

# Short codes -> readable names
df["experience_level"] = df["experience_level"].map(
    {"EN": "Entry", "MI": "Mid", "SE": "Senior", "EX": "Executive"})
df["company_size"] = df["company_size"].map(
    {"S": "Small", "M": "Medium", "L": "Large"})
df["employment_type"] = df["employment_type"].map(
    {"FT": "Full-time", "PT": "Part-time", "CT": "Contract", "FL": "Freelance"})

# Skills text -> one 0/1 column per skill
all_skills = sorted({s for row in df["required_skills"] for s in row.split(", ")})
skill_cols = []
for skill in all_skills:
    col = "skill_" + skill.lower().replace(" ", "_")
    df[col] = df["required_skills"].apply(lambda x: int(skill in x.split(", ")))
    skill_cols.append(col)

# Drop columns that are not useful for prediction
df = df.drop(columns=["job_id", "salary_currency", "posting_date",
                      "application_deadline", "required_skills"])

# Outliers in salary_usd are real (Executive roles) and the target, so they are kept.

# ==========================================================================
# 3. Feature Engineering (Sprint 3 of the notebook)
#    These are row-wise calculations, so doing them before the split
#    does not leak information.
# ==========================================================================
df["total_skills"] = df[skill_cols].sum(axis=1)
df["experience_squared"] = df["years_experience"] ** 2
df["skills_per_experience"] = df["total_skills"] / (df["years_experience"] + 1)

print("Model data shape:", df.shape)

# ==========================================================================
# 4. Segregate Features and Target, Train / Test Split
# ==========================================================================
X = df.drop(columns="salary_usd")
y = df["salary_usd"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SEED
)
print("Train:", X_train.shape, " Test:", X_test.shape)

# ==========================================================================
# 5. Column groups + preprocessing
#    The preprocessor lives INSIDE the pipeline, so it is re-fitted on each
#    CV training fold only (no data leakage).
# ==========================================================================
ordinal_cols = ["experience_level", "education_required", "company_size"]
cat_cols = ["job_title", "employment_type", "company_location",
            "employee_residence", "industry", "company_name"]
num_cols = ["remote_ratio", "years_experience", "job_description_length",
            "benefits_score", "posting_month", "days_to_deadline",
            "total_skills", "experience_squared", "skills_per_experience"]


def build_preprocessor(scaler_type):
    """ColumnTransformer; the numeric scaler is a tunable hyperparameter."""
    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", scaler),
    ])
    ord_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(categories=[
            ["Entry", "Mid", "Senior", "Executive"],
            ["Associate", "Bachelor", "Master", "PhD"],
            ["Small", "Medium", "Large"],
        ])),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("ordinal", ord_pipe, ordinal_cols),
        ("cat", cat_pipe, cat_cols),
        ("skills", "passthrough", skill_cols),
    ])


def build_pipeline(model, scaler_type):
    return Pipeline([
        ("Preprocessor", build_preprocessor(scaler_type)),
        ("Model", model),
    ])


# ==========================================================================
# 6. Model definitions
#    For every model:
#       <model>_search_space(trial) -> dict of hyperparameters (Optuna search space)
#       <model>_estimator(params)   -> unfitted model built from that dict
#    The same <model>_estimator is used while tuning and for the final fit,
#    so the final model is guaranteed to use exactly the best parameters.
# ==========================================================================

# ---- 1. Linear Regression (no real hyperparameters; tune intercept + scaler)
def linear_search_space(trial):
    return {"fit_intercept": trial.suggest_categorical("fit_intercept", [True, False])}

def linear_estimator(p):
    return LinearRegression(fit_intercept=p["fit_intercept"])


# ---- 2. Ridge
def ridge_search_space(trial):
    return {
        "alpha": trial.suggest_float("alpha", 1e-2, 1e4, log=True),
        "solver": trial.suggest_categorical("solver", ["auto", "svd", "cholesky", "lsqr"]),
    }

def ridge_estimator(p):
    return Ridge(alpha=p["alpha"], solver=p["solver"], random_state=SEED)


# ---- 3. Lasso
def lasso_search_space(trial):
    return {
        "alpha": trial.suggest_float("alpha", 1e-2, 1e3, log=True),
        "selection": trial.suggest_categorical("selection", ["cyclic", "random"]),
    }

def lasso_estimator(p):
    return Lasso(alpha=p["alpha"], selection=p["selection"],
                 max_iter=20000, random_state=SEED)


# ---- 4. ElasticNet
def elasticnet_search_space(trial):
    return {
        "alpha": trial.suggest_float("alpha", 1e-2, 1e3, log=True),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.05, 0.95),
    }

def elasticnet_estimator(p):
    return ElasticNet(alpha=p["alpha"], l1_ratio=p["l1_ratio"],
                      max_iter=20000, random_state=SEED)


# ---- 5. Decision Tree
def decision_tree_search_space(trial):
    return {
        "criterion": trial.suggest_categorical("criterion", ["squared_error", "friedman_mse"]),
        "max_depth": trial.suggest_int("max_depth", 3, 30),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 30),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30),
        "max_features": trial.suggest_categorical("max_features", [None, "sqrt", "log2"]),
    }

def decision_tree_estimator(p):
    return DecisionTreeRegressor(
        criterion=p["criterion"], max_depth=p["max_depth"],
        min_samples_split=p["min_samples_split"],
        min_samples_leaf=p["min_samples_leaf"],
        max_features=p["max_features"], random_state=SEED)


# ---- 6. Random Forest
def random_forest_search_space(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
        "max_depth": trial.suggest_int("max_depth", 5, 30),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_float("max_features", 0.2, 1.0),
        "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
    }

def random_forest_estimator(p):
    return RandomForestRegressor(
        n_estimators=p["n_estimators"], max_depth=p["max_depth"],
        min_samples_split=p["min_samples_split"],
        min_samples_leaf=p["min_samples_leaf"],
        max_features=p["max_features"], bootstrap=p["bootstrap"],
        random_state=SEED, n_jobs=-1)


# ---- 7. Gradient Boosting
def gradient_boosting_search_space(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        "loss": trial.suggest_categorical("loss", ["squared_error", "huber"]),
    }

def gradient_boosting_estimator(p):
    return GradientBoostingRegressor(
        n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
        max_depth=p["max_depth"], min_samples_split=p["min_samples_split"],
        min_samples_leaf=p["min_samples_leaf"], subsample=p["subsample"],
        max_features=p["max_features"], loss=p["loss"], random_state=SEED)


# ---- 8. KNN
def knn_search_space(trial):
    return {
        "n_neighbors": trial.suggest_int("n_neighbors", 3, 31, step=2),
        "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        "p": trial.suggest_int("p", 1, 2),   # 1 = Manhattan, 2 = Euclidean
    }

def knn_estimator(p):
    return KNeighborsRegressor(n_neighbors=p["n_neighbors"],
                               weights=p["weights"], p=p["p"], n_jobs=-1)


# ---- 9. SVR
# SVR is very sensitive to the scale of the target (salary is ~30k-400k), so the
# target is standardized inside the model with TransformedTargetRegressor.
# Predictions are automatically converted back to USD.
def svr_search_space(trial):
    kernel = trial.suggest_categorical("kernel", ["linear", "rbf", "poly"])
    p = {
        "kernel": kernel,
        "C": trial.suggest_float("C", 1e-1, 1e2, log=True),
        "epsilon": trial.suggest_float("epsilon", 1e-2, 0.5, log=True),
    }
    if kernel in ("rbf", "poly"):
        p["gamma"] = trial.suggest_float("gamma", 1e-4, 1e-1, log=True)
    if kernel == "poly":
        p["degree"] = trial.suggest_int("degree", 2, 3)
    return p

def svr_estimator(p):
    svr = SVR(kernel=p["kernel"], C=p["C"], epsilon=p["epsilon"],
              gamma=p.get("gamma", "scale"), degree=p.get("degree", 3),
              cache_size=1000)
    return TransformedTargetRegressor(regressor=svr, transformer=StandardScaler())


# name -> (search_space_fn, estimator_fn, n_trials, cv_folds)
# SVR is O(n^2) in the number of samples, so it gets fewer trials / folds.
MODEL_REGISTRY = {
    "LinearRegression":  (linear_search_space,            linear_estimator,            6,  5),
    "Ridge":             (ridge_search_space,             ridge_estimator,             20, 5),
    "Lasso":             (lasso_search_space,             lasso_estimator,             20, 5),
    "ElasticNet":        (elasticnet_search_space,        elasticnet_estimator,        20, 5),
    "DecisionTree":      (decision_tree_search_space,     decision_tree_estimator,     20, 5),
    "RandomForest":      (random_forest_search_space,     random_forest_estimator,     20, 5),
    "GradientBoosting":  (gradient_boosting_search_space, gradient_boosting_estimator, 20, 5),
    "KNN":               (knn_search_space,               knn_estimator,               20, 5),
    "SVR":               (svr_search_space,               svr_estimator,               10, 3),
}


# ==========================================================================
# 7. Optuna objective (generic: one objective works for every model)
#    Optuna MINIMIZES the cross-validated RMSE (in USD).
# ==========================================================================
def make_objective(search_space_fn, estimator_fn, cv_folds):
    def objective(trial):
        scaler_type = trial.suggest_categorical("scaler_type", ["standard", "minmax"])
        params = search_space_fn(trial)
        pipe = build_pipeline(estimator_fn(params), scaler_type)
        kf = KFold(n_splits=cv_folds, shuffle=True, random_state=SEED)
        scores = cross_val_score(pipe, X_train, y_train, cv=kf,
                                 scoring="neg_root_mean_squared_error")
        return -scores.mean()
    return objective


def regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2_score(y_true, y_pred),
    }


def fit_status(train_r2, test_r2):
    """Same rule as the notebook's check_model_fit()."""
    if train_r2 < 0.60 and test_r2 < 0.60:
        return "Possible Underfitting"
    if (train_r2 - test_r2) > 0.15:
        return "Possible Overfitting"
    return "Reasonable Generalization"


# ==========================================================================
# 8. Tune, train and evaluate every model
# ==========================================================================
mlflow.set_experiment("AI_SALARY_PL_RUNS")

model_dict = {name: i for i, name in enumerate(MODEL_REGISTRY)}
scaler_dict = {"standard": 0, "minmax": 1}

results = {}
fitted_pipelines = {}

for model_name, (search_space_fn, estimator_fn, n_trials, cv_folds) in MODEL_REGISTRY.items():
    if args.trials is not None:
        n_trials = args.trials
    print(f"\n--- Optimizing {model_name} ({n_trials} trials, {cv_folds}-fold CV) ---")

    # Parent run for this model; every Optuna trial is logged as a nested child run
    with mlflow.start_run(run_name=model_name):

        mlflow_cb = MLflowCallback(
            tracking_uri=None,              # Auto-detect (str/None)
            metric_name="cv_rmse",          # Primary metric (str)
            mlflow_kwargs={"nested": True}  # Child runs under parent
        )

        study = optuna.create_study(
            direction="minimize",           # we minimize RMSE
            sampler=optuna.samplers.TPESampler(seed=SEED),
        )

        # ---- Hyperparameter tuning
        start_tune = time.time()
        study.optimize(
            make_objective(search_space_fn, estimator_fn, cv_folds),
            n_trials=n_trials,
            callbacks=[mlflow_cb],
        )
        tune_time = time.time() - start_tune

        best_params = dict(study.best_params)
        best_scaler = best_params.pop("scaler_type")
        print(f"Best CV RMSE for {model_name}: {study.best_value:,.2f}")
        print(f"Best params: {study.best_params}")

        # ---- Train the final model with the best parameters (on full train set)
        pipeline = build_pipeline(estimator_fn(best_params), best_scaler)
        start_fit = time.time()
        pipeline.fit(X_train, y_train)
        fit_time = time.time() - start_fit

        # ---- Evaluate on train and test data
        y_train_pred = pipeline.predict(X_train)
        start_test = time.time()
        y_test_pred = pipeline.predict(X_test)
        test_time = time.time() - start_test

        train_m = regression_metrics(y_train, y_train_pred)
        test_m = regression_metrics(y_test, y_test_pred)

        print(f"{model_name} Train: MAE={train_m['mae']:,.0f} RMSE={train_m['rmse']:,.0f} R2={train_m['r2']:.4f}")
        print(f"{model_name} Test : MAE={test_m['mae']:,.0f} RMSE={test_m['rmse']:,.0f} R2={test_m['r2']:.4f}")
        print(f"{model_name} Tune Time: {tune_time:.2f}s, Fit Time: {fit_time:.2f}s, Test Time: {test_time:.3f}s")

        # ---- Save model manually to track model size
        model_path = f"{model_name}_final_model.pkl"
        joblib.dump(pipeline, model_path)
        model_size = os.path.getsize(model_path)
        os.remove(model_path)

        # ---- Log everything to MLflow (parent run)
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_param("best_scaler_type", best_scaler)
        mlflow.log_metric("model_id", model_dict[model_name])
        mlflow.log_metric("Scaler_id", scaler_dict[best_scaler])
        mlflow.log_metric("cv_rmse", study.best_value)
        for split, m in (("train", train_m), ("test", test_m)):
            mlflow.log_metric(f"{split}_mae", m["mae"])
            mlflow.log_metric(f"{split}_rmse", m["rmse"])
            mlflow.log_metric(f"{split}_r2", m["r2"])
        mlflow.log_metric("tune_time", tune_time)
        mlflow.log_metric("train_time", fit_time)
        mlflow.log_metric("test_time", test_time)
        mlflow.log_metric("model_size", model_size)
        try:
            mlflow.sklearn.log_model(
                pipeline, name=f"{model_name}_salary_model",
                serialization_format="cloudpickle")
        except TypeError:  # MLflow 2.x uses artifact_path instead of name
            mlflow.sklearn.log_model(
                pipeline, artifact_path=f"{model_name}_salary_model",
                serialization_format="cloudpickle")

    results[model_name] = {
        "best_params": {"scaler_type": best_scaler, **best_params},
        "best_cv_rmse": study.best_value,
        "train_mae": train_m["mae"], "test_mae": test_m["mae"],
        "train_rmse": train_m["rmse"], "test_rmse": test_m["rmse"],
        "train_r2": train_m["r2"], "test_r2": test_m["r2"],
        "tune_time": tune_time, "fit_time": fit_time, "test_time": test_time,
        "model_size_bytes": model_size,
        "fit_status": fit_status(train_m["r2"], test_m["r2"]),
    }
    fitted_pipelines[model_name] = pipeline

# ==========================================================================
# 9. Summary and best model
# ==========================================================================
summary = (
    pd.DataFrame(results).T
    .drop(columns="best_params")
    .astype({c: float for c in [
        "best_cv_rmse", "train_mae", "test_mae", "train_rmse", "test_rmse",
        "train_r2", "test_r2", "tune_time", "fit_time", "test_time",
        "model_size_bytes"]})
)
summary["r2_gap"] = summary["train_r2"] - summary["test_r2"]
summary = summary.sort_values("best_cv_rmse")

print("\n--- Summary (sorted by CV RMSE) ---")
for name, r in summary.iterrows():
    print(f"{name:17s}: CV RMSE={r.best_cv_rmse:>9,.0f}, Train R2={r.train_r2:.4f}, "
          f"Test R2={r.test_r2:.4f}, Test MAE={r.test_mae:>8,.0f}, "
          f"Test RMSE={r.test_rmse:>8,.0f}, Fit={r.fit_time:.2f}s, "
          f"Size={int(r.model_size_bytes):,} bytes, [{r.fit_status}]")

# The best model is chosen with CV RMSE (not the test set), so the test set stays
# a truly unseen estimate of final performance.
best_model_name = summary.index[0]
best_pipeline = fitted_pipelines[best_model_name]
b = summary.loc[best_model_name]

print(f"\nBEST MODEL (lowest CV RMSE): {best_model_name}")
print(f"  Params   : {results[best_model_name]['best_params']}")
print(f"  Test MAE : ${b.test_mae:,.2f}")
print(f"  Test RMSE: ${b.test_rmse:,.2f}")
print(f"  Test R2  : {b.test_r2:.4f}")
print(f"  Lowest Test RMSE overall: {summary['test_rmse'].idxmin()}")

# ---- Save results + best model
summary.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"))
pd.DataFrame({k: {**v["best_params"]} for k, v in results.items()}).T.to_csv(
    os.path.join(OUTPUT_DIR, "best_params.csv"))
joblib.dump(best_pipeline, os.path.join(OUTPUT_DIR, "best_salary_model.joblib"))
print(f"\nSaved best pipeline (preprocessing + model) to {OUTPUT_DIR}/best_salary_model.joblib")

# ---- Plots
fig, ax = plt.subplots(figsize=(11, 5))
summary[["train_r2", "test_r2"]].plot(kind="bar", ax=ax)
ax.set_title("Training vs Testing R2")
ax.set_ylabel("R2")
ax.grid(axis="y", alpha=0.3)
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "train_vs_test_r2.png"), dpi=120)
plt.close()

pred_best = best_pipeline.predict(X_test)
lo, hi = min(y_test.min(), pred_best.min()), max(y_test.max(), pred_best.max())
plt.figure(figsize=(7, 6))
plt.scatter(y_test, pred_best, alpha=0.4, s=10)
plt.plot([lo, hi], [lo, hi], "--", color="red")
plt.title(f"Actual vs Predicted Salary - {best_model_name}")
plt.xlabel("Actual Salary (USD)")
plt.ylabel("Predicted Salary (USD)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "actual_vs_predicted.png"), dpi=120)
plt.close()
print(f"Saved plots and CSVs to {OUTPUT_DIR}/")

# ---- Example: predict with the saved model (raw feature columns are enough,
#      because the preprocessing is part of the pipeline)
loaded = joblib.load(os.path.join(OUTPUT_DIR, "best_salary_model.joblib"))
sample = X_test.head(3)
print("\nExample predictions (USD):", np.round(loaded.predict(sample)).astype(int).tolist())
print("Actual salaries         (USD):", y_test.head(3).tolist())
