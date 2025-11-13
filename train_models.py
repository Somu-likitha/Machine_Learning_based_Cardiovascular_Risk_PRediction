# train_models.py
# Trains pipelines for Cleveland and Framingham, evaluates models, saves best pipeline and metric images.

import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, auc, confusion_matrix, classification_report
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

# ------------------ Config ------------------
DATA_CLEV = "data/Heart_disease_cleveland_new.csv"
DATA_FRAM = "data/framingham.csv"
OUT_MODELS_DIR = "models"
STATIC_IMG_DIR = "static/images"   # <<<<<<<<<<<<<< changed output folder for images
RANDOM_STATE = 42
TEST_SIZE = 0.20
POLY_DEG = 2
USE_SMOTE = True
CV_FOLDS = 5

os.makedirs(OUT_MODELS_DIR, exist_ok=True)
os.makedirs(STATIC_IMG_DIR, exist_ok=True)

# ------------------ Helper plotting ------------------
def plot_roc_curve(y_true, y_proba, fname, title="ROC Curve"):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6,6))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0,1],[0,1], linestyle='--', color='gray')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(fname)
    plt.close()

def plot_confusion(y_true, y_pred, fname, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(fname)
    plt.close()

# ------------------ Train-Eval helper ------------------
def train_and_evaluate(X, y, dataset_name, feature_names=None):
    """Train multiple models on (X,y), evaluate, save best pipeline."""
    poly = PolynomialFeatures(degree=POLY_DEG, include_bias=False)
    X_poly = poly.fit_transform(X)

    if USE_SMOTE:
        sm = SMOTE(random_state=RANDOM_STATE)
        X_res, y_res = sm.fit_resample(X_poly, y)
    else:
        X_res, y_res = X_poly, y

    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=TEST_SIZE, stratify=y_res, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ------------------ Define models ------------------
    models = {
        "SVM": SVC(kernel='rbf', C=25, gamma=0.001, probability=True, random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=RANDOM_STATE, n_jobs=-1),
        "XGBoost": xgb.XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=5, eval_metric='logloss', random_state=RANDOM_STATE, use_label_encoder=False),
        "LightGBM": lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, max_depth=5, random_state=RANDOM_STATE),
        "CatBoost": CatBoostClassifier(iterations=300, learning_rate=0.03, depth=5, verbose=0, random_state=RANDOM_STATE),
        "GradBoost": GradientBoostingClassifier(n_estimators=300, learning_rate=0.03, max_depth=5, random_state=RANDOM_STATE),
        "AdaBoost": AdaBoostClassifier(n_estimators=300, learning_rate=0.05, random_state=RANDOM_STATE),
        "ANN": MLPClassifier(hidden_layer_sizes=(64, 32, 16), activation='relu', solver='adam',
                             max_iter=300, random_state=RANDOM_STATE),
    }

    estimators = [
        ('rf', models["RandomForest"]),
        ('xgb', models["XGBoost"]),
        ('lgb', models["LightGBM"]),
        ('svm', models["SVM"])
    ]
    models["Stacking"] = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=300),
        cv=3,
        n_jobs=-1
    )

    # ------------------ Train + Evaluate ------------------
    results = {}
    for name, mdl in models.items():
        t0 = time.time()
        mdl.fit(X_train_scaled, y_train)
        ttime = time.time() - t0

        y_pred = mdl.predict(X_test_scaled)
        y_proba = mdl.predict_proba(X_test_scaled)[:, 1] if hasattr(mdl, "predict_proba") else mdl.decision_function(X_test_scaled)

        acc = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)
        cv_scores = cross_val_score(
            mdl, X_train_scaled, y_train,
            cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
            scoring='accuracy', n_jobs=-1
        )

        results[name] = {
            "model": mdl,
            "accuracy": acc,
            "roc_auc": roc_auc,
            "train_time_s": round(ttime, 3),
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "y_pred": y_pred,
            "y_proba": y_proba
        }

        print(f"[{dataset_name}] {name} -> Acc:{acc:.4f}, ROC:{roc_auc:.4f}, CV:{cv_scores.mean():.4f} ± {cv_scores.std():.4f} (train {ttime:.2f}s)")

    best_name = max(results.keys(), key=lambda k: results[k]['roc_auc'])
    best_model = results[best_name]['model']
    best_metrics = results[best_name]

    print(f"\n[{dataset_name}] Best model: {best_name} (ROC AUC={best_metrics['roc_auc']:.4f}, Acc={best_metrics['accuracy']:.4f})")

    # ------------------ Save plots to static/images ------------------
    roc_fname = os.path.join(STATIC_IMG_DIR, f"{dataset_name.lower()}_roc.png")
    cm_fname = os.path.join(STATIC_IMG_DIR, f"{dataset_name.lower()}_confusion.png")
    plot_roc_curve(y_test, best_metrics['y_proba'], roc_fname, title=f"{dataset_name} ROC Curve ({best_name})")
    plot_confusion(y_test, best_metrics['y_pred'], cm_fname, title=f"{dataset_name} Confusion Matrix ({best_name})")

    # ------------------ Save model pipeline ------------------
    pipeline_obj = {
        "poly": poly,
        "scaler": scaler,
        "model": best_model,
        "features": X.columns.tolist() if feature_names is None else feature_names,
        "model_name": best_name
    }
    model_fname = os.path.join(OUT_MODELS_DIR, f"{dataset_name.lower()}_pipeline.joblib")
    joblib.dump(pipeline_obj, model_fname)
    print(f"[{dataset_name}] Pipeline saved -> {model_fname}")

    summary = {
        "dataset": dataset_name,
        "best_model_name": best_name,
        "accuracy": best_metrics['accuracy'],
        "roc_auc": best_metrics['roc_auc'],
        "cv_mean": best_metrics['cv_mean'],
        "cv_std": best_metrics['cv_std'],
        "roc_image": roc_fname,
        "confusion_image": cm_fname,
        "model_file": model_fname,
        "classification_report": classification_report(y_test, best_metrics['y_pred'], zero_division=0)
    }
    return pipeline_obj, summary


# ------------------ Load & Train ------------------
print("Loading Cleveland dataset:", DATA_CLEV)
clev_df = pd.read_csv(DATA_CLEV).replace('?', np.nan).dropna().apply(pd.to_numeric)
if 'target' not in clev_df.columns:
    raise RuntimeError("Cleveland CSV must have 'target' column")
X_c = clev_df.drop(columns=['target'])
y_c = (clev_df['target'] > 0).astype(int)
clev_pipeline, clev_summary = train_and_evaluate(X_c, y_c, "Cleveland", feature_names=X_c.columns.tolist())

print("\nLoading Framingham dataset:", DATA_FRAM)
fram_df = pd.read_csv(DATA_FRAM).replace('?', np.nan).dropna().apply(pd.to_numeric)
if 'TenYearCHD' not in fram_df.columns:
    raise RuntimeError("Framingham CSV must have 'TenYearCHD' column")
X_f = fram_df.drop(columns=['TenYearCHD'])
y_f = fram_df['TenYearCHD'].astype(int)
fram_pipeline, fram_summary = train_and_evaluate(X_f, y_f, "Framingham", feature_names=X_f.columns.tolist())

# ------------------ Save Summary ------------------
import json
summary_all = {"cleveland": clev_summary, "framingham": fram_summary}
with open(os.path.join(OUT_MODELS_DIR, "training_summary.json"), "w") as f:
    json.dump(summary_all, f, indent=2)

print("\n✅ Training finished. Summaries saved to models/training_summary.json")
print("✅ ROC and Confusion Matrix images saved in static/images/")
