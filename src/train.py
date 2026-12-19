import os
import joblib
import numpy as np
import pandas as pd
from datetime import date
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV,
    RandomizedSearchCV,
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

ORDERS_MODEL_PATH = os.path.join("data", "processed", "orders_model.csv")
MODELS_DIR = "models"
DROP_COLS = [
    "order_id",
    "customer_id",
    "order_date",
    "city",
    "membership_level",
    "distance_band",
    "refund_requested",
]


def prepare_data(df: pd.DataFrame):
    """One-hot encode segment and separate numeric features from target."""
    df_enc = pd.get_dummies(df, columns=["segment"], drop_first=False, dtype=int)
    feature_cols = [c for c in df_enc.columns if c not in DROP_COLS]
    X = df_enc[feature_cols].astype(float)
    y = df_enc["refund_requested"].astype(int)
    return X, y, feature_cols


def eval_metrics(y_true, y_pred, y_prob):
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    df = pd.read_csv(ORDERS_MODEL_PATH)
    X, y, feature_cols = prepare_data(df)

    # Task 2: 80/20 stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print("=== Task 2: Split Class Counts ===")
    print(
        f"Train: {len(y_train)} rows | Positives: {y_train.sum()} "
        f"({y_train.mean() * 100:.3f}%) | Negatives: {(y_train == 0).sum()}"
    )
    print(
        f"Test : {len(y_test)} rows | Positives: {y_test.sum()} "
        f"({y_test.mean() * 100:.3f}%) | Negatives: {(y_test == 0).sum()}"
    )

    # Task 3: Always-no-refund baseline
    no_refund_acc = accuracy_score(y_test, np.zeros_like(y_test))
    print("\n=== Task 3: Always-No-Refund Accuracy ===")
    print(f"{no_refund_acc:.4f} ({no_refund_acc * 100:.2f}%)")

    # Fit scaler strictly on training data
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Tasks 3 & 4: Untuned Baselines
    lr = LogisticRegression(random_state=42, max_iter=1000)
    rf = RandomForestClassifier(random_state=42, oob_score=True, n_estimators=200)
    xgb = XGBClassifier(random_state=42, eval_metric="logloss")

    models = {
        "LogisticRegression": (lr, X_train_sc, X_test_sc),
        "RandomForest": (rf, X_train, X_test),
        "XGBoost": (xgb, X_train, X_test),
    }

    print("\n=== Task 4: Untuned Models & 5-Fold CV ===")
    baseline_results = {}
    for name, (clf, Xtr, Xte) in models.items():
        clf.fit(Xtr, y_train)
        tr_prob = clf.predict_proba(Xtr)[:, 1]
        tr_auc = roc_auc_score(y_train, tr_prob)
        cv_scores = cross_val_score(clf, Xtr, y_train, cv=cv, scoring="roc_auc")
        te_prob = clf.predict_proba(Xte)[:, 1]
        te_pred = clf.predict(Xte)
        m = eval_metrics(y_test, te_pred, te_prob)
        baseline_results[name] = {
            **m,
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "train_auc": tr_auc,
            "gap": tr_auc - cv_scores.mean(),
        }
        print(
            f"{name:20s} | Test P={m['precision']:.4f} R={m['recall']:.4f} "
            f"F1={m['f1']:.4f} AUC={m['roc_auc']:.4f} | "
            f"CV AUC={cv_scores.mean():.4f} +/- {cv_scores.std():.4f} | "
            f"Train AUC={tr_auc:.4f} (Gap={tr_auc - cv_scores.mean():.4f})"
        )
        if name == "LogisticRegression":
            cm = confusion_matrix(y_test, te_pred)
            print("LR Test Confusion Matrix:")
            print(f"| | Pred 0 | Pred 1 |")
            print(f"|---|---|---|")
            print(f"| True 0 | {cm[0, 0]} | {cm[0, 1]} |")
            print(f"| True 1 | {cm[1, 0]} | {cm[1, 1]} |")

    # Save best untuned baseline by CV AUC as model_v1.pkl
    best_base_name = max(baseline_results, key=lambda k: baseline_results[k]["cv_mean"])
    best_base_clf = models[best_base_name][0]
    joblib.dump(
        {
            "model": best_base_clf,
            "scaler": scaler if best_base_name == "LogisticRegression" else None,
            "feature_cols": feature_cols,
        },
        os.path.join(MODELS_DIR, "model_v1.pkl"),
    )
    print(f"\nSaved best untuned baseline ({best_base_name}) to models/model_v1.pkl")

    # Task 5: Hyperparameter Tuning
    print("\n=== Task 5: Hyperparameter Tuning (Scoring: roc_auc) ===")
    rf_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [4, 6, 10],
        "min_samples_leaf": [2, 5, 10],
    }
    gs_rf = GridSearchCV(
        RandomForestClassifier(random_state=42, oob_score=True),
        rf_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    gs_rf.fit(X_train, y_train)
    rf_te_prob = gs_rf.best_estimator_.predict_proba(X_test)[:, 1]
    rf_te_pred = gs_rf.best_estimator_.predict(X_test)
    rf_te_m = eval_metrics(y_test, rf_te_pred, rf_te_prob)
    print(
        f"RF GridSearchCV combos: {len(gs_rf.cv_results_['params'])} | "
        f"Best CV AUC: {gs_rf.best_score_:.4f} | Best params: {gs_rf.best_params_}"
    )
    print(
        f"RF Tuned Test: P={rf_te_m['precision']:.4f} R={rf_te_m['recall']:.4f} "
        f"F1={rf_te_m['f1']:.4f} AUC={rf_te_m['roc_auc']:.4f}"
    )

    xgb_dist = {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0],
    }
    rs_xgb = RandomizedSearchCV(
        XGBClassifier(random_state=42, eval_metric="logloss"),
        xgb_dist,
        n_iter=15,
        cv=cv,
        scoring="roc_auc",
        random_state=42,
        n_jobs=-1,
    )
    rs_xgb.fit(X_train, y_train)
    xgb_te_prob = rs_xgb.best_estimator_.predict_proba(X_test)[:, 1]
    xgb_te_pred = rs_xgb.best_estimator_.predict(X_test)
    xgb_te_m = eval_metrics(y_test, xgb_te_pred, xgb_te_prob)
    print(
        f"XGB RandomizedSearchCV combos: {len(rs_xgb.cv_results_['params'])} | "
        f"Best CV AUC: {rs_xgb.best_score_:.4f} | Best params: {rs_xgb.best_params_}"
    )
    print(
        f"XGB Tuned Test: P={xgb_te_m['precision']:.4f} R={xgb_te_m['recall']:.4f} "
        f"F1={xgb_te_m['f1']:.4f} AUC={xgb_te_m['roc_auc']:.4f}"
    )

    # Pick champion by CV AUC
    if gs_rf.best_score_ >= rs_xgb.best_score_:
        champ_name = "RandomForest_Tuned"
        champ_clf = gs_rf.best_estimator_
        champ_prob = rf_te_prob
        champ_m = rf_te_m
        champ_params = gs_rf.best_params_
    else:
        champ_name = "XGBoost_Tuned"
        champ_clf = rs_xgb.best_estimator_
        champ_prob = xgb_te_prob
        champ_m = xgb_te_m
        champ_params = rs_xgb.best_params_

    print(f"\nChampion selected by CV AUC: {champ_name}")
    joblib.dump(
        {"model": champ_clf, "scaler": None, "feature_cols": feature_cols},
        os.path.join(MODELS_DIR, "model_v2.pkl"),
    )

    # Task 6: Cost-based threshold evaluation
    print("\n=== Task 6: Threshold Cost Analysis (FP=INR 15, FN=INR 120) ===")
    best_th, best_cost = 0.5, float("inf")
    for th in [0.2, 0.3, 0.4, 0.5]:
        preds = (champ_prob >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        cost = fp * 15 + fn * 120
        m = eval_metrics(y_test, preds, champ_prob)
        print(
            f"th={th:.1f} | TN={tn} FP={fp} FN={fn} TP={tp} | "
            f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} | "
            f"Cost=INR {cost}"
        )
        if cost < best_cost:
            best_cost, best_th = cost, th
    print(f"Cheapest RISK_THRESHOLD = {best_th} (Cost = INR {best_cost})")

    # Task 7: L1 vs L2 Logistic Regression & RF Importances
    print("\n=== Task 7: L1 vs L2 Regularization ===")
    lr_l2 = LogisticRegression(
        l1_ratio=0.0, C=0.1, solver="lbfgs", max_iter=1000, random_state=42
    ).fit(X_train_sc, y_train)
    lr_l1 = LogisticRegression(
        l1_ratio=1.0, C=0.1, solver="liblinear", max_iter=1000, random_state=42
    ).fit(X_train_sc, y_train)
    l2_zeros = int(np.sum(lr_l2.coef_[0] == 0))
    l1_zeros = int(np.sum(lr_l1.coef_[0] == 0))
    l1_dropped = [f for f, c in zip(feature_cols, lr_l1.coef_[0]) if c == 0]
    print(f"L2 zero coeffs: {l2_zeros} | L1 (liblinear) zero coeffs: {l1_zeros}")
    print(f"Features zeroed by L1: {l1_dropped}")

    print(f"\nRandom Forest OOB Score: {rf.oob_score_:.4f}")
    imp_df = (
        pd.DataFrame(
            {"feature": feature_cols, "impurity_importance": rf.feature_importances_}
        )
        .sort_values("impurity_importance", ascending=False)
        .head(10)
    )
    perm = permutation_importance(
        rf, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=42
    )
    perm_map = dict(zip(feature_cols, perm.importances_mean))
    imp_df["perm_importance_roc_auc"] = imp_df["feature"].map(perm_map)
    print(imp_df.to_string(index=False))

    # Task 8: Fairness Check (Metro vs Tier-2)
    print("\n=== Task 8: Fairness Check (Metro vs Tier-2 at RISK_THRESHOLD) ===")
    test_preds = (champ_prob >= best_th).astype(int)
    if "city_tier_Metro" in X_test.columns:
        is_metro = X_test["city_tier_Metro"] == 1
    else:
        is_metro = df.loc[X_test.index, "city_tier"] == "Metro"

    for label, mask in [("Metro", is_metro), ("Tier-2", ~is_metro)]:
        yt, yp = y_test[mask], test_preds[mask]
        dp = yp.mean()
        rec = recall_score(yt, yp, zero_division=0)
        prec = precision_score(yt, yp, zero_division=0)
        print(
            f"{label:8s} | n={len(yt)} | positives={yt.sum()} | "
            f"Pred Risky Rate (DP)={dp:.4f} | Recall={rec:.4f} | Precision={prec:.4f}"
        )

    # Task 9: Save model_registry.md
    reg_path = os.path.join(MODELS_DIR, "model_registry.md")
    with open(reg_path, "w", encoding="utf-8") as f:
        f.write("# Model Registry\n\n")
        f.write(
            "| Version | File Name | Training Data | Model Type | "
            "Key Hyperparameters | Test ROC AUC | Test F1 | Date |\n"
        )
        f.write("|---|---|---|---|---|---|---|---|\n")
        f.write(
            f"| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` | "
            f"{best_base_name} | Default (untuned) | "
            f"{baseline_results[best_base_name]['roc_auc']:.4f} | "
            f"{baseline_results[best_base_name]['f1']:.4f} | {date.today()} |\n"
        )
        f.write(
            f"| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` | "
            f"{champ_name} | {champ_params} | {champ_m['roc_auc']:.4f} | "
            f"{champ_m['f1']:.4f} | {date.today()} |\n"
        )
    print(f"\nSaved registry to {reg_path}")


if __name__ == "__main__":
    main()