# Model Registry

| Version | File Name | Training Data | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---|---|---|---|
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` | LogisticRegression | Default (untuned) | 0.7901 | 0.3429 | 2026-12-19 |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` | XGBoost_Tuned | {'subsample': 0.8, 'n_estimators': 200, 'max_depth': 3, 'learning_rate': 0.01, 'colsample_bytree': 0.8} | 0.7909 | 0.3168 | 2026-12-19 |
