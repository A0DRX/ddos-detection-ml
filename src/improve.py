import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

df = pd.read_parquet("data/clean.parquet")
dos = ["DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest"]
train = df[(df.day != "Friday") & df.Label.isin(dos + ["BENIGN"])]
test = df[(df.day == "Friday") & df.Label.isin(["DDoS", "BENIGN"])]

# 20% من الحركة الطبيعية في أيام التدريب لاختيار العتبة
fit_b, val_b = train_test_split(train[train.Label == "BENIGN"],
                                test_size=0.2, random_state=42)
fit = pd.concat([fit_b, train[train.Label != "BENIGN"]])

cols = ["Label", "day", "Destination Port"]
X_fit, y_fit = fit.drop(columns=cols), (fit.Label != "BENIGN").astype(int)
X_val = val_b.drop(columns=cols)
X_te, y_te = test.drop(columns=cols), (test.Label != "BENIGN").to_numpy()

models = {
    "RF": RandomForestClassifier(n_estimators=100, n_jobs=-1,
                                 class_weight="balanced", random_state=42),
    "XGB": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                         scale_pos_weight=(y_fit == 0).sum() / y_fit.sum(),
                         n_jobs=-1, random_state=42),
}

for name, m in models.items():
    m.fit(X_fit, y_fit)
    low = np.quantile(m.predict_proba(X_val)[:, 1], 0.99)
    score = m.predict_proba(X_te)[:, 1]
    for kind, t in [("default", 0.5), ("low", low)]:
        pred = score > t
        print(name, kind, "threshold:", round(float(t), 4))
        print("  recall:", round(recall_score(y_te, pred), 4),
              "precision:", round(precision_score(y_te, pred, zero_division=0), 4),
              "f1:", round(f1_score(y_te, pred), 4),
              "false alarm rate:", round(float(pred[~y_te].mean()), 4))