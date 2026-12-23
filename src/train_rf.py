import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_parquet("data/clean.parquet")
ddos = ["DDoS", "DoS Hulk", "DoS GoldenEye",
        "DoS slowloris", "DoS Slowhttptest"]
df = df[df["Label"].isin(ddos + ["BENIGN"])]

y = df["Label"].isin(ddos).astype(int)
X = df.drop(columns=["Label", "day"])
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42)

rf = RandomForestClassifier(n_estimators=100, n_jobs=-1,
                            class_weight="balanced", random_state=42)
rf.fit(X_tr, y_tr)
pred = rf.predict(X_te)

print(classification_report(y_te, pred, digits=4))
print(confusion_matrix(y_te, pred))
imp = pd.Series(rf.feature_importances_, index=X.columns)
print(imp.sort_values(ascending=False).head(10))