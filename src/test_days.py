import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_parquet("data/clean.parquet")
dos = ["DoS Hulk", "DoS GoldenEye",
       "DoS slowloris", "DoS Slowhttptest"]

train = df[(df.day != "Friday") & df.Label.isin(dos + ["BENIGN"])]
test = df[(df.day == "Friday") & df.Label.isin(["DDoS", "BENIGN"])]

for drop in [[], ["Destination Port"]]:
    cols = ["Label", "day"] + drop
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1,
                                class_weight="balanced", random_state=42)
    rf.fit(train.drop(columns=cols), train.Label != "BENIGN")
    pred = rf.predict(test.drop(columns=cols))
    y = test.Label != "BENIGN"
    print("dropped:", drop)
    print(classification_report(y, pred, digits=4))
    print(confusion_matrix(y, pred))