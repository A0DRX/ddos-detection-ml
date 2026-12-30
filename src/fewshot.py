exec(open("src/improve.py", encoding="utf-8").read().split("models = {")[0])

# 1000 مثال DDoS جانباً للإضافة، ولا تدخل في الاختبار أبداً
pool = test[test.Label == "DDoS"].sample(1000, random_state=42)
rest = test.drop(pool.index)
X_rest = rest.drop(columns=cols)
y_rest = (rest.Label != "BENIGN").to_numpy()

for n in [0, 10, 100, 1000]:
    for seed in range(3):
        data = pd.concat([fit, pool.sample(n, random_state=seed)])
        rf = RandomForestClassifier(n_estimators=100, n_jobs=-1,
                                    class_weight="balanced", random_state=seed)
        rf.fit(data.drop(columns=cols), data.Label != "BENIGN")
        low = np.quantile(rf.predict_proba(X_val)[:, 1], 0.99)
        score = rf.predict_proba(X_rest)[:, 1]
        for t in [0.5, low]:
            pred = score > t
            print("n:", n, "seed:", seed, "threshold:", round(float(t), 4),
                  "recall:", round(recall_score(y_rest, pred), 4),
                  "f1:", round(f1_score(y_rest, pred), 4),
                  "false alarm:", round(float(pred[~y_rest].mean()), 4))