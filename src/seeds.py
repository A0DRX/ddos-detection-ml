exec(open("src/improve.py", encoding="utf-8").read().split("models = {")[0])

for seed in range(5):
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1,
                                class_weight="balanced", random_state=seed)
    rf.fit(X_fit, y_fit)
    low = np.quantile(rf.predict_proba(X_val)[:, 1], 0.99)
    pred = rf.predict_proba(X_te)[:, 1] > low
    print(seed, round(float(low), 4),
          "recall:", round(recall_score(y_te, pred), 4),
          "f1:", round(f1_score(y_te, pred), 4),
          "false alarm:", round(float(pred[~y_te].mean()), 4))