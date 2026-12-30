exec(open("src/improve.py", encoding="utf-8").read().split("models = {")[0])
from sklearn.ensemble import IsolationForest

X_norm = fit_b.drop(columns=cols)

for seed in range(5):
    iso = IsolationForest(n_estimators=200, n_jobs=-1, random_state=seed)
    iso.fit(X_norm)
    t = np.quantile(-iso.score_samples(X_val), 0.99)
    pred = -iso.score_samples(X_te) > t
    print(seed,
          "recall:", round(recall_score(y_te, pred), 4),
          "precision:", round(precision_score(y_te, pred, zero_division=0), 4),
          "f1:", round(f1_score(y_te, pred), 4),
          "false alarm:", round(float(pred[~y_te].mean()), 4))