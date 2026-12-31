import joblib, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.calibration import calibration_curve

df = pd.read_csv("data/bank-full.csv", sep=";")
X, y = df.drop(columns=["y", "duration"]), df.y.eq("yes").astype(int)
# same split as the notebook
_, Xte, _, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
p = joblib.load("model.joblib")["model"].predict_proba(Xte)[:, 1]
Xte.sample(300, random_state=1).to_csv("data/sample_clients.csv", index=False)

order = np.argsort(p)[::-1]
called = np.arange(1, len(p) + 1) / len(p)
found = yte.iloc[order].cumsum() / yte.sum()
plt.plot(called * 100, found * 100, label="model")
plt.plot([0, 100], [0, 100], "--", label="random calls")
plt.xlabel("% of clients called"); plt.ylabel("% of subscribers reached"); plt.title("Gains chart (test set)")
plt.legend(); plt.savefig("images/gains.png", dpi=130); plt.close()

true, guess = calibration_curve(yte, p, n_bins=10, strategy="quantile")
plt.plot(guess, true, "o-", label="model"); plt.plot([0, .7], [0, .7], "--", label="perfect")
plt.xlabel("predicted chance"); plt.ylabel("actual rate"); plt.title("Calibration (test set)")
plt.legend(); plt.savefig("images/calibration.png", dpi=130)
print(np.c_[guess, true].round(2).tolist())

# segments: same features and settings as the notebook
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import brier_score_loss
from features import add_features

cols = ["age", "balance", "pdays", "previous", "job", "marital", "education", "default", "housing", "loan"]
seg = add_features(df[cols]).drop(columns="pdays")
nums = ["age", "balance", "previous", "contacted_before"]
pipe = Pipeline([("pre", ColumnTransformer([("n", StandardScaler(), nums),
    ("c", OneHotEncoder(), [c for c in seg if c not in nums])], sparse_threshold=0)),
    ("km", KMeans(4, n_init=5, random_state=42))])
s = pipe.fit_predict(seg)
joblib.dump(pipe, "segments.joblib", compress=3)
t = df.assign(segment=s).groupby("segment").agg(clients=("age", "size"), median_age=("age", "median"),
    median_balance=("balance", "median"), earlier_contacts=("previous", "mean"),
    housing_loan=("housing", lambda v: v.eq("yes").mean()), personal_loan=("loan", lambda v: v.eq("yes").mean()),
    subscribed=("y", lambda v: v.eq("yes").mean()))
t.round(3).to_csv("data/segments.csv")
print(t.clients.tolist(), "brier", round(brier_score_loss(yte, p), 4), "base", round(brier_score_loss(yte, [y.mean()] * len(yte)), 4))
