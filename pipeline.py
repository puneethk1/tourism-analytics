"""Clean -> join -> EDA -> features -> models -> save.  Run: python pipeline.py"""
import json, sqlite3, joblib, numpy as np, pandas as pd
from scipy.stats import chi2_contingency
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
                              HistGradientBoostingRegressor, HistGradientBoostingClassifier)
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, precision_recall_fscore_support
from recommend import scores

read = lambda n: pd.read_excel(f"data/{n}.xlsx")

# 1. Clean and join
t, u, item = read("Transaction"), read("User"), read("Item")
city, country, region, cont = read("City"), read("Country"), read("Region"), read("Continent")
u["CityId"] = u["CityId"].fillna(0).astype(int)
for d in (city, country, region, cont):
    cols = d.select_dtypes(exclude="number").columns
    d[cols] = d[cols].fillna("-").apply(lambda s: s.str.strip().replace("-", "Unknown"))
t = t.drop_duplicates("TransactionId")
t = t[t.Rating.between(1, 5) & t.VisitMonth.between(1, 12)]
modes = read("Mode").set_index("VisitModeId").VisitMode.to_dict()
df = (t.merge(u, on="UserId", how="left")
       .merge(cont, on="ContinentId", how="left")
       .merge(region[["RegionId", "Region"]], on="RegionId", how="left")
       .merge(country[["CountryId", "Country"]], on="CountryId", how="left")
       .merge(city[["CityId", "CityName"]], on="CityId", how="left")
       .merge(item, on="AttractionId", how="left")
       .merge(read("Type"), on="AttractionTypeId", how="left"))
df["CityName"] = df.CityName.fillna("Unknown")
df["VisitModeName"] = df.VisitMode.map(modes)
assert len(df) == len(t)
df.to_csv("outputs/cleaned_tourism.csv", index=False)

# 2. SQL and statistics
with sqlite3.connect(":memory:") as con:
    df.to_sql("visits", con, index=False)
    for q in open("queries.sql").read().split(";"):
        if q.strip(): print(pd.read_sql(q, con).to_string(index=False), "\n")
ct = pd.crosstab(df.Continent, df.VisitModeName)
chi, p, *_ = chi2_contingency(ct)
print("chi2", chi, "p", p, "cramers_v", np.sqrt(chi / len(df) / (min(ct.shape) - 1)))
print(ct.div(ct.sum(1), axis=0).round(2))

# 3. Features: history uses only EARLIER months (no leakage)
df = df.sort_values(["VisitYear", "VisitMonth", "TransactionId"]).reset_index(drop=True)
df["period"] = df.VisitYear * 12 + df.VisitMonth
for m in range(1, 6): df[f"m{m}"] = (df.VisitMode == m).astype(int)

def history(key, cols):
    g = df.groupby([key, "period"])[cols].sum()
    return df[[key, "period"]].join(g.groupby(level=0).cumsum() - g, on=[key, "period"])[cols]

df["n"] = 1
global_avg = df.Rating.mean()
for key, pre in (("UserId", "user"), ("AttractionId", "attr")):
    h = history(key, ["Rating", "n"])
    df[f"{pre}_n"] = h.n
    df[f"{pre}_avg"] = (h.Rating / h.n).fillna(global_avg)
h = history("UserId", [f"m{m}" for m in range(1, 6)])
for m in range(1, 6): df[f"user_share{m}"] = (h[f"m{m}"] / df.user_n).fillna(0)

BASE = ["ContinentId", "RegionId", "CountryId", "CityId", "VisitYear", "VisitMonth", "AttractionId",
        "AttractionTypeId", "AttractionCityId", "user_n", "user_avg", "attr_n", "attr_avg"]
REG = BASE + ["VisitMode"]
CLF = BASE + [f"user_share{m}" for m in range(1, 6)]
cut = int(len(df) * .8); tr, te = df.iloc[:cut], df.iloc[cut:]   # time-based split

# 4a. Regression
reg, best = {}, {}
for name, m in {"Mean baseline": DummyRegressor(),
        "Ridge": make_pipeline(StandardScaler(), Ridge()),
        "Random Forest": RandomForestRegressor(100, min_samples_leaf=50, random_state=42, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingRegressor(max_depth=4, learning_rate=.05, random_state=42)}.items():
    pred = m.fit(tr[REG], tr.Rating).predict(te[REG])
    reg[name] = dict(MSE=mean_squared_error(te.Rating, pred), R2=r2_score(te.Rating, pred)); best[name] = m
reg_name = min(reg, key=lambda k: reg[k]["MSE"])

# 4b. Classification
clf, cbest = {}, {}
for name, m in {"Majority baseline": DummyClassifier(),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Random Forest": RandomForestClassifier(100, min_samples_leaf=20, random_state=42, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingClassifier(max_depth=4, learning_rate=.05, random_state=42)}.items():
    pred = m.fit(tr[CLF], tr.VisitMode).predict(te[CLF])
    pr, rc, f1, _ = precision_recall_fscore_support(te.VisitMode, pred, average="macro", zero_division=0)
    clf[name] = dict(Accuracy=accuracy_score(te.VisitMode, pred), Precision=pr, Recall=rc, MacroF1=f1); cbest[name] = m
clf_name = max(clf, key=lambda k: clf[k]["MacroF1"])

# 5. Recommender: hide each repeat user's latest NEW attraction
first = df.drop_duplicates(["UserId", "AttractionId"])
last = first.groupby("UserId").tail(1)
last = last[last.UserId.map(first.UserId.value_counts()) > 1]
train = first.drop(last.index)
hist = train.groupby("UserId").AttractionId.apply(list).to_dict()
rec = {}
for method in ["popularity", "collaborative", "content", "hybrid"]:
    S, cache, ranks = scores(train, item), {}, []
    for uid, target in zip(last.UserId, last.AttractionId):
        key = tuple(sorted(hist[uid]))
        if key not in cache: cache[key] = list(S.rank(key, method).index[:5])
        ranks.append(1 / (cache[key].index(target) + 1) if target in cache[key] else 0)
    rec[method] = {"HitRate@5": float(np.mean(np.array(ranks) > 0)), "MAP@5": float(np.mean(ranks))}
rec_name = max(rec, key=lambda k: rec[k]["MAP@5"])

metrics = dict(regression=reg, classification=clf, recommendation=rec,
               chosen=[reg_name, clf_name, rec_name], train=len(tr), test=len(te), eval_users=len(last))
json.dump(metrics, open("outputs/metrics.json", "w"), indent=1)
print(json.dumps(metrics, indent=1))
print(pd.Series(cbest[clf_name].predict(te[CLF])).map(modes).value_counts())

stats = lambda key: df.groupby(key).Rating.agg(["count", "mean"])
joblib.dump(dict(reg=best[reg_name], clf=cbest[clf_name], REG=REG, CLF=CLF, attr=stats("AttractionId"),
                 global_avg=global_avg, modes=modes, rec=rec_name, item=item), "outputs/model.joblib", compress=3)
