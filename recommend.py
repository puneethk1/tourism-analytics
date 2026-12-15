"""Popularity, item-item collaborative, content-based and hybrid ranking."""
import numpy as np, pandas as pd

class scores:
    def __init__(self, visits, item):
        ids = item.AttractionId
        m = pd.crosstab(visits.UserId, visits.AttractionId).reindex(columns=ids, fill_value=0).clip(upper=1).values.astype(float)
        co = m.T @ m
        norm = np.sqrt(np.diag(co)); norm[norm == 0] = 1
        sim = co / np.outer(norm, norm); np.fill_diagonal(sim, 0)
        self.cf = pd.DataFrame(sim, ids.values, ids.values)
        x = pd.get_dummies(item[["AttractionTypeId", "AttractionCityId"]].astype(str)).values.astype(float)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        self.cb = pd.DataFrame(x @ x.T, ids.values, ids.values)
        self.pop = pd.Series(m.sum(0) / m.sum(), ids.values)

    def rank(self, seen, method="hybrid"):
        seen = list(seen)
        scale = lambda s: s / s.max() if s.max() > 0 else s
        pop = scale(self.pop)
        if method == "popularity" or not seen:
            s = pop
        else:
            cf, cb = scale(self.cf[seen].sum(1)), scale(self.cb[seen].sum(1))
            s = {"collaborative": cf, "content": cb, "hybrid": .5*cf + .2*cb + .3*pop}[method] + 1e-6*pop
        return s.drop(seen).sort_values(ascending=False)
