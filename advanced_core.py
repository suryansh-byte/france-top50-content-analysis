"""Advanced analytics for the France Top 50 project.

Shared by analysis_advanced.py (paper numbers/figures) and app.py (dashboard).
Track-level view: one row per (song, artist).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


# ---------------------------------------------------------------- track table
def build_tracks(df: pd.DataFrame) -> pd.DataFrame:
    """One row per track with lifespan, censoring flags and content attributes."""
    d = df.sort_values(["date", "position"])
    last_day = d["date"].max()
    first_day = d["date"].min()
    g = d.groupby(["song", "artist"])
    t = g.agg(first_date=("date", "min"), last_date=("date", "max"), days_on_chart=("date", "nunique"),
              best_pos=("position", "min"), mean_pos=("position", "mean"),
              explicit=("is_explicit", "max"), fmt=("format", "first"),
              total_tracks=("total_tracks", "first"), duration_min=("duration_min", "mean"),
              mean_pop=("popularity_valid", "mean")).reset_index()
    first_rows = d.drop_duplicates(["song", "artist"], keep="first")[["song", "artist", "position", "popularity_valid"]]
    first_rows = first_rows.rename(columns={"position": "entry_pos", "popularity_valid": "entry_pop"})
    t = t.merge(first_rows, on=["song", "artist"], how="left")
    t["lifespan_days"] = (t["last_date"] - t["first_date"]).dt.days + 1
    # Left-truncated: already charting on the first day of data (true entry unknown)
    t["left_truncated"] = t["first_date"] == first_day
    # Right-censored: still charting on the last day of data (true exit unknown)
    t["censored"] = t["last_date"] == last_day
    t["event"] = (~t["censored"]).astype(int)  # 1 = observed exit
    t["single"] = (t["fmt"] == "Single").astype(int)
    t["explicit"] = t["explicit"].astype(int)
    t["reached_top10"] = (t["best_pos"] <= 10).astype(int)
    t["log_tracks"] = np.log1p(t["total_tracks"])
    return t


# ---------------------------------------------------------------- survival
def kaplan_meier(durations: np.ndarray, events: np.ndarray, horizon: int = 180) -> pd.DataFrame:
    """Kaplan-Meier survival curve (manual implementation) with Greenwood 95% CI."""
    durations = np.asarray(durations)
    events = np.asarray(events)
    times = np.arange(0, horizon + 1)
    surv, var_sum, rows = 1.0, 0.0, []
    for tm in times:
        at_risk = (durations >= tm).sum()
        d_i = ((durations == tm) & (events == 1)).sum()
        if at_risk > 0 and d_i > 0:
            surv *= 1 - d_i / at_risk
            if at_risk > d_i:
                var_sum += d_i / (at_risk * (at_risk - d_i))
        se = surv * np.sqrt(var_sum)
        rows.append((tm, surv, max(surv - 1.96 * se, 0), min(surv + 1.96 * se, 1), at_risk))
    return pd.DataFrame(rows, columns=["day", "survival", "lo", "hi", "at_risk"])


def km_median(km: pd.DataFrame) -> float:
    below = km[km["survival"] <= 0.5]
    return float(below["day"].iloc[0]) if len(below) else float("nan")


def logrank(d1, e1, d2, e2) -> tuple[float, float]:
    """Two-group log-rank test. Returns (chi-square, p-value)."""
    d1, e1, d2, e2 = map(np.asarray, (d1, e1, d2, e2))
    all_t = np.unique(np.concatenate([d1[e1 == 1], d2[e2 == 1]]))
    O1 = E1 = V = 0.0
    for tm in all_t:
        n1, n2 = (d1 >= tm).sum(), (d2 >= tm).sum()
        n = n1 + n2
        dd = ((d1 == tm) & (e1 == 1)).sum() + ((d2 == tm) & (e2 == 1)).sum()
        if n < 2:
            continue
        O1 += ((d1 == tm) & (e1 == 1)).sum()
        E1 += dd * n1 / n
        V += dd * (n1 / n) * (n2 / n) * (n - dd) / (n - 1)
    if V == 0:
        return float("nan"), float("nan")
    chi = (O1 - E1) ** 2 / V
    return float(chi), float(1 - stats.chi2.cdf(chi, 1))


def survival_groups(tracks: pd.DataFrame, by: str, horizon: int = 180) -> dict:
    """KM curves for new entrants (excluding left-truncated) split by a binary/categorical column."""
    ent = tracks[~tracks["left_truncated"]]
    out = {}
    for name, grp in ent.groupby(by):
        km = kaplan_meier(grp["lifespan_days"].values, grp["event"].values, horizon)
        out[name] = {"km": km, "n": len(grp), "median": km_median(km),
                     "mean_lifespan": float(grp["lifespan_days"].mean())}
    return out


# ---------------------------------------------------------------- trajectories
def decay_curve(df: pd.DataFrame, by: str, max_day: int = 60) -> pd.DataFrame:
    """Mean chart position by days since entry for new entrants (survivors only at each day)."""
    d = df.sort_values("date").copy()
    first = d.groupby(["song", "artist"])["date"].transform("min")
    d["age"] = (d["date"] - first).dt.days
    first_day = d["date"].min()
    d = d[(first != first_day) & (d["age"] <= max_day)]
    return d.groupby([by, "age"])["position"].agg(["mean", "size"]).reset_index()


# ---------------------------------------------------------------- artists
def artist_concentration(df: pd.DataFrame) -> dict:
    share = df["artist"].value_counts(normalize=True)
    hhi = float((share ** 2).sum() * 10000)
    cum = share.cumsum()
    top = share.head(10).rename("share").reset_index().rename(columns={"index": "artist", "artist": "artist"})
    top.columns = ["artist", "share"]
    monthly = df.groupby("month")["artist"].apply(lambda s: float((s.value_counts(normalize=True) ** 2).sum() * 10000))
    return {
        "n_artists": int(share.size),
        "hhi": hhi,
        "top1_share": float(share.iloc[0]),
        "top5_share": float(share.head(5).sum()),
        "top10_share": float(share.head(10).sum()),
        "artists_for_50pct": int((cum < 0.5).sum() + 1),
        "top_table": top,
        "share": share,
        "monthly_hhi": monthly,
    }


def within_artist_explicit(tracks: pd.DataFrame) -> dict:
    """Compare explicit vs clean tracks of the SAME artist (controls for artist popularity/genre)."""
    t = tracks[~tracks["left_truncated"]]
    both = t.groupby("artist")["explicit"].nunique()
    both = both[both == 2].index
    sub = t[t["artist"].isin(both)]
    if len(both) == 0:
        return {"n_artists": 0, "n_tracks": 0}
    piv = sub.groupby(["artist", "explicit"]).agg(life=("lifespan_days", "mean"), pos=("mean_pos", "mean"),
                                                   pop=("mean_pop", "mean"), best=("best_pos", "min")).unstack()
    res = {"n_artists": int(len(both)), "n_tracks": int(len(sub))}
    for col, label in [("life", "lifespan_days"), ("pos", "mean_position"), ("pop", "popularity"), ("best", "best_position")]:
        a, b = piv[(col, 1)], piv[(col, 0)]
        diff = (a - b).dropna()
        if len(diff) >= 5:
            try:
                p = float(stats.wilcoxon(diff).pvalue)
            except ValueError:
                p = float("nan")
        else:
            p = float("nan")
        res[label] = {"explicit_mean": float(a.mean()), "clean_mean": float(b.mean()),
                      "mean_diff": float(diff.mean()), "median_diff": float(diff.median()),
                      "wilcoxon_p": p, "n_pairs": int(len(diff))}
    return res


# ---------------------------------------------------------------- clustering
CLUSTER_FEATURES = ["duration_min", "log_tracks", "explicit", "single", "mean_pop", "mean_pos"]


def cluster_tracks(tracks: pd.DataFrame, k_range=range(3, 7)):
    X = tracks[CLUSTER_FEATURES].copy()
    X["mean_pop"] = X["mean_pop"].fillna(X["mean_pop"].median())
    Z = StandardScaler().fit_transform(X)
    scores = {}
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Z)
        scores[k] = float(silhouette_score(Z, km.labels_))
    best_k = max(scores, key=scores.get)
    km = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE).fit(Z)
    out = tracks.copy()
    out["cluster"] = km.labels_
    prof = out.groupby("cluster").agg(
        tracks=("song", "size"), share=("song", lambda s: len(s) / len(out)),
        explicit=("explicit", "mean"), single=("single", "mean"), duration=("duration_min", "mean"),
        album_tracks=("total_tracks", "median"), popularity=("mean_pop", "mean"),
        mean_pos=("mean_pos", "mean"), days=("days_on_chart", "mean"),
        top10=("reached_top10", "mean"))
    return out, prof, scores, best_k


def name_cluster(row: pd.Series) -> str:
    fmt = "Single" if row["single"] >= 0.5 else "Album track"
    cont = "explicit" if row["explicit"] >= 0.5 else "clean"
    size = "long-running" if row["days"] >= 60 else ("short-lived" if row["days"] < 20 else "mid-life")
    return f"{cont.title()} {fmt.lower()} ({size})"


# ---------------------------------------------------------------- prediction
CONTENT_FEATURES = ["explicit", "single", "log_tracks", "duration_min"]
ENTRY_FEATURES = CONTENT_FEATURES + ["entry_pop"]


def _prep(t: pd.DataFrame, feats, fill_values: dict | None = None):
    X = t[feats].copy()
    if "entry_pop" in X:
        median = X["entry_pop"].median() if fill_values is None else fill_values["entry_pop"]
        X["entry_pop"] = X["entry_pop"].fillna(median)
    return X


def train_top10_models(tracks: pd.DataFrame, test_frac: float = 0.3) -> dict:
    """Predict whether a NEW track ever reaches the Top 10, with a time-based split
    (train on earlier entrants, test on later entrants). Returns metrics and fitted models."""
    t = tracks[~tracks["left_truncated"]].sort_values("first_date").reset_index(drop=True)
    test_start = t["first_date"].quantile(1 - test_frac)
    tr = t[t["first_date"] < test_start]
    te = t[t["first_date"] >= test_start]
    y_tr, y_te = tr["reached_top10"], te["reached_top10"]
    res = {"n_train": len(tr), "n_test": len(te), "train_end": str(tr["first_date"].max().date()),
           "test_start": str(te["first_date"].min().date()),
           "base_rate_train": float(y_tr.mean()), "base_rate_test": float(y_te.mean()), "models": {}}
    for label, feats in [("Content only", CONTENT_FEATURES), ("Content + entry popularity", ENTRY_FEATURES)]:
        Xtr = _prep(tr, feats)
        fill_values = {"entry_pop": Xtr["entry_pop"].median()} if "entry_pop" in feats else None
        Xte = _prep(te, feats, fill_values)
        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(max_iter=1000).fit(sc.transform(Xtr), y_tr)
        gb = GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8,
                                        random_state=RANDOM_STATE).fit(Xtr, y_tr)
        auc_lr = roc_auc_score(y_te, lr.predict_proba(sc.transform(Xte))[:, 1])
        auc_gb = roc_auc_score(y_te, gb.predict_proba(Xte)[:, 1])
        imp = permutation_importance(gb, Xte, y_te, scoring="roc_auc", n_repeats=20, random_state=RANDOM_STATE)
        res["models"][label] = {
            "_y_test": y_te.values, "_p_gbm": gb.predict_proba(Xte)[:, 1], "_p_lr": lr.predict_proba(sc.transform(Xte))[:, 1],
            "features": feats, "auc_logistic": float(auc_lr), "auc_gbm": float(auc_gb),
            "importance": dict(sorted(zip(feats, map(float, imp.importances_mean)), key=lambda x: -x[1])),
            "coef": dict(zip(feats, map(float, lr.coef_[0]))),
        }
    return res


def bootstrap_auc(y, p, n_boot: int = 1000, seed: int = RANDOM_STATE) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return float(centre - half), float(centre + half)


def reach_rates(tracks: pd.DataFrame) -> pd.DataFrame:
    """Observed share of NEW tracks that ever reach the Top 10, by content group, with Wilson 95% CI."""
    t = tracks[~tracks["left_truncated"]].copy()
    t["Content"] = np.where(t["explicit"] == 1, "Explicit", "Clean")
    t["Format"] = np.where(t["single"] == 1, "Single", "Album")
    t["Size"] = np.where(t["total_tracks"] >= 18, "Large album (18+)", np.where(t["single"] == 1, "Single", "Other album (2-17)"))
    t["Length"] = pd.cut(t["duration_min"], [0, 2.5, 3.5, 99], right=False, labels=["Short", "Medium", "Long"]).astype(str)
    rows = []
    for col in ["Content", "Format", "Size", "Length"]:
        for name, g in t.groupby(col):
            lo, hi = wilson(int(g["reached_top10"].sum()), len(g))
            rows.append({"Attribute": col, "Group": name, "New tracks": len(g),
                         "Reached Top 10": g["reached_top10"].mean(), "CI low": lo, "CI high": hi})
    return pd.DataFrame(rows)
