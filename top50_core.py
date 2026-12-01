"""Shared data preparation and analytics for the France Top 50 project.

Used by both analysis.py (report numbers/figures) and app.py (Streamlit),
so the dashboard and the research paper always agree.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DURATION_BINS = [0, 2.5, 3.5, np.inf]
DURATION_LABELS = ["Short (<2.5 min)", "Medium (2.5-3.5 min)", "Long (>3.5 min)"]
ALBUM_SIZE_BINS = [0, 1, 12, 17, np.inf]
ALBUM_SIZE_LABELS = ["Single (1 track)", "Compact (2-12)", "Standard (13-17)", "Large (18+)"]
TIER_RANGES = {"Top 10": 10, "Top 25": 25, "Top 50": 50}


def load_raw(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def prepare(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate and clean. Returns (clean_df, validation_report)."""
    df = raw.copy()
    rep: dict = {"raw_rows": len(df)}

    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")

    # 1. Exactly 50 entries per day: keep the first snapshot where a day is duplicated
    counts = df.groupby("date").size()
    rep["days_in_file"] = int(counts.size)
    rep["days_not_50"] = {str(k.date()): int(v) for k, v in counts[counts != 50].items()}
    before = len(df)
    df = df.drop_duplicates(["date", "position"], keep="first")
    rep["duplicate_rows_removed"] = before - len(df)
    full = pd.date_range(df["date"].min(), df["date"].max())
    rep["calendar_days_span"] = len(full)
    rep["missing_calendar_days"] = [str(d.date()) for d in full.difference(df["date"].unique())]
    rep["days_with_exactly_50_after_clean"] = int((df.groupby("date").size() == 50).sum())

    # 2. Unusable rows (no song name, zero duration)
    bad = df["song"].isna() | (df["duration_ms"] <= 0)
    rep["invalid_rows_removed"] = int(bad.sum())
    df = df[~bad].copy()

    # 3. Duration ms -> minutes
    df["duration_min"] = df["duration_ms"] / 60000.0

    # 4. Standardise album-type labels
    df["album_type"] = df["album_type"].astype(str).str.strip().str.lower()
    rep["album_type_labels"] = df["album_type"].value_counts().to_dict()
    df["format"] = np.where(df["album_type"] == "single", "Single", "Album")  # compilation folded into Album
    df["album_type"] = df["album_type"].str.title()

    # 5. Explicit flag
    df["is_explicit"] = df["is_explicit"].astype(bool)
    df["content"] = np.where(df["is_explicit"], "Explicit", "Clean")
    g = df.groupby(["song", "artist"])["is_explicit"].nunique()
    rep["tracks_with_inconsistent_explicit_flag"] = int((g > 1).sum())

    # 6. Popularity of 0 is an API gap (not a real score): exclude from popularity metrics only
    df["popularity_valid"] = df["popularity"].where(df["popularity"] > 0)
    rep["zero_popularity_rows"] = int((df["popularity"] == 0).sum())

    # 7. Derived attributes
    df["duration_bucket"] = pd.cut(df["duration_min"], DURATION_BINS, labels=DURATION_LABELS, right=False)
    df["album_size_bucket"] = pd.cut(df["total_tracks"], ALBUM_SIZE_BINS, labels=ALBUM_SIZE_LABELS)
    df["rank_weight"] = (51 - df["position"]) / 50.0
    df["month"] = df["date"].dt.to_period("M").astype(str)

    rep["clean_rows"] = len(df)
    rep["date_min"] = str(df["date"].min().date())
    rep["date_max"] = str(df["date"].max().date())
    rep["unique_tracks"] = int(df.groupby(["song", "artist"]).ngroups)
    return df.reset_index(drop=True), rep


def filter_df(df, start=None, end=None, tier="Top 50", content=("Explicit", "Clean"),
              album_types=None) -> pd.DataFrame:
    out = df
    if start is not None:
        out = out[out["date"] >= pd.Timestamp(start)]
    if end is not None:
        out = out[out["date"] <= pd.Timestamp(end)]
    out = out[out["position"] <= TIER_RANGES[tier]]
    out = out[out["content"].isin(list(content))]
    if album_types is not None:
        out = out[out["album_type"].isin(list(album_types))]
    return out


def weighted_share(d: pd.DataFrame, mask: pd.Series) -> float:
    w = d["rank_weight"]
    return float((w * mask).sum() / w.sum()) if len(d) else float("nan")


def kpis(d: pd.DataFrame) -> dict:
    """Six KPIs from the brief, computed on whatever slice is passed in."""
    if len(d) == 0:
        return {}
    n = len(d)
    exp = d["is_explicit"]
    sing = d["format"] == "Single"
    exp_share = exp.mean()
    out = {
        "Explicit Content Share": exp_share,
        "Clean Content Dominance Ratio": (~exp).sum() / exp.sum() if exp.sum() else float("nan"),
        "Single vs Album Track Ratio": sing.sum() / (~sing).sum() if (~sing).sum() else float("nan"),
        "Average Song Duration (min)": d["duration_min"].mean(),
    }
    alb = d[(d["format"] == "Album") & d["popularity_valid"].notna()]
    large = alb.loc[alb["total_tracks"] >= 18, "popularity_valid"]
    small = alb.loc[alb["total_tracks"] <= 12, "popularity_valid"]
    out["Album Size Impact Index"] = (large.mean() / small.mean()) if len(large) and len(small) else float("nan")
    # Content Acceptance Score: rank-weighted share / raw share x 100 (100 = rank-neutral)
    out["Content Acceptance Score (Explicit)"] = (weighted_share(d, exp) / exp_share * 100) if exp_share > 0 else float("nan")
    out["Content Acceptance Score (Single)"] = (weighted_share(d, sing) / sing.mean() * 100) if sing.mean() > 0 else float("nan")
    return out


def share_by_tier(d: pd.DataFrame, col: str) -> pd.DataFrame:
    rows = []
    for name, k in TIER_RANGES.items():
        t = d[d["position"] <= k]
        s = t[col].value_counts(normalize=True)
        for cat, v in s.items():
            rows.append({"tier": name, col: cat, "share": v})
    return pd.DataFrame(rows)


def profile_table(d: pd.DataFrame) -> pd.DataFrame:
    """Content profiles = content x format x duration bucket, with over-index vs Top 50."""
    d = d.copy()
    d["profile"] = d["content"] + " | " + d["format"] + " | " + d["duration_bucket"].astype(str).str.split(" ").str[0]
    base = d["profile"].value_counts(normalize=True)
    res = pd.DataFrame({"Top 50": base})
    for name in ("Top 10", "Top 25"):
        t = d[d["position"] <= TIER_RANGES[name]]
        res[name] = t["profile"].value_counts(normalize=True)
    res = res.fillna(0)
    res["Top 10 index"] = (res["Top 10"] / res["Top 50"] * 100).round(0)
    return res.sort_values("Top 50", ascending=False)
