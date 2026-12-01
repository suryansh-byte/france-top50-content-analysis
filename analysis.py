"""Run the full EDA, save cleaned data, figures and results.json.

Usage:  python analysis.py  [path/to/Atlantic_France.csv]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from top50_core import TIER_RANGES, kpis, load_raw, prepare, profile_table, share_by_tier

SRC = sys.argv[1] if len(sys.argv) > 1 else "Atlantic_France.csv"
OUT = Path("outputs")
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

EXP, CLEAN = "#C8553D", "#2E6F95"
SINGLE, ALBUM = "#E0A030", "#5B4B8A"
GREY = "#6B6B6B"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "figure.dpi": 150, "savefig.bbox": "tight"})

raw = load_raw(SRC)
df, rep = prepare(raw)
df.drop(columns=["album_cover_url"]).to_csv(OUT / "cleaned_data.csv", index=False)
R = {"validation": rep}

# ---------------- KPIs ----------------
R["kpis_all"] = kpis(df)
R["kpis_by_tier"] = {t: kpis(df[df.position <= k]) for t, k in TIER_RANGES.items()}

# ---------------- Explicit ----------------
exp_pop = df[df.is_explicit].popularity_valid.dropna()
cln_pop = df[~df.is_explicit].popularity_valid.dropna()
mw = stats.mannwhitneyu(exp_pop, cln_pop)
pos_mw = stats.mannwhitneyu(df[df.is_explicit].position, df[~df.is_explicit].position)
chi = stats.chi2_contingency(pd.crosstab(df.position <= 10, df.is_explicit))
by_content = df.groupby("content").agg(rows=("position", "size"), mean_pop=("popularity_valid", "mean"),
                                       median_pop=("popularity_valid", "median"),
                                       mean_pos=("position", "mean"), mean_dur=("duration_min", "mean"))
R["explicit"] = {
    "by_content": by_content.round(3).to_dict("index"),
    "share_by_tier": {t: float(df[df.position <= k].is_explicit.mean()) for t, k in TIER_RANGES.items()},
    "mannwhitney_pop_p": float(mw.pvalue), "mannwhitney_pos_p": float(pos_mw.pvalue),
    "chi2_top10_vs_rest_p": float(chi[1]),
    "monthly_share": df.groupby("month").is_explicit.mean().round(3).to_dict(),
    "share_rank_1_10": float(df[df.position <= 10].is_explicit.mean()),
    "share_rank_41_50": float(df[df.position > 40].is_explicit.mean()),
}
# robustness: unique tracks, and excluding the most frequent artist
u = df.groupby(["song", "artist"]).agg(exp=("is_explicit", "max"), fmt=("format", "first"),
                                      days=("date", "size"), best=("position", "min"),
                                      pop=("popularity_valid", "mean")).reset_index()
top_artist = df.artist.value_counts().index[0]
R["robustness"] = {
    "unique_tracks": int(len(u)),
    "unique_explicit_share": float(u.exp.mean()),
    "unique_single_share": float((u.fmt == "Single").mean()),
    "top_artist": top_artist,
    "top_artist_row_share": float((df.artist == top_artist).mean()),
    "explicit_share_excl_top_artist": float(df[df.artist != top_artist].is_explicit.mean()),
    "mean_days_on_chart_explicit": float(u[u.exp].days.mean()),
    "mean_days_on_chart_clean": float(u[~u.exp].days.mean()),
    "median_days_explicit": float(u[u.exp].days.median()),
    "median_days_clean": float(u[~u.exp].days.median()),
    "mean_days_single": float(u[u.fmt == "Single"].days.mean()),
    "mean_days_album": float(u[u.fmt == "Album"].days.mean()),
    "median_days_single": float(u[u.fmt == "Single"].days.median()),
    "median_days_album": float(u[u.fmt == "Album"].days.median()),
    "top_artists": df.artist.value_counts().head(8).to_dict(),
}

# ---------------- Format ----------------
fmt = df.groupby("format").agg(rows=("position", "size"), mean_pop=("popularity_valid", "mean"),
                               mean_pos=("position", "mean"))
R["format"] = {
    "by_format": fmt.round(3).to_dict("index"),
    "by_album_type_rows": df.album_type.value_counts().to_dict(),
    "single_share_by_tier": {t: float((df[df.position <= k].format == "Single").mean()) for t, k in TIER_RANGES.items()},
    "mannwhitney_pop_p": float(stats.mannwhitneyu(df[df.format == "Single"].popularity_valid.dropna(),
                                                  df[df.format == "Album"].popularity_valid.dropna()).pvalue),
    "format_by_content": pd.crosstab(df.format, df.content, normalize="index").round(3).to_dict("index"),
    "monthly_single_share": df.groupby("month").format.apply(lambda s: (s == "Single").mean()).round(3).to_dict(),
}

# ---------------- Album structure ----------------
alb = df[df.format == "Album"].dropna(subset=["popularity_valid"])
sz = df.groupby("album_size_bucket", observed=True).agg(rows=("position", "size"), mean_pop=("popularity_valid", "mean"),
                                                        mean_pos=("position", "mean"))
R["album_structure"] = {
    "by_bucket": sz.round(3).to_dict("index"),
    "album_tracks_median": float(df[df.format == "Album"].total_tracks.median()),
    "album_tracks_mean": float(df[df.format == "Album"].total_tracks.mean()),
    "spearman_size_pop": float(stats.spearmanr(alb.total_tracks, alb.popularity_valid)[0]),
    "spearman_size_pos": float(stats.spearmanr(alb.total_tracks, alb.position)[0]),
}
# Album concentration: how many tracks of each album chart on a given day
ab = df.groupby(["date", "album_cover_url"]).size().rename("n").reset_index()
ab = ab[ab.album_cover_url.map(df.groupby("album_cover_url").format.first()) == "Album"]
R["album_structure"]["avg_charting_tracks_per_album_per_day"] = float(ab.n.mean())
R["album_structure"]["share_album_days_with_3plus_tracks"] = float((ab.n >= 3).mean())

# ---------------- Duration ----------------
dd = df.dropna(subset=["popularity_valid"])
db = df.groupby("duration_bucket", observed=True).agg(rows=("position", "size"), mean_pop=("popularity_valid", "mean"),
                                                      mean_pos=("position", "mean"))
R["duration"] = {
    "mean_min": float(df.duration_min.mean()), "median_min": float(df.duration_min.median()),
    "p10": float(df.duration_min.quantile(.1)), "p90": float(df.duration_min.quantile(.9)),
    "by_bucket": db.round(3).to_dict("index"),
    "bucket_share": df.duration_bucket.value_counts(normalize=True).round(3).to_dict(),
    "spearman_dur_pos": float(stats.spearmanr(df.duration_min, df.position)[0]),
    "spearman_dur_pos_p": float(stats.spearmanr(df.duration_min, df.position)[1]),
    "spearman_dur_pop": float(stats.spearmanr(dd.duration_min, dd.popularity_valid)[0]),
    "mean_min_by_tier": {t: float(df[df.position <= k].duration_min.mean()) for t, k in TIER_RANGES.items()},
    "mean_min_explicit": float(df[df.is_explicit].duration_min.mean()),
    "mean_min_clean": float(df[~df.is_explicit].duration_min.mean()),
    "mean_min_single": float(df[df.format == "Single"].duration_min.mean()),
    "mean_min_album": float(df[df.format == "Album"].duration_min.mean()),
}

# ---------------- Profiles ----------------
pt = profile_table(df)
R["profiles"] = pt.round(3).head(10).to_dict("index")
R["profile_attribute_density"] = {
    t: {
        "explicit": float(df[df.position <= k].is_explicit.mean()),
        "single": float((df[df.position <= k].format == "Single").mean()),
    } for t, k in TIER_RANGES.items()
}
for t, k in TIER_RANGES.items():
    s = df[df.position <= k]
    R["profile_attribute_density"][t]["long_track"] = float(s.duration_bucket.astype(str).str.startswith("Long").mean())
    R["profile_attribute_density"][t]["short_track"] = float(s.duration_bucket.astype(str).str.startswith("Short").mean())
    R["profile_attribute_density"][t]["large_album_18plus"] = float((s.total_tracks >= 18).mean())

json.dump(R, open(OUT / "results.json", "w"), indent=1, default=lambda o: None if o != o else float(o))

# =============== FIGURES ===============
def save(name):
    plt.savefig(FIG / name)
    plt.close()

# 1 Explicit vs clean: overall, by rank, popularity
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
vals = [df.is_explicit.mean(), 1 - df.is_explicit.mean()]
ax[0].pie(vals, labels=["Explicit", "Clean"], colors=[EXP, CLEAN], autopct="%1.1f%%", startangle=90,
          wedgeprops=dict(width=0.45, edgecolor="white"), textprops={"color": "black"})
ax[0].set_title("Share of chart entries")
rk = df.groupby("position").is_explicit.mean()
ax[1].bar(rk.index, rk.values * 100, color=EXP, width=0.8)
ax[1].axhline(df.is_explicit.mean() * 100, color=GREY, ls="--", lw=1)
ax[1].set(xlabel="Playlist rank", ylabel="% explicit", title="Explicit share by rank", ylim=(0, 100))
bp = ax[2].boxplot([cln_pop, exp_pop], tick_labels=["Clean", "Explicit"], patch_artist=True, showfliers=False,
                   medianprops=dict(color="black"))
for p, c in zip(bp["boxes"], [CLEAN, EXP]):
    p.set_facecolor(c); p.set_alpha(.85)
ax[2].set(ylabel="Popularity score", title="Popularity: clean vs explicit")
plt.tight_layout(); save("01_explicit_overview.png")

# 2 Explicit trend monthly
m = df.groupby("month").is_explicit.mean() * 100
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.plot(m.index, m.values, marker="o", color=EXP)
ax.set(ylabel="% explicit", title="Explicit share of Top 50 entries by month", ylim=(30, 80))
ax.tick_params(axis="x", rotation=60)
plt.tight_layout(); save("02_explicit_trend.png")

# 3 Format
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
fs = share_by_tier(df, "format").pivot(index="tier", columns="format", values="share").loc[["Top 10", "Top 25", "Top 50"]]
fs.plot(kind="bar", stacked=True, ax=ax[0], color=[ALBUM, SINGLE], width=.6, rot=0)
ax[0].set(ylabel="Share", title="Format mix by rank tier"); ax[0].legend(title="")
mp = df.groupby("format").popularity_valid.mean()
ax[1].bar(mp.index, mp.values, color=[ALBUM, SINGLE], width=.5)
ax[1].set(ylabel="Mean popularity", title="Popularity by format", ylim=(60, 85))
for i, v in enumerate(mp.values): ax[1].text(i, v + .3, f"{v:.1f}", ha="center")
fm = df.groupby(["month", "format"]).size().unstack()
(fm.div(fm.sum(1), axis=0)["Single"] * 100).plot(ax=ax[2], color=SINGLE, marker="o")
ax[2].set(ylabel="% singles", title="Single share by month", xlabel=""); ax[2].tick_params(axis="x", rotation=60)
plt.tight_layout(); save("03_format.png")

# 4 Album structure
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ax[0].hist(df[df.format == "Album"].total_tracks.clip(upper=40), bins=range(5, 42, 2), color=ALBUM)
ax[0].set(xlabel="Tracks in album (capped at 40)", ylabel="Chart entries", title="Album size distribution")
bs = sz.mean_pop
ax[1].bar(range(len(bs)), bs.values, color=[SINGLE, ALBUM, ALBUM, ALBUM], alpha=.9)
ax[1].set_xticks(range(len(bs))); ax[1].set_xticklabels([s.split(" (")[0] + "\n(" + s.split("(")[1] for s in bs.index], fontsize=8)
ax[1].set(ylabel="Mean popularity", title="Popularity by album size", ylim=(60, 85))
for i, v in enumerate(bs.values): ax[1].text(i, v + .3, f"{v:.1f}", ha="center")
ax[2].bar(range(len(sz)), sz.mean_pos.values, color=[SINGLE, ALBUM, ALBUM, ALBUM])
ax[2].set_xticks(range(len(sz))); ax[2].set_xticklabels([s.split(" (")[0] for s in sz.index], fontsize=8)
ax[2].set(ylabel="Mean rank (lower = better)", title="Rank by album size", ylim=(20, 31))
plt.tight_layout(); save("04_album_structure.png")

# 5 Duration
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ax[0].hist(df.duration_min.clip(upper=6), bins=40, color=CLEAN)
ax[0].axvline(df.duration_min.mean(), color=EXP, ls="--"); ax[0].text(df.duration_min.mean() + .05, ax[0].get_ylim()[1] * .9, f"mean {df.duration_min.mean():.2f}", color=EXP)
ax[0].set(xlabel="Minutes (capped at 6)", ylabel="Chart entries", title="Duration distribution")
lab = [s.split(" (")[0] for s in db.index]
ax[1].bar(lab, db.mean_pop.values, color=CLEAN); ax[1].set(ylim=(60, 85), ylabel="Mean popularity", title="Popularity by duration bucket")
for i, v in enumerate(db.mean_pop.values): ax[1].text(i, v + .3, f"{v:.1f}", ha="center")
ax[2].bar(lab, db.mean_pos.values, color=CLEAN); ax[2].set(ylim=(20, 31), ylabel="Mean rank (lower = better)", title="Rank by duration bucket")
plt.tight_layout(); save("05_duration.png")

# 6 Tier attribute comparison
fig, ax = plt.subplots(figsize=(8, 3.8))
dens = pd.DataFrame(R["profile_attribute_density"]).T[["explicit", "single", "long_track", "short_track", "large_album_18plus"]] * 100
dens.columns = ["Explicit", "Single", "Long (>3.5m)", "Short (<2.5m)", "Large album (18+)"]
dens.plot(kind="bar", ax=ax, rot=0, color=[EXP, SINGLE, CLEAN, "#8FB8DE", ALBUM], width=.75)
ax.set(ylabel="% of entries", title="Attribute density by rank tier"); ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.12))
plt.tight_layout(); save("06_tier_attributes.png")

# 7 Profile heatmap
top = pt.head(8)[["Top 10", "Top 25", "Top 50"]] * 100
fig, ax = plt.subplots(figsize=(7.5, 4))
im = ax.imshow(top.values, cmap="Blues", aspect="auto")
ax.set_xticks(range(3)); ax.set_xticklabels(top.columns)
ax.set_yticks(range(len(top))); ax.set_yticklabels(top.index, fontsize=8)
for i in range(top.shape[0]):
    for j in range(3):
        ax.text(j, i, f"{top.values[i, j]:.1f}%", ha="center", va="center", fontsize=8,
                color="white" if top.values[i, j] > top.values.max() * .6 else "black")
ax.set_title("Most common content profiles by tier"); ax.spines[:].set_visible(False)
plt.tight_layout(); save("07_profiles.png")

print("done:", OUT.resolve())
print(json.dumps(R["kpis_all"], indent=1, default=float))
