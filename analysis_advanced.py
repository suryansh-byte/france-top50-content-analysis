"""Advanced analytics: longevity, artist concentration, within-artist test, clusters, Top 10 model.

Usage:  python analysis_advanced.py [path/to/Atlantic_France.csv]
Writes outputs/advanced_results.json and outputs/figures/08_* ... 12_*.png
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from advanced_core import (artist_concentration, bootstrap_auc, build_tracks, cluster_tracks, decay_curve,
                           logrank, name_cluster, reach_rates, survival_groups, train_top10_models,
                           within_artist_explicit)
from top50_core import load_raw, prepare

warnings.filterwarnings("ignore")
SRC = sys.argv[1] if len(sys.argv) > 1 else "Atlantic_France.csv"
OUT = Path("outputs"); FIG = OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
EXP, CLEAN, SINGLE, ALBUM, GREY = "#C8553D", "#2E6F95", "#E0A030", "#5B4B8A", "#6B6B6B"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "figure.dpi": 150, "savefig.bbox": "tight"})

df, rep = prepare(load_raw(SRC))
tracks = build_tracks(df)
ent = tracks[~tracks["left_truncated"]]
R = {}

# ---------- survival ----------
R["survival"] = {"n_new_tracks": int(len(ent)), "n_left_truncated_excluded": int(tracks["left_truncated"].sum()),
                 "n_still_charting": int(ent["censored"].sum())}
for by, labels in [("explicit", {0: "Clean", 1: "Explicit"}), ("fmt", {"Single": "Single", "Album": "Album"})]:
    s = survival_groups(tracks, by)
    names = list(s)
    a, b = ent[ent[by] == names[0]], ent[ent[by] == names[1]]
    chi, p = logrank(a["lifespan_days"].values, a["event"].values, b["lifespan_days"].values, b["event"].values)
    R["survival"][by] = {labels[k]: {"n": v["n"], "median_days": v["median"], "mean_lifespan": v["mean_lifespan"],
                                     "survival_30d": float(v["km"].set_index("day").loc[30, "survival"]),
                                     "survival_90d": float(v["km"].set_index("day").loc[90, "survival"])}
                         for k, v in s.items()}
    R["survival"][by]["logrank_chi2"], R["survival"][by]["logrank_p"] = chi, p

fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for a_, (by, labels, colors, title) in zip(ax, [
        ("explicit", {0: "Clean", 1: "Explicit"}, {0: CLEAN, 1: EXP}, "Explicit vs clean"),
        ("fmt", {"Album": "Album", "Single": "Single"}, {"Album": ALBUM, "Single": SINGLE}, "Single vs album")]):
    for k, v in survival_groups(tracks, by).items():
        km = v["km"]
        a_.step(km["day"], km["survival"], where="post", color=colors[k], lw=2,
                label=f"{labels[k]} (n={v['n']}, median {v['median']:.0f} d)")
        a_.fill_between(km["day"], km["lo"], km["hi"], step="post", color=colors[k], alpha=.15)
    a_.set(xlabel="Days since chart entry", title=title, xlim=(0, 180), ylim=(0, 1))
    a_.legend(frameon=False, loc="upper right")
ax[0].set_ylabel("Share of tracks still on the Top 50")
plt.tight_layout(); plt.savefig(FIG / "08_survival.png"); plt.close()

# ---------- decay ----------
dc = decay_curve(df, "format")
dce = decay_curve(df.assign(content=np.where(df["is_explicit"], "Explicit", "Clean")), "content")
R["decay"] = {"single_day0": float(dc[(dc.format == "Single") & (dc.age == 0)]["mean"].iloc[0]),
              "album_day0": float(dc[(dc.format == "Album") & (dc.age == 0)]["mean"].iloc[0]),
              "single_day30": float(dc[(dc.format == "Single") & (dc.age == 30)]["mean"].iloc[0]),
              "album_day30": float(dc[(dc.format == "Album") & (dc.age == 30)]["mean"].iloc[0])}
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for a_, (d_, col, colors) in zip(ax, [(dc, "format", {"Single": SINGLE, "Album": ALBUM}),
                                       (dce, "content", {"Explicit": EXP, "Clean": CLEAN})]):
    for k, g in d_.groupby(col):
        g = g[g["size"] >= 20]
        a_.plot(g["age"], g["mean"], color=colors[k], lw=2, label=k)
    a_.invert_yaxis(); a_.set(xlabel="Days since chart entry", title=f"Mean rank of survivors by {col}")
    a_.legend(frameon=False)
ax[0].set_ylabel("Mean chart position (1 = top)")
plt.tight_layout(); plt.savefig(FIG / "09_decay.png"); plt.close()

# ---------- artist concentration ----------
ac = artist_concentration(df)
R["artists"] = {k: v for k, v in ac.items() if k not in ("top_table", "share", "monthly_hhi")}
R["artists"]["top10"] = {r.artist: float(r.share) for r in ac["top_table"].itertuples()}
R["artists"]["hhi_month_min"] = float(ac["monthly_hhi"].min()); R["artists"]["hhi_month_max"] = float(ac["monthly_hhi"].max())
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
tt = ac["top_table"].iloc[::-1]
ax[0].barh(tt["artist"], tt["share"] * 100, color=CLEAN); ax[0].set(xlabel="% of all chart entries", title="Top 10 artists")
cum = ac["share"].cumsum().values * 100
ax[1].plot(np.arange(1, len(cum) + 1), cum, color=CLEAN, lw=2)
ax[1].axhline(50, color=GREY, ls="--", lw=1); ax[1].axvline(ac["artists_for_50pct"], color=GREY, ls="--", lw=1)
ax[1].set(xlabel="Artists (ranked by entries)", ylabel="Cumulative % of entries", title=f"{ac['artists_for_50pct']} artists = 50% of entries")
ax[2].plot(ac["monthly_hhi"].index, ac["monthly_hhi"].values, marker="o", color=EXP)
ax[2].set(ylabel="HHI (0 to 10,000)", title="Monthly artist concentration"); ax[2].tick_params(axis="x", rotation=60)
plt.tight_layout(); plt.savefig(FIG / "10_artists.png"); plt.close()

# ---------- within artist ----------
R["within_artist"] = within_artist_explicit(tracks)

# ---------- clusters ----------
ct, prof, sil, best_k = cluster_tracks(tracks)
prof["name"] = prof.apply(name_cluster, axis=1)
R["clusters"] = {"best_k": best_k, "silhouette": sil,
                 "profiles": {str(i): {k: (float(v) if not isinstance(v, str) else v) for k, v in r.items()}
                              for i, r in prof.iterrows()}}
pal = [EXP, ALBUM, CLEAN, SINGLE, GREY, "#2E8B57"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for i, r in prof.iterrows():
    g = ct[ct["cluster"] == i]
    ax[0].scatter(g["days_on_chart"], g["mean_pos"], s=14, alpha=.5, color=pal[i], label=f"{r['name']} (n={int(r['tracks'])})")
ax[0].set(xscale="log", xlabel="Days on chart (log scale)", ylabel="Mean position", title="Track clusters")
ax[0].invert_yaxis(); ax[0].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.17), ncol=2)
x = np.arange(len(prof)); w = .27
ax[1].bar(x - w, prof["explicit"] * 100, w, color=EXP, label="% explicit")
ax[1].bar(x, prof["single"] * 100, w, color=SINGLE, label="% single")
ax[1].bar(x + w, prof["top10"] * 100, w, color=CLEAN, label="% reached Top 10")
ax[1].set_xticks(x); ax[1].set_xticklabels([f"C{i}" for i in prof.index]); ax[1].set(ylabel="%", title="Cluster composition")
ax[1].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "11_clusters.png"); plt.close()

# ---------- prediction ----------
mod = train_top10_models(tracks)
R["prediction"] = {k: v for k, v in mod.items() if k != "models"}
R["prediction"]["models"] = {}
for name, m in mod["models"].items():
    lo_g, hi_g = bootstrap_auc(m["_y_test"], m["_p_gbm"])
    lo_l, hi_l = bootstrap_auc(m["_y_test"], m["_p_lr"])
    R["prediction"]["models"][name] = {**{k: v for k, v in m.items() if not k.startswith("_")},
                                       "auc_gbm_ci": [lo_g, hi_g], "auc_logistic_ci": [lo_l, hi_l]}
rr = reach_rates(tracks)
R["reach_rates"] = rr.round(4).to_dict("records")

fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
names = list(R["prediction"]["models"]); xs = np.arange(len(names)); w = .35
for j, (key, lab, col) in enumerate([("auc_logistic", "Logistic", CLEAN), ("auc_gbm", "Gradient boosting", SINGLE)]):
    v = [R["prediction"]["models"][n][key] for n in names]
    lo = [R["prediction"]["models"][n][key + "_ci"][0] for n in names]
    hi = [R["prediction"]["models"][n][key + "_ci"][1] for n in names]
    ax[0].bar(xs + (j - .5) * w, v, w, color=col, label=lab, yerr=[np.array(v) - lo, np.array(hi) - v], capsize=3)
ax[0].axhline(.5, color=GREY, ls="--", lw=1); ax[0].set_xticks(xs); ax[0].set_xticklabels(names, fontsize=8)
ax[0].set(ylim=(.4, .8), ylabel="Test AUC (0.5 = chance)", title="Predicting a Top 10 finish"); ax[0].legend(frameon=False, fontsize=8)
imp = R["prediction"]["models"]["Content + entry popularity"]["importance"]
ax[1].barh(list(imp)[::-1], list(imp.values())[::-1], color=SINGLE)
ax[1].set(xlabel="Drop in AUC when shuffled", title="Permutation importance")
g = rr[rr.Attribute.isin(["Content", "Format", "Size"])].reset_index(drop=True)
ax[2].barh(g["Group"][::-1], g["Reached Top 10"][::-1] * 100, color=CLEAN,
           xerr=[(g["Reached Top 10"] - g["CI low"])[::-1] * 100, (g["CI high"] - g["Reached Top 10"])[::-1] * 100], capsize=3)
ax[2].set(xlabel="% of new tracks reaching Top 10", title="Observed Top 10 reach rate")
plt.tight_layout(); plt.savefig(FIG / "12_prediction.png"); plt.close()

json.dump(R, open(OUT / "advanced_results.json", "w"), indent=1, default=lambda o: float(o) if hasattr(o, "__float__") else str(o))
ct.drop(columns=[]).to_csv(OUT / "track_table.csv", index=False)
print("advanced analysis done")
