"""France Top 50 - Audience Sensitivity, Content Compliance & Format Preference dashboard.

Run:  streamlit run app.py
Place Atlantic_France.csv next to this file (or upload it in the sidebar).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from advanced_core import (artist_concentration, bootstrap_auc, build_tracks, cluster_tracks, decay_curve,
                           logrank, name_cluster, reach_rates, survival_groups, train_top10_models,
                           within_artist_explicit)
from top50_core import (DURATION_LABELS, TIER_RANGES, filter_df, kpis, load_raw, prepare,
                        profile_table, share_by_tier)

EXP, CLEAN, SINGLE, ALBUM, GREY = "#C8553D", "#2E6F95", "#E0A030", "#5B4B8A", "#6B6B6B"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                     "font.size": 9})

st.set_page_config(page_title="France Top 50 | Content Intelligence", layout="wide")


@st.cache_data(show_spinner="Validating and preparing data...")
def get_data(src):
    raw = load_raw(src)
    return prepare(raw)


# ---------------- Data source ----------------
default = Path(__file__).parent / "Atlantic_France.csv"
src = default if default.exists() else None
if src is None:
    up = st.sidebar.file_uploader("Upload Atlantic_France.csv", type="csv")
    if up is None:
        st.title("France Top 50: Content Intelligence")
        st.info("Place Atlantic_France.csv next to app.py, or upload it in the sidebar.")
        st.stop()
    src = up
df, rep = get_data(src)

# ---------------- Sidebar filters ----------------
st.sidebar.header("Filters")
dmin, dmax = df["date"].min().date(), df["date"].max().date()
rng = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
start, end = (rng[0], rng[1]) if isinstance(rng, (list, tuple)) and len(rng) == 2 else (dmin, dmax)
tier = st.sidebar.radio("Rank tier", list(TIER_RANGES), index=2, horizontal=True)
content = st.sidebar.multiselect("Content type (explicit toggle)", ["Explicit", "Clean"],
                                 default=["Explicit", "Clean"])
atypes = st.sidebar.multiselect("Album type", sorted(df["album_type"].unique()),
                                default=sorted(df["album_type"].unique()))

d = filter_df(df, start, end, tier, content, atypes)
if d.empty:
    st.warning("No rows match these filters.")
    st.stop()

st.title("France Top 50: Audience Sensitivity, Content Compliance & Format Preference")
st.caption(f"{start} to {end}  |  {tier}  |  {len(d):,} chart entries across {d['date'].nunique()} daily snapshots")

(tab_sum, tab_exp, tab_fmt, tab_alb, tab_dur, tab_tier,
 tab_life, tab_art, tab_clu, tab_mod, tab_dq) = st.tabs(
    ["Compliance summary", "Explicit vs clean", "Album format", "Album size", "Song duration",
     "Rank-tier profiles", "Longevity (advanced)", "Artists (advanced)", "Clusters (advanced)",
     "Top 10 model (advanced)", "Data quality"])

# Advanced tabs use the date range only (all ranks, content and album types), because tracks must be
# followed across their whole chart life; the other sidebar filters would cut tracks in half.
adv_df = filter_df(df, start, end, "Top 50", ("Explicit", "Clean"), None)
ADV_NOTE = ("Advanced tabs use the selected date range only. Tracks already charting on the first day of the "
            "range are excluded from lifespan statistics because their true entry date is unknown.")


@st.cache_data(show_spinner="Building track table...")
def get_tracks(s, e):
    return build_tracks(filter_df(df, s, e, "Top 50", ("Explicit", "Clean"), None))


tracks = get_tracks(start, end)
new_tracks = tracks[~tracks["left_truncated"]]

# ---------------- Compliance summary ----------------
with tab_sum:
    k = kpis(d)
    c = st.columns(4)
    c[0].metric("Explicit Content Share", f"{k['Explicit Content Share']:.1%}")
    c[1].metric("Clean Dominance Ratio", f"{k['Clean Content Dominance Ratio']:.2f}",
                help="Clean entries per explicit entry. Below 1 = explicit dominates.")
    c[2].metric("Single vs Album Ratio", f"{k['Single vs Album Track Ratio']:.2f}",
                help="Single entries per album-format entry. Above 1 = singles dominate.")
    c[3].metric("Avg Song Duration", f"{k['Average Song Duration (min)']:.2f} min")
    c = st.columns(3)
    c[0].metric("Album Size Impact Index", f"{k['Album Size Impact Index']:.3f}",
                help="Mean popularity of tracks from albums with 18+ tracks divided by that of albums with 12 or fewer. Below 1 = large albums dilute.")
    c[1].metric("Acceptance Score: Explicit", f"{k['Content Acceptance Score (Explicit)']:.0f}",
                help="Rank-weighted share / raw share x 100. 100 = rank-neutral, above 100 = skews to higher ranks.")
    c[2].metric("Acceptance Score: Single", f"{k['Content Acceptance Score (Single)']:.0f}")

    st.subheader("Preferred content profiles")
    pt = profile_table(d).head(8)
    pt_show = (pt[["Top 50", "Top 25", "Top 10"]] * 100).round(1).astype(str) + "%"
    pt_show["Top 10 index"] = pt["Top 10 index"].astype(int)
    st.dataframe(pt_show)
    st.caption("Profile = content type | release format | duration bucket. Index 100 = same share in Top 10 as in Top 50.")

# ---------------- Explicit vs clean ----------------
with tab_exp:
    a, b, c = st.columns(3)
    fig, ax = plt.subplots(figsize=(4, 3.2))
    cnt = d["content"].value_counts()
    ax.pie(cnt.values, labels=cnt.index, colors=[EXP if i == "Explicit" else CLEAN for i in cnt.index],
           autopct="%1.1f%%", startangle=90, wedgeprops=dict(width=.45, edgecolor="white"))
    ax.set_title("Share of entries"); a.pyplot(fig)

    fig, ax = plt.subplots(figsize=(4, 3.2))
    rk = d.groupby("position")["is_explicit"].mean() * 100
    ax.bar(rk.index, rk.values, color=EXP); ax.axhline(d["is_explicit"].mean() * 100, color=GREY, ls="--", lw=1)
    ax.set(xlabel="Rank", ylabel="% explicit", ylim=(0, 100), title="Explicit share by rank"); b.pyplot(fig)

    fig, ax = plt.subplots(figsize=(4, 3.2))
    groups = [(n, g["popularity_valid"].dropna()) for n, g in d.groupby("content")]
    bp = ax.boxplot([g for _, g in groups], tick_labels=[n for n, _ in groups], patch_artist=True,
                    showfliers=False, medianprops=dict(color="black"))
    for p, (n, _) in zip(bp["boxes"], groups):
        p.set_facecolor(EXP if n == "Explicit" else CLEAN)
    ax.set(ylabel="Popularity", title="Popularity by content"); c.pyplot(fig)

    m = d.groupby("month")["is_explicit"].mean() * 100
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.plot(m.index, m.values, marker="o", color=EXP)
    ax.set(ylabel="% explicit", title="Explicit share by month"); ax.tick_params(axis="x", rotation=60)
    st.pyplot(fig)
    st.dataframe(d.groupby("content").agg(entries=("position", "size"), mean_popularity=("popularity_valid", "mean"),
                                          mean_rank=("position", "mean"), mean_minutes=("duration_min", "mean")).round(2))

# ---------------- Album format ----------------
with tab_fmt:
    a, b = st.columns(2)
    fs = share_by_tier(d, "format")
    if not fs.empty:
        pv = fs.pivot(index="tier", columns="format", values="share").reindex(["Top 10", "Top 25", "Top 50"]).dropna(how="all")
        fig, ax = plt.subplots(figsize=(5, 3.4))
        pv.plot(kind="bar", stacked=True, ax=ax, rot=0, color=[ALBUM if c == "Album" else SINGLE for c in pv.columns], width=.6)
        ax.set(ylabel="Share", title="Single vs album by rank tier", xlabel=""); a.pyplot(fig)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    mp = d.groupby("album_type")["popularity_valid"].mean()
    ax.bar(mp.index, mp.values, color=SINGLE); ax.set(ylabel="Mean popularity", title="Popularity by album type")
    ax.set_ylim(min(60, mp.min() - 5), 100)
    for i, v in enumerate(mp.values): ax.text(i, v + .5, f"{v:.1f}", ha="center")
    b.pyplot(fig)
    fm = d.groupby(["month", "format"]).size().unstack(fill_value=0)
    if "Single" in fm:
        fig, ax = plt.subplots(figsize=(10, 2.8))
        (fm["Single"] / fm.sum(axis=1) * 100).plot(ax=ax, color=SINGLE, marker="o")
        ax.set(ylabel="% singles", xlabel="", title="Single share by month"); ax.tick_params(axis="x", rotation=60)
        st.pyplot(fig)
    st.dataframe(d.groupby("album_type").agg(entries=("position", "size"), mean_popularity=("popularity_valid", "mean"),
                                             mean_rank=("position", "mean")).round(2))

# ---------------- Album size ----------------
with tab_alb:
    a, b = st.columns(2)
    alb = d[d["format"] == "Album"]
    fig, ax = plt.subplots(figsize=(5, 3.4))
    if len(alb):
        ax.hist(alb["total_tracks"].clip(upper=40), bins=range(5, 42, 2), color=ALBUM)
    ax.set(xlabel="Tracks in album (capped at 40)", ylabel="Entries", title="Album size distribution"); a.pyplot(fig)
    sz = d.groupby("album_size_bucket", observed=True).agg(entries=("position", "size"),
                                                           mean_popularity=("popularity_valid", "mean"),
                                                           mean_rank=("position", "mean"))
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.bar([s.split(" (")[0] for s in sz.index], sz["mean_popularity"], color=ALBUM)
    ax.set(ylabel="Mean popularity", title="Popularity by album size", ylim=(55, 90)); b.pyplot(fig)
    st.dataframe(sz.round(2))
    k = kpis(d)
    idx = k["Album Size Impact Index"]
    if idx == idx:
        st.info(f"Album Size Impact Index = {idx:.3f}. " +
                ("Below 1: tracks from large albums score lower than those from compact albums (dilution)."
                 if idx < 1 else "Above 1: large albums strengthen individual tracks (concentration)."))

# ---------------- Duration ----------------
with tab_dur:
    a, b = st.columns(2)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.hist(d["duration_min"].clip(upper=6), bins=40, color=CLEAN)
    ax.axvline(d["duration_min"].mean(), color=EXP, ls="--")
    ax.set(xlabel="Minutes (capped at 6)", ylabel="Entries", title="Duration histogram"); a.pyplot(fig)
    db = d.groupby("duration_bucket", observed=True).agg(entries=("position", "size"),
                                                          mean_popularity=("popularity_valid", "mean"),
                                                          mean_rank=("position", "mean"))
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.bar([s.split(" (")[0] for s in db.index], db["mean_popularity"], color=CLEAN)
    ax.set(ylabel="Mean popularity", title="Popularity by duration bucket", ylim=(55, 90)); b.pyplot(fig)
    st.dataframe(db.round(2))

# ---------------- Rank-tier comparison ----------------
with tab_tier:
    base = filter_df(df, start, end, "Top 50", content, atypes)
    rows = {}
    for t, kk in TIER_RANGES.items():
        s = base[base["position"] <= kk]
        rows[t] = {"Explicit": s["is_explicit"].mean(), "Single": (s["format"] == "Single").mean(),
                   "Long (>3.5m)": s["duration_bucket"].astype(str).str.startswith("Long").mean(),
                   "Short (<2.5m)": s["duration_bucket"].astype(str).str.startswith("Short").mean(),
                   "Large album (18+)": (s["total_tracks"] >= 18).mean()}
    dens = pd.DataFrame(rows).T * 100
    fig, ax = plt.subplots(figsize=(8, 3.6))
    dens.plot(kind="bar", ax=ax, rot=0, color=[EXP, SINGLE, CLEAN, "#8FB8DE", ALBUM], width=.75)
    ax.set(ylabel="% of entries", title="Attribute density by rank tier")
    ax.legend(ncol=5, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.1))
    st.pyplot(fig)
    st.dataframe(dens.round(1))
    st.caption("This tab always compares all three tiers; the rank-tier filter applies to the other tabs.")

# ---------------- Longevity ----------------
with tab_life:
    st.caption(ADV_NOTE)
    if len(new_tracks) < 30:
        st.warning("Too few new tracks in this date range for survival curves. Widen the date range.")
    else:
        st.subheader("How long do tracks stay on the Top 50?")
        c1, c2 = st.columns(2)
        for col, (by, labels, colors, title) in zip([c1, c2], [
                ("explicit", {0: "Clean", 1: "Explicit"}, {0: CLEAN, 1: EXP}, "Explicit vs clean"),
                ("fmt", {"Album": "Album", "Single": "Single"}, {"Album": ALBUM, "Single": SINGLE}, "Single vs album")]):
            sg = survival_groups(tracks, by)
            fig, ax = plt.subplots(figsize=(5.2, 3.6))
            for k, v in sg.items():
                km = v["km"]
                ax.step(km["day"], km["survival"], where="post", color=colors[k], lw=2,
                        label=f"{labels[k]} (n={v['n']}, median {v['median']:.0f} d)")
                ax.fill_between(km["day"], km["lo"], km["hi"], step="post", color=colors[k], alpha=.15)
            ax.set(xlabel="Days since chart entry", ylabel="Share still on chart", title=title, xlim=(0, 180), ylim=(0, 1))
            ax.legend(frameon=False, fontsize=8)
            col.pyplot(fig)
            names = list(sg)
            if len(names) == 2:
                g1, g2 = [new_tracks[new_tracks[by] == n] for n in names]
                chi, p = logrank(g1["lifespan_days"].values, g1["event"].values, g2["lifespan_days"].values, g2["event"].values)
                col.caption(f"Log-rank test: chi-square {chi:.1f}, p = {p:.2g}")
        dc = decay_curve(filter_df(df, start, end, "Top 50", ("Explicit", "Clean"), None), "format")
        fig, ax = plt.subplots(figsize=(10, 3))
        for k, g in dc.groupby("format"):
            g = g[g["size"] >= 20]
            ax.plot(g["age"], g["mean"], lw=2, color=SINGLE if k == "Single" else ALBUM, label=k)
        ax.invert_yaxis(); ax.set(xlabel="Days since chart entry", ylabel="Mean position", title="Mean rank of surviving tracks")
        ax.legend(frameon=False); st.pyplot(fig)
        st.caption("Kaplan-Meier curves with 95% bands. A track 'exits' on its last day on the chart; tracks still charting on the final day are treated as censored.")

# ---------------- Artists ----------------
with tab_art:
    ac = artist_concentration(adv_df)
    c = st.columns(4)
    c[0].metric("Artists on chart", f"{ac['n_artists']:,}")
    c[1].metric("Top artist share", f"{ac['top1_share']:.1%}")
    c[2].metric("Top 10 artists share", f"{ac['top10_share']:.1%}")
    c[3].metric("Artists for 50% of entries", ac["artists_for_50pct"])
    st.caption(f"HHI = {ac['hhi']:.0f} on a 0 to 10,000 scale (under 1,500 is conventionally unconcentrated).")
    a_, b_ = st.columns(2)
    tt = ac["top_table"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.barh(tt["artist"], tt["share"] * 100, color=CLEAN); ax.set(xlabel="% of chart entries", title="Top 10 artists")
    a_.pyplot(fig)
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.plot(ac["monthly_hhi"].index, ac["monthly_hhi"].values, marker="o", color=EXP)
    ax.set(ylabel="HHI", title="Monthly artist concentration"); ax.tick_params(axis="x", rotation=60)
    b_.pyplot(fig)
    st.subheader("Explicit vs clean within the same artist")
    wa = within_artist_explicit(tracks)
    st.caption(f"{wa['n_artists']} artists have both explicit and clean new tracks ({wa['n_tracks']} tracks). "
               "Comparing an artist with themselves removes artist popularity and genre effects. Small samples: read as indicative.")
    if wa["n_artists"] >= 5:
        st.dataframe(pd.DataFrame({k: {"Explicit mean": v["explicit_mean"], "Clean mean": v["clean_mean"],
                                       "Median diff": v["median_diff"], "Wilcoxon p": v["wilcoxon_p"], "Pairs": v["n_pairs"]}
                                   for k, v in wa.items() if isinstance(v, dict)}).T.round(3))
    else:
        st.info("Not enough artists with both versions in this date range.")

# ---------------- Clusters ----------------
with tab_clu:
    st.caption(ADV_NOTE)
    if len(tracks) < 40:
        st.warning("Too few tracks in this date range to cluster.")
    else:
        ct, prof, sil, best_k = cluster_tracks(tracks)
        prof["name"] = prof.apply(name_cluster, axis=1)
        st.write(f"K-means on duration, album size, explicit, single, popularity and mean rank. Best k = {best_k} "
                 f"(silhouette {sil[best_k]:.2f}; silhouette by k: " + ", ".join(f"{k}: {v:.2f}" for k, v in sil.items()) + ").")
        pal = [EXP, ALBUM, CLEAN, SINGLE, GREY, "#2E8B57"]
        fig, ax = plt.subplots(figsize=(9, 4.2))
        for i, r in prof.iterrows():
            g = ct[ct["cluster"] == i]
            ax.scatter(g["days_on_chart"], g["mean_pos"], s=14, alpha=.55, color=pal[i], label=f"{r['name']} (n={int(r['tracks'])})")
        ax.set(xscale="log", xlabel="Days on chart (log scale)", ylabel="Mean position"); ax.invert_yaxis()
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2)
        st.pyplot(fig)
        show = prof[["name", "tracks", "explicit", "single", "duration", "album_tracks", "popularity", "mean_pos", "days", "top10"]].copy()
        for col in ["explicit", "single", "top10"]:
            show[col] = (show[col] * 100).round(0)
        show.columns = ["Cluster", "Tracks", "% explicit", "% single", "Avg min", "Median album size",
                        "Avg popularity", "Avg position", "Avg days on chart", "% reached Top 10"]
        st.dataframe(show.round(2))
        st.caption("Clusters mostly separate along explicit and single. That is itself a result: these two attributes "
                   "are the main structure in the data; duration and album size add little.")

# ---------------- Top 10 model ----------------
with tab_mod:
    st.caption(ADV_NOTE)
    if len(new_tracks) < 150:
        st.warning("Need at least about 150 new tracks for a train/test split. Widen the date range.")
    else:
        mod = train_top10_models(tracks)
        st.write(f"Question: can a new track's attributes predict whether it ever reaches the Top 10? "
                 f"Time-based split: trained on {mod['n_train']} tracks entering up to {mod['train_end']}, "
                 f"tested on the {mod['n_test']} that entered later. Base rate: {mod['base_rate_test']:.0%}.")
        rows = []
        for name, m in mod["models"].items():
            lo, hi = bootstrap_auc(m["_y_test"], m["_p_gbm"], n_boot=300)
            rows.append({"Model inputs": name, "AUC logistic": m["auc_logistic"], "AUC gradient boosting": m["auc_gbm"],
                         "GBM 95% CI": f"{lo:.2f} to {hi:.2f}"})
        st.dataframe(pd.DataFrame(rows).round(3))
        st.info("AUC 0.5 means no better than chance. Content attributes alone barely predict a Top 10 finish; "
                "entry popularity adds the most. Content describes the chart's shape more than it drives who wins.")
        imp = mod["models"]["Content + entry popularity"]["importance"]
        a_, b_ = st.columns(2)
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.barh(list(imp)[::-1], list(imp.values())[::-1], color=SINGLE)
        ax.set(xlabel="Drop in AUC when shuffled", title="Permutation importance"); a_.pyplot(fig)
        rr = reach_rates(tracks)
        g = rr[rr.Attribute.isin(["Content", "Format", "Size"])].reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.barh(g["Group"][::-1], g["Reached Top 10"][::-1] * 100, color=CLEAN,
                xerr=[(g["Reached Top 10"] - g["CI low"])[::-1] * 100, (g["CI high"] - g["Reached Top 10"])[::-1] * 100], capsize=3)
        ax.set(xlabel="% of new tracks reaching Top 10", title="Observed reach rate (95% CI)"); b_.pyplot(fig)

# ---------------- Data quality ----------------
with tab_dq:
    st.write("Validation applied to the raw file (before filters):")
    st.json({k: v for k, v in rep.items()})
