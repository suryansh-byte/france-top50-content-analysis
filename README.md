# France Top 50: Audience Sensitivity, Content Compliance & Format Preference Analysis

> Content-centric intelligence for **Atlantic Recording Corporation** on the French music market, built from 555 daily snapshots of the France Top 50 playlist (18 May 2024 to 27 Nov 2025).

[Open the live Streamlit dashboard](https://france-top50-content-analysis-eavke8c776tspqhcbhsqir.streamlit.app/)

![Explicit vs clean overview](outputs/figures/01_explicit_overview.png)

## Table of contents
1. [Business problem](#business-problem)
2. [Headline findings](#headline-findings)
3. [KPIs](#kpis)
4. [Quick start](#quick-start)
5. [Using the dashboard](#using-the-dashboard)
6. [Project structure](#project-structure)
7. [Data and preparation](#data-and-preparation)
8. [Methodology](#methodology)
9. [Limitations](#limitations)
10. [Deploy and submit](#deploy-and-submit)
11. [Troubleshooting](#troubleshooting)

## Business problem
Atlantic has daily France Top 50 data but no clear view of how content attributes relate to chart success. This project answers four questions:

1. How does explicit content perform relative to clean tracks?
2. Does the French chart prefer singles or album tracks?
3. How does song duration align with listener acceptance?
4. Do larger albums dilute or strengthen individual track performance?

The answers feed release-format decisions, explicit-content risk management, playlist pitching and localisation of global releases.

## Headline findings
| Question | Finding |
| --- | --- |
| Explicit vs clean | Explicit tracks are **56.3%** of entries and **62.4%** of the Top 10. Clean tracks score higher on popularity (80.9 vs 73.6) and stay on the chart longer (mean 48.1 vs 33.4 days per track). |
| Singles vs albums | Singles are 47.1% of entries and album tracks 52.9%. Singles rank higher (mean position 24.1 vs 26.7) and last about 59 days per track vs 27 for album tracks. |
| Album size | Popularity falls with album size: 77.0 (2 to 12 tracks), 73.3 (13 to 17), 71.2 (18+). Large albums are 7.3% of the Top 10 but 12.3% of the Top 50. |
| Duration | Mean 3.09 min, identical across rank tiers. Duration has no relationship with rank (Spearman 0.008, p = 0.19). |
| Preferred profile | Explicit, medium-length album track (28.5% of the Top 10). Long explicit singles are the most over-represented profile at the top (12.0% of the Top 10 vs 5.4% of the Top 50). |

**Advanced findings** (track level, 674 new tracks)

| Analysis | Finding |
| --- | --- |
| Longevity (survival) | Median stay on the chart: **30 days for singles vs 6 for album tracks**, 25 for clean vs 7 for explicit (log-rank p < 0.001 for both). |
| Peak vs staying power | Explicit tracks reach the Top 10 more often (29.8% vs 21.1%) but fade sooner. Only 14.1% of tracks from 18-track-plus albums reach the Top 10. |
| Artist concentration | 323 artists; top 10 hold 29.2% of entries; HHI 161 (unconcentrated). |
| Within-artist test | Among the 12 artists with both versions, explicit vs clean shows no significant difference on any measure (small sample). |
| Clusters | Four track groups, mostly explicit x single; explicit singles have the highest Top 10 rate (38.8%), clean singles the longest run (71.5 days). |
| Prediction | Content attributes alone barely predict a Top 10 finish (test AUC 0.54 to 0.56, chance = 0.5); entry-day popularity adds most (AUC 0.60). |

Robustness: one artist (Werenoi) is 7.9% of entries; without him the explicit share is 52.5%. Counting each track once, 66.3% of the 724 unique tracks are explicit.

## KPIs
| KPI | Definition | Top 50 | Top 25 | Top 10 |
| --- | --- | --- | --- | --- |
| Explicit Content Share | Explicit entries / all entries | 56.3% | 57.7% | 62.4% |
| Clean Content Dominance Ratio | Clean entries per explicit entry (below 1 = explicit dominates) | 0.78 | 0.73 | 0.60 |
| Single vs Album Track Ratio | Single entries per album-format entry | 0.89 | 1.04 | 1.03 |
| Average Song Duration | Mean length in minutes | 3.09 | 3.08 | 3.09 |
| Album Size Impact Index | Mean popularity of 18+ track albums / that of albums with 12 or fewer (below 1 = dilution) | 0.945 | 0.963 | 0.940 |
| Content Acceptance Score | Rank-weighted share / raw share x 100 (explicit shown; above 100 = favoured at higher ranks) | 102 | 101 | 100 |

## Quick start
Requires Python 3.10 or newer.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) regenerate cleaned data, figures and results files
python analysis.py Atlantic_France.csv            # descriptive analysis -> outputs/results.json
python analysis_advanced.py Atlantic_France.csv   # advanced analysis   -> outputs/advanced_results.json

# 3. Launch the dashboard
streamlit run app.py
```

`Atlantic_France.csv` must sit next to `app.py`; otherwise the dashboard asks you to upload it in the sidebar.

## Using the dashboard
**Sidebar filters** (apply to every tab except where noted)

| Filter | Effect |
| --- | --- |
| Date range | Restricts snapshots to the chosen window |
| Rank tier | Top 10, Top 25 or Top 50 |
| Content type | Toggle Explicit and Clean on or off |
| Album type | Single, Album, Compilation |

**Tabs**

| Tab | What it shows |
| --- | --- |
| Compliance summary | The six KPI cards plus a table of preferred content profiles with a Top 10 index |
| Explicit vs clean | Share donut, explicit share by rank, popularity box plot, monthly trend, comparison table |
| Album format | Single vs album mix by tier, popularity by album type, monthly single share |
| Album size | Album size histogram, popularity by size bucket, dilution/concentration reading of the index |
| Song duration | Duration histogram, popularity by duration bucket |
| Rank-tier profiles | Attribute density across Top 10 / 25 / 50 (always shows all three tiers) |
| Longevity (advanced) | Kaplan-Meier survival curves for explicit vs clean and single vs album, with log-rank tests; rank decay by days since entry |
| Artists (advanced) | Artist concentration (top artists, HHI) and the within-artist explicit vs clean comparison |
| Clusters (advanced) | K-means track groups with a profile table |
| Top 10 model (advanced) | Time-split prediction of a Top 10 finish (AUC, importance) and observed reach rates with 95% intervals |
| Data quality | The validation report for the raw file |

The four advanced tabs use the date range only (all ranks, content and album types), because tracks must be followed across their whole chart life. Very short date ranges show a warning instead of a chart.

KPIs recalculate for any filter combination. Where a slice has no data for a ratio (for example only singles selected, so no album comparison), the dashboard shows `nan` rather than a misleading number.

## Project structure
```
france_top50/
├── app.py               Streamlit dashboard
├── top50_core.py        Validation, cleaning, KPI and profile functions (shared by app and analysis)
├── advanced_core.py     Survival, artist concentration, clustering and prediction functions
├── analysis.py          Descriptive EDA; writes outputs/
├── analysis_advanced.py Advanced analysis; writes outputs/advanced_results.json and figures 08 to 12
├── Atlantic_France.csv  Raw data
├── requirements.txt
├── README.md
└── outputs/
    ├── cleaned_data.csv
    ├── results.json            Descriptive numbers quoted in the paper
    ├── advanced_results.json   Advanced numbers quoted in the paper (section 10)
    ├── track_table.csv         One row per track with lifespan, cluster and attributes
    └── figures/                Twelve report figures (PNG)
```

## Data and preparation
Source: `Atlantic_France.csv`, 27,800 rows, 10 columns (date, position, song, artist, popularity, duration_ms, album_type, total_tracks, is_explicit, album_cover_url). After validation, **27,749 rows** remain: 555 snapshots of exactly 50 entries and 724 unique tracks.

| Check | Finding | Treatment |
| --- | --- | --- |
| 50 entries per day | 1 March 2025 held two snapshots (100 rows) | First snapshot kept, 50 rows removed |
| Date continuity | 4 days missing: 14 Mar, 25 Mar, 11 Jul, 13 Aug 2025 | Left as gaps, not interpolated |
| Unusable row | 1 row with no song name, zero duration and zero popularity | Removed |
| Popularity of 0 | 72 further rows (API gap, not a real score) | Excluded from popularity metrics only |
| Duration | Milliseconds | Converted to minutes (`duration_min`) |
| Album type labels | album, single, compilation (9 rows) | Standardised; compilation grouped with Album for format analysis |
| Explicit flag | 5 tracks carry different flags on different dates (clean and explicit versions sharing a title) | Kept as recorded per row |

Derived fields: duration buckets (short under 2.5 min, medium 2.5 to 3.5, long over 3.5), album size buckets (single, compact 2 to 12, standard 13 to 17, large 18+), rank weight `(51 - position) / 50`.

## Methodology
- **Unit of analysis:** the chart entry (one track on one day), cross-checked at the unique-track level because tracks repeat across days.
- **Tests:** Mann-Whitney U for group differences in popularity and rank, Spearman for rank correlations, chi-square for explicit share in the Top 10 vs the rest.
- **Content profiles:** content type x release format x duration bucket, compared across Top 10 / 25 / 50 with a Top 10 index (100 = same share as Top 50).
- **Survival analysis:** Kaplan-Meier curves (implemented by hand) with Greenwood 95% bands and a log-rank test. A track's lifespan runs from its first to its last day on the chart. Tracks already charting on the first day of data are excluded (entry date unknown); tracks still charting on the last day are right-censored.
- **Within-artist test:** for artists with both explicit and clean new tracks, paired Wilcoxon signed-rank tests on per-artist means.
- **Clustering:** K-means on standardised duration, log album size, explicit, single, popularity and mean position; k chosen from 3 to 6 by silhouette.
- **Prediction:** logistic regression and gradient boosting predict whether a new track ever reaches the Top 10, using a time-based split (earlier 70% of entrants train, later 30% test). AUC intervals come from 1,000 bootstrap resamples of the test set; importance is by permutation.
- **Single source of truth:** `top50_core.py` computes the KPIs for both the dashboard and the paper, so the numbers always match.

## Limitations
- Popularity is an Atlantic API score, not a stream count.
- The explicit flag is a label; it does not measure lyrical content, cultural sensitivity or regulatory exposure, and the data does not cover radio, TV or advertising.
- Genre is not recorded, so content effects cannot be separated from genre effects (French rap likely drives both explicit share and album format).
- Results are association, not cause, and sensitive to a few high-volume artists.
- The within-artist test covers only 12 artists, and the prediction models use 674 new tracks, so their intervals are wide. Artist and promotion data are not in the file.
- 1,758 entries labelled single belong to releases with 2 to 10 tracks (EPs or multi-track singles).

## Deploy and submit
### 1. Push to GitHub
Create a new repository (the **+** menu, then **New repository**), then from this folder:

```bash
git init
git add .
git commit -m "France Top 50 analysis and Streamlit dashboard"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

Keep `app.py`, `top50_core.py`, `requirements.txt` and `Atlantic_France.csv` in the repository root so the deployed app can find them.

### 2. Deploy on Streamlit Community Cloud
1. Go to [streamlit.io](https://streamlit.io), open Cloud and join using **Continue with GitHub** (the same account that holds the repo).
2. Click **Create app**, choose the repository and branch, and set the main file to `app.py`.
3. Deploy. The first build takes a few minutes; the **Share** button then gives the public app link.

Live dashboard: [france-top50-content-analysis-eavke8c776tspqhcbhsqir.streamlit.app](https://france-top50-content-analysis-eavke8c776tspqhcbhsqir.streamlit.app/)

### 3. Deliverables and submission checklist
| Item | Format | Notes |
| --- | --- | --- |
| GitHub repository link | URL | The repository from step 1 |
| Research paper | PDF on Google Drive | Set sharing to **Anyone with the link**; copy the link |
| Deployed project link | URL | Streamlit **Share** link from step 2 |
| Project explanation video | Google Drive link, up to 2 minutes | Share your screen and walk through the dashboard or the code; sharing set to anyone with the link |
| Internship experience and feedback video | Google Drive link, about 1 minute | Selfie video |
| Executive summary | Document | Written for stakeholders; include with the paper if the portal allows |

Submit the links on the Unified Mentor project portal under **Submit project**, then click **Submit URLs**. The status moves from *Evaluation in progress* to *Evaluated*.

### Research paper outline
The portal's expected structure: title, prepared by, domain and deliverables; abstract; introduction; problem statement and objectives in your own words; dataset description; methodology (data preparation and validation, plus the analysis steps); exploratory findings and results with dashboard screenshots; KPIs; business insights and recommendations; limitations and future work; conclusion and references. Aim for at least five to six pages, saved from Word as PDF.

## Troubleshooting
| Problem | Fix |
| --- | --- |
| `ModuleNotFoundError: streamlit` | `pip install -r requirements.txt` |
| Dashboard asks for the CSV | Place `Atlantic_France.csv` next to `app.py` or upload it in the sidebar |
| `No rows match these filters` | Widen the date range or re-enable both content types |
| Streamlit Cloud build fails | Check that `requirements.txt` (it includes `scikit-learn`) is in the repository root and the main file path is `app.py` |
| `ModuleNotFoundError: sklearn` | `pip install scikit-learn` or `pip install -r requirements.txt` |
| Advanced tab says too few tracks | Widen the date range in the sidebar |
| Deployed app asks for the CSV | `Atlantic_France.csv` was not committed; add it and push again |
| Figures not regenerating | Run `python analysis.py Atlantic_France.csv` from the project folder |
