#!/usr/bin/env python
# =============================================================================
# Step 08 (PMBB only): health score S_HS against EMRAge and PhenoAge, same analyses as all_of_us/GH08
#   panel b   Kaplan-Meier curves by S_HS tertile within age bands, high vs low tertile mortality ratio
#   panel c   Spearman correlation of S_HS with age, EMRAge and PhenoAge (also adjusted for age)
#   panel d   HR per SD of S_HS for mortality and incident age-related diseases, without and with each clock:
#             Cox(age + sex + N_obs + z(S_HS) [+ z(clock)])
#   appendix  HR per SD of S_HS, EMRAge and PhenoAge in the same persons, one Cox model per score
# Panel a (C-index of mortality) is written by inference/06_evaluate.py.
# All persons of the cohort are used (external validation, nothing was trained here). Follow-up starts at the
# index date and is cut at the longest follow-up of the AoU training data, as in inference/06_evaluate.py.
#
# Usage : python pmbb/08_shs_vs_clocks_pmbb.py pmbb/config_pmbb.yaml     (after steps 02-05 and pmbb/07)
# Output: <output_dir>/results/<run>/evaluation/    aggregate results only; file and column names as in GH08
#   mortality_km_ratio.csv, mortality_ba_correlation.csv, mortality_ba_age_related_disease_hr.csv, mortality_ba_age_headtohead_hr.csv
#   fig_clocks/  b_km_tertiles, c_age_clocks, d_shs_beyond_clocks, appendix_headtohead (.pdf and .png)
# =============================================================================

import os
import sys
import json
import numpy as np
import pandas as pd
import yaml
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from lifelines import CoxPHFitter, KaplanMeierFitter
from scipy.stats import chi2, spearmanr

# -----------------------------------------------------------------------------
# 0. Config and figure style (same as GH08)
# -----------------------------------------------------------------------------
CONFIG_PATH = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "config_pmbb.yaml")
BASE = os.path.dirname(CONFIG_PATH)
with open(CONFIG_PATH) as f:
    cfg = yaml.safe_load(f)
RUN = cfg["model"]["run"]
OUT_DIR = os.path.join(BASE, cfg["output_dir"])
GRAPH_DIR = os.path.join(OUT_DIR, "graph")
RESULT_DIR = os.path.join(OUT_DIR, "results", RUN)
EVAL_DIR = os.path.join(RESULT_DIR, "evaluation")
FIG_DIR = os.path.join(EVAL_DIR, "fig_clocks")
os.makedirs(FIG_DIR, exist_ok=True)
MIN_EV = cfg["evaluation"]["min_events"]
MIN_CELL = cfg["evaluation"]["min_cell_count"]             # counts from 1 to MIN_CELL - 1 are not reported
INDEX_DATE = pd.Timestamp(cfg["design"]["index_date"], tz="UTC")
with open(os.path.join(BASE, cfg["repo"]["model_dir"], RUN, "config.json")) as f:
    T_CAP = float(json.load(f)["time_grid"][-1])        # longest follow-up in the AoU training data

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600})
TERT_COLORS = ["#2c7bb6", "#9e9e9e", "#d7191c"]
INK, INK2 = "#222222", "#555555"
SHS = r"$S_{\mathrm{HS}}$"
STYLE = {"S_HS": (SHS, "#2a78d6", "o"), "EMRAge": ("EMRAge", "#eb6834", "s"), "PhenoAge": ("PhenoAge", "#1baf7a", "^")}

# -----------------------------------------------------------------------------
# 1. S_HS, covariates and outcomes in the row order of step 04
# -----------------------------------------------------------------------------
row_index = pd.read_csv(os.path.join(GRAPH_DIR, "row_index.tsv"), sep="\t", dtype=str, keep_default_na=False)
pid = row_index["person_id"].to_numpy()
health = pd.read_csv(os.path.join(RESULT_DIR, "health_score.tsv"), sep="\t", dtype={"person_id": str})
assert np.array_equal(health["person_id"].to_numpy(), pid), "run step 05 again: persons do not match"
with open(os.path.join(BASE, cfg["repo"]["reference_dir"], "target_icd_list_death.json")) as f:
    node_list = json.load(f)
DEATH_IDX = len(node_list) - 1
assert node_list[DEATH_IDX] == "DEATH"

x_person = np.load(os.path.join(GRAPH_DIR, "x_person.npy")).astype(np.float64)
valid = np.load(os.path.join(GRAPH_DIR, "mask.npy")) == 1
time = np.load(os.path.join(GRAPH_DIR, "tte.npy")).astype(np.float64)
event = (np.load(os.path.join(GRAPH_DIR, "y.npy")) == 1) & valid & (time <= T_CAP)
time = np.minimum(time, T_CAP)

# N_obs: target diseases diagnosed on or before the index date
target_set, prev_parts = set(node_list[:DEATH_IDX]), []
for blk in pd.read_csv(os.path.join(BASE, cfg["input"]["diagnosis"]), sep="\t", dtype=str,
                       usecols=["person_id", "icd10", "date"], chunksize=5_000_000):
    blk["icd"] = blk["icd10"].str.upper().str.strip().str[:3]
    blk["date"] = pd.to_datetime(blk["date"], format="ISO8601", utc=True)
    prev_parts.append(blk.loc[blk["icd"].isin(target_set) & (blk["date"] <= INDEX_DATE), ["person_id", "icd"]].drop_duplicates())
prev = pd.concat(prev_parts).drop_duplicates().groupby("person_id").size()
base_df = pd.DataFrame({"person_id": pid, "pos": np.arange(len(pid)), "S_HS": health["S_HS"].to_numpy(dtype=np.float64),
                        "age": x_person[:, 0], "sex": (x_person[:, 1] == 1).astype(int),
                        "n_obs": pd.Series(pid).map(prev).fillna(0).to_numpy(dtype=np.float64)})
fu = valid[:, :DEATH_IDX].any(axis=1)
assert np.array_equal(base_df["n_obs"].to_numpy()[fu], (~valid[fu, :DEATH_IDX]).sum(axis=1)), "N_obs does not match the outcome masks"

# Clocks of step 07 (persons with EMRAge; PhenoAge where available)
clk = pd.read_csv(os.path.join(OUT_DIR, "aging_clocks", "aging_clocks.tsv"), sep="\t", dtype={"person_id": str},
                  usecols=["person_id", "baseline_date", "EMRAge", "PhenoAge"])
assert clk["person_id"].is_unique and set(clk["person_id"]) <= set(pid), "clock file does not match the cohort: run step 07 again"
assert (clk["baseline_date"] == str(INDEX_DATE.date())).all(), "clocks must be computed at the index date"
cmp_df = base_df.merge(clk.drop(columns="baseline_date"), on="person_id", how="inner")
print(f"run: {RUN} | cohort: {len(base_df):,} | with EMRAge: {cmp_df['EMRAge'].notna().sum():,} | with PhenoAge: {cmp_df['PhenoAge'].notna().sum():,}")

# -----------------------------------------------------------------------------
# 2. Outcomes: mortality and composite age-related diseases (Argentieri et al. 2024)
#    At risk: free of every component at the index date; event: first component diagnosed
# -----------------------------------------------------------------------------
AGE_RELATED = {"All-cause mortality": ["DEATH"], "Ischemic heart disease": ["I20", "I21", "I22", "I23", "I24", "I25"],
               "Ischemic stroke": ["I63"], "Type 2 diabetes": ["E11"], "Chronic kidney disease": ["N18"], "COPD": ["J43", "J44"],
               "Chronic liver disease": ["K70", "K73", "K74", "K76"], "Osteoarthritis": ["M15", "M16", "M17", "M18", "M19"],
               "Rheumatoid arthritis": ["M05", "M06"]}
outcomes = {}
for name, codes in AGE_RELATED.items():
    cols = [node_list.index(c) for c in codes if c in node_list]
    if not cols:
        print(f"{name}: no component in the node list, skipped")
        continue
    y_c = event[:, cols].any(axis=1)
    t_c = np.where(y_c, np.where(event[:, cols], time[:, cols], np.inf).min(axis=1), time[:, cols].min(axis=1))
    outcomes[name] = (y_c.astype(int), t_c, valid[:, cols].all(axis=1))

# -----------------------------------------------------------------------------
# 3. Kaplan-Meier curves by S_HS tertile within age bands (whole cohort)
#    Ratio = mortality of the high over the low tertile (Haldane correction, bootstrap CI), as in GH08
# -----------------------------------------------------------------------------
BANDS, N_BOOT_R = [(40, 60), (60, 70), (70, 95)], 1000
rng = np.random.default_rng(0)
age_all, shs_all = base_df["age"].to_numpy(), base_df["S_HS"].to_numpy()
t_death, y_death = np.maximum(time[:, DEATH_IDX], 1e-4), event[:, DEATH_IDX].astype(int)
rows_b, y_floor = [], 1.0
fig, axes = plt.subplots(1, len(BANDS), figsize=(4.10, 2), sharey=True)
for ax, (a_lo, a_hi) in zip(axes, BANDS):
    sel = (age_all >= a_lo) & (age_all < a_hi)
    t_b, y_b, r_b = t_death[sel], y_death[sel], shs_all[sel]
    grp = np.digitize(r_b, np.percentile(r_b, [100 / 3, 200 / 3]))         # 0 low, 1 mid, 2 high within the band
    for g, col in enumerate(TERT_COLORS):
        km = KaplanMeierFitter().fit(t_b[grp == g], y_b[grp == g]).survival_function_
        ax.step(km.index, km.iloc[:, 0], where="post", color=col, lw=1.0)
        y_floor = min(y_floor, km[km.index <= 6].iloc[:, 0].min())        # lowest survival within the plotted 6 years
    ratio = ((y_b[grp == 2].sum() + 0.5) / ((grp == 2).sum() + 1)) / ((y_b[grp == 0].sum() + 0.5) / ((grp == 0).sum() + 1))
    bs = []
    for _ in range(N_BOOT_R):
        k = rng.integers(0, sel.sum(), sel.sum())
        g_k, y_k = grp[k], y_b[k]
        bs.append(((y_k[g_k == 2].sum() + 0.5) / ((g_k == 2).sum() + 1)) / ((y_k[g_k == 0].sum() + 0.5) / ((g_k == 0).sum() + 1)))
    ci_lo, ci_hi = np.percentile(bs, [2.5, 97.5])
    # Mortality percentages would give back a small number of deaths: hide both if either tertile has one
    small = any(0 < y_b[grp == g].sum() < MIN_CELL for g in (0, 2))
    n_death = int(y_b.sum())
    d_txt = f"<{MIN_CELL}" if 0 < n_death < MIN_CELL else f"{n_death:,}"
    rows_b.append({"band": f"{a_lo}-{a_hi}", "n": int(sel.sum()), "deaths": d_txt.replace(",", ""),
                   "mort_low_pct": np.nan if small else 100 * y_b[grp == 0].mean(),
                   "mort_high_pct": np.nan if small else 100 * y_b[grp == 2].mean(), "ratio": ratio, "lo": ci_lo, "hi": ci_hi})
    ax.set_title(f"Age {a_lo}–{a_hi}: {d_txt} deaths\nHigh vs low: {ratio:.1f}× ({ci_lo:.1f}–{ci_hi:.1f})", fontsize=5.8)
    ax.set_xlim(0, 6); ax.set_xticks([0, 2, 4, 6])
    ax.tick_params(axis="both", labelsize=8)
axes[0].set_ylim(y_floor - 0.05 * (1 - y_floor), 1.0 + 0.02 * (1 - y_floor))
axes[0].set_ylabel("All-cause survival", fontsize=8)
for ax in axes[1:]:
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
axes[0].legend(handles=[Line2D([0], [0], color=c, lw=1.0, label=l + " " + SHS) for c, l in zip(TERT_COLORS, ["Low", "Mid", "High"])],
               loc="lower left", frameon=False, handlelength=1.2, borderaxespad=0.2)
fig.supxlabel("Years from index date", fontsize=8)
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(os.path.join(FIG_DIR, "b_km_tertiles.pdf"))
fig.savefig(os.path.join(FIG_DIR, "b_km_tertiles.png"))
plt.close(fig)
res_b = pd.DataFrame(rows_b)
res_b.to_csv(os.path.join(EVAL_DIR, "mortality_km_ratio.csv"), index=False)
print("\n" + res_b.round(3).to_string(index=False))

# -----------------------------------------------------------------------------
# 4. Correlations of S_HS with age and the clocks
# -----------------------------------------------------------------------------
rho_age = spearmanr(base_df["S_HS"], base_df["age"]).statistic
corr_rows = [{"score": "Age", "n": len(base_df), "spearman": rho_age, "spearman_age_adj": np.nan,
              "r2": np.corrcoef(base_df["S_HS"], base_df["age"])[0, 1] ** 2}]
for col in ["EMRAge", "PhenoAge"]:
    sub = cmp_df[cmp_df[col].notna()]
    X = np.column_stack([np.ones(len(sub)), sub["age"]])
    res_hs = sub["S_HS"].to_numpy() - X @ np.linalg.lstsq(X, sub["S_HS"].to_numpy(), rcond=None)[0]
    res_ck = sub[col].to_numpy() - X @ np.linalg.lstsq(X, sub[col].to_numpy(), rcond=None)[0]
    corr_rows.append({"score": col, "n": len(sub), "spearman": spearmanr(sub["S_HS"], sub[col]).statistic,
                      "spearman_age_adj": spearmanr(res_hs, res_ck).statistic, "r2": np.nan})
res_c = pd.DataFrame(corr_rows)
res_c.to_csv(os.path.join(EVAL_DIR, "mortality_ba_correlation.csv"), index=False)
print("\n" + res_c.round(3).to_string(index=False))

# -----------------------------------------------------------------------------
# 5. HR of S_HS without and with each clock
# -----------------------------------------------------------------------------
BASE_COLS = ["age", "sex", "n_obs"]
SPECS = [("S_HS", "EMRAge", []), ("+ EMRAge", "EMRAge", ["EMRAge"]),
         ("S_HS (PhenoAge set)", "PhenoAge", []), ("+ PhenoAge", "PhenoAge", ["PhenoAge"])]
rows_e = []
for label, set_col, clocks in SPECS:
    sub = cmp_df.dropna(subset=[set_col]).reset_index(drop=True)
    for c in ["S_HS"] + clocks:
        sub[f"{c}_z"] = (sub[c] - sub[c].mean()) / sub[c].std()            # standardized within the set
    pos = sub["pos"].to_numpy()
    red = BASE_COLS + [f"{c}_z" for c in clocks]
    for name, (y_o, t_o, ar_o) in outcomes.items():
        keep = ar_o[pos] & (t_o[pos] > 0)
        E = y_o[pos][keep]
        if E.sum() < MIN_EV:
            print(f"{label} | {name}: fewer than {MIN_EV} events, skipped")
            continue
        dd = sub.loc[keep, red + ["S_HS_z"]].assign(T=t_o[pos][keep], E=E)
        cph_full = CoxPHFitter().fit(dd, duration_col="T", event_col="E")
        cph_red = CoxPHFitter().fit(dd.drop(columns="S_HS_z"), duration_col="T", event_col="E")
        lrt = 2 * (cph_full.log_likelihood_ - cph_red.log_likelihood_)
        ci = np.exp(cph_full.confidence_intervals_.loc["S_HS_z"]).to_numpy()
        rows_e.append({"model": label, "set": set_col, "outcome": name, "n": int(keep.sum()), "n_ev": int(E.sum()),
                       "HR": float(np.exp(cph_full.params_["S_HS_z"])), "lo": ci[0], "hi": ci[1], "p_lrt": float(chi2.sf(lrt, 1)),
                       "dC": cph_full.concordance_index_ - cph_red.concordance_index_})
res_e = pd.DataFrame(rows_e)

# Attenuation of log HR relative to the model without the clock in the same persons
ref_hr = res_e[res_e["model"].isin(["S_HS", "S_HS (PhenoAge set)"])].set_index(["set", "outcome"])["HR"]
res_e["attenuation_pct"] = [100 * (1 - np.log(r.HR) / np.log(ref_hr[(r.set, r.outcome)])) if r.model.startswith("+") else 0.0
                            for r in res_e.itertuples()]
res_e.to_csv(os.path.join(EVAL_DIR, "mortality_ba_age_related_disease_hr.csv"), index=False)
print("\n" + res_e.round(3).to_string(index=False))

# -----------------------------------------------------------------------------
# 6. Head to head: HR per SD of each score in the same persons
# -----------------------------------------------------------------------------
rows_h, set_n = [], {}
for set_name, scores in {"EMRAge set": ["S_HS", "EMRAge"], "PhenoAge set": ["S_HS", "EMRAge", "PhenoAge"]}.items():
    sub = cmp_df.dropna(subset=[s for s in scores if s != "S_HS"]).reset_index(drop=True)
    set_n[set_name] = len(sub)
    pos = sub["pos"].to_numpy()
    for name, (y_o, t_o, ar_o) in outcomes.items():
        keep = ar_o[pos] & (t_o[pos] > 0)
        E = y_o[pos][keep]
        if E.sum() < MIN_EV:
            continue
        base = sub.loc[keep, BASE_COLS].assign(T=t_o[pos][keep], E=E)
        for s in scores:
            z = (sub[s] - sub[s].mean()) / sub[s].std()                    # standardized within the set
            cph = CoxPHFitter().fit(base.assign(z=z[keep].to_numpy()), duration_col="T", event_col="E")
            ci = np.exp(cph.confidence_intervals_.loc["z"]).to_numpy()
            rows_h.append({"set": set_name, "outcome": name, "score": s, "n": int(keep.sum()), "n_ev": int(E.sum()),
                           "HR": float(np.exp(cph.params_["z"])), "lo": ci[0], "hi": ci[1],
                           "p": float(cph.summary.loc["z", "p"]), "C": cph.concordance_index_})
res_h = pd.DataFrame(rows_h)
res_h.to_csv(os.path.join(EVAL_DIR, "mortality_ba_age_headtohead_hr.csv"), index=False)
print("\n" + res_h.pivot_table(index="outcome", columns=["set", "score"], values="HR").round(2).to_string())

# -----------------------------------------------------------------------------
# 7. Figure c: S_HS against age and the clocks
# -----------------------------------------------------------------------------
FIG_C = (4.40, 1.70)
r_c = res_c.set_index("score")["spearman"]
panels = [(base_df["age"].to_numpy(), base_df["S_HS"].to_numpy(), "Chronological age (years)", rho_age)]
for col in ["EMRAge", "PhenoAge"]:
    sub = cmp_df[cmp_df[col].notna()]
    panels.append((sub[col].to_numpy(), sub["S_HS"].to_numpy(), f"{col} (years)", r_c[col]))
y_lo, y_hi = np.percentile(base_df["S_HS"], [0.2, 99.8])
Y_LIM = (y_lo - 0.15 * (y_hi - y_lo), y_hi + 0.18 * (y_hi - y_lo))
fig, axes = plt.subplots(1, 3, figsize=FIG_C, sharey=True)
fig.subplots_adjust(left=0.42 / FIG_C[0], right=0.995, bottom=0.36 / FIG_C[1], top=1 - 0.18 / FIG_C[1], wspace=0.10)
hbs = []
for ax, (x, y, xlab, rho) in zip(axes, panels):
    x_lo, x_hi = np.percentile(x, [0.5, 99.5])
    xlim = (x_lo - 0.05 * (x_hi - x_lo), x_hi + 0.05 * (x_hi - x_lo))
    # Regular hexagons 0.045 inches wide in every panel; colour = share of the persons in the panel
    box = ax.get_position()
    w_in, h_in = box.width * FIG_C[0], box.height * FIG_C[1]
    nx = int(round(w_in / 0.045))
    ny = max(1, int(round(nx * h_in / (np.sqrt(3) * w_in))))
    hbs.append(ax.hexbin(x, y, C=np.full(len(x), 1.0 / len(x)), reduce_C_function=np.sum, gridsize=(nx, ny),
                         extent=(*xlim, *Y_LIM), cmap="Blues", mincnt=1, linewidths=0))
    xs = np.linspace(*np.percentile(x, [1, 99]), 50)
    ax.plot(xs, np.polyval(np.polyfit(x, y, 1), xs), color=INK, lw=0.8)
    ax.text(0.03, 0.97, f"ρ = {rho:.2f}", transform=ax.transAxes, va="top", fontsize=8, color=INK2)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlab, fontsize=8)
vals = np.concatenate([h.get_array() for h in hbs])
for h in hbs:
    h.set_norm(LogNorm(vmin=vals[vals > 0].min(), vmax=vals.max()))
axes[0].set_ylim(*Y_LIM)
axes[0].set_ylabel(SHS, fontsize=8)
fig.savefig(os.path.join(FIG_DIR, "c_age_clocks.pdf"))
fig.savefig(os.path.join(FIG_DIR, "c_age_clocks.png"))
plt.close(fig)

# -----------------------------------------------------------------------------
# 8. Figure d: HR of S_HS without and with each clock
#    Outcomes whose clock-free estimate includes 1 are left out, as in GH08; mortality always stays
# -----------------------------------------------------------------------------
SHOW = {"S_HS": (SHS, "#2a78d6", "o"), "+ EMRAge": ("control EMRAge", "#eb6834", "s"), "+ PhenoAge": ("control PhenoAge", "#1baf7a", "^")}
b_e = res_e[res_e["model"] == "S_HS"].sort_values("HR", ascending=False)
rows_show = ["All-cause mortality"] + [r.outcome for r in b_e.itertuples() if r.outcome != "All-cause mortality" and r.lo > 1]
print("\nleft out of figure d (95% CI of S_HS includes 1):", [o for o in b_e["outcome"] if o not in rows_show])
fig, ax = plt.subplots(figsize=(4.0, 1.70))
for k, (m, (lab, col, mk)) in enumerate(SHOW.items()):
    r = res_e[res_e["model"] == m].set_index("outcome").reindex(rows_show)
    yy = np.arange(len(rows_show)) + (k - 1) * 0.24
    ok = r["HR"].notna().to_numpy()
    ax.hlines(yy[ok], r["lo"][ok], r["hi"][ok], color=col, lw=1.0)
    ax.scatter(r["HR"][ok], yy[ok], color=col, marker=mk, s=10, zorder=3, edgecolor="white", linewidth=0.3)
shown = res_e[res_e["model"].isin(SHOW) & res_e["outcome"].isin(rows_show)]
lim = (min(shown["lo"].min(), 1) * 0.9, shown["hi"].max() * 1.1)
ticks = [t for t in [0.5, 0.75, 1, 1.5, 2, 3, 4, 6] if lim[0] <= t <= lim[1]]
ax.set_xscale("log")
ax.set_xlim(*lim)
ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
ax.xaxis.set_minor_locator(NullLocator())
ax.axvline(1, ls="--", color="0.6", lw=0.6)
ax.axhline(0.5, color="0.85", lw=0.5)
ax.set_yticks(np.arange(len(rows_show))); ax.set_yticklabels(rows_show)
ax.set_ylim(len(rows_show) - 0.5, -0.5)
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_xlabel("HR per SD of " + SHS + " (95% CI)", fontsize=8)
ax.legend(handles=[Line2D([0], [0], color=c, marker=m, lw=1.0, ms=3.5, markeredgecolor="white", label=l) for l, c, m in SHOW.values()],
          loc="lower right", frameon=False, handlelength=1.4, borderaxespad=0.0, labelspacing=0.3)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(FIG_DIR, "d_shs_beyond_clocks.pdf"))
fig.savefig(os.path.join(FIG_DIR, "d_shs_beyond_clocks.png"))
plt.close(fig)

# -----------------------------------------------------------------------------
# 9. Appendix figure: S_HS, EMRAge and PhenoAge in the same persons
# -----------------------------------------------------------------------------
rows_ap = ["All-cause mortality"] + [o for o in b_e["outcome"] if o != "All-cause mortality"]
OFF = {2: [-0.15, 0.15], 3: [-0.25, 0.0, 0.25]}
x_lo, x_hi = min(res_h["lo"].min(), 1.0) * 0.92, res_h["hi"].max() * 1.08
ticks = [t for t in [0.5, 0.75, 1, 1.5, 2, 3, 4, 6] if x_lo <= t <= x_hi]
fig, axes = plt.subplots(1, 2, figsize=(5.2, 0.20 * len(rows_ap) + 0.75), sharey=True)
for ax, (set_name, scores) in zip(axes, {"EMRAge set": ["S_HS", "EMRAge"], "PhenoAge set": ["S_HS", "EMRAge", "PhenoAge"]}.items()):
    dat = res_h[res_h["set"] == set_name]
    for s, off in zip(scores, OFF[len(scores)]):
        r = dat[dat["score"] == s].set_index("outcome").reindex(rows_ap)
        yy, ok = np.arange(len(rows_ap)) + off, r["HR"].notna().to_numpy()
        ax.hlines(yy[ok], r["lo"][ok], r["hi"][ok], color=STYLE[s][1], lw=0.9)
        ax.scatter(r["HR"][ok], yy[ok], color=STYLE[s][1], marker=STYLE[s][2], s=8, zorder=3, edgecolor="white", linewidth=0.3)
    # Number of events right of the panel
    ev = dat.groupby("outcome")["n_ev"].first()
    for k, o in enumerate(rows_ap):
        ax.text(1.03, k, f"{int(ev[o]):,}" if o in ev.index else "–", transform=ax.get_yaxis_transform(), va="center", fontsize=5.5, color=INK2)
    ax.text(1.03, -0.9, "Events", transform=ax.get_yaxis_transform(), va="center", fontsize=5.5, color=INK2)
    ax.set_title(f"{set_name} (n = {set_n[set_name]:,})", fontsize=7.5, loc="left", color=INK)
    ax.axvline(1, ls="--", color="0.6", lw=0.6)
    ax.axhline(0.5, color="0.85", lw=0.5)
    ax.set_xscale("log")
    ax.set_xlim(x_lo, x_hi)
    ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("HR per SD of score (95% CI)", fontsize=8)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
axes[0].set_yticks(range(len(rows_ap))); axes[0].set_yticklabels(rows_ap)
axes[0].set_ylim(len(rows_ap) - 0.5, -1.3)
axes[1].legend(handles=[Line2D([0], [0], color=c, marker=m, lw=0.9, ms=3, markeredgecolor="white", label=l) for l, c, m in STYLE.values()],
               loc="lower right", frameon=False, handlelength=1.4, borderaxespad=0.2, labelspacing=0.3)
fig.tight_layout(pad=0.3, w_pad=1.2)
fig.savefig(os.path.join(FIG_DIR, "appendix_headtohead.pdf"))
fig.savefig(os.path.join(FIG_DIR, "appendix_headtohead.png"))
plt.close(fig)
print(f"[DONE] {os.path.normpath(EVAL_DIR)}")
