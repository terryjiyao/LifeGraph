#!/usr/bin/env python
# =============================================================================
# Step 06: performance of LifeGraph in this cohort; needs the outcomes of steps 02 and 04
#   Metrics follow all_of_us/GH07b_eval_lifegraph.ipynb:
#   - C-td: time-dependent C-index (Antolini) per node, overall and by ancestry
#   - truncated C-index at 1-6 years (risk by year t, follow-up cut at t)
#   - prevalence ratio: observed incidence in the top vs bottom decile of six-year risk
#   - health score S_HS: C-index for mortality, alone and with age, sex and N_obs, and hazard ratios for
#     incident age-related diseases adjusted for age, sex and N_obs, as in all_of_us/GH08
#     N_obs = number of target diseases diagnosed on or before the index date
#   Follow-up is cut at the longest follow-up of the AoU training data.
# Usage : python 06_evaluate.py config.yaml      (after step 05 with the same config)
# Output: <output_dir>/results/<run>/evaluation/
#   All files hold aggregate results only, and small counts are hidden. Check the rules of your institution
#   before sharing this folder; the other output folders hold individual-level data and must stay local.
# =============================================================================

import os
import sys
import json
import numpy as np
import pandas as pd
import yaml
from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceError
from lifelines.utils import concordance_index
from pycox.evaluation import EvalSurv
from scipy.stats import chi2

# -----------------------------------------------------------------------------
# 0. Config
# -----------------------------------------------------------------------------
CONFIG_PATH = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
BASE = os.path.dirname(CONFIG_PATH)
with open(CONFIG_PATH) as f:
    cfg = yaml.safe_load(f)
RUN = cfg["model"]["run"]
OUT_DIR = os.path.join(BASE, cfg["output_dir"])
GRAPH_DIR = os.path.join(OUT_DIR, "graph")
RESULT_DIR = os.path.join(OUT_DIR, "results", RUN)
EVAL_DIR = os.path.join(RESULT_DIR, "evaluation")
if not os.path.exists(os.path.join(GRAPH_DIR, "y.npy")):
    sys.exit("[ERROR] no outcomes: give date_of_death, last_ehr_date and admin_cutoff, then run steps 02-05 again")
os.makedirs(EVAL_DIR, exist_ok=True)

MIN_EVENTS = cfg["evaluation"]["min_events"]
MIN_EVENTS_ANCESTRY = cfg["evaluation"]["min_events_ancestry"]
N_BOOT = cfg["evaluation"]["n_bootstrap"]
MIN_CELL = cfg["evaluation"]["min_cell_count"]
HIDDEN = f"<{MIN_CELL}"
ANCESTRIES = ["EUR", "EAS", "AFR", "AMR"]
TAU = 6.0
with open(os.path.join(BASE, cfg["repo"]["model_dir"], RUN, "config.json")) as f:
    time_grid = np.array(json.load(f)["time_grid"])
T_CAP = float(time_grid[-1])                # longest follow-up in the AoU training data

# -----------------------------------------------------------------------------
# 1. Predictions, outcomes and person data in the same row order
# -----------------------------------------------------------------------------
pred = np.load(os.path.join(RESULT_DIR, "dsm_params.npz"))
node_list = pred["node_list"].tolist()
N_NODES = len(node_list)
DEATH_IDX = N_NODES - 1
row_index = pd.read_csv(os.path.join(GRAPH_DIR, "row_index.tsv"), sep="\t", dtype=str, keep_default_na=False)
assert np.array_equal(pred["person_id"], row_index["person_id"].to_numpy(dtype=str)), "run step 05 again: persons do not match"

x_person = np.load(os.path.join(GRAPH_DIR, "x_person.npy")).astype(np.float64)
n_obs_window = (np.load(os.path.join(GRAPH_DIR, "x_node.npy"), mmap_mode="r")[:, :DEATH_IDX, 0] == 1).sum(axis=1)
age, male, ancestry = x_person[:, 0], x_person[:, 1] == 1, row_index["ancestry"].to_numpy()
covered = pd.read_csv(os.path.join(OUT_DIR, "cohort", "icd_coverage.csv"))["covered"].tolist() + [True]
n_samples = len(row_index)

# Cut follow-up at T_CAP; later events count as censored
valid = np.load(os.path.join(GRAPH_DIR, "mask.npy")) == 1
time = np.load(os.path.join(GRAPH_DIR, "tte.npy")).astype(np.float64)
event = (np.load(os.path.join(GRAPH_DIR, "y.npy")) == 1) & valid & (time <= T_CAP)

# N_obs: target diseases diagnosed on or before the index date, from the diagnosis dates
#   (the at-risk mask cannot give it: persons without follow-up after the index date are at risk for no disease)
INDEX_DATE = pd.Timestamp(cfg["design"]["index_date"], tz="UTC")
target_set, prev_parts = set(node_list[:DEATH_IDX]), []
for blk in pd.read_csv(os.path.join(BASE, cfg["input"]["diagnosis"]), sep="\t", dtype=str,
                       usecols=["person_id", "icd10", "date"], chunksize=5_000_000):
    blk["icd"] = blk["icd10"].str.upper().str.strip().str[:3]
    blk["date"] = pd.to_datetime(blk["date"], format="ISO8601", utc=True)
    blk = blk[blk["icd"].isin(target_set) & (blk["date"] <= INDEX_DATE)]
    prev_parts.append(blk[["person_id", "icd"]].drop_duplicates())
prev = pd.concat(prev_parts).drop_duplicates().groupby("person_id").size()
n_obs = row_index["person_id"].map(prev).fillna(0).to_numpy(dtype=np.int64)

# Check: for persons with follow-up, N_obs equals the number of diseases outside the risk set
has_followup = valid[:, :DEATH_IDX].any(axis=1)
assert np.array_equal(n_obs[has_followup], (~valid[has_followup, :DEATH_IDX]).sum(axis=1)), "N_obs does not match the outcome masks"
print(f"N_obs: median {np.median(n_obs):.0f} | persons without follow-up after the index date: {int((~has_followup).sum()):,}")
time = np.minimum(time, T_CAP)
print(f"run: {RUN} | persons: {n_samples:,} | follow-up cut at {T_CAP:.2f} years")

# Weibull mixture: S(t) = sum_k pi_k exp(-(lambda_k t)^kappa_k)
gate = pred["gate"].astype(np.float64)
pi = np.exp(gate - gate.max(axis=2, keepdims=True))
pi = pi / pi.sum(axis=2, keepdims=True)
kappa, lam = np.exp(pred["shape"].astype(np.float64)), np.exp(pred["scale"].astype(np.float64))

# -----------------------------------------------------------------------------
# 2. Table 1; counts below the limit are hidden
# -----------------------------------------------------------------------------
meta = pd.DataFrame({"ancestry": ancestry, "age": age, "male": male, "n_obs": n_obs_window,
                     "n_incident": event[:, :DEATH_IDX].sum(axis=1), "death": event[:, DEATH_IDX]})
table1 = {}
for a in ANCESTRIES + ["All"]:
    g = meta if a == "All" else meta[meta["ancestry"] == a]
    if 0 < len(g) < MIN_CELL:
        table1[a] = {"N (%)": HIDDEN}
    elif len(g):
        q_obs, q_inc = g["n_obs"].quantile([0.5, 0.25, 0.75]), g["n_incident"].quantile([0.5, 0.25, 0.75])
        n_male, n_death = int(g["male"].sum()), int(g["death"].sum())
        table1[a] = {
            "N (%)": f"{len(g):,} ({len(g) / n_samples:.1%})",
            "Age at index, mean (SD)": f"{g['age'].mean():.1f} ({g['age'].std():.1f})",
            "Male, N (%)": HIDDEN if min(n_male, len(g) - n_male) < MIN_CELL else f"{n_male:,} ({n_male / len(g):.1%})",
            "Observed diagnoses, median [IQR]": "{:.0f} [{:.0f}-{:.0f}]".format(*q_obs),
            "Incident diagnoses, median [IQR]": "{:.0f} [{:.0f}-{:.0f}]".format(*q_inc),
            "Deaths, N (%)": HIDDEN if 0 < n_death < MIN_CELL else f"{n_death:,} ({n_death / len(g):.2%})",
        }
table1 = pd.DataFrame(table1)

# One hidden group could be recovered from the total: hide the smallest other group as well
counts = {"N (%)": meta.groupby("ancestry").size(), "Male, N (%)": meta.groupby("ancestry")["male"].sum(),
          "Deaths, N (%)": meta.groupby("ancestry")["death"].sum()}
for row_name, n_group in counts.items():
    groups = [a for a in ANCESTRIES if a in table1.columns]
    hidden = [a for a in groups if table1.loc[row_name, a] == HIDDEN or pd.isna(table1.loc[row_name, a])]
    shown = [a for a in groups if a not in hidden and n_group[a] > 0]
    if len(hidden) == 1 and shown:
        table1.loc[row_name, min(shown, key=lambda a: n_group[a])] = "hidden"
table1.index.name = "characteristic"
table1.to_csv(os.path.join(EVAL_DIR, "table1.csv"))
print(table1.to_string())

# -----------------------------------------------------------------------------
# 3. C-td per node, overall and by ancestry
# -----------------------------------------------------------------------------
ctd_rows, anc_rows = [], []
for i, icd in enumerate(node_list):
    rows = valid[:, i]
    n_event = int(event[rows, i].sum())
    ctd = np.nan
    if n_event >= MIN_EVENTS:
        # Survival curves on the training time grid: [time, person]
        surv = np.einsum("nk,nkt->tn", pi[rows, i], np.exp(-np.power(lam[rows, i, :, None] * time_grid, kappa[rows, i, :, None])))
        surv = np.clip(surv, 0.0, 1.0).astype(np.float32)
        ctd = EvalSurv(pd.DataFrame(surv, index=time_grid), time[rows, i], event[rows, i]).concordance_td(method="antolini")
    status = "evaluated" if n_event >= MIN_EVENTS else ("no record in cohort" if not covered[i] else "too few events")
    ctd_rows.append({"icd": icd, "n_valid": int(rows.sum()), "n_event": n_event, "ctd": ctd, "status": status})

    for a in ANCESTRIES:
        sel = ancestry[rows] == a
        n_event_a = int(event[rows, i][sel].sum())
        ctd_a = np.nan
        if n_event_a >= max(MIN_EVENTS_ANCESTRY, MIN_EVENTS):
            ctd_a = EvalSurv(pd.DataFrame(surv[:, sel], index=time_grid), time[rows, i][sel], event[rows, i][sel]).concordance_td(method="antolini")
        anc_rows.append({"icd": icd, "ancestry": a, "n_event": n_event_a, "ctd": ctd_a})
    if i % 50 == 0:
        print(f"[INFO] C-td: node {i + 1} / {N_NODES}")
ctd_df, ctd_anc = pd.DataFrame(ctd_rows), pd.DataFrame(anc_rows)

# The death node is reported separately from the diseases
disease = ctd_df.loc[ctd_df["icd"] != "DEATH", "ctd"].dropna()
print(f"C-td: {len(disease)} diseases evaluated | mean {disease.mean():.4f}, median {disease.median():.4f} | DEATH {ctd_df['ctd'].iloc[-1]:.4f}")
print(ctd_df["status"].value_counts().to_string())

# Rows by ancestry are kept only where C-td was computed, so no small count is left in that table
ctd_out = ctd_df.copy()
for c in ["n_valid", "n_event"]:
    ctd_out[c] = [HIDDEN if 0 < v < MIN_CELL else v for v in ctd_out[c]]
ctd_out.to_csv(os.path.join(EVAL_DIR, "ctd.csv"), index=False)
total_event = ctd_anc.groupby("icd")["n_event"].sum()
ctd_anc = ctd_anc.dropna(subset=["ctd"]).copy()
# A small count could be recovered as total minus the groups shown: hide the smallest group shown in that case
rest = total_event - ctd_anc.groupby("icd")["n_event"].sum().reindex(total_event.index, fill_value=0)
risky = ctd_anc["icd"].map(rest).between(1, MIN_CELL - 1)
smallest = ctd_anc.groupby("icd")["n_event"].transform("min") == ctd_anc["n_event"]
ctd_anc["n_event"] = ctd_anc["n_event"].astype(object).mask(risky & smallest, "hidden")
ctd_anc.to_csv(os.path.join(EVAL_DIR, "ctd_by_ancestry.csv"), index=False)

# -----------------------------------------------------------------------------
# 4. Truncated C-index at 1-6 years (no event counts: differences between years would reveal small counts)
# -----------------------------------------------------------------------------
trunc_rows = []
for t_star in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]:
    risk_t = 1.0 - (pi * np.exp(-np.power(lam * t_star, kappa))).sum(axis=2)
    for i, icd in enumerate(node_list):
        rows = valid[:, i]
        e = event[rows, i] & (time[rows, i] <= t_star)
        if e.sum() >= MIN_EVENTS:
            c = concordance_index(np.minimum(time[rows, i], t_star), -risk_t[rows, i], e)
            trunc_rows.append({"t_star": t_star, "icd": icd, "c_index": c})
trunc_df = pd.DataFrame(trunc_rows, columns=["t_star", "icd", "c_index"])
trunc_df.to_csv(os.path.join(EVAL_DIR, "truncated_cindex.csv"), index=False)
print(trunc_df[trunc_df["icd"] != "DEATH"].groupby("t_star")["c_index"].agg(["count", "mean", "median"]).round(4).to_string())

# -----------------------------------------------------------------------------
# 5. Prevalence ratio: top vs bottom decile of six-year risk (at least 100 persons and 50 cases)
# -----------------------------------------------------------------------------
risk6 = pd.read_parquet(os.path.join(RESULT_DIR, "risk_6yr.parquet"))[node_list].to_numpy()
pr_rows = []
for i, icd in enumerate(node_list):
    rows = valid[:, i]
    y = event[rows, i]
    if rows.sum() < 100 or y.sum() < max(50, MIN_EVENTS):
        continue
    pct = pd.Series(risk6[rows, i]).rank(pct=True).to_numpy()
    deciles = {"top10": y[pct > 0.90], "median10": y[(pct > 0.45) & (pct <= 0.55)], "bot10": y[pct <= 0.10]}
    row = {"icd": icd, "n_eval": int(rows.sum()), "n_case": int(y.sum()), "overall_prev": y.mean()}
    # Decile prevalences would reveal small counts, so they are left out when any decile has few cases; the ratio stays
    small = any(0 < d.sum() < MIN_CELL for d in deciles.values())
    for name, d in deciles.items():
        row[f"{name}_prev"] = np.nan if small else d.mean()
    row["prev_ratio"] = deciles["top10"].mean() / deciles["bot10"].mean() if deciles["bot10"].any() else np.nan
    pr_rows.append(row)
pr_df = pd.DataFrame(pr_rows, columns=["icd", "n_eval", "n_case", "overall_prev", "top10_prev", "median10_prev", "bot10_prev", "prev_ratio"])
pr_df.to_csv(os.path.join(EVAL_DIR, "prevalence_ratio.csv"), index=False)
pr_disease = pr_df.loc[pr_df["icd"] != "DEATH", "prev_ratio"].dropna()
print(f"prevalence ratio: {len(pr_disease)} diseases | median {pr_disease.median():.2f}")

# -----------------------------------------------------------------------------
# 6. Health score S_HS and mortality, compared with age, sex and the number of observed diagnoses (N_obs)
# -----------------------------------------------------------------------------
score = pd.read_csv(os.path.join(RESULT_DIR, "health_score.tsv"), sep="\t", dtype={"person_id": str})["S_HS"].to_numpy()
y_death, t_death = event[:, DEATH_IDX].astype(int), time[:, DEATH_IDX]
death_rows, n_death = [], int(y_death.sum())
c_score, c_age, lrt_p, dc_full = np.nan, np.nan, np.nan, {"C": np.nan, "lo": np.nan, "hi": np.nan}
if n_death >= MIN_EVENTS:
    # Same four models and names as all_of_us/GH08 panel a; with no validation set, Cox models are fit in this cohort
    cox_df = pd.DataFrame({"T": t_death, "E": y_death, "age": age, "sex": male.astype(int), "n_obs": n_obs, "shs": score})
    specs = {"age": ["age"], "age + sex + n_obs": ["age", "sex", "n_obs"], "shs": ["shs"],
             "shs + age + sex + n_obs": ["shs", "age", "sex", "n_obs"]}
    fits, risk_score = {}, {}
    for name, cols in specs.items():
        fits[name] = CoxPHFitter().fit(cox_df[["T", "E"] + cols], duration_col="T", event_col="E")
        risk_score[name] = fits[name].predict_log_partial_hazard(cox_df[cols]).to_numpy()
    # Single scores are used as they are: a Cox fit would turn a score around that points the wrong way
    risk_score["age"], risk_score["shs"] = age, score

    # Paired bootstrap: every model is scored on the same resampled persons
    rng = np.random.default_rng(0)
    boot = {name: [] for name in specs}
    for _ in range(N_BOOT):
        b = rng.integers(0, n_samples, n_samples)
        for name in specs:
            boot[name].append(concordance_index(t_death[b], -risk_score[name][b], y_death[b]))
    c_hat = {name: concordance_index(t_death, -risk_score[name], y_death) for name in specs}
    for name in specs:
        death_rows.append({"type": "C_index", "model": name, "group": "All", "n": n_samples, "n_death": n_death,
                           "C": c_hat[name], "lo": np.percentile(boot[name], 2.5), "hi": np.percentile(boot[name], 97.5)})
    # Paired Delta C: S_HS alone vs age alone; full model vs covariates without S_HS
    for new, ref in [("shs", "age"), ("shs + age + sex + n_obs", "age + sex + n_obs")]:
        d_boot = np.array(boot[new]) - np.array(boot[ref])
        death_rows.append({"type": "delta_C", "model": f"{new} vs {ref}", "group": "All", "n": n_samples, "n_death": n_death,
                           "C": c_hat[new] - c_hat[ref], "lo": np.percentile(d_boot, 2.5), "hi": np.percentile(d_boot, 97.5)})
    c_age, c_score = c_hat["age"], c_hat["shs"]
    dc_full = death_rows[-1]

    # S_HS alone within each ancestry group
    for a in ANCESTRIES:
        sel = ancestry == a
        if y_death[sel].sum() >= MIN_EVENTS:
            death_rows.append({"type": "C_index", "model": "shs", "group": a, "n": int(sel.sum()), "n_death": int(y_death[sel].sum()),
                               "C": concordance_index(t_death[sel], -score[sel], y_death[sel])})

    lrt = 2 * (fits["shs + age + sex + n_obs"].log_likelihood_ - fits["age + sex + n_obs"].log_likelihood_)
    lrt_p = chi2.sf(lrt, 1)
    print(f"likelihood ratio test, S_HS added to age + sex + N_obs: chi2 = {lrt:.1f}, p = {lrt_p:.2e}")
else:
    print(f"mortality: fewer than {MIN_EVENTS} deaths, not evaluated")
death_df = pd.DataFrame(death_rows, columns=["type", "model", "group", "n", "n_death", "C", "lo", "hi"])
death_df["n_boot"] = np.where(death_df["group"] == "All", N_BOOT, 0)
# Hide the group sizes that Table 1 hides
for j in death_df.index[death_df["group"] != "All"]:
    a = death_df.loc[j, "group"]
    for c, row_name in {"n": "N (%)", "n_death": "Deaths, N (%)"}.items():
        if table1.loc[row_name, a] in (HIDDEN, "hidden"):
            death_df[c] = death_df[c].astype(object)
            death_df.loc[j, c] = "hidden"
death_df.to_csv(os.path.join(EVAL_DIR, "mortality_cindex.csv"), index=False)
print(death_df.round(4).to_string(index=False))

# -----------------------------------------------------------------------------
# 7. S_HS and incident age-related diseases (disease set of Argentieri et al. 2024, as in all_of_us/GH08)
#    Cox models adjusted for age, sex and N_obs
# -----------------------------------------------------------------------------
AGE_RELATED = {"All-cause mortality": ["DEATH"], "Ischemic heart disease": ["I20", "I21", "I22", "I23", "I24", "I25"],
               "Ischemic stroke": ["I63"], "Type 2 diabetes": ["E11"], "Chronic kidney disease": ["N18"], "COPD": ["J43", "J44"],
               "Chronic liver disease": ["K70", "K73", "K74", "K76"], "All-cause dementia": ["F01", "F02", "F03", "G30"],
               "Alzheimer's disease": ["G30"], "Parkinson's disease": ["G20"], "Osteoarthritis": ["M15", "M16", "M17", "M18", "M19"],
               "Rheumatoid arthritis": ["M05", "M06"]}
z = (score - score.mean()) / score.std()
tertile = np.digitize(score, np.percentile(score, [100 / 3, 200 / 3]))
hr_rows = []
for name, codes in AGE_RELATED.items():
    idx = [node_list.index(c) for c in codes if c in node_list]
    if not idx:
        continue
    # At risk: free of every component; event: the first component diagnosed
    rows = valid[:, idx].all(axis=1)
    e = event[:, idx].any(axis=1)
    t = np.where(e, np.where(event[:, idx], time[:, idx], np.inf).min(axis=1), time[:, idx].min(axis=1))
    if e[rows].sum() < MIN_EVENTS:
        print(f"{name}: fewer than {MIN_EVENTS} events, skipped")
        continue
    d = pd.DataFrame({"T": t[rows], "E": e[rows].astype(int), "age": age[rows], "sex": male[rows].astype(int), "n_obs": n_obs[rows]})
    try:
        per_sd = CoxPHFitter().fit(d.assign(z=z[rows]), duration_col="T", event_col="E").summary.loc["z"]
        high = CoxPHFitter().fit(d.assign(mid=(tertile[rows] == 1).astype(int), high=(tertile[rows] == 2).astype(int)),
                                 duration_col="T", event_col="E").summary.loc["high"]
    except ConvergenceError:
        print(f"{name}: Cox model did not converge, skipped")
        continue
    hr_rows.append({"outcome": name, "icd": ",".join(node_list[j] for j in idx), "n": int(rows.sum()), "n_event": int(e[rows].sum()),
                    "hr_per_sd": per_sd["exp(coef)"], "low": per_sd["exp(coef) lower 95%"], "high": per_sd["exp(coef) upper 95%"], "p": per_sd["p"],
                    "hr_top_vs_bottom_tertile": high["exp(coef)"], "low_tertile": high["exp(coef) lower 95%"], "high_tertile": high["exp(coef) upper 95%"]})
hr_df = pd.DataFrame(hr_rows, columns=["outcome", "icd", "n", "n_event", "hr_per_sd", "low", "high", "p",
                                       "hr_top_vs_bottom_tertile", "low_tertile", "high_tertile"])
hr_df.to_csv(os.path.join(EVAL_DIR, "age_related_disease_hr.csv"), index=False)
print(hr_df.round(3).to_string(index=False))

# -----------------------------------------------------------------------------
# 8. One-page summary
# -----------------------------------------------------------------------------
trunc6 = trunc_df[(trunc_df["t_star"] == 6.0) & (trunc_df["icd"] != "DEATH")]["c_index"]
summary = pd.Series({
    "cohort": cfg["cohort_name"], "model_run": RUN, "n_persons": n_samples, "followup_cap_years": round(T_CAP, 4),
    "diseases_evaluated": len(disease), "ctd_mean": disease.mean(), "ctd_median": disease.median(), "ctd_death": ctd_df["ctd"].iloc[-1],
    "truncated_cindex_6yr_mean": trunc6.mean(), "prevalence_ratio_median": pr_disease.median(),
    "mortality_cindex_S_HS": c_score, "mortality_cindex_age": c_age,
    "mortality_delta_c_full_vs_covariates": dc_full["C"], "lrt_p_S_HS_added_to_age_sex_n_obs": lrt_p,
    "min_events": MIN_EVENTS, "min_cell_count": MIN_CELL,
}, name="value")
summary.to_csv(os.path.join(EVAL_DIR, "summary.csv"), index_label="item")
print(f"aggregate results: {os.path.normpath(EVAL_DIR)}")
