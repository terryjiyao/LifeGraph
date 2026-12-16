#!/usr/bin/env python
# =============================================================================
# Step 02: build df_cohort.parquet from person.tsv and diagnosis.tsv
#   (same rules as all_of_us/GH01_build_cohort.ipynb)
#   - persons: Female/Male, ancestry EUR/EAS/AFR/AMR, complete PRS, alive at the index date,
#     and at least one of the 199 target ICDs in the observation window
#   - per ICD: diagnosis in the observation window and years before the index date
#   - with follow-up data: at-risk flag, event label and time to event per ICD and for DEATH
# Usage : python 02_build_cohort.py config.yaml
# Output: <output_dir>/cohort/df_cohort.parquet, cohort_flow.csv, icd_coverage.csv
# =============================================================================

import os
import sys
import json
import numpy as np
import pandas as pd
import yaml

# -----------------------------------------------------------------------------
# 0. Config
# -----------------------------------------------------------------------------
CONFIG_PATH = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
BASE = os.path.dirname(CONFIG_PATH)
with open(CONFIG_PATH) as f:
    cfg = yaml.safe_load(f)
REF_DIR = os.path.join(BASE, cfg["repo"]["reference_dir"])
COHORT_DIR = os.path.join(BASE, cfg["output_dir"], "cohort")
os.makedirs(COHORT_DIR, exist_ok=True)

OBS_START = pd.Timestamp(cfg["design"]["obs_start"], tz="UTC")
OBS_END = pd.Timestamp(cfg["design"]["obs_end"], tz="UTC")
INDEX_DATE = pd.Timestamp(cfg["design"]["index_date"], tz="UTC")
SECONDS_PER_YEAR = 365.25 * 24 * 60 * 60
PRS_MODELS = ["C+T-pseudo", "lassosum2-pseudo", "LDpred2-pseudo"]
ANCESTRIES = ["EUR", "EAS", "AFR", "AMR"]
with open(os.path.join(REF_DIR, "target_icd_list.json")) as f:
    target_icd_list = json.load(f)

# -----------------------------------------------------------------------------
# 1. Persons; every filter is counted
# -----------------------------------------------------------------------------
person = pd.read_csv(os.path.join(BASE, cfg["input"]["person"]), sep="\t", dtype=str)
for c in ["date_of_birth", "date_of_death", "last_ehr_date"]:
    if c in person.columns:
        person[c] = pd.to_datetime(person[c], format="ISO8601", utc=True)
HAS_OUTCOME = {"date_of_death", "last_ehr_date"} <= set(person.columns) and cfg["admin_cutoff"] is not None
flow = [("person.tsv", len(person))]

person = person[person["sex_at_birth"].isin(["Female", "Male"])]
flow.append(("sex at birth Female/Male", len(person)))
person = person[person["ancestry"].isin(ANCESTRIES)]
flow.append(("ancestry EUR/EAS/AFR/AMR", len(person)))

# Complete PRS for all 199 ICDs and 3 methods
prs_cols = [f"{icd}_prs_{m}" for icd in target_icd_list for m in PRS_MODELS]
prs = pd.read_parquet(os.path.join(BASE, cfg["input"]["prs"]), columns=["person_id"] + prs_cols)
prs_ids = set(prs.loc[np.isfinite(prs[prs_cols].to_numpy(dtype=np.float64)).all(axis=1), "person_id"].astype(str))
del prs
person = person[person["person_id"].isin(prs_ids)]
flow.append(("complete PRS", len(person)))

# Persons who died on or before the index date have no prediction period
if "date_of_death" in person.columns:
    person = person[~(person["date_of_death"] <= INDEX_DATE)]
flow.append(("alive at the index date", len(person)))

# -----------------------------------------------------------------------------
# 2. Diagnoses: earliest date per person and target ICD-10 root (E11.9 -> E11)
# -----------------------------------------------------------------------------
person_ids = set(person["person_id"])
parts = []
for blk in pd.read_csv(os.path.join(BASE, cfg["input"]["diagnosis"]), sep="\t", dtype=str,
                       usecols=["person_id", "icd10", "date"], chunksize=5_000_000):
    blk["icd"] = blk["icd10"].str.upper().str.strip().str[:3]
    blk = blk[blk["person_id"].isin(person_ids) & blk["icd"].isin(target_icd_list)].copy()
    blk["date"] = pd.to_datetime(blk["date"], format="ISO8601", utc=True)
    parts.append(blk.groupby(["person_id", "icd"], as_index=False)["date"].min())
dx = pd.concat(parts, ignore_index=True).groupby(["person_id", "icd"], as_index=False)["date"].min()

# Inclusion: at least one target ICD first recorded in the observation window
in_window = (dx["date"] >= OBS_START) & (dx["date"] < OBS_END)
include_ids = set(dx.loc[in_window, "person_id"])
person = person[person["person_id"].isin(include_ids)].reset_index(drop=True)
dx = dx[dx["person_id"].isin(include_ids)]
flow.append(("target ICD in the observation window", len(person)))
assert len(person) > 0, "no person left; see the input check of step 01"

flow = pd.DataFrame(flow, columns=["step", "n"])
flow["n_removed"] = (-flow["n"].diff()).fillna(0).astype(int)
print(flow.to_string(index=False))
flow.to_csv(os.path.join(COHORT_DIR, "cohort_flow.csv"), index=False)

# Wide table of earliest dates: rows = persons, columns = the 199 ICDs in node order
dx_wide = dx.pivot(index="person_id", columns="icd", values="date").reindex(index=person["person_id"], columns=target_icd_list)
dx_wide.index = person.index
dx_wide = dx_wide.astype("datetime64[ns, UTC]")          # ICDs without any record are empty date columns

# ICDs without any record in the cohort: predicted later, but never evaluated
coverage = pd.DataFrame({"icd": target_icd_list, "n_persons": dx_wide.notna().sum().to_numpy()})
coverage["covered"] = coverage["n_persons"] > 0
coverage.to_csv(os.path.join(COHORT_DIR, "icd_coverage.csv"), index=False)
print(f"ICDs without any record: {coverage.loc[~coverage['covered'], 'icd'].tolist()}")

# -----------------------------------------------------------------------------
# 3. Censoring: earliest of death, last EHR activity and the administrative cutoff
# -----------------------------------------------------------------------------
if HAS_OUTCOME:
    ADMIN_CUTOFF = pd.Timestamp(cfg["admin_cutoff"], tz="UTC")
    assert ADMIN_CUTOFF > INDEX_DATE, "admin_cutoff must be after the index date"

    # Persons without an EHR activity date: last target diagnosis instead (as in AoU)
    n_fallback = int(person["last_ehr_date"].isna().sum())
    person["last_ehr_date"] = person["last_ehr_date"].fillna(person["person_id"].map(dx.groupby("person_id")["date"].max()))
    person["admin_cutoff"] = ADMIN_CUTOFF
    person["censor_date"] = person[["date_of_death", "last_ehr_date", "admin_cutoff"]].min(axis=1)
    has_followup = person["censor_date"] >= INDEX_DATE + pd.DateOffset(days=1)
    print(f"persons without last_ehr_date (last diagnosis used): {n_fallback:,}")
    print(f"persons with follow-up after the index date: {has_followup.sum():,} / {len(person):,}")

# -----------------------------------------------------------------------------
# 4. Features and outcomes per ICD
# -----------------------------------------------------------------------------
obs, years_before, at_risk, label, time_to_event = {}, {}, {}, {}, {}
for icd in target_icd_list:
    dx_date = dx_wide[icd]

    # Observation-window features
    in_obs = dx_date.notna() & (dx_date >= OBS_START) & (dx_date < OBS_END)
    obs[f"{icd}_obs"] = in_obs.astype(np.int8)
    years_before[f"{icd}_years_before_index"] = ((INDEX_DATE - dx_date).dt.days / 365.25).where(in_obs, np.nan).astype(np.float32)
    if not HAS_OUTCOME:
        continue

    # Risk set: no diagnosis on or before the index date, and some follow-up
    risk = ~(dx_date.notna() & (dx_date <= INDEX_DATE)) & has_followup
    event = risk & dx_date.notna() & (dx_date > INDEX_DATE) & (dx_date <= person["censor_date"])
    censored = risk & ~event
    at_risk[f"{icd}_at_risk"] = risk.astype(np.int8)
    label[f"{icd}_label"] = pd.Series(np.where(event, 1.0, np.where(censored, 0.0, np.nan)), index=person.index, dtype=np.float32)
    t_event = (dx_date - INDEX_DATE).dt.total_seconds() / SECONDS_PER_YEAR
    t_censor = (person["censor_date"] - INDEX_DATE).dt.total_seconds() / SECONDS_PER_YEAR
    time_to_event[f"{icd}_time_to_event"] = t_event.where(event, t_censor.where(censored)).astype(np.float32)

# Death: administrative censoring only
if HAS_OUTCOME:
    t_admin = (ADMIN_CUTOFF - INDEX_DATE).total_seconds() / SECONDS_PER_YEAR
    t_death = (person["date_of_death"] - INDEX_DATE).dt.total_seconds() / SECONDS_PER_YEAR
    death = t_death.notna() & (t_death > 0) & (t_death <= t_admin)
    at_risk["DEATH_at_risk"] = pd.Series(1, index=person.index, dtype=np.int8)
    label["DEATH_label"] = death.astype(np.float32)
    time_to_event["DEATH_time_to_event"] = t_death.where(death, t_admin).astype(np.float32)
    print(f"deaths in the prediction period: {death.sum():,} / {len(person):,} ({death.mean():.2%})")

# -----------------------------------------------------------------------------
# 5. Save
# -----------------------------------------------------------------------------
df_cohort = pd.concat([person] + [pd.DataFrame(d, index=person.index) for d in (obs, years_before, at_risk, label, time_to_event) if d], axis=1)
assert df_cohort["person_id"].is_unique and not df_cohort.columns.duplicated().any()
df_cohort.to_parquet(os.path.join(COHORT_DIR, "df_cohort.parquet"), index=False)
print(f"df_cohort: {df_cohort.shape} | outcomes: {HAS_OUTCOME}")
print(df_cohort["ancestry"].value_counts().to_string())
