#!/usr/bin/env python
# =============================================================================
# Step 01: check the three standard input files before anything is computed
#   person.tsv | diagnosis.tsv | prs.parquet
# Errors stop the pipeline; warnings need a look but do not stop it.
# Usage : python 01_check_inputs.py config.yaml
# Output: <output_dir>/qc/input_check.txt
# =============================================================================

import os
import sys
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

# -----------------------------------------------------------------------------
# 0. Config and reference lists
# -----------------------------------------------------------------------------
CONFIG_PATH = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
BASE = os.path.dirname(CONFIG_PATH)
with open(CONFIG_PATH) as f:
    cfg = yaml.safe_load(f)
PERSON_FILE = os.path.join(BASE, cfg["input"]["person"])
DIAGNOSIS_FILE = os.path.join(BASE, cfg["input"]["diagnosis"])
PRS_FILE = os.path.join(BASE, cfg["input"]["prs"])
REF_DIR = os.path.join(BASE, cfg["repo"]["reference_dir"])
QC_DIR = os.path.join(BASE, cfg["output_dir"], "qc")
os.makedirs(QC_DIR, exist_ok=True)

OBS_START = pd.Timestamp(cfg["design"]["obs_start"], tz="UTC")
OBS_END = pd.Timestamp(cfg["design"]["obs_end"], tz="UTC")
INDEX_DATE = pd.Timestamp(cfg["design"]["index_date"], tz="UTC")
PRS_MODELS = ["C+T-pseudo", "lassosum2-pseudo", "LDpred2-pseudo"]
ANCESTRIES = ["EUR", "EAS", "AFR", "AMR"]
with open(os.path.join(REF_DIR, "target_icd_list.json")) as f:
    target_icd_list = json.load(f)

errors, warnings, report = [], [], [f"cohort: {cfg['cohort_name']}"]

# -----------------------------------------------------------------------------
# 1. person.tsv
# -----------------------------------------------------------------------------
person = pd.read_csv(PERSON_FILE, sep="\t", dtype=str)
missing_cols = [c for c in ["person_id", "date_of_birth", "sex_at_birth", "ancestry"] if c not in person.columns]
if missing_cols:
    sys.exit(f"[ERROR] person.tsv lacks the columns {missing_cols}; found {list(person.columns)}")
report.append(f"person.tsv: {len(person):,} rows")

if person["person_id"].isna().any() or person["person_id"].duplicated().any():
    sys.exit("[ERROR] person.tsv: person_id has missing or duplicated values (one row per person is required)")

# Dates must be ISO (YYYY-MM-DD, with or without a time)
date_cols = [c for c in ["date_of_birth", "date_of_death", "last_ehr_date"] if c in person.columns]
for c in date_cols:
    parsed = pd.to_datetime(person[c], format="ISO8601", errors="coerce", utc=True)
    n_bad = int((person[c].notna() & parsed.isna()).sum())
    if n_bad:
        errors.append(f"person.tsv: {n_bad:,} values of {c} are not YYYY-MM-DD dates")
    person[c] = parsed
if person["date_of_birth"].isna().any():
    errors.append(f"person.tsv: {int(person['date_of_birth'].isna().sum()):,} persons without date_of_birth")
age = (INDEX_DATE - person["date_of_birth"]).dt.days / 365.25
report.append(f"age at {INDEX_DATE.date()}: min {age.min():.1f}, mean {age.mean():.1f}, max {age.max():.1f}")
if age.min() < 0 or age.max() > 120:
    errors.append("person.tsv: ages at the index date outside 0-120 years; check date_of_birth")

# Sex and ancestry labels; other values are dropped in step 02
n_sex = int((~person["sex_at_birth"].isin(["Female", "Male"])).sum())
n_anc = int((~person["ancestry"].isin(ANCESTRIES)).sum())
if n_sex == len(person):
    errors.append("person.tsv: no sex_at_birth value is Female or Male")
elif n_sex:
    warnings.append(f"person.tsv: {n_sex:,} persons are not Female/Male and will be dropped")
if n_anc == len(person):
    errors.append(f"person.tsv: no ancestry value is one of {ANCESTRIES}")
elif n_anc:
    warnings.append(f"person.tsv: {n_anc:,} persons are outside {ANCESTRIES} and will be dropped")
report.append("ancestry: " + ", ".join(f"{k} {v:,}" for k, v in person["ancestry"].value_counts(dropna=False).items()))
person_ids = set(person["person_id"])

# Follow-up columns are needed for evaluation only
has_followup = {"date_of_death", "last_ehr_date"} <= set(person.columns) and cfg["admin_cutoff"] is not None
report.append(f"outcomes for evaluation: {'yes' if has_followup else 'no (date_of_death, last_ehr_date or admin_cutoff not given)'}")

# -----------------------------------------------------------------------------
# 2. diagnosis.tsv, read in chunks
# -----------------------------------------------------------------------------
header = pd.read_csv(DIAGNOSIS_FILE, sep="\t", nrows=0).columns
missing_cols = [c for c in ["person_id", "icd10", "date"] if c not in header]
if missing_cols:
    sys.exit(f"[ERROR] diagnosis.tsv lacks the columns {missing_cols}; found {list(header)}")

n_rows, n_bad_date, n_no_person, n_not_icd10 = 0, 0, 0, 0
year_counts, icd_counts, last_dx_parts = [], [], []
for blk in pd.read_csv(DIAGNOSIS_FILE, sep="\t", dtype=str, usecols=["person_id", "icd10", "date"], chunksize=5_000_000):
    n_rows += len(blk)
    blk["date"] = pd.to_datetime(blk["date"], format="ISO8601", errors="coerce", utc=True)
    n_bad_date += int(blk["date"].isna().sum())
    n_no_person += int((~blk["person_id"].isin(person_ids)).sum())

    # ICD-10 codes start with a letter; numeric codes are unmapped ICD-9
    code = blk["icd10"].str.upper().str.strip()
    n_not_icd10 += int((~code.str.match(r"^[A-Z][0-9][0-9A-Z]", na=False)).sum())
    blk["icd"] = code.str[:3]
    blk = blk[blk["icd"].isin(target_icd_list) & blk["person_id"].isin(person_ids)].dropna(subset=["date"])
    year_counts.append(blk["date"].dt.year.value_counts())
    icd_counts.append(blk["icd"].value_counts())
    last_dx_parts.append(blk.groupby("person_id")["date"].max())

year_counts = pd.concat(year_counts).groupby(level=0).sum()
icd_counts = pd.concat(icd_counts).groupby(level=0).sum().reindex(target_icd_list, fill_value=0)
last_dx = pd.concat(last_dx_parts).groupby(level=0).max()
report.append(f"diagnosis.tsv: {n_rows:,} rows | target-ICD rows: {int(icd_counts.sum()):,} | persons with a target ICD: {len(last_dx):,}")
report.append("target-ICD rows per year: " + ", ".join(f"{y}: {year_counts.get(y, 0):,}" for y in range(OBS_START.year, INDEX_DATE.year + 7)))

if icd_counts.sum() == 0:
    errors.append("diagnosis.tsv: no row matches a target ICD of a person in person.tsv; check icd10 and person_id")
if n_bad_date:
    errors.append(f"diagnosis.tsv: {n_bad_date:,} dates are missing or not YYYY-MM-DD")
if n_no_person:
    warnings.append(f"diagnosis.tsv: {n_no_person:,} rows belong to persons who are not in person.tsv and are ignored")
if n_not_icd10:
    warnings.append(f"diagnosis.tsv: {n_not_icd10:,} codes are not ICD-10 and are ignored; map ICD-9 codes to ICD-10 first")

# US records before October 2015 are mostly ICD-9: a gap there means that they were not mapped
early = np.mean([year_counts.get(y, 0) for y in range(2010, 2015)])
late = np.mean([year_counts.get(y, 0) for y in range(2016, 2020)])
if late > 0 and early < 0.2 * late:
    warnings.append(f"diagnosis.tsv: few records in 2010-2014 ({early:,.0f} per year) compared with 2016-2019 ({late:,.0f}); "
                    "were ICD-9 codes mapped to ICD-10?")
if year_counts[year_counts.index >= INDEX_DATE.year].sum() == 0 and has_followup:
    warnings.append("diagnosis.tsv: no record after the index date, so there are no disease events to evaluate")

not_covered = icd_counts.index[icd_counts == 0].tolist()
if not_covered:
    warnings.append(f"{len(not_covered)} target ICDs have no record in the cohort; they are predicted but not evaluated: {not_covered}")

# last_ehr_date should cover all EHR activity, so it cannot precede a diagnosis
if "last_ehr_date" in person.columns:
    last_ehr = person.set_index("person_id")["last_ehr_date"]
    n_early = int((last_ehr.reindex(last_dx.index) < last_dx.dt.normalize()).sum())
    if n_early:
        warnings.append(f"person.tsv: last_ehr_date is before the last diagnosis for {n_early:,} persons")
    n_same = float((last_ehr.reindex(last_dx.index).dt.normalize() == last_dx.dt.normalize()).mean())
    if n_same > 0.9:
        warnings.append(f"person.tsv: last_ehr_date equals the last target diagnosis for {n_same:.0%} of persons; "
                        "it should be the last date of any EHR record")

# -----------------------------------------------------------------------------
# 3. prs.parquet
# -----------------------------------------------------------------------------
expected = [f"{icd}_prs_{m}" for icd in target_icd_list for m in PRS_MODELS]
prs_cols = pq.ParquetFile(PRS_FILE).schema_arrow.names
missing_prs = [c for c in expected if c not in prs_cols]
if "person_id" not in prs_cols:
    errors.append("prs.parquet: no person_id column")
if missing_prs:
    errors.append(f"prs.parquet: {len(missing_prs)} of {len(expected)} PRS columns are missing, e.g. {missing_prs[:3]}")
if "person_id" in prs_cols and not missing_prs:
    prs = pd.read_parquet(PRS_FILE, columns=["person_id"] + expected)
    prs["person_id"] = prs["person_id"].astype(str)
    report.append(f"prs.parquet: {prs.shape[0]:,} persons x {len(expected)} PRS | also in person.tsv: {prs['person_id'].isin(person_ids).sum():,}")
    if prs["person_id"].duplicated().any():
        errors.append("prs.parquet: duplicated person_id")
    if not prs["person_id"].isin(person_ids).any():
        errors.append("prs.parquet: no person_id in common with person.tsv")
    values = prs[expected].to_numpy(dtype=np.float64)
    n_nan = int((~np.isfinite(values)).any(axis=1).sum())
    if n_nan:
        warnings.append(f"prs.parquet: {n_nan:,} persons have a missing PRS and will be dropped")
    constant = [c for c, s in zip(expected, np.nanstd(values, axis=0)) if not s > 0]
    if constant:
        warnings.append(f"prs.parquet: {len(constant)} PRS are constant (no variant matched?), e.g. {constant[:3]}")

    # Size of each ancestry group that will be used to standardize the PRS
    n_by_anc = person[person["person_id"].isin(prs["person_id"])]["ancestry"].value_counts()
    small = {a: int(n_by_anc[a]) for a in ANCESTRIES if 0 < n_by_anc.get(a, 0) < 100}
    if small and cfg["prs_scaler"] == "cohort":
        warnings.append(f"ancestry groups with fewer than 100 persons have unstable PRS means and SDs: {small}")

# -----------------------------------------------------------------------------
# 4. Report
# -----------------------------------------------------------------------------
lines = [f"[INFO] {r}" for r in report] + [f"[WARNING] {w}" for w in warnings] + [f"[ERROR] {e}" for e in errors]
lines.append(f"[{'FAIL' if errors else 'PASS'}] {len(errors)} errors, {len(warnings)} warnings")
print("\n".join(lines))
with open(os.path.join(QC_DIR, "input_check.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
if errors:
    sys.exit(1)
