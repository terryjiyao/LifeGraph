#!/usr/bin/env python
# =============================================================================
# Simulate the three standard input files for 700 persons, to test the pipeline.
# Everything is drawn from a random number generator with a fixed seed. No value comes from
# All of Us, PMBB or any other cohort, so the predictions have no medical meaning.
# Usage : python make_example_data.py
# Output: input/person.tsv, input/diagnosis.tsv, input/prs.parquet
# =============================================================================

import os
import json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "input")
os.makedirs(OUT_DIR, exist_ok=True)
with open(os.path.join(HERE, "..", "reference", "target_icd_list.json")) as f:
    target_icd_list = json.load(f)

N = 700
rng = np.random.default_rng(2026)
PRS_MODELS = ["C+T-pseudo", "lassosum2-pseudo", "LDpred2-pseudo"]
ADMIN_CUTOFF = np.datetime64("2023-12-31")
person_id = np.array([f"SIM{i:05d}" for i in range(1, N + 1)])

# -----------------------------------------------------------------------------
# 1. Persons; a few have labels that step 02 must drop
# -----------------------------------------------------------------------------
date_of_birth = np.datetime64("1935-01-01") + rng.integers(0, 365 * 60, N).astype("timedelta64[D]")
sex = rng.choice(["Female", "Male", "Unknown"], N, p=[0.50, 0.48, 0.02])
ancestry = rng.choice(["EUR", "EAS", "AFR", "AMR", "SAS"], N, p=[0.40, 0.18, 0.20, 0.18, 0.04])

# About 15% die between 2016 and the cutoff; deaths before the index date must be dropped
date_of_death = np.datetime64("2016-01-01") + rng.integers(0, 2920, N).astype("timedelta64[D]")
date_of_death[rng.random(N) > 0.15] = np.datetime64("NaT", "D")

# Last EHR record of any kind: up to eight years after the index date, never after death or the cutoff
last_ehr_date = np.datetime64("2016-06-01") + rng.integers(0, 2770, N).astype("timedelta64[D]")
last_ehr_date = np.fmin(np.minimum(last_ehr_date, ADMIN_CUTOFF), date_of_death)

# -----------------------------------------------------------------------------
# 2. Diagnoses: random dates from 2003 to the last EHR record, with full ICD-10 codes
#    Two target ICDs have no record at all, to test ICDs that a cohort does not cover
# -----------------------------------------------------------------------------
pool = [icd for icd in target_icd_list if icd not in ("F17", "F31")]
weight = rng.gamma(0.6, 1.0, len(pool))        # a few common and many rare diseases
weight = weight / weight.sum()
rows = []
for i in range(N):
    span = int((last_ehr_date[i] - np.datetime64("2003-01-01")).astype(int))
    for _ in range(rng.poisson(16)):
        day = np.datetime64("2003-01-01") + np.timedelta64(int(rng.integers(0, span + 1)), "D")
        # Some visits give two diagnoses on the same day
        for icd in rng.choice(pool, size=rng.choice([1, 2], p=[0.7, 0.3]), replace=False, p=weight):
            rows.append((person_id[i], icd + rng.choice(["", ".0", ".9"]), str(day)))
    # A code outside the 199 target ICDs is ignored by the pipeline
    if rng.random() < 0.3:
        rows.append((person_id[i], "Z00.0", "2012-06-15"))
diagnosis = pd.DataFrame(rows, columns=["person_id", "icd10", "date"])

# -----------------------------------------------------------------------------
# 3. Raw PRS: each score has its own mean and spread; 20 persons have no PRS
# -----------------------------------------------------------------------------
columns = [f"{icd}_prs_{m}" for icd in target_icd_list for m in PRS_MODELS]
mean, sd = rng.normal(0, 5, len(columns)), rng.uniform(0.2, 2.0, len(columns))
prs = pd.DataFrame(rng.normal(mean, sd, (N, len(columns))).astype(np.float32), columns=columns)
prs.insert(0, "person_id", person_id)
prs = prs.iloc[:N - 20]

# -----------------------------------------------------------------------------
# 4. Save
# -----------------------------------------------------------------------------
person = pd.DataFrame({"person_id": person_id, "date_of_birth": date_of_birth.astype(str), "sex_at_birth": sex, "ancestry": ancestry,
                       "date_of_death": pd.Series(date_of_death.astype(str)).replace("NaT", ""), "last_ehr_date": last_ehr_date.astype(str)})
person.to_csv(os.path.join(OUT_DIR, "person.tsv"), sep="\t", index=False, lineterminator="\n")
diagnosis.to_csv(os.path.join(OUT_DIR, "diagnosis.tsv"), sep="\t", index=False, lineterminator="\n")
prs.to_parquet(os.path.join(OUT_DIR, "prs.parquet"), index=False)
print(f"person.tsv {person.shape} | diagnosis.tsv {diagnosis.shape} | prs.parquet {prs.shape}")
