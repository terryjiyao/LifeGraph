#!/usr/bin/env python
# =============================================================================
# Step 07 (PMBB only): EMRAge and PhenoAge, following the AoU notebooks
#   GH06a_CharlsonIndexBuilder and GH06b_EMRAge_PhenoAge
# Run after 00_prepare_pmbb.py and inference/02_build_cohort.py.
#
# Baseline = LifeGraph index date, as in the AoU notebooks:
#   labs and vitals    10-year look-back; for each lab, the median over the 360 days ending at the
#                      person's most recent record (recent values where they exist, older ones otherwise)
#   Charlson, smoking  records on or before the index date
#
# Differences from the AoU notebooks:
#   - congestive heart failure counts in the Charlson index (label typo in GH06a gave 0 persons)
#   - CRP: mg/L is divided by 10 and mg/dL is kept (reversed in GH06b)
#   - lymphocyte % = lymphocytes / WBC x 100 (PMBB reports absolute counts)
#   - MCV = hematocrit / RBC x 10 on days without a measured MCV
#   - values outside wide plausible ranges are dropped after unit conversion
# Kept as in AoU: PhenoAge is computed only within the EMRAge cohort, and persons whose PhenoAge is Inf get no PhenoAge
#
# Usage : python pmbb/07_aging_clocks_pmbb.py pmbb/config_pmbb.yaml
# Output: <output_dir>/aging_clocks/aging_clocks.tsv   (individual level: keep on the server)
#         <output_dir>/qc/pmbb_aging_clocks.txt         (aggregate counts only)
# =============================================================================

import os
import re
import sys
import numpy as np
import pandas as pd
import yaml

pd.set_option("display.width", 200, "display.max_rows", 500, "display.max_columns", 50)

# -----------------------------------------------------------------------------
# 0. Config
# -----------------------------------------------------------------------------
CONFIG_PATH = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "config_pmbb.yaml")
BASE = os.path.dirname(CONFIG_PATH)
with open(CONFIG_PATH) as f:
    cfg = yaml.safe_load(f)
P = cfg["pmbb"]
TABLE = os.path.join(P["phenotype_dir"], P["release"] + "_phenotype_{}.txt")
OUT_ROOT = os.path.join(BASE, cfg["output_dir"])
OUT_DIR = os.path.join(OUT_ROOT, "aging_clocks")
QC_DIR = os.path.join(OUT_ROOT, "qc")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(QC_DIR, exist_ok=True)

INDEX_DATE = pd.Timestamp(str(cfg["design"]["index_date"]))
WINDOW = 3650                     # look-back in days before the index date, same as gap_threshold in GH06b
RECENT = 360                      # days ending at the most recent record of each lab, summarized by the median
MIN_AGE = 20                      # AoU cohort: age at baseline >= 20
CHUNK = 5_000_000
report = [f"release: {P['release']} | index date: {INDEX_DATE.date()} | labs: {WINDOW}-day look-back, median of the last {RECENT} days with records"]

# -----------------------------------------------------------------------------
# 1. Final LifeGraph cohort with demographics
# -----------------------------------------------------------------------------
cohort_ids = pd.read_parquet(os.path.join(OUT_ROOT, "cohort", "df_cohort.parquet"), columns=["person_id"])["person_id"].astype(str)
person = pd.read_csv(os.path.join(BASE, cfg["input"]["person"]), sep="\t", dtype=str)
person = person[person["person_id"].isin(set(cohort_ids))].drop_duplicates("person_id").set_index("person_id")
assert len(person) == cohort_ids.nunique(), "some cohort members are missing from person.tsv"
person["date_of_birth"] = pd.to_datetime(person["date_of_birth"])

ids = set(person.index)
report.append(f"cohort: {len(person):,}")

# -----------------------------------------------------------------------------
# 2. Lab and vital settings
#    UNIT: factor to the unit used by the formulas; "" = missing unit; units not listed are dropped and reported
#    RANGE: wide limits after conversion, only to remove unit errors and typos
# -----------------------------------------------------------------------------
FILES = {"BMI": ["vitals_bmi"], "DBP": ["vitals_bp_diastolic"], "Albumin": ["labs_albumin"], "ALP": ["labs_alp"],
         "ALT": ["labs_alt"], "AST": ["labs_ast"], "BUN": ["labs_bun"], "Glucose": ["labs_glucose"],
         "Triglycerides": ["labs_triglycerides"], "Creatinine": ["labs_creatinine"],
         "Platelets": ["labs_platelets"], "WBC": ["labs_wbc"], "Neutrophils": ["labs_neutrophils"],
         "Eosinophils": ["labs_eosinophils"], "Lymphocytes": ["labs_lymphocytes"], "RBC": ["labs_rbc"],
         "CRP": ["labs_crp", "labs_crp_hs"],
         "misc": ["measurement_misc"]}
MISC_CONCEPT = {"3019897": "RDW", "3023314": "Hematocrit", "3023599": "MCV"}

# Cell counts to K/uL; a missing unit is accepted only for WBC and platelets (no percentage version exists)
K_UL = dict.fromkeys(["THO/UL", "10*3/UL", "X10E3/UL", "K/UL", "THOUSAND/UL", "THOUS/UL", "K/CUMM", "K/MM3", "X10(3)/MCL",
                      "10E3/UL", "X10*3/UL", "10^3/UL", "THOU/UL", "K/MCL", "10*9/L", "X10E9/L"], 1.0)
CELLS_UL = dict.fromkeys(["CELLS/UL", "/UL", "CELLS/MCL", "/CUMM", "/MM3"], 0.001)
# None = every unit is taken as already correct and checked by RANGE
UNIT = {"Platelets": {**K_UL, "": 1.0}, "WBC": {**K_UL, **CELLS_UL, "": 1.0},
        "Neutrophils": {**K_UL, **CELLS_UL}, "Eosinophils": {**K_UL, **CELLS_UL}, "Lymphocytes": {**K_UL, **CELLS_UL},
        "CRP": {"MG/DL": 1.0, "MG/L": 0.1}, "Albumin": {"G/DL": 1.0, "GM/DL": 1.0, "G/L": 0.1, "": 1.0},
        "RDW": {"%": 1.0, "": 1.0}}
RANGE = {"BMI": (10, 100), "DBP": (10, 200), "Albumin": (0.5, 8), "ALP": (1, 5000), "ALT": (1, 20000), "AST": (1, 20000),
         "BUN": (1, 300), "Glucose": (10, 2000), "Triglycerides": (5, 15000), "Creatinine": (0.1, 30),
         "Platelets": (1, 3000), "WBC": (0.05, 600), "Neutrophils": (0, 300), "Eosinophils": (0, 100),
         "Lymphocytes": (0, 500), "RBC": (0.5, 10), "CRP": (0, 100), "RDW": (8, 45), "Hematocrit": (5, 80), "MCV": (40, 160)}

# -----------------------------------------------------------------------------
# 3. Read labs and vitals; keep records in the WINDOW days up to the index date
# -----------------------------------------------------------------------------
parts = {v: [] for v in RANGE}
unit_log = []
for key, tables in FILES.items():
    for table in tables:
        cols = ["person_id", "measurement_concept_id", "measurement_date", "value_as_number", "unit_source_value"]
        for ch in pd.read_csv(TABLE.format(table), sep="\t", dtype=str, usecols=cols, chunksize=CHUNK, quoting=3):
            ch = ch[ch["person_id"].isin(ids)]
            ch = ch.assign(variable=ch["measurement_concept_id"].map(MISC_CONCEPT) if key == "misc" else key)
            ch = ch[ch["variable"].notna()]
            ch["value"] = pd.to_numeric(ch["value_as_number"], errors="coerce")
            ch["date"] = pd.to_datetime(ch["measurement_date"].str[:10], format="%Y-%m-%d", errors="coerce")
            ch = ch[(ch["value"] > 0) & ch["date"].notna()]
            ch = ch[(INDEX_DATE - ch["date"]).dt.days.between(0, WINDOW)]
            ch["unit"] = ch["unit_source_value"].fillna("").str.strip().str.upper()
            for var, sub in ch.groupby("variable"):
                factor = sub["unit"].map(UNIT[var]) if var in UNIT else pd.Series(1.0, index=sub.index)
                value = sub["value"] * factor
                ok = factor.notna() & value.between(*RANGE[var])
                unit_log.append(pd.DataFrame({"variable": var, "source": table, "unit": sub["unit"], "factor": factor, "kept": ok})
                                .groupby(["variable", "source", "unit", "factor"], dropna=False)["kept"].agg(["size", "sum"]).reset_index())
                parts[var].append(pd.DataFrame({"person_id": sub["person_id"], "date": sub["date"], "value": value})[ok])
    print(f"[INFO] {key}: done", flush=True)
labs = {v: pd.concat(p, ignore_index=True) for v, p in parts.items() if p}
missing_vars = [v for v in RANGE if v not in labs or labs[v].empty]
if missing_vars:
    sys.exit(f"[ERROR] no usable record for: {missing_vars}")

unit_tab = pd.concat(unit_log).groupby(["variable", "source", "unit", "factor"], dropna=False)[["size", "sum"]].sum().reset_index()
unit_tab.columns = ["variable", "source", "unit", "factor", "n_records", "n_kept"]
unit_tab = unit_tab.sort_values(["variable", "n_records"], ascending=[True, False])
report.append("\n== Units (factor NaN = unit not listed, dropped) ==\n" + unit_tab.to_string(index=False))

# -----------------------------------------------------------------------------
# 4. Derived labs, matched on person and day
# -----------------------------------------------------------------------------
daily = {v: labs[v].groupby(["person_id", "date"])["value"].median() for v in ["Lymphocytes", "WBC", "Hematocrit", "RBC", "MCV"]}

# Lymphocyte percentage
lym = pd.concat({"lym": daily["Lymphocytes"], "wbc": daily["WBC"]}, axis=1, join="inner")
lym_pct = (100 * lym["lym"] / lym["wbc"]).rename("value")
labs["LymphocytePct"] = lym_pct[lym_pct.between(0, 100, inclusive="right")].reset_index()

# MCV: measured where available, otherwise hematocrit / RBC x 10
hr = pd.concat({"hct": daily["Hematocrit"], "rbc": daily["RBC"]}, axis=1, join="inner")
mcv_derived = (10 * hr["hct"] / hr["rbc"]).rename("value")
mcv_derived = mcv_derived[mcv_derived.between(*RANGE["MCV"])]
check = pd.concat({"measured": daily["MCV"], "derived": mcv_derived}, axis=1, join="inner")
diff = check["derived"] - check["measured"]
report.append(f"\n== Derived vs measured MCV, same day ==\nn = {len(check):,} | Pearson r = {check['derived'].corr(check['measured']):.3f} | "
              f"median difference = {diff.median():.2f} fL | within 2 fL: {100 * (diff.abs() <= 2).mean():.1f}%")
labs["MCV"] = daily["MCV"].combine_first(mcv_derived).rename("value").reset_index()
labs["MCV"]["measured"] = pd.MultiIndex.from_frame(labs["MCV"][["person_id", "date"]]).isin(daily["MCV"].index)

# -----------------------------------------------------------------------------
# 5. Charlson conditions: ICD codes of GH06a mapped to standard concepts
# -----------------------------------------------------------------------------
CCI_ICD9 = {
    "MI": "410 412", "CHF": "428", "PVD": "441 443.9 785.4 V43.4", "CVA": "430 431 432 433 434 435 436 437 438",
    "Dementia": "290", "Pulmonary": "490 491 492 493 494 495 496 500 501 502 503 504 505",
    "CTD": "710.0 710.1 710.4 714.0 714.1 714.2 714.81 725", "PepticUlcer": "531 532 533 534",
    "Liver": "571.2 571.4 571.5 571.6", "Diabetes": "250.0 250.1 250.2 250.3 250.7", "DiabetesComp": "250.4 250.5 250.6",
    "Paraplegia": "342 344.1", "Renal": "582 583.0 583.1 583.2 583.3 583.5 583.6 583.7 583.4 585 586 588",
    "Cancer": "14 15 16 18 170 171 172 174 175 176 179 190 191 192 193 194 195.0 195.1 195.2 195.3 195.4 195.5 195.8 "
              "200 201 202 203 204 205 206 207 208",
    "SevereLiver": "572.2 572.3 572.4 572.8", "Metastatic": "196 197 198 199.0 199.1", "HIV": "042 043 044"}
CCI_ICD10 = {
    "MI": "I21 I22 I25.2", "CHF": "I50", "PVD": "I71 I79.0 I73.9 R02 Z95.8 Z95.9",
    "CVA": "I60 I61 I62 I63 I65 I66 G45.0 G45.1 G45.2 G45.8 G45.9 G46 I64 G45.4 I67.0 I67.1 I67.2 I67.4 I67.5 I67.6 "
           "I67.7 I67.8 I67.9 I68.1 I68.2 I68.8 I69",
    "Dementia": "F00 F01 F02 F05.1", "Pulmonary": "J40 J41 J42 J43 J44 J45 J46 J47 J60 J61 J62 J63 J64 J65 J66 J67",
    "CTD": "M32 M34 M33.2 M05.3 M05.8 M05.9 M06.0 M06.3 M06.9 M05.0 M05.2 M05.1 M35.3", "PepticUlcer": "K25 K26 K27 K28",
    "Liver": "K70.2 K70.3 K73 K71.7 K74.0 K74.2 K74.6 K74.3 K74.4 K74.5",
    "Diabetes": "E10.9 E11.9 E13.9 E14.9 E10.1 E11.1 E13.1 E14.1 E10.5 E11.5 E13.5 E14.5",
    "DiabetesComp": "E10.2 E11.2 E13.2 E14.2 E10.3 E11.3 E13.3 E14.3 E10.4 E11.4 E13.4 E14.4",
    "Paraplegia": "G81 G04.1 G82.0 G82.1 G82.2",
    "Renal": "N03 N05.2 N05.3 N05.4 N05.5 N05.6 N07.2 N07.3 N07.4 N01 N18 N19 N25",
    "Cancer": "C0 C1 C2 C3 C40 C41 C43 C45 C46 C47 C48 C49 C5 C6 C70 C71 C72 C73 C74 C75 C76 C80 C81 C82 C83 C84 C85 "
              "C88.3 C88.7 C88.9 C90.0 C90.1 C91 C92 C93 C94.0 C94.1 C94.2 C94.3 C94.5 C94.7 C95 C96",
    "SevereLiver": "K72.9 K76.6 K76.7 K72.1", "Metastatic": "C77 C78 C79 C80", "HIV": "B20 B21 B22 B23 B24"}
WEIGHT = {**dict.fromkeys(CCI_ICD9, 1), "DiabetesComp": 2, "Paraplegia": 2, "Renal": 2, "Cancer": 2,
          "SevereLiver": 3, "Metastatic": 6, "HIV": 6}

# ICD concepts and the set of SNOMED concepts
icd_parts, snomed_ids = [], set()
for blk in pd.read_csv(TABLE.format("concept"), sep="\t", dtype=str, usecols=["concept_id", "vocabulary_id", "concept_code"],
                       chunksize=CHUNK, quoting=3):
    icd_parts.append(blk[blk["vocabulary_id"].isin(["ICD9CM", "ICD10CM"])])
    snomed_ids.update(blk.loc[blk["vocabulary_id"] == "SNOMED", "concept_id"])
icd = pd.concat(icd_parts, ignore_index=True)
class_parts = []
for vocab, table in [("ICD9CM", CCI_ICD9), ("ICD10CM", CCI_ICD10)]:
    v = icd[icd["vocabulary_id"] == vocab]
    for cls, codes in table.items():
        hit = v[v["concept_code"].str.match("(?:" + "|".join(re.escape(c) for c in codes.split()) + ")", na=False)]
        class_parts.append(pd.DataFrame({"icd_id": hit["concept_id"], "cls": cls}))
icd_class = pd.concat(class_parts, ignore_index=True).drop_duplicates()

# "Maps to" first; codes without it use any relationship to a SNOMED concept (as in GH06a)
rel_parts = []
icd_ids = set(icd_class["icd_id"])
for blk in pd.read_csv(TABLE.format("concept_relationship"), sep="\t", dtype=str, chunksize=CHUNK, quoting=3,
                       usecols=["concept_id_1", "concept_id_2", "relationship_id", "invalid_reason"]):
    rel_parts.append(blk[blk["concept_id_1"].isin(icd_ids) & blk["invalid_reason"].fillna("").eq("")])
rel = pd.concat(rel_parts, ignore_index=True)
direct = rel[rel["relationship_id"] == "Maps to"]
other = rel[~rel["concept_id_1"].isin(set(direct["concept_id_1"])) & rel["concept_id_2"].isin(snomed_ids)]
concept_class = (pd.concat([direct, other]).merge(icd_class, left_on="concept_id_1", right_on="icd_id")
                 [["concept_id_2", "cls"]].drop_duplicates())
report.append(f"\n== Charlson mapping ==\nICD codes: {len(icd_ids):,} | mapped: {rel['concept_id_1'].nunique():,} | "
              f"standard concepts: {concept_class['concept_id_2'].nunique():,}")
no_concept = sorted(set(CCI_ICD9) - set(concept_class["cls"]))
if no_concept:
    sys.exit(f"[ERROR] Charlson classes without any mapped concept: {no_concept}")

# First date of each Charlson class per person
target = set(concept_class["concept_id_2"])
first_parts = []
for k, blk in enumerate(pd.read_csv(TABLE.format("condition_occurrence"), sep="\t", dtype=str, chunksize=CHUNK, quoting=3,
                                    usecols=["person_id", "condition_concept_id", "condition_start_date"])):
    blk = blk[blk["person_id"].isin(ids) & blk["condition_concept_id"].isin(target)]
    first_parts.append(blk.assign(date=blk["condition_start_date"].str[:10])
                       .groupby(["person_id", "condition_concept_id"])["date"].min().reset_index())
    print(f"[INFO] condition_occurrence: chunk {k + 1}", flush=True)
first = pd.concat(first_parts, ignore_index=True).merge(concept_class, left_on="condition_concept_id", right_on="concept_id_2")
first["date"] = pd.to_datetime(first["date"], format="%Y-%m-%d", errors="coerce")
first_date = first.groupby(["person_id", "cls"])["date"].min().unstack().reindex(index=person.index, columns=list(CCI_ICD9))

# -----------------------------------------------------------------------------
# 6. Smoking records ("Not Asked" and "Passive" carry no current-smoking status)
# -----------------------------------------------------------------------------
smoke = pd.read_csv(TABLE.format("substance_use"), sep="\t", dtype=str, usecols=["person_id", "ENCOUNTER_DATE", "TOBACCO_USER"])
smoke = smoke[smoke["person_id"].isin(ids) & smoke["TOBACCO_USER"].isin(["Yes", "Quit", "Never"])].copy()
smoke["date"] = pd.to_datetime(smoke["ENCOUNTER_DATE"], errors="coerce", format="mixed")
share_parsed = smoke["date"].notna().mean()
assert share_parsed > 0.95, f"ENCOUNTER_DATE: only {share_parsed:.1%} parsed, check its format"
smoke["date"] = smoke["date"].dt.normalize()
smoke = smoke.dropna(subset=["date"])

# -----------------------------------------------------------------------------
# 7. EMRAge and PhenoAge at the index date
# -----------------------------------------------------------------------------
EMR_VARS = ["BMI", "DBP", "Albumin", "ALP", "ALT", "AST", "BUN", "Eosinophils", "Neutrophils", "Glucose",
            "Platelets", "Triglycerides", "Hematocrit", "RDW"]
PHE_VARS = ["Albumin", "Creatinine", "Glucose", "CRP", "LymphocytePct", "MCV", "RDW", "ALP", "WBC"]

d = person[["date_of_birth", "sex_at_birth", "ancestry"]].copy()
d["baseline_date"] = INDEX_DATE
d["age"] = np.floor((INDEX_DATE - d["date_of_birth"]).dt.days / 365.25)     # completed years, as in AoU
d = d[d["age"] >= MIN_AGE]

# Each lab: median over the RECENT days ending at the person's last record before the index date
lab_age = {}
for var in sorted(set(EMR_VARS + PHE_VARS)):
    t = labs[var]
    last = t.groupby("person_id")["date"].transform("max")
    t = t[(last - t["date"]).dt.days <= RECENT]
    d[var] = t.groupby("person_id")["value"].median().reindex(d.index)
    lab_age[var] = (INDEX_DATE - t.groupby("person_id")["date"].max()).dt.days.reindex(d.index)
    if var == "MCV":
        d["MCV_measured"] = t.groupby("person_id")["measured"].any().reindex(d.index)
lab_age = pd.DataFrame(lab_age) / 365.25        # years between the last record and the index date

# Charlson index: conditions first recorded on or before the index date; the severe form replaces the mild form
has = first_date.reindex(d.index).le(INDEX_DATE)
pts = has.astype(int) * pd.Series(WEIGHT)
pts["LiverMax"] = pts[["Liver", "SevereLiver"]].max(axis=1)
pts["DiabetesMax"] = pts[["Diabetes", "DiabetesComp"]].max(axis=1)
pts["CancerMax"] = pts[["Cancer", "Metastatic"]].max(axis=1)
d["CCI_raw"] = pts[["MI", "CHF", "PVD", "CVA", "Dementia", "Pulmonary", "CTD", "PepticUlcer", "Paraplegia", "Renal", "HIV",
                    "LiverMax", "DiabetesMax", "CancerMax"]].sum(axis=1)
d["CCI"] = d["CCI_raw"] + ((d["age"] // 10) - 4).clip(0, 5)      # age points: 50s = 1 ... 90 and over = 5
charlson_6 = (d["CCI"] == 6).astype(int)
charlson_7 = (d["CCI"] >= 7).astype(int)

# Last smoking status on or before the index date; unknown counts as not current (as in AoU)
s = smoke[smoke["date"] <= INDEX_DATE]
s = s.assign(yes=s["TOBACCO_USER"].eq("Yes")).sort_values(["date", "yes"], ascending=[False, False])
d["smoking"] = s.drop_duplicates("person_id").set_index("person_id")["TOBACCO_USER"].reindex(d.index).fillna("Unknown")
current = d["smoking"].eq("Yes").astype(int)
female = d["sex_at_birth"].eq("Female").astype(int)

# EMRAge (missing if any lab is missing)
d["EMRAge_xb"] = (0.0380 * d["age"] - 0.0216 * d["BMI"] + 0.0138 * d["BUN"] + 0.8237 * charlson_6 + 1.3148 * charlson_7
                  - 0.0187 * d["DBP"] - 0.0073 * d["Eosinophils"] - 0.3742 * female + 0.0041 * d["Glucose"]
                  - 0.0367 * d["Hematocrit"] - 0.7382 * d["Albumin"] + 0.0022 * d["ALP"] - 0.0079 * d["ALT"]
                  + 0.0049 * d["AST"] + 0.0006 * d["Neutrophils"] - 0.0018 * d["Platelets"] + 0.2112 * d["RDW"]
                  + 0.3273 * current + 0.0010 * d["Triglycerides"] + 0.9777)
d["EMRAge"] = 9.70296 * d["EMRAge_xb"] + 51.68254

# UKB-calibrated EMRAge, rescaled to the age mean and SD of the persons with EMRAge
xb = (0.096146044 * d["age"] + 0.025128163 * d["BMI"] + 0.006456511 * d["BUN"] + 0.517820029 * charlson_6
      + 0.671890326 * charlson_7 - 0.001056064 * d["DBP"] - 0.000151776553 * d["Eosinophils"] - 0.646380752 * female
      + 0.004346361 * d["Glucose"] - 0.028934568 * d["Hematocrit"] - 0.300793895 * d["Albumin"] + 0.003450625 * d["ALP"]
      - 0.009980108 * d["ALT"] + 0.015477394 * d["AST"] + 0.000111678991 * d["Neutrophils"] - 0.00071618 * d["Platelets"]
      + 0.143738677 * d["RDW"] + 0.735059648 * current + 1.3587e-05 * d["Triglycerides"] - 6.711503)
age_emr = d.loc[xb.notna(), "age"]
d["EMRAge_ukbb"] = age_emr.std() * (xb - xb.mean()) / xb.std() + age_emr.mean()

# PhenoAge: albumin g/L, creatinine umol/L, glucose mmol/L, ln CRP in mg/dL
d["PhenoAge_xb"] = (-19.90667 - 0.03359355 * d["Albumin"] * 10 + 0.009506491 * d["Creatinine"] * 88.42
                    + 0.1953192 * d["Glucose"] * 0.0555 + 0.09536762 * np.log(d["CRP"]) - 0.01199984 * d["LymphocytePct"]
                    + 0.02676401 * d["MCV"] + 0.3306156 * d["RDW"] + 0.001868778 * d["ALP"] + 0.05542406 * d["WBC"]
                    + 0.08035356 * d["age"])
d["PhenoAge_xb"] = d["PhenoAge_xb"].where(d["EMRAge"].notna())       # only within the EMRAge cohort, as in AoU
m = 1 - np.exp(-1.51714 * np.exp(d["PhenoAge_xb"]) / 0.007692696)
with np.errstate(divide="ignore"):
    d["PhenoAge"] = np.log(-0.0055305 * np.log(1 - m)) / 0.09165 + 141.50225
n_inf = int(np.isinf(d["PhenoAge"]).sum())
d["PhenoAge"] = d["PhenoAge"].replace(np.inf, np.nan)                # Inf dropped, as in AoU
d["MCV_source"] = np.where(d["MCV"].isna(), "none", np.where(d["MCV_measured"].eq(True), "measured", "derived"))

# Summary (aggregate only)
e, p = d["EMRAge"].notna(), d["PhenoAge"].notna()
report.append("\n== EMRAge and PhenoAge ==")
report.append(f"eligible (age >= {MIN_AGE}): {len(d):,} | EMRAge: {int(e.sum()):,} | PhenoAge: {int(p.sum()):,} "
              f"(MCV measured {int((p & d['MCV_source'].eq('measured')).sum()):,}, derived {int((p & d['MCV_source'].eq('derived')).sum()):,}) | "
              f"PhenoAge Inf (dropped): {n_inf:,}")
report.append("correlation with age: " + " | ".join(f"{c} {d[c].corr(d['age']):.3f}" for c in ["EMRAge", "EMRAge_ukbb", "PhenoAge"]))
report.append(d[["age", "EMRAge", "EMRAge_ukbb", "PhenoAge"]].describe().round(2).to_string())
report.append("lab medians: " + " | ".join(f"{v} {d[v].median():.4g}" for v in sorted(set(EMR_VARS + PHE_VARS))))
report.append("years from the last record to the index date, EMRAge cohort (median / 90th percentile): " + " | ".join(
    f"{v} {lab_age.loc[e, v].median():.1f} / {lab_age.loc[e, v].quantile(.9):.1f}" for v in EMR_VARS))
report.append("same, PhenoAge cohort: " + " | ".join(
    f"{v} {lab_age.loc[p, v].median():.1f} / {lab_age.loc[p, v].quantile(.9):.1f}" for v in PHE_VARS))
report.append("Charlson classes (persons): " + " | ".join(f"{c} {int(has[c].sum()):,}" for c in has))
report.append("smoking: " + " | ".join(f"{a} {b:,}" for a, b in d["smoking"].value_counts().items()))
report.append("by ancestry (EMRAge / PhenoAge): " + " | ".join(
    f"{a} {int(g['EMRAge'].notna().sum()):,} / {int(g['PhenoAge'].notna().sum()):,}" for a, g in d.groupby("ancestry")))

# Persons with EMRAge; PhenoAge is empty where it is not available
out = d[e].drop(columns=["date_of_birth", "MCV_measured"]).copy()
out["baseline_date"] = out["baseline_date"].dt.strftime("%Y-%m-%d")
out.rename_axis("person_id").reset_index().to_csv(os.path.join(OUT_DIR, "aging_clocks.tsv"), sep="\t", index=False)

# -----------------------------------------------------------------------------
# 8. Report
# -----------------------------------------------------------------------------
with open(os.path.join(QC_DIR, "pmbb_aging_clocks.txt"), "w") as f:
    f.write("\n".join(report) + "\n")
print("\n".join(report))
print(f"[DONE] {OUT_DIR}")
