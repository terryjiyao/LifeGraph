#!/usr/bin/env python
# =============================================================================
# Step 00 (PMBB only): write the three standard input files from the PMBB release
#   person.tsv    person table, death table, ancestry from the by-ancestry PCA files,
#                 last_ehr_date = last record in any EHR table listed in the config
#   diagnosis.tsv ICD-10 records of the 199 target roots, all dates
#   prs.parquet   597 PRS from the .sscore files scored earlier with PLINK2 (no new scoring)
# Usage : python pmbb/00_prepare_pmbb.py pmbb/config_pmbb.yaml       (then inference/01 ... 06)
# Output: the three files named under "input" in the config, and <output_dir>/qc/pmbb_prepare.txt
#   All three files hold individual-level data: keep them on the PMBB server.
# =============================================================================

import os
import sys
import glob
import json
import numpy as np
import pandas as pd
import yaml

# -----------------------------------------------------------------------------
# 0. Config
# -----------------------------------------------------------------------------
CONFIG_PATH = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "config_pmbb.yaml")
BASE = os.path.dirname(CONFIG_PATH)
with open(CONFIG_PATH) as f:
    cfg = yaml.safe_load(f)
P = cfg["pmbb"]
TABLE = os.path.join(P["phenotype_dir"], P["release"] + "_phenotype_{}.txt")      # path of one phenotype table
PERSON_OUT = os.path.join(BASE, cfg["input"]["person"])
DIAGNOSIS_OUT = os.path.join(BASE, cfg["input"]["diagnosis"])
PRS_OUT = os.path.join(BASE, cfg["input"]["prs"])
REF_DIR = os.path.join(BASE, cfg["repo"]["reference_dir"])
QC_DIR = os.path.join(BASE, cfg["output_dir"], "qc")
for d in [os.path.dirname(PERSON_OUT), os.path.dirname(DIAGNOSIS_OUT), os.path.dirname(PRS_OUT), QC_DIR]:
    os.makedirs(d, exist_ok=True)

ADMIN_CUTOFF = str(cfg["admin_cutoff"])          # ISO dates compare correctly as text
CHUNK = 5_000_000
ISO_DATE = r"^\d{4}-\d{2}-\d{2}$"
with open(os.path.join(REF_DIR, "target_icd_list.json")) as f:
    target_icd_set = set(json.load(f))
report = [f"release: {P['release']} | admin_cutoff: {ADMIN_CUTOFF}"]

# -----------------------------------------------------------------------------
# 1. Person table: date of birth and sex at birth (OMOP gender concepts)
# -----------------------------------------------------------------------------
person_raw = pd.read_csv(TABLE.format("person"), sep="\t", dtype=str,
                         usecols=["person_id", "gender_concept_id", "year_of_birth", "month_of_birth",
                                  "day_of_birth", "birth_datetime"])
assert person_raw["person_id"].is_unique, "person table: duplicated person_id"
person = pd.DataFrame({"person_id": person_raw["person_id"].str.strip()})

# Date of birth: birth_datetime, otherwise year, month and day
dob = pd.to_datetime(person_raw["birth_datetime"].str[:10], format="%Y-%m-%d", errors="coerce")
dob_parts = pd.to_datetime(pd.DataFrame({"year": pd.to_numeric(person_raw["year_of_birth"], errors="coerce"),
                                         "month": pd.to_numeric(person_raw["month_of_birth"], errors="coerce"),
                                         "day": pd.to_numeric(person_raw["day_of_birth"], errors="coerce")}),
                           errors="coerce")
person["date_of_birth"] = dob.fillna(dob_parts)

# Sex at birth: 8507 male, 8532 female; any other concept is dropped in step 02
person["sex_at_birth"] = person_raw["gender_concept_id"].map({"8507": "Male", "8532": "Female"}).fillna("Other")
# Persons without a date of birth have no age at the index date and are left out
report.append(f"person table: {len(person):,} persons | without date of birth (left out): {int(person['date_of_birth'].isna().sum()):,}")
person = person[person["date_of_birth"].notna()].reset_index(drop=True)
report.append("sex at birth: " + ", ".join(f"{k} {v:,}" for k, v in person["sex_at_birth"].value_counts().items()))
person_ids = set(person["person_id"])

# -----------------------------------------------------------------------------
# 2. Death date: earliest date per person
# -----------------------------------------------------------------------------
death = pd.read_csv(TABLE.format("death"), sep="\t", dtype=str, usecols=["person_id", "death_date"])
death["death_date"] = pd.to_datetime(death["death_date"].str[:10], format="%Y-%m-%d", errors="coerce")
death_first = death.dropna().groupby("person_id")["death_date"].min()
person["date_of_death"] = person["person_id"].map(death_first)
report.append(f"death table: {death['person_id'].nunique():,} persons | matched to the person table: {int(person['date_of_death'].notna().sum()):,}")

# -----------------------------------------------------------------------------
# 3. Genetic ancestry: the by-ancestry PCA file that holds the person (as in AoU and the earlier PMBB run)
#    SAS, UNK and persons in no file are kept here and dropped in step 02
# -----------------------------------------------------------------------------
anc_frames = []
for anc in ["EUR", "EAS", "AFR", "AMR", "SAS", "UNK"]:
    path = os.path.join(P["pca_dir"], f"{P['release']}_genetic_imputed.no1KG.eigenvectors.{anc}.tsv")
    eig = pd.read_csv(path, sep="\t", dtype=str)
    eig.columns = [c.lstrip("#") for c in eig.columns]
    id_col = "IID" if "IID" in eig.columns else eig.columns[0]
    anc_frames.append(pd.DataFrame({"person_id": eig[id_col].str.strip(), "ancestry": anc}))
anc = pd.concat(anc_frames, ignore_index=True)
n_multi = int(anc["person_id"].duplicated().sum())
anc = anc.drop_duplicates("person_id", keep="first")
person["ancestry"] = person["person_id"].map(anc.set_index("person_id")["ancestry"]).fillna("none")
report.append(f"ancestry files: {len(anc):,} persons, {n_multi:,} in more than one file (first kept)")
report.append("ancestry in the person table: " + ", ".join(f"{k} {v:,}" for k, v in person["ancestry"].value_counts().items()))

# -----------------------------------------------------------------------------
# 4. Diagnoses: ICD-10 records of the target roots, all dates
#    Records whose source concept is ICD-9-CM are left out, so ICD-9 E codes cannot pose as ICD-10 roots
# -----------------------------------------------------------------------------
icd9_ids = set()
for blk in pd.read_csv(TABLE.format("concept"), sep="\t", dtype=str, usecols=["concept_id", "vocabulary_id"],
                       chunksize=CHUNK, quoting=3):
    icd9_ids.update(blk.loc[blk["vocabulary_id"] == "ICD9CM", "concept_id"])

parts, n_rows, n_icd9, n_not_icd10, n_no_dot, n_bad_date = [], 0, 0, 0, 0, 0
for k, blk in enumerate(pd.read_csv(TABLE.format("conditions_icd10"), sep="\t", dtype=str, chunksize=CHUNK,
                                    usecols=["person_id", "condition_start_date", "condition_start_datetime",
                                             "condition_source_value", "condition_source_concept_id"])):
    n_rows += len(blk)
    blk = blk[blk["person_id"].isin(person_ids)]
    is_icd9 = blk["condition_source_concept_id"].isin(icd9_ids)
    n_icd9 += int(is_icd9.sum())
    blk = blk[~is_icd9]

    # Root = first three characters of a valid ICD-10 code (E11.9 and E119 both give E11)
    code = blk["condition_source_value"].str.upper().str.strip()
    valid = code.str.match(r"^[A-Z][0-9][0-9A-Z]", na=False)
    n_not_icd10 += int((~valid).sum())
    blk, code = blk[valid], code[valid]
    n_no_dot += int((~code.str.contains(".", regex=False) & (code.str.len() > 3)).sum())
    blk = blk.assign(icd10=code.str[:3])
    blk = blk[blk["icd10"].isin(target_icd_set)]

    # Date: condition_start_date, otherwise the date part of condition_start_datetime
    date = blk["condition_start_date"].str[:10].where(blk["condition_start_date"].str[:10].str.match(ISO_DATE, na=False),
                                                       blk["condition_start_datetime"].str[:10])
    ok = date.str.match(ISO_DATE, na=False)
    n_bad_date += int((~ok).sum())
    parts.append(pd.DataFrame({"person_id": blk["person_id"], "icd10": blk["icd10"], "date": date})[ok].drop_duplicates())
    print(f"[INFO] conditions: chunk {k + 1}, {n_rows:,} rows read")

# Same person, root and day counted once
dx = pd.concat(parts, ignore_index=True).drop_duplicates().sort_values(["person_id", "date", "icd10"], ignore_index=True)
report.append(f"conditions_icd10: {n_rows:,} rows | ICD-9-CM source concept: {n_icd9:,} | not an ICD-10 code: {n_not_icd10:,} | "
              f"codes without a dot: {n_no_dot:,} | no valid date: {n_bad_date:,}")
report.append(f"diagnosis.tsv: {len(dx):,} rows | persons: {dx['person_id'].nunique():,} | target roots: {dx['icd10'].nunique()} / {len(target_icd_set)}")

# -----------------------------------------------------------------------------
# 5. last_ehr_date: last record on or before admin_cutoff in any EHR table of the config
# -----------------------------------------------------------------------------
last_parts = []
for pattern, date_col in P["ehr_activity"].items():
    paths = sorted(glob.glob(TABLE.format(pattern)))
    if not paths:
        sys.exit(f"[ERROR] no table matches {TABLE.format(pattern)}")
    n_tab, n_after, latest = 0, 0, ""
    for path in paths:
        for blk in pd.read_csv(path, sep="\t", dtype=str, usecols=["person_id", date_col], chunksize=CHUNK, quoting=3):
            d = blk[date_col].str[:10]
            ok = d.str.match(ISO_DATE, na=False) & blk["person_id"].isin(person_ids)
            n_tab += int(ok.sum())
            if ok.any():
                latest = max(latest, d[ok].max())
            after = ok & (d > ADMIN_CUTOFF)
            n_after += int(after.sum())
            keep = ok & ~after
            last_parts.append(pd.DataFrame({"person_id": blk["person_id"][keep], "d": d[keep]}).groupby("person_id")["d"].max())
    report.append(f"EHR activity {pattern} ({len(paths)} file{'s' * (len(paths) > 1)}): {n_tab:,} dated records | "
                  f"latest date {latest} | after admin_cutoff (ignored): {n_after:,}")
    print(f"[INFO] EHR activity: {pattern} done")
last_ehr = pd.concat(last_parts).groupby(level=0).max()
person["last_ehr_date"] = pd.to_datetime(person["person_id"].map(last_ehr), format="%Y-%m-%d")
report.append(f"persons with an EHR activity date: {int(person['last_ehr_date'].notna().sum()):,} / {len(person):,}")

# -----------------------------------------------------------------------------
# 6. PRS: SCORE1_SUM of the 597 .sscore files, named as in reference/prs_manifest.tsv
# -----------------------------------------------------------------------------
manifest = pd.read_csv(os.path.join(REF_DIR, "prs_manifest.tsv"), sep="\t")
sscore_path = {os.path.basename(p): p for p in glob.glob(os.path.join(P["sscore_dir"], "*", "*.sscore"))}
sscore_name = manifest["file"].str.replace(".PRS.txt", ".sscore", regex=False)
missing = sscore_name[~sscore_name.isin(sscore_path.keys())].tolist()
if missing:
    sys.exit(f"[ERROR] {len(missing)} of {len(manifest)} .sscore files not found under {P['sscore_dir']}, e.g. {missing[:3]}")

prs_cols = {}
for col, name in zip(manifest["prs_column"], sscore_name):
    s = pd.read_csv(sscore_path[name], sep="\t", dtype={"#IID": str}, usecols=["#IID", "SCORE1_SUM"])
    assert s["#IID"].is_unique, f"{name}: duplicated IID"
    prs_cols[col] = s.set_index("#IID")["SCORE1_SUM"]
prs = pd.DataFrame(prs_cols)
prs.index = prs.index.str.strip()
prs = prs.rename_axis("person_id").reset_index()
n_incomplete = int(prs[manifest["prs_column"]].isna().any(axis=1).sum())
report.append(f"prs.parquet: {len(prs):,} genotyped persons x {len(manifest)} PRS | in the person table: "
              f"{int(prs['person_id'].isin(person_ids).sum()):,} | with a missing PRS: {n_incomplete:,}")

# -----------------------------------------------------------------------------
# 7. Write the standard files (dates as YYYY-MM-DD)
# -----------------------------------------------------------------------------
person_out = person[["person_id", "date_of_birth", "sex_at_birth", "ancestry", "date_of_death", "last_ehr_date"]].copy()
for c in ["date_of_birth", "date_of_death", "last_ehr_date"]:
    person_out[c] = person_out[c].dt.strftime("%Y-%m-%d")
person_out.to_csv(PERSON_OUT, sep="\t", index=False)
dx.to_csv(DIAGNOSIS_OUT, sep="\t", index=False)
prs.to_parquet(PRS_OUT, index=False)

with open(os.path.join(QC_DIR, "pmbb_prepare.txt"), "w") as f:
    f.write("\n".join(report) + "\n")
print("\n".join(f"[INFO] {r}" for r in report))
print(f"[DONE] {PERSON_OUT}\n       {DIAGNOSIS_OUT}\n       {PRS_OUT}")
