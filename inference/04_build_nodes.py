#!/usr/bin/env python
# =============================================================================
# Step 04: node features and outcomes in the layout used for training
#   (same rules as all_of_us/GH04_node_features.ipynb)
#   x_node.npy   [N, 200, 5]  diagnosis in window, years before index, PRS C+T / lassosum2 / LDpred2 (raw)
#   x_person.npy [N, 3]       age at the index date, sex (1 = Male), ancestry code (EUR 0, EAS 1, AFR 2, AMR 3)
#   y.npy, mask.npy, tte.npy  [N, 200] event, valid outcome, years to event or censoring (only with outcomes)
#   row_index.tsv             person_id and ancestry of every row
# Node order: the 199 target ICDs, then DEATH (no diagnosis and no PRS of its own)
# Usage : python 04_build_nodes.py config.yaml
# Output: <output_dir>/graph/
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
OUT_DIR = os.path.join(BASE, cfg["output_dir"])
GRAPH_DIR = os.path.join(OUT_DIR, "graph")
os.makedirs(GRAPH_DIR, exist_ok=True)
with open(os.path.join(BASE, cfg["repo"]["reference_dir"], "target_icd_list.json")) as f:
    target_icd_list = json.load(f)

INDEX_DATE = pd.Timestamp(cfg["design"]["index_date"], tz="UTC")
ANCESTRY_CODE = {"EUR": 0, "EAS": 1, "AFR": 2, "AMR": 3}
PRS_MODELS = ["C+T-pseudo", "lassosum2-pseudo", "LDpred2-pseudo"]
N_ICD = len(target_icd_list)
DEATH_IDX = N_ICD

# -----------------------------------------------------------------------------
# 1. Cohort and PRS in the same row order
# -----------------------------------------------------------------------------
df = pd.read_parquet(os.path.join(OUT_DIR, "cohort", "df_cohort.parquet"))
n_samples = len(df)
prs = pd.read_parquet(os.path.join(BASE, cfg["input"]["prs"]))
prs["person_id"] = prs["person_id"].astype(str)
prs = prs.set_index("person_id").loc[df["person_id"]]

# -----------------------------------------------------------------------------
# 2. Node features
# -----------------------------------------------------------------------------
x_node = np.zeros((n_samples, N_ICD + 1, 5), dtype=np.float32)
x_node[:, :N_ICD, 0] = df[[f"{icd}_obs" for icd in target_icd_list]].to_numpy()
x_node[:, :N_ICD, 1] = df[[f"{icd}_years_before_index" for icd in target_icd_list]].to_numpy()
x_node[:, DEATH_IDX, 1] = np.nan
for m, model in enumerate(PRS_MODELS):
    x_node[:, :N_ICD, 2 + m] = prs[[f"{icd}_prs_{model}" for icd in target_icd_list]].to_numpy()
assert np.array_equal(np.isnan(x_node[:, :, 1]), x_node[:, :, 0] == 0), "years_before_index must exist exactly where a diagnosis exists"
assert np.isfinite(x_node[:, :, 2:]).all(), "missing PRS"

# -----------------------------------------------------------------------------
# 3. Person features: age at the index date, sex, ancestry
# -----------------------------------------------------------------------------
x_person = np.column_stack([
    (INDEX_DATE - df["date_of_birth"]).dt.days / 365.25,
    (df["sex_at_birth"] == "Male").astype(float),
    df["ancestry"].map(ANCESTRY_CODE).astype(float),
]).astype(np.float32)
assert np.isfinite(x_person).all()
print(f"age at {INDEX_DATE.date()}: min {x_person[:, 0].min():.1f}, mean {x_person[:, 0].mean():.1f}, max {x_person[:, 0].max():.1f}")

np.save(os.path.join(GRAPH_DIR, "x_node.npy"), x_node)
np.save(os.path.join(GRAPH_DIR, "x_person.npy"), x_person)
df[["person_id", "ancestry"]].to_csv(os.path.join(GRAPH_DIR, "row_index.tsv"), sep="\t", index=False)
print(f"x_node {x_node.shape} | x_person {x_person.shape}")

# -----------------------------------------------------------------------------
# 4. Outcomes, when follow-up data were given
# -----------------------------------------------------------------------------
if "DEATH_label" in df.columns:
    nodes = target_icd_list + ["DEATH"]
    label = df[[f"{n}_label" for n in nodes]].to_numpy(dtype=np.float64)
    time = df[[f"{n}_time_to_event" for n in nodes]].to_numpy(dtype=np.float64)
    assert np.array_equal(np.isnan(label), np.isnan(time)), "label and time must be missing together"
    np.save(os.path.join(GRAPH_DIR, "y.npy"), np.nan_to_num(label).astype(np.int8))
    np.save(os.path.join(GRAPH_DIR, "mask.npy"), (~np.isnan(label)).astype(np.int8))
    np.save(os.path.join(GRAPH_DIR, "tte.npy"), np.nan_to_num(time).astype(np.float32))
    print(f"outcomes: {int(np.nansum(label[:, :N_ICD])):,} disease events, {int(label[:, DEATH_IDX].sum()):,} deaths")
