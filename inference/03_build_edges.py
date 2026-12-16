#!/usr/bin/env python
# =============================================================================
# Step 03: individual graph edges from the observation-window diagnoses
#   (same rules as all_of_us/GH03_edge_features.ipynb, section 5)
#   - ICD -> ICD: every ordered pair of a person's diagnoses, earlier -> later; same-day pairs once
#   - ICD -> DEATH: every diagnosis
#   Edge attributes [strength, sign, type]: strength = exp(-gap / 2 years), sign = 1 ordered / 0 same day, type = 1
# The global PRS edges are part of the trained model (preprocess.pkl) and are added in step 05.
# Stored CSR-style: person s owns the columns ptr[s]:ptr[s + 1]
# Usage : python 03_build_edges.py config.yaml
# Output: <output_dir>/graph/codx_edge_index.npy, codx_edge_attr.npy, codx_edge_ptr.npy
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

N_ICD = len(target_icd_list)
DEATH_IDX = N_ICD
TAU_GAP = 2.0          # years; decay constant used in training

# -----------------------------------------------------------------------------
# 1. Diagnosis matrices in node order
# -----------------------------------------------------------------------------
df = pd.read_parquet(os.path.join(OUT_DIR, "cohort", "df_cohort.parquet"))
obs = df[[f"{icd}_obs" for icd in target_icd_list]].to_numpy() == 1
years = df[[f"{icd}_years_before_index" for icd in target_icd_list]].to_numpy(dtype=np.float64)
n_samples = len(df)
assert np.isfinite(years[obs]).all() and (years[obs] > 0).all(), "observed diagnoses need a positive years_before_index"

# -----------------------------------------------------------------------------
# 2. Edges per person
# -----------------------------------------------------------------------------
src_parts, tgt_parts, attr_parts = [], [], []
ptr = np.zeros(n_samples + 1, dtype=np.int64)
for s in range(n_samples):
    nodes = np.flatnonzero(obs[s])
    yrs = years[s, nodes]

    # ICD -> ICD: gap > 0 means that the source is the earlier diagnosis
    src, tgt = np.meshgrid(nodes, nodes, indexing="ij")
    gap = yrs[:, None] - yrs[None, :]
    ordered = gap > 0
    tie = (gap == 0) & (src < tgt)
    n_ordered, n_tie = int(ordered.sum()), int(tie.sum())

    # ICD -> DEATH: the death node sits at the index date, so the gap is years before index
    src_parts.append(np.concatenate([src[ordered], src[tie], nodes]))
    tgt_parts.append(np.concatenate([tgt[ordered], tgt[tie], np.full(len(nodes), DEATH_IDX)]))
    strength = np.exp(-np.concatenate([gap[ordered], np.zeros(n_tie), yrs]) / TAU_GAP)
    sign = np.concatenate([np.ones(n_ordered), np.zeros(n_tie), np.ones(len(nodes))])
    attr_parts.append(np.column_stack([strength, sign, np.ones(len(strength))]))
    ptr[s + 1] = ptr[s] + len(strength)

edge_index = np.stack([np.concatenate(src_parts), np.concatenate(tgt_parts)]).astype(np.int64)
edge_attr = np.concatenate(attr_parts).astype(np.float32)

# -----------------------------------------------------------------------------
# 3. Sanity checks and save
# -----------------------------------------------------------------------------
n_dx = obs.sum(axis=1)
assert ptr[-1] == edge_index.shape[1] == len(edge_attr)
assert np.array_equal(np.diff(ptr), n_dx * (n_dx - 1) // 2 + n_dx), "one edge per pair of diagnoses plus one per diagnosis expected"
assert (edge_index[0] != edge_index[1]).all() and edge_index[0].max() < N_ICD and edge_index[1].max() == DEATH_IDX
np.save(os.path.join(GRAPH_DIR, "codx_edge_index.npy"), edge_index)
np.save(os.path.join(GRAPH_DIR, "codx_edge_attr.npy"), edge_attr)
np.save(os.path.join(GRAPH_DIR, "codx_edge_ptr.npy"), ptr)
print(f"persons: {n_samples:,} | diagnoses per person: median {np.median(n_dx):.0f}, max {n_dx.max()} | edges: {ptr[-1]:,}")
