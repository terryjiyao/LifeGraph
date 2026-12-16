#!/usr/bin/env python
# =============================================================================
# Step 05: apply the trained LifeGraph model; nothing is retrained
#   - model settings, AoU scalers and the global PRS graph come from model/<run>/
#   - age and years before index: AoU training scalers
#   - PRS: z-score within each ancestry group of this cohort (prs_scaler: cohort) or AoU scalers (aou);
#     set to 0 for the model without PRS (ablation)
# Usage : python 05_predict.py config.yaml
# Output: <output_dir>/results/<run>/
#   risk_6yr.parquet   person_id + six-year risk of the 199 ICDs and DEATH
#   health_score.tsv   person_id, rmtl6_death (years), S_HS = log RMTL
#   dsm_params.npz     Weibull mixture parameters: S(t) = sum_k pi_k exp(-(lambda_k t)^kappa_k),
#                      kappa = exp(shape), lambda = exp(scale), pi = softmax(gate)
#   run_info.json      settings of this run
# =============================================================================

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
import torch
import yaml

# -----------------------------------------------------------------------------
# 0. Config, model settings and AoU preprocessing objects
# -----------------------------------------------------------------------------
CONFIG_PATH = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
BASE = os.path.dirname(CONFIG_PATH)
with open(CONFIG_PATH) as f:
    cfg = yaml.safe_load(f)
RUN = cfg["model"]["run"]
RUN_DIR = os.path.join(BASE, cfg["repo"]["model_dir"], RUN)
REF_DIR = os.path.join(BASE, cfg["repo"]["reference_dir"])
GRAPH_DIR = os.path.join(BASE, cfg["output_dir"], "graph")
RESULT_DIR = os.path.join(BASE, cfg["output_dir"], "results", RUN)
os.makedirs(RESULT_DIR, exist_ok=True)
assert cfg["prs_scaler"] in ("cohort", "aou"), "prs_scaler must be cohort or aou"

with open(os.path.join(RUN_DIR, "config.json")) as f:
    model_cfg = json.load(f)
with open(os.path.join(RUN_DIR, "preprocess.pkl"), "rb") as f:
    prep = pickle.load(f)
with open(os.path.join(REF_DIR, "target_icd_list_death.json")) as f:
    node_list = json.load(f)
node_emb = np.load(os.path.join(REF_DIR, "node_embedding_ica64_death.npy")).astype(np.float64)

ABLATE_GENETIC = bool(model_cfg["ablate_genetic"])
ANCESTRIES = ["EUR", "EAS", "AFR", "AMR"]
TAU = 6.0                                   # prediction horizon in years
N_NODES = len(node_list)
DEATH_IDX = N_NODES - 1
DEVICE = cfg["device"] if cfg["device"] != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
assert node_list[DEATH_IDX] == "DEATH" and N_NODES == model_cfg["model"]["n_nodes"] and node_emb.shape == (N_NODES, 64)

# -----------------------------------------------------------------------------
# 1. Features of steps 03 and 04
# -----------------------------------------------------------------------------
x_node = np.load(os.path.join(GRAPH_DIR, "x_node.npy")).astype(np.float64)
x_person = np.load(os.path.join(GRAPH_DIR, "x_person.npy")).astype(np.float64)
row_index = pd.read_csv(os.path.join(GRAPH_DIR, "row_index.tsv"), sep="\t", dtype=str, keep_default_na=False)
codx_edge_index = np.load(os.path.join(GRAPH_DIR, "codx_edge_index.npy"))
codx_edge_attr = np.load(os.path.join(GRAPH_DIR, "codx_edge_attr.npy"))
codx_edge_ptr = np.load(os.path.join(GRAPH_DIR, "codx_edge_ptr.npy"))
n_samples = len(x_node)
assert len(x_person) == len(row_index) == len(codx_edge_ptr) - 1 == n_samples, "run steps 02-04 again: files do not match"

# -----------------------------------------------------------------------------
# 2. Standardization
# -----------------------------------------------------------------------------
# Years before index: AoU scaler on observed diagnoses, 0 elsewhere
observed = x_node[:, :, 0] == 1
yrb = (x_node[:, :, 1] - prep["yrb_scaler"].mean_[0]) / prep["yrb_scaler"].scale_[0]
x_node[:, :, 1] = np.where(observed, yrb, 0.0)

# Age: AoU scaler
x_person[:, 0] = (x_person[:, 0] - prep["age_scaler"].mean_[0]) / prep["age_scaler"].scale_[0]

# PRS, separately for every ancestry group, node and method
anc_code = x_person[:, 2].astype(int)
if ABLATE_GENETIC:
    x_node[:, :, 2:5] = 0.0
else:
    for a in np.unique(anc_code):
        rows = anc_code == a
        for col in (2, 3, 4):
            if cfg["prs_scaler"] == "aou":
                mean, sd = prep["prs_scalers"][(col, int(a))].mean_, prep["prs_scalers"][(col, int(a))].scale_
            else:
                mean, sd = x_node[rows, :, col].mean(axis=0), x_node[rows, :, col].std(axis=0)
                sd = np.where(sd > 0, sd, 1.0)
            x_node[rows, :, col] = (x_node[rows, :, col] - mean) / sd
        print(f"{ANCESTRIES[a]}: {rows.sum():,} persons | PRS scaler: {cfg['prs_scaler']}")
assert np.isfinite(x_node).all() and np.isfinite(x_person).all()

# -----------------------------------------------------------------------------
# 3. Trained model
# -----------------------------------------------------------------------------
sys.path.insert(0, os.path.join(BASE, cfg["repo"]["model_code_dir"]))
from GH07_model import DiseaseGATDSM
model = DiseaseGATDSM(**model_cfg["model"]).to(DEVICE)
state = torch.load(os.path.join(RUN_DIR, cfg["model"]["checkpoint"]), map_location=DEVICE, weights_only=True)
model.load_state_dict(state, strict=True)
model.eval()
print(f"model: {RUN}/{cfg['model']['checkpoint']} | device: {DEVICE} | persons: {n_samples:,}")

# -----------------------------------------------------------------------------
# 4. Inference; the 72-dim layout [obs, years, PRS x3, embedding x64, age, sex, ancestry] is built per batch
# -----------------------------------------------------------------------------
edge_index_t = torch.from_numpy(np.asarray(prep["edge_index"])).long().to(DEVICE)
edge_attr_t = torch.from_numpy(np.asarray(prep["edge_attr"])).float().to(DEVICE)
codx_index_t = torch.from_numpy(codx_edge_index).long().to(DEVICE)
codx_attr_t = torch.from_numpy(codx_edge_attr).float().to(DEVICE)
codx_ptr_t = torch.from_numpy(codx_edge_ptr).long()

shape_parts, scale_parts, gate_parts = [], [], []
with torch.no_grad():
    for start in range(0, n_samples, cfg["batch_size"]):
        rows = np.arange(start, min(start + cfg["batch_size"], n_samples))
        x = np.concatenate([
            x_node[rows],
            np.broadcast_to(node_emb, (len(rows),) + node_emb.shape),
            np.broadcast_to(x_person[rows, None, :], (len(rows), N_NODES, 3)),
        ], axis=2)
        shape, scale, gate = model(torch.from_numpy(x).float().to(DEVICE), edge_index_t, edge_attr_t,
                                   codx_index_t, codx_attr_t, codx_ptr_t, torch.from_numpy(rows))
        shape_parts.append(shape.cpu()); scale_parts.append(scale.cpu()); gate_parts.append(gate.cpu())
        if (start // cfg["batch_size"]) % 100 == 0:
            print(f"[INFO] {rows[-1] + 1:,} / {n_samples:,}")
shape, scale, gate = torch.cat(shape_parts), torch.cat(scale_parts), torch.cat(gate_parts)
assert torch.isfinite(shape).all() and torch.isfinite(scale).all() and torch.isfinite(gate).all()

# -----------------------------------------------------------------------------
# 5. Six-year risk, and the health score S_HS = log of the restricted mean time lost of the death node
# -----------------------------------------------------------------------------
log_pi, kappa, lam = torch.log_softmax(gate, dim=-1), shape.exp(), scale.exp()
risk = (1.0 - torch.logsumexp(log_pi - torch.pow(lam * TAU, kappa), dim=-1).exp()).clamp(0, 1).numpy()

t_grid = torch.linspace(0.0, TAU, 121).view(1, 1, -1)
S_death = torch.logsumexp(log_pi[:, DEATH_IDX, :, None] - torch.pow(lam[:, DEATH_IDX, :, None] * t_grid, kappa[:, DEATH_IDX, :, None]),
                          dim=1).exp().clamp(0, 1).numpy().astype(np.float64)
lost = 1.0 - S_death
rmtl = ((lost[:, 1:] + lost[:, :-1]) / 2).sum(axis=1) * TAU / 120          # trapezoid rule

# -----------------------------------------------------------------------------
# 6. Save
# -----------------------------------------------------------------------------
person_id = row_index["person_id"].to_numpy()
risk_df = pd.DataFrame(risk.astype(np.float32), columns=node_list)
risk_df.insert(0, "person_id", person_id)
risk_df.to_parquet(os.path.join(RESULT_DIR, "risk_6yr.parquet"), index=False)
pd.DataFrame({"person_id": person_id, "rmtl6_death": rmtl, "S_HS": np.log(np.clip(rmtl, 1e-6, None))}).to_csv(
    os.path.join(RESULT_DIR, "health_score.tsv"), sep="\t", index=False)
np.savez_compressed(os.path.join(RESULT_DIR, "dsm_params.npz"), person_id=person_id.astype(str), node_list=np.array(node_list),
                    shape=shape.numpy(), scale=scale.numpy(), gate=gate.numpy())
with open(os.path.join(RESULT_DIR, "run_info.json"), "w") as f:
    json.dump({"cohort": cfg["cohort_name"], "model_run": RUN, "checkpoint": cfg["model"]["checkpoint"],
               "ablate_genetic": ABLATE_GENETIC, "prs_scaler": None if ABLATE_GENETIC else cfg["prs_scaler"],
               "age_and_years_scaler": "aou", "n_persons": int(n_samples),
               "n_by_ancestry": {ANCESTRIES[a]: int((anc_code == a).sum()) for a in np.unique(anc_code)},
               "design": cfg["design"], "torch": torch.__version__}, f, indent=2)
print(f"six-year risk: mean {risk[:, :DEATH_IDX].mean():.4f} (ICDs), {risk[:, DEATH_IDX].mean():.4f} (death)")
print(f"results: {os.path.normpath(RESULT_DIR)}")
