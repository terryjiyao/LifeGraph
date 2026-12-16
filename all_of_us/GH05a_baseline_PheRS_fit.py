# ============================================================
# phers_fit.py - GH06a PheRS for all 199 ICDs, sharded across workers on one node
# Usage:   python -u phers_fit.py <worker_id> <n_workers> [n_jobs]
# Example: python -u phers_fit.py 0 4 16   -> worker 0 of 4, 16 CPUs for GridSearchCV
# Worker k fits ICDs target_icd_list[k::n_workers]; finished ICDs (phers_holdout.tsv exists) are skipped.
# The model code is the GH06a / GH6 PheRS code; only data loading and n_jobs differ.
# ============================================================
import os
import sys
import json
import time
import pickle
import csv
import numpy as np
import pandas as pd

from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score

# ---- Worker arguments ----
WORKER_ID = int(sys.argv[1])
N_WORKERS = int(sys.argv[2])
N_JOBS = int(sys.argv[3]) if len(sys.argv) > 3 else 16
assert 0 <= WORKER_ID < N_WORKERS

# ---- Paths (same as GH06a) ----
GH_HOME = "/home/jupyter/workspace/rw-migration-aou-rw-1383a7b6/data/graph_project/"
FEATURE_DIR = os.path.join(GH_HOME, "features")
OUTDIR = os.path.join(GH_HOME, "model", "PheRS")
os.makedirs(OUTDIR, exist_ok=True)
PRS_MODELS = ["C+T-pseudo", "lassosum2-pseudo", "LDpred2-pseudo"]   # order of x_node[:, :, 2:5]

# ---- GH04 arrays (memory-mapped; each ICD reads only its own columns) ----
x_node = np.load(os.path.join(FEATURE_DIR, "x_node.npy"), mmap_mode="r")      # [N, 200, 5]
x_person = np.load(os.path.join(FEATURE_DIR, "x_person.npy"))                 # [N, 3] age, sex, anc_code
y_node = np.load(os.path.join(FEATURE_DIR, "y.npy"), mmap_mode="r")
mask_node = np.load(os.path.join(FEATURE_DIR, "mask.npy"), mmap_mode="r")
tte_node = np.load(os.path.join(FEATURE_DIR, "tte.npy"), mmap_mode="r")
row_index = pd.read_parquet(os.path.join(FEATURE_DIR, "row_index.parquet")).sort_values("row").reset_index(drop=True)
with open(os.path.join(FEATURE_DIR, "node_list.json"), "r") as f:
    node_list = json.load(f)
assert node_list[-1] == "DEATH"
assert len(row_index) == x_node.shape[0] and (row_index["row"].to_numpy() == np.arange(len(row_index))).all()

# ---- PheRS uses ICD nodes only (DEATH excluded) ----
target_icd_list = node_list[:-1]
N_ICD = len(target_icd_list)
person_id = row_index["person_id"].astype("int64").to_numpy()

# ---- ICDs for this worker (round-robin), minus those already finished ----
TRAIT_SET = target_icd_list[WORKER_ID::N_WORKERS]
TRAIT_SET = [c for c in TRAIT_SET if not os.path.exists(os.path.join(OUTDIR, c, "phers_holdout.tsv"))]
print(f"[worker {WORKER_ID}/{N_WORKERS}] {len(TRAIT_SET)} ICDs to fit, n_jobs={N_JOBS}: {TRAIT_SET}", flush=True)

# ---- Past-diagnosis block for all ICD nodes (shared by every ICD of this worker) ----
all_obs_cols = [f"{c}_obs" for c in target_icd_list]
obs_block = pd.DataFrame(np.asarray(x_node[:, :N_ICD, 0]), columns=all_obs_cols)
obs_block.insert(0, "person_id", person_id)

# ---- Shared GH04 split, looked up by person_id ----
split_map = dict(zip(person_id, row_index["split"]))

failed = []
for icd in TRAIT_SET:
    t0 = time.time()
    try:
        # ---- Per-ICD df with the GH6 df_cohort column names: label / tte / PRS of this ICD + age, sex ----
        jt = target_icd_list.index(icd)
        valid = np.asarray(mask_node[:, jt]) == 1
        df = pd.DataFrame({"person_id": person_id, "age": x_person[:, 0], "sex_at_birth": x_person[:, 1]})
        df[f"{icd}_label"] = np.where(valid, np.asarray(y_node[:, jt]), np.nan)
        df[f"{icd}_time_to_event"] = np.where(valid, np.asarray(tte_node[:, jt]), np.nan)
        for m, model in enumerate(PRS_MODELS):
            df[f"{icd}_prs_{model}"] = np.asarray(x_node[:, jt, 2 + m])

        # ======== PheRS code (GH06a cell, unchanged except n_jobs) ========
        # Start from person_id as a DataFrame (double brackets)
        data = obs_block.drop(columns=[f"{icd}_obs"]).copy()

        # ---- Load three PRS models for this trait (GH04 x_node, raw SCORE1_SUM) and merge by person_id ----
        for model in PRS_MODELS:
            col_name = f"{icd}_prs_{model}"
            sscore_df = df[["person_id", col_name]].copy()
            sscore_df[col_name] = -sscore_df[col_name]

            # Align by person_id
            data = data.merge(sscore_df, on="person_id", how="left")

        extra_cols = ["person_id", f"{icd}_label", f"{icd}_time_to_event", "age", "sex_at_birth"]
        data = (
            data.merge(df[extra_cols], on="person_id", how="left")
                .rename(columns={f"{icd}_label": "y", f"{icd}_time_to_event": "tte", "sex_at_birth": "sex"})
                .dropna(subset=["y", "tte", "age", "sex"])
                .reset_index(drop=True)
        )

        non_feat = {"person_id", "y", "tte", "age", "sex"}
        feature_cols = [c for c in data.columns if c not in non_feat]
        X = data[feature_cols].values
        y = data["y"].values.astype(int)

        # ---- Shared GH04 split by person_id: train -> fit, val -> check set (was 15%), test -> holdout (was 50%) ----
        split_i = data["person_id"].map(split_map).to_numpy()
        idx_train = np.flatnonzero(split_i == "train")
        idx_test = np.flatnonzero(split_i == "val")
        idx_holdout = np.flatnonzero(split_i == "test")
        X_train, X_test, X_holdout = X[idx_train], X[idx_test], X[idx_holdout]
        y_train, y_test, y_holdout = y[idx_train], y[idx_test], y[idx_holdout]

        # Impute missing values with column mean (fit on train, apply to all)
        imp = SimpleImputer(missing_values=np.nan, strategy="mean")
        X_train   = imp.fit_transform(X_train)
        X_test    = imp.transform(X_test)
        X_holdout = imp.transform(X_holdout)

        # Standardize features (fit on train, apply to all)
        scaler = StandardScaler()
        X_train   = scaler.fit_transform(X_train)
        X_test    = scaler.transform(X_test)
        X_holdout = scaler.transform(X_holdout)

        # ---- Fit PheRS ----
        hyper_grid = {
            "l1_ratio": list(np.arange(0.05, 1.0, 0.05)),
            "C": [1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 5e-1, 1.0],
        }
        logreg = LogisticRegression(
            penalty="elasticnet", random_state=42, solver="saga",
            class_weight="balanced", max_iter=250, tol=0.005,
        )
        grid = GridSearchCV(
            logreg, hyper_grid, cv=5, n_jobs=N_JOBS, refit=True,
            scoring="neg_log_loss", verbose=1, error_score="raise",
        )
        grid.fit(X_train, y_train)

        # ---- Evaluate on the validation split ----
        probs_test = grid.predict_proba(X_test)[:, 1]
        auc_test = roc_auc_score(y_test, probs_test)
        ap_test  = average_precision_score(y_test, probs_test)
        print(f"{icd}: test AUC={auc_test:.4f}, AP={ap_test:.4f}", flush=True)

        # ---- Generate PheRS scores for the test split (for downstream Cox / PRS integration) ----
        phers_holdout = grid.predict_proba(X_holdout)[:, 1]

        # ---- Save outputs ----
        outdir_i = os.path.join(OUTDIR, icd)
        os.makedirs(outdir_i, exist_ok=True)

        with open(os.path.join(outdir_i, "imputer.pkl"), "wb") as f:
            pickle.dump(imp, f)
        with open(os.path.join(outdir_i, "scaler.pkl"), "wb") as f:
            pickle.dump(scaler, f)
        with open(os.path.join(outdir_i, "best_model.pkl"), "wb") as f:
            pickle.dump(grid.best_estimator_, f)
        with open(os.path.join(outdir_i, "cv_results.pkl"), "wb") as f:
            pickle.dump(grid.cv_results_, f)

        with open(os.path.join(outdir_i, "best_model_hyperparameters.txt"), "wt") as f:
            f.write(f"Best neg_log_loss: {grid.best_score_}\n")
            f.write("Best model hyperparameters:\n")
            f.write(str(grid.best_params_))

        with open(os.path.join(outdir_i, "best_model_coefficients.txt"), "wt") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["feature_name", "coefficient"])
            w.writerow(["intercept", grid.best_estimator_.intercept_[0]])
            for i, feat in enumerate(feature_cols):
                w.writerow([feat, grid.best_estimator_.coef_[0, i]])

        # ---- Save PheRS scores on the test split along with person_id, y, tte, age, sex, PRS ----
        # Written last, so its presence marks the ICD as finished (skip check on restart)
        holdout_df = data.iloc[idx_holdout].copy()
        holdout_df["phers"] = phers_holdout
        holdout_df.to_csv(os.path.join(outdir_i, "phers_holdout.tsv"), sep="\t", index=False)
        print(f"[worker {WORKER_ID}] {icd} done in {(time.time() - t0) / 60:.1f} min", flush=True)

    except Exception as ex:
        # Keep the worker running; a rerun retries only the ICDs without phers_holdout.tsv
        failed.append(icd)
        print(f"[worker {WORKER_ID}] {icd} FAILED: {type(ex).__name__}: {ex}", flush=True)

print(f"[worker {WORKER_ID}] finished; failed ICDs: {failed}", flush=True)
