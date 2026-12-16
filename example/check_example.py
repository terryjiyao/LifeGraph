#!/usr/bin/env python
# =============================================================================
# Compare the results of the simulated example with the reference results in expected/
# Usage : python example/check_example.py        (after steps 01-06 with config_example.yaml)
# Small numerical differences between computers are normal; the tolerance is 1e-4 (0.002 for C-td).
# =============================================================================

import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TOLERANCE = 1e-4

# The expected file holds six-year risks of a few nodes and the health score S_HS
expected = pd.read_csv(os.path.join(HERE, "expected", "example_full.tsv"), sep="\t", dtype={"person_id": str}).set_index("person_id")
risk = pd.read_parquet(os.path.join(HERE, "output", "results", "full", "risk_6yr.parquet")).set_index("person_id")
score = pd.read_csv(os.path.join(HERE, "output", "results", "full", "health_score.tsv"), sep="\t", dtype={"person_id": str}).set_index("person_id")
result = risk.join(score["S_HS"])

if set(result.index) != set(expected.index):
    sys.exit(f"[FAIL] different persons: {len(result)} here, {len(expected)} expected")
diff = (result.loc[expected.index, expected.columns] - expected).abs().max()
print(diff.to_string())
if not (diff < TOLERANCE).all():
    sys.exit(f"[FAIL] differences above {TOLERANCE}")

# C-td of every evaluated node
expected_ctd = pd.read_csv(os.path.join(HERE, "expected", "example_full_ctd.csv")).set_index("icd")["ctd"].dropna()
ctd = pd.read_csv(os.path.join(HERE, "output", "results", "full", "evaluation", "ctd.csv")).set_index("icd")["ctd"].dropna()
if set(ctd.index) != set(expected_ctd.index) or (ctd.loc[expected_ctd.index] - expected_ctd).abs().max() > 0.002:
    sys.exit("[FAIL] C-td differs from the expected values")
print(f"C-td: {len(ctd)} nodes agree")
print(f"[PASS] {len(expected)} persons, all differences below {TOLERANCE}")
