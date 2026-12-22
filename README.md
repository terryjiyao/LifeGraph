# LifeGraph

**Graph attention networks for interpretable joint multi-disease survival prediction and health status from polygenic scores and longitudinal EHR**

> 🚧 **Status:** Model and methods are finalized; results and external validation (PMBB, UK Biobank) are in progress. Code and documentation will be updated as the manuscript is finalized.

---

## Overview

LifeGraph models each individual as a **directed disease graph** and jointly predicts the survival function for **199 ICD-10 diseases and all-cause mortality** over a six-year prediction window. It integrates:

- **Inherited genetic risk**: polygenic risk scores (PRS) for each disease
- **Longitudinal clinical history**: diagnosis status and timing from EHR
- **Population-level disease knowledge**: cross-trait PRS relationships and ICD-10 semantic embeddings

An all-cause mortality node, trained jointly with the disease nodes, summarizes each person's whole disease graph into a single **health profile score** ($S_{HS}$).

### Key features

1. Diseases are modelled jointly as an interacting network, not as independent tasks.
2. Population-level knowledge (cross-trait PRS edges, ICD embeddings) and individual-level information (PRS, diagnosis timing, demographics, ancestry) are combined in one graph.
3. A full, non-proportional-hazards survival function for every disease and for death.
4. Trained on a multi-ancestry cohort (EUR, AFR, AMR, EAS).
5. Interpretable through attention weights and learned disease embeddings.

---

## Model

<!-- TODO: add Fig. 1 overview -->
<!-- ![LifeGraph overview](figures/fig1.png) -->

### Study design

| Window | Period |
|---|---|
| Observation window | 2006-01-01 to 2016-01-01 |
| Washout | 1 year |
| Index date | 2017-01-01 |
| Prediction window | 6 years from the index date |

### Graph construction

Each individual is a directed graph with **200 nodes** (199 ICD-10 diseases + all-cause mortality).

**Node features (82-dim)**

| Feature | Dim | Scope |
|---|---|---|
| Diagnosis indicator in observation window | 1 | individual |
| Functional time encoding of years from diagnosis to index (learnable Fourier, 4 freq.) | 8 | individual |
| PRS (C+T, LDpred2, Lassosum2) | 3 | individual |
| Sex | 1 | individual |
| Age at index | 1 | individual |
| Genetic ancestry (learnable embedding) | 4 | individual |
| ICD-10 semantic embedding | 64 | shared |

ICD-10 semantic embeddings: GPT-generated clinical descriptions → `text-embedding-3-large` (3072-dim) → FastICA (64-dim), following Xu et al. (2025).

**Edge features (3-dim: strength, sign, type)**

- **Global PRS edges** (`type = 0`, shared by all individuals): edge $j \to n$ means "PRS for disease $j$ predicts disease $n$".
  Strength $= \min(2\,|AUC_{jn} - 0.5|, 1)$, sign $= \mathrm{sign}(AUC_{jn} - 0.5)$; top 20 incoming edges per disease.
- **Co-diagnosis edges** (`type = 1`, individual-specific): link diseases diagnosed in the observation window, from earlier to later diagnosis; attribute $(1, 0, 1)$.
- **Mortality edges**: every disease node sends an edge to the mortality node.

### Architecture

```
Input (82-dim per node)
   │
   ├─► GATv2 layer 1  (4 heads, concat → 512) + LayerNorm + ELU
   ├─► GATv2 layer 2  (4 heads, mean   → 128) + LayerNorm + ELU
   ├─► 2 × shared pre-norm residual MLP blocks (128)
   ├─► + linear feature skip  P·x  (82 → 128), LayerNorm
   │
   └─► Per-node Deep Survival Machines head (K = 3 Weibull mixture)
          → S_{i,n}(t) for 199 diseases + mortality
```

- **Survival function:** $S_{i,n}(t) = \sum_{k=1}^{3} \pi_{i,n,k}\, \exp\{-(\lambda_{i,n,k}\, t)^{\kappa_{i,n,k}}\}$
- **Six-year risk:** $1 - S_{i,n}(6)$
- **Health profile score:** $S_{HS,i} = \log \int_0^{6} [1 - S_{i,D}(t)]\, dt$ (log restricted mean time lost of the mortality node)
- **Parameters:** 893,428 (encoder 660,628; DSM head 232,800)

### Training

| Setting | Value |
|---|---|
| Loss | Masked DSM negative log-likelihood (ELBO form); diseases already present in the observation window are excluded from the risk set |
| Optimizer | AdamW (lr 1e-3, weight decay 1e-5) |
| Schedule | Cosine annealing, 30 epochs |
| Batch size | 64 |
| Gradient clipping | 1.0 |
| Model selection | Validation macro Antolini $C^{td}$ on 40 ICDs + mortality |
| Hardware | Single NVIDIA A100 (40 GB), All of Us Researcher Workbench |

---

## Data

| Cohort | Role |
|---|---|
| All of Us (AoU) Controlled Tier V8 | Development: train / validation / test split 70 / 10 / 20, stratified by ancestry |
| Penn Medicine BioBank (PMBB) | External validation only (no retraining) |
| UK Biobank (UKB) | External validation (planned) |

- PRS: FinnGen GWAS summary statistics, trained with [PennPRS](https://doi.org/10.1101/2025.02.07.25321875) (C+T, LDpred2, Lassosum2) and scored with PLINK2.
- Individual-level data from AoU, PMBB and UKB are **not** redistributed in this repository. Access must be obtained from each resource.

---

## Setup

Linux with conda is required; a GPU is optional. Run the three steps once, from the repository folder.

| Step | Command | Needed for |
|---|---|---|
| 1. Environment | `conda env create -f environment.yml` | everything |
| 2. PRS weights | `bash inference/download_prs.sh` | PRS scoring in a new cohort |
| 3. Test | run the simulated example | checking the installation |

### 1. Create the environment

```bash
git clone https://github.com/terryjiyao/LifeGraph.git
cd LifeGraph
conda env create -f environment.yml
conda activate lifegraph
```

All versions are fixed in `environment.yml` (Python 3.13), including PLINK2 for PRS scoring.

### 2. Download the PRS weights

```bash
bash inference/download_prs.sh                    # saves to prs_weights/ in this repository
bash inference/download_prs.sh /path/to/folder    # or to a folder with more space
```

The script downloads one archive (3.1 GB; 8.4 GB unpacked, so keep about 12 GB free), verifies its checksum and unpacks 597 weight files: 199 FinnGen R12 phenotypes × 3 methods (C+T, LDpred2, lassosum2), trained with PennPRS. It ends with `[PASS]`. After an interruption, run the same command again.

```
prs_weights/FinnGen_PRS_LifeGraph/
└── <phenotype folder>/
    ├── EUR_finngen_R12_<phenotype>.C+T-pseudo.PRS.txt
    ├── EUR_finngen_R12_<phenotype>.LDpred2-pseudo.PRS.txt
    └── EUR_finngen_R12_<phenotype>.lassosum2-pseudo.PRS.txt
```

- **Columns of each file:** `CHR`, `SNP` (rsID), `A1` (effect allele), `A2`, `BETA`.
- **File to disease:** `reference/prs_manifest.tsv` gives the ICD-10 code of every file and the column of `prs.parquet` that holds its score, e.g. `E11_prs_LDpred2-pseudo`.

### 3. Test the installation

The example uses simulated data and does not need the PRS weights. The last command should end with `[PASS]`.

```bash
for s in 01_check_inputs 02_build_cohort 03_build_edges 04_build_nodes 05_predict 06_evaluate; do
  python inference/$s.py example/config_example.yaml || break
done
python example/check_example.py
```

### Packages for `all_of_us/`

These scripts ran on the All of Us Researcher Workbench and are not needed for inference. They use additional packages:

- Python: pandas-gbq, statsmodels, scikit-survival, umap-learn, matplotlib
- R: tidyverse, data.table, janitor, ggpubr, gtsummary, nanoparquet, bit64, allofus, bigrquery, [BioAge](https://github.com/dayoonkwon/BioAge)

---

## Applying LifeGraph to a new cohort

The model is applied as trained in All of Us, with no retraining. Each cohort writes three standard files with its own preprocessing; everything after that is the same pipeline for every cohort.

```
cohort data ──► preprocessing (cohort-specific) ──► person.tsv, diagnosis.tsv, prs.parquet ──► inference/01–06
```

`example/input/` holds the three files for 700 simulated persons, and `pmbb/00_prepare_pmbb.py` is the preprocessing written for the Penn Medicine BioBank.

### Fixed dates

All dates are fixed by the trained model; do not change them.

| | Dates |
|---|---|
| Observation window (diagnoses used as input) | 2006-01-01 to 2015-12-31 |
| Index date (age is computed here; prediction starts) | 2017-01-01 |
| Prediction period | 6 years from the index date |

### Standard input files

**`person.tsv`** — tab-separated, one row per person

| Column | Required | Format and meaning |
|---|---|---|
| `person_id` | yes | unique identifier, the same as in the other two files |
| `date_of_birth` | yes | `YYYY-MM-DD` |
| `sex_at_birth` | yes | `Female` or `Male`; other values are dropped |
| `ancestry` | yes | genetic ancestry: `EUR`, `EAS`, `AFR` or `AMR`; other values are dropped |
| `date_of_death` | for evaluation | `YYYY-MM-DD`; empty if alive |
| `last_ehr_date` | for evaluation | `YYYY-MM-DD`, last date of any EHR record (visits, diagnoses, procedures, drugs, measurements), not only of diagnoses |

**`diagnosis.tsv`** — tab-separated, one row per diagnosis record

| Column | Format and meaning |
|---|---|
| `person_id` | as in `person.tsv` |
| `icd10` | ICD-10 code; `E11`, `E11.9` and `E119` are all read as the root `E11` |
| `date` | `YYYY-MM-DD` |

- Give all records of all dates. The pipeline picks the observation window and the outcomes itself, and ignores codes outside the 199 target roots.
- Map ICD-9 codes to ICD-10 beforehand. Numeric ICD-9 codes are ignored, but ICD-9 E and V codes look like ICD-10 codes and would be misread (e.g. `E876.1` as `E87`).

**`prs.parquet`** — one row per person

| Column | Format and meaning |
|---|---|
| `person_id` | as in `person.tsv` |
| `{ICD}_prs_{method}` | 597 columns: 199 ICDs × `C+T-pseudo`, `lassosum2-pseudo`, `LDpred2-pseudo`, e.g. `E11_prs_LDpred2-pseudo` |

- Score each person with every weight file from `download_prs.sh`; `reference/prs_manifest.tsv` names the column of each file.
- Give the raw score sum (PLINK2 `--score ... cols=scoresums`, column `SCORE1_SUM`), not a standardized score. The pipeline standardizes the scores within each ancestry group of the cohort.
- Persons with any missing PRS are dropped.

### Settings

Copy `inference/config.yaml` and edit only these entries. Relative paths are read from the folder of the config file.

| Entry | Meaning |
|---|---|
| `cohort_name` | name shown in the outputs |
| `input` | paths of the three standard files |
| `output_dir` | folder for all outputs |
| `admin_cutoff` | last date covered by the data release (`YYYY-MM-DD`); `null` scores the cohort without evaluation |
| `model.run` | `full`, or `ablation` for the same model without PRS |
| `prs_scaler` | `cohort` (default), or `aou` when an ancestry group is too small for its own mean and SD |
| `device` | `auto`, `cpu` or `cuda` |

### Run

```bash
for s in 01_check_inputs 02_build_cohort 03_build_edges 04_build_nodes 05_predict 06_evaluate; do
  python inference/$s.py my_config.yaml || break
done
```

| Step | What it does |
|---|---|
| `01_check_inputs` | checks the three files; stops on errors, lists warnings |
| `02_build_cohort` | applies the inclusion criteria and builds the outcomes |
| `03_build_edges`, `04_build_nodes` | build each person's disease graph |
| `05_predict` | six-year risks and the health profile score |
| `06_evaluate` | performance; needs `date_of_death`, `last_ehr_date` and `admin_cutoff` |

Step 02 keeps persons with sex at birth Female or Male, ancestry EUR, EAS, AFR or AMR, complete PRS, alive on the index date and at least one target diagnosis in the observation window. Follow-up ends at the earliest of death, `last_ehr_date` and `admin_cutoff`.

For the model without PRS, set `model.run: ablation` in a copy of the config, keep the same `output_dir` and run steps 05 and 06 again.

### Outputs

```
<output_dir>/
├── qc/                     # input checks
├── cohort/                 # cohort, flow of the inclusion criteria, ICD coverage
├── graph/                  # model inputs and outcomes
└── results/<model run>/
    ├── risk_6yr.parquet    # six-year risk of each of the 199 ICDs and death, per person
    ├── health_score.tsv    # rmtl6_death and S_HS (log restricted mean time lost to death); higher = higher risk
    ├── dsm_params.npz      # survival-curve parameters per person and node
    ├── run_info.json       # settings of the run
    └── evaluation/         # aggregate results: start with summary.csv
```

`evaluation/` holds aggregate tables only, with counts from 1 to 19 hidden, and is the folder meant for sharing after the cohort's own rules are checked. All other outputs are individual-level data and stay with the cohort.

---

## Repository structure

```
LifeGraph/
├── all_of_us/            # development in All of Us (code only, outputs removed)
│   ├── GH01              # cohort, diagnoses and survival outcomes
│   ├── GH02              # cross-trait PRS performance
│   ├── GH03, GH04        # graph edges; node features, labels and data split
│   ├── GH05a, GH05b      # PheRS and Cox baselines
│   ├── GH06a, GH06b      # Charlson index, EMRAge and PhenoAge
│   ├── GH07_model.py     # GATv2 encoder, DSM head, loss and survival functions
│   └── GH07a, b, c       # training, evaluation, Shapley attribution
├── inference/            # apply the trained model to a new cohort
│   ├── config.yaml       # the only file to edit
│   ├── download_prs.sh   # download the PRS weights (about 3.1 GB)
│   ├── 01_check_inputs.py
│   ├── 02_build_cohort.py
│   ├── 03_build_edges.py
│   ├── 04_build_nodes.py
│   ├── 05_predict.py     # six-year risks and health profile score
│   └── 06_evaluate.py    # performance, when follow-up data are available
├── example/              # simulated input data and expected results
├── pmbb/                 # PMBB: step 00 (release -> three input files) and its settings
├── model/
│   ├── full/             # checkpoints, configuration, scalers and global edges
│   └── ablation/         # the same model without genetic information
├── reference/            # target ICD list, PRS manifest, ICD embeddings, global edges
├── environment.yml
└── README.md
```


---

## Results

Results will be added when the manuscript is released. For an external cohort, `inference/06_evaluate.py` reports the time-dependent C-index, the truncated C-index at 1–6 years, prevalence ratios, and the association of $S_{HS}$ with mortality and age-related diseases.

---

## Citation

Manuscript in preparation.

```
Zhang J, Jin J. LifeGraph: Graph attention networks for interpretable joint
multi-disease survival prediction and health status using polygenic scores
and longitudinal EHR. (in preparation)
```

## Contact

- Jiyao (Terry) Zhang — jiyaoz@sas.upenn.edu
- Jin Jin — jin.jin@pennmedicine.upenn.edu

Department of Biostatistics, Epidemiology and Informatics, Perelman School of Medicine, University of Pennsylvania
Department of Mathematics, School of Art and Science, University of Pennsylvania
