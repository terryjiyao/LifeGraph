#!/usr/bin/env Rscript
# auc_ranking_compute.R
# For each .sscore file, compute adjusted AUC across all traits in trait_file
# Usage: Rscript auc_ranking_compute.R <prs_score_file> <trait_file> <output_file>

library(readr)
library(dplyr)
library(tidyr)

# ── AUC functions (from auc_compute.R) ───────────────────────────────────────

auc <- function(sens, spec) {
    fpr <- 1 - spec
    ok  <- !is.na(sens + fpr)
    sens <- sens[ok]; fpr <- fpr[ok]
    ord <- order(fpr, sens)
    sens <- c(0, sens[ord], 1); fpr <- c(0, fpr[ord], 1)
    sum(diff(fpr) * (head(sens, -1) + tail(sens, -1)) / 2)
}

roc.binary <- function(status, variable, confounders, data, precision=seq(0.05, 0.95, by=0.025), estimator="pv"){
    
    cut.off <- quantile(data[,variable], probs=precision, na.rm=TRUE)
    
    if((max(precision)==1) | (min(precision)==0)){ stop("The cut-off values have to be different from the minimum or the maximum of the variable") }
    
    if(estimator != "ipw" & estimator != "pv"){stop("Error: the argument used in estimator is incorrect")}
    
    data$temp <- data[,status] + data[,variable]
    
    form0 <- update.formula(confounders, temp ~ .)
    
    if((length(data[,status]) - summary(glm(form0, data=data))$df.null - 1) > 0) {stop("Error: missing values are not allowed")}
    
    if(estimator == "ipw"){
    
    data$YyY54 <- data[, status]
    form <- update.formula(confounders, YyY54 ~ .)
    W <- glm(form, family = binomial(link = logit), data = data)$fitted.values
    
    se <- function(x) {
    	sum(1 * (data[, variable] > cut.off[x]) * data[, 
    		status] * pmin(1/(W),1/(mean(W)^2*0.1)))/sum(data[, status] * 
    		pmin(1/(W),1/(mean(W)^2*0.1)))
    }
    sp <- function(x) {
    	sum(1 * (data[, variable] <= cut.off[x]) * (data[, 
    		status] - 1) * pmin(1/(1-W),1/(mean(1-W)^2*0.1)))/sum((data[, status] - 
    		1) * pmin(1/(1-W),1/(mean(1-W)^2*0.1)))
    }
    
    temp.se <- sapply(1:length(cut.off), FUN = "se")
    temp.sp <- sapply(1:length(cut.off), FUN = "sp")
    
    .tab <-data.frame( cut.off = cut.off, se = temp.se, sp1 = 1-temp.sp)
    
    .tab$se[.tab$se > 1] <- NA
    .tab$sp1[.tab$sp1 > 1] <- NA
    
    .tab.res.temp <- .tab[!is.na(.tab$sp1 + .tab$se), ]
    .tab.res.temp <- .tab.res.temp[order(.tab.res.temp$sp1, .tab.res.temp$se), ]
    .tab.res.temp <- rbind(c(NA, 0, 0), .tab.res.temp, c(NA, 1, 1)) 
    colnames(.tab.res.temp) <- colnames(.tab)
    
    .tab$sp <- 1 - .tab$sp1
    .tab <- rbind(c(min(data[,variable]),1,1,0) ,.tab, c(max(data[,variable]),0,0,1))
    
    if(dim(.tab.res.temp)[1]>2){
    .auc <- auc(.tab.res.temp$se, 1-.tab.res.temp$sp1)
    }else{.auc<-NA}
    
    .obj <- list(table=.tab[,c("cut.off", "se", "sp")], auc = .auc)
    
    class(.obj) <- "rocrisca"
    
    return(.obj)
    }
    
    if(estimator == "pv")
    {
    data$YyY54 <- data[, variable]
    data0 <- data[data[, status] == 0, ]
    form <- update.formula(confounders, YyY54 ~ .)
    lm.0 <- lm(form, data = data0)

    # [NEW 1] Detect degenerate PRS: residual SD negligible relative to score scale
    # (exactly constant score, or variation that is only floating-point noise)
    .res_sd   <- sd(lm.0$residuals)
    .scale    <- max(sd(data0$YyY54), abs(mean(data0$YyY54)), .Machine$double.eps)
    .is_degen <- is.na(.res_sd) || .res_sd < 1e-8 * .scale

    # [NEW 1] Degenerate PRS -> return chance-level AUC = 0.5 instead of error/inflation
    if (.is_degen) {
        # No discriminative information: return chance-level AUC instead of skipping
        .tab <- data.frame(se = 1 - precision, sp = precision)
        .tab <- rbind(c(1, 0), .tab, c(0, 1))
        .tab$J <- .tab$sp + .tab$se - 1
        .obj <- list(table = .tab[, c("se", "sp", "J")], auc = 0.5)
        class(.obj) <- "rocrisca"
        return(.obj)
    }

    chaine <- "(data[,variable] - (lm.0$coef[1]"
    if( length(names((lm.0)$coef)) > 1){
        for (i in 2:length(names((lm.0)$coef))){
        chaine <- paste(chaine, " + lm.0$coef[",i,"]*data[,names((lm.0)$coef[",i,"])]",sep="") 
        }
    }
    
    chaine <- paste(chaine,"))/sd(lm.0$residuals)",sep="")
    # .y0 <- eval(parse(text=chaine))

    # [CHANGED 2] Same standardized residuals, computed with predict() instead of eval(parse())
    .y0 <- (data[, variable] - predict(lm.0, newdata = data)) / .res_sd
        
    # .pv <- sapply(.y0[data[,status]==1], FUN = function(x) {sum(.y0[data[,status]==0]<=x)/length(.y0[data[,status]==0])})
    # .pv <- ecdf(.y0[data[, status] == 0])(.y0[data[, status] == 1])
        
    # [CHANGED 3] Mid-rank placement value: ties count 0.5 instead of 1
    .y0_ctrl <- sort(.y0[data[, status] == 0])
    .y0_case <- .y0[data[, status] == 1]
    .pv_le <- findInterval(.y0_case, .y0_ctrl) / length(.y0_ctrl)                    # P(ctrl <= case)
    .pv_lt <- findInterval(.y0_case, .y0_ctrl, left.open = TRUE) / length(.y0_ctrl)  # P(ctrl <  case)
    .pv    <- (.pv_le + .pv_lt) / 2

    .ROCu <- sapply(precision, FUN=function(x) {sum((1-.pv)<=x)/length(.pv)})
    
    .tab <-data.frame(se = .ROCu, sp = 1-precision)
    
    .tab$se[.tab$se > 1] <- NA
    .tab$sp[.tab$sp > 1] <- NA
    
    .tab <- .tab[order(.tab$sp, .tab$se), ]
    .tab <- rbind(c(1,0) ,.tab, c(0,1))
    
    .auc <- mean(.pv)
    
    .tab$J <- .tab$sp + .tab$se - 1
    
    .obj <- list(table=.tab[,c("se", "sp", "J")], auc = .auc)
    
    class(.obj) <- "rocrisca"
    
    return(.obj)
    }
}

# ── 0. Parse arguments ────────────────────────────────────────────────────────
args          <- commandArgs(trailingOnly = TRUE)
prs_dirs      <- trimws(strsplit(args[1], ",")[[1]])   # comma-separated PRS root dirs, one per ancestry
trait_file    <- args[2]   # excl_diagnosis_data.csv (EUR + non-EUR, with ancestry column)
output_file   <- args[3]   # output path
target_trait  <- args[4]   # single trait (ICD code) to process
map_file      <- args[5]   # icd_phenocode_pairs_final.csv (columns: icd, phenocode)
 
outcome_col <- paste0(target_trait, "_obs")
 
cat("Target trait:", target_trait, "\n")
cat("Outcome column:", outcome_col, "\n")
cat("PRS dirs:", paste(prs_dirs, collapse = " | "), "\n")
 
# ── 1. Load trait data, keep only target trait + covariates + ancestry ───────
trait_df <- read_csv(trait_file, col_types = cols(person_id = col_character()), progress = FALSE)
 
if (!outcome_col %in% colnames(trait_df)) {
    stop("Trait not found in trait file: ", target_trait)
}
 
# All ICDs present in the trait file (columns "<ICD>_obs"), recorded before subsetting
trait_icds <- sub("_obs$", "", grep("_obs$", colnames(trait_df), value = TRUE))
cat("ICD traits in trait file:", length(trait_icds), "\n")
 
pc_cols  <- paste0("PC", 1:10)
covars   <- c("person_id", "age", "sex", pc_cols, "ancestry")
trait_df <- trait_df %>% select(all_of(covars), all_of(outcome_col))
 
# Map trait ICDs to FinnGen phenocodes; only PRS of these phenocodes will be evaluated
icd_map <- read_csv(map_file, col_types = cols(.default = col_character()), progress = FALSE) %>%
    select(icd, phenocode) %>%
    mutate(icd = trimws(icd), phenocode = trimws(phenocode)) %>%
    filter(icd %in% trait_icds)
keep_phenocodes <- unique(icd_map$phenocode)
cat("Mapped ICDs:", n_distinct(icd_map$icd), "/", length(trait_icds),
    "| PRS phenocodes to evaluate:", length(keep_phenocodes), "\n")
unmapped_icds <- setdiff(trait_icds, icd_map$icd)
if (length(unmapped_icds) > 0) {
    cat("ICDs without phenocode mapping:", paste(unmapped_icds, collapse = ", "), "\n")
}
 
# ── 2. Index .sscore files in every ancestry dir by relative path ─────────────
sscore_index <- list()
for (d in prs_dirs) {
    # Relative paths, expected to look like <phenocode>/<...>.sscore
    rel <- list.files(d, pattern = "\\.sscore$", recursive = TRUE, full.names = FALSE)
    cat("Found", length(rel), ".sscore files in", d, "\n")
    # Print a few example paths so naming differences across ancestries are visible in the log
    cat("  Examples:", paste(head(rel, 3), collapse = " | "), "\n")
    sscore_index[[d]] <- data.frame(prs_dir = d, rel_path = rel, stringsAsFactors = FALSE)
}
sscore_index <- bind_rows(sscore_index)
 
# Build a naming-robust matching key: <phenocode>/<PRS method>
# Top-level folder holds the phenocode:
#   EUR    : AB1_HERPES_SIMPLEX/
#   EAS/AFR: EUR_finngen_R12_AB1_HERPES_SIMPLEX_EUR_C+T-pseudo.lassosum2-pseudo.LDpred2-pseudo_wang4421_finn/
top_folder <- sub("/.*$", "", sscore_index$rel_path)
# Strip the non-EUR PennPRS prefix and suffix to recover the bare FinnGen phenocode
top_folder <- sub("^EUR_finngen_R12_", "", top_folder)
top_folder <- sub("_EUR_C\\+T-pseudo.*$", "", top_folder)
sscore_index$prs_phenocode <- top_folder
 
# PRS method = LAST method string in the file name (greedy .* skips earlier matches,
# e.g. when the file name repeats "C+T-pseudo.lassosum2-pseudo.LDpred2-pseudo" from the folder)
bn         <- basename(sscore_index$rel_path)
method_pat <- "(C\\+T|LDpred2|lassosum2)-pseudo"
sscore_index$method <- ifelse(grepl(method_pat, bn),
                              sub(paste0("^.*", method_pat, ".*$"), "\\1-pseudo", bn),
                              sub("\\.sscore$", "", bn))
sscore_index$key <- paste(sscore_index$prs_phenocode, sscore_index$method, sep = "/")
 
# Restrict to PRS whose phenocode maps to one of the trait-file ICDs
sscore_index <- sscore_index %>% filter(prs_phenocode %in% keep_phenocodes)
cat("PRS files after phenocode filter, per ancestry dir:\n")
print(sscore_index %>% count(prs_dir))
 
# Phenocodes with no PRS file in a given ancestry dir (scores not yet computed there)
for (d in prs_dirs) {
    miss_pc <- setdiff(keep_phenocodes, sscore_index$prs_phenocode[sscore_index$prs_dir == d])
    if (length(miss_pc) > 0) {
        cat("Missing", length(miss_pc), "phenocodes in", d, ", e.g.:",
            paste(head(miss_pc, 5), collapse = ", "), "\n")
    }
}
 
# Sanity check: one file per (ancestry dir, key); duplicates mean the method was not parsed correctly
dup_keys <- sscore_index %>% count(prs_dir, key) %>% filter(n > 1)
if (nrow(dup_keys) > 0) {
    cat("Duplicated (prs_dir, key) pairs:", nrow(dup_keys), "\n")
    print(dup_keys %>% count(prs_dir, name = "n_dup_keys"))
    # Print the actual file paths behind the first few duplicated keys
    dup_paths <- sscore_index %>%
        semi_join(head(dup_keys, 5), by = c("prs_dir", "key")) %>%
        select(prs_dir, key, rel_path)
    print(as.data.frame(dup_paths), right = FALSE)
    stop("Duplicated PRS files per ancestry dir: keep one file per phenocode/method and rerun")
}
 
# Keep only PRS models present in ALL ancestry dirs, so every AUC uses the full pooled cohort
key_counts     <- sscore_index %>% group_by(key) %>% summarise(n = n_distinct(prs_dir), .groups = "drop")
complete_key   <- key_counts$key[key_counts$n == length(prs_dirs)]
incomplete_key <- setdiff(key_counts$key, complete_key)
cat("PRS models available in all ancestries:", length(complete_key), "\n")
if (length(incomplete_key) > 0) {
    cat("Skipping", length(incomplete_key), "models missing in >=1 ancestry, e.g.:",
        paste(head(incomplete_key, 3), collapse = ", "), "\n")
}
 
# Per-ancestry count of matchable models, to see which directory is incomplete
print(sscore_index %>% filter(key %in% complete_key) %>% count(prs_dir))
 
# ── 3. Loop over each PRS model ───────────────────────────────────────────────
pc_terms          <- paste(pc_cols, collapse = " + ")
# Ancestry-specific PCs are not on a common scale, so ancestry is added as a factor covariate
conf_formula_anc  <- as.formula(paste("~ age + sex + ancestry +", pc_terms))
conf_formula_base <- as.formula(paste("~ age + sex +", pc_terms))
need_cols         <- c(outcome_col, "age", "sex", pc_cols, "ancestry", "score")
results           <- list()
 
for (j in seq_along(complete_key)) {
    key_j         <- complete_key[j]
    files_j       <- sscore_index[sscore_index$key == key_j, ]
    prs_phenocode <- files_j$prs_phenocode[1]
    model_file    <- files_j$method[1]
 
    cat("  [", j, "/", length(complete_key), "] PRS:", key_j, "\n")
 
    # Read the same PRS model from every ancestry dir and stack them
    prs_list <- list()
    for (r in seq_len(nrow(files_j))) {
        d   <- files_j$prs_dir[r]
        fp  <- file.path(d, files_j$rel_path[r])
        tmp <- read_table(fp, col_types = cols(), progress = FALSE)
        if (is.null(tmp) || !"SCORE1_SUM" %in% colnames(tmp)) {
            cat("    Missing SCORE1_SUM in", fp, "\n")
            next
        }
        colnames(tmp)[1] <- "person_id"  # First column is always IID
        prs_list[[d]] <- tmp %>%
            transmute(
                person_id = as.character(person_id),
                score     = -SCORE1_SUM
            )
    }
    if (length(prs_list) < length(prs_dirs)) next
 
    # Pool ancestries; guard against a person appearing in two ancestry score files
    prs_score_df <- bind_rows(prs_list) %>% distinct(person_id, .keep_all = TRUE)
 
    # Merge with phenotype/covariates; plain data.frame so data[, col] returns a vector
    df <- trait_df %>% inner_join(prs_score_df, by = "person_id")
    df <- as.data.frame(df)
 
    # Drop individuals with any missing value (e.g. no PCs) instead of skipping the whole PRS
    df <- df[complete.cases(df[, need_cols]), ]
 
    # Skip if no cases or no controls after filtering
    n_cases <- sum(df[[outcome_col]])
    if (n_cases == 0 || n_cases == nrow(df)) next
 
    # Use ancestry covariate only when more than one ancestry remains
    conf_formula <- if (n_distinct(df$ancestry) > 1) conf_formula_anc else conf_formula_base
 
    # Per-ancestry sample counts for bookkeeping, e.g. "AFR:1234;EAS:567;EUR:40000"
    anc_tab <- table(df$ancestry)
    anc_str <- paste(names(anc_tab), as.integer(anc_tab), sep = ":", collapse = ";")
 
    tryCatch({
        roc_obj <- roc.binary(
            status      = outcome_col,
            variable    = "score",
            confounders = conf_formula,
            data        = df,
            precision   = seq(0.05, 0.95, by = 0.025)
        )
        results[[length(results) + 1]] <- data.frame(
            auc           = as.numeric(roc_obj$auc),
            prs_phenocode = prs_phenocode,
            model_file    = model_file,
            n_samples     = nrow(df),
            n_cases       = n_cases,
            ancestry_n    = anc_str
        )
    }, error = function(e) {
        cat("  AUC error for", prs_phenocode, ":", e$message, "\n")
    })
}
 
# ── 4. Save results ───────────────────────────────────────────────────────────
# Empty results: write a header-only file instead of crashing in arrange()
if (length(results) == 0) {
    cat("WARNING: no AUC computed for", target_trait, "\n")
    final_df <- data.frame(auc = numeric(), prs_phenocode = character(), model_file = character(),
                           n_samples = integer(), n_cases = integer(), ancestry_n = character())
} else {
    final_df <- bind_rows(results) %>% arrange(desc(.data$auc))
}
write_csv(final_df, output_file)
cat("Saved:", output_file, "\n")