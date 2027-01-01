#!/usr/bin/env Rscript
# Head-to-head R/Bioconductor competitor benchmark for braidlet v1.0.0.
#
# Benchmarks crumblr, dreamlet, and LEMUR cleanly on:
#   1. Real Stephenson 2021 COVID-19 PBMC baseline cohort (52,370 cells, 113 donors,
#      ~Site + sex + Status; 6 coarse lineages and 42 fine subtypes).
#   2. Simulated NB opposing-shift (Simpson's cancellation) cohort matching Track 2
#      of benchmarks/02_head_to_head_competitors.py (D=30, K=4, 240 genes, 5 reps).
#
# Each subtask can be invoked independently (--task <name>) or sequentially via
# isolated child Rscript processes (--task all) so that peak RSS (Linux VmHWM)
# and wall-clock runtime are measured per competitor without cross-task leakage.

suppressPackageStartupMessages({
  library(jsonlite)
  library(data.table)
})

# CLI parsing ------------------------------------------------------------------
parse_args <- function(args) {
  cfg <- list(
    stage_dir = "runs/v1_validation/r_h2h/_stage",
    out_dir = "runs/v1_validation/r_h2h",
    task = "all",
    seed = 0L
  )
  i <- 1L
  while (i <= length(args)) {
    key <- args[[i]]
    if (key == "--stage-dir" && i < length(args)) {
      cfg$stage_dir <- args[[i + 1L]]
      i <- i + 2L
    } else if (key == "--out-dir" && i < length(args)) {
      cfg$out_dir <- args[[i + 1L]]
      i <- i + 2L
    } else if (key == "--task" && i < length(args)) {
      cfg$task <- args[[i + 1L]]
      i <- i + 2L
    } else if (key == "--seed" && i < length(args)) {
      cfg$seed <- as.integer(args[[i + 1L]])
      i <- i + 2L
    } else {
      stop(sprintf("Unknown argument: %s", key))
    }
  }
  cfg
}

get_peak_rss_gib <- function() {
  status_path <- "/proc/self/status"
  if (!file.exists(status_path)) {
    return(NA_real_)
  }
  lines <- readLines(status_path, warn = FALSE)
  hit <- grep("^VmHWM:", lines, value = TRUE)
  if (length(hit) == 0L) {
    return(NA_real_)
  }
  kb <- as.numeric(sub("^VmHWM:\\s*([0-9]+).*", "\\1", hit[[1L]]))
  kb / (1024 * 1024)
}

write_json_clean <- function(obj, path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  writeLines(
    jsonlite::toJSON(obj, auto_unbox = TRUE, pretty = TRUE, digits = 8, na = "null"),
    path
  )
}

read_h5_dgc <- function(h5_path, group_name, row_names, col_names) {
  # Python CSR (n_cells, n_genes) == R CSC dgCMatrix (n_genes, n_cells) with zero transpose.
  shape <- as.integer(rhdf5::h5read(h5_path, paste0(group_name, "/shape")))
  idx <- as.integer(rhdf5::h5read(h5_path, paste0(group_name, "/indices")))
  ptr <- as.integer(rhdf5::h5read(h5_path, paste0(group_name, "/indptr")))
  dat <- as.numeric(rhdf5::h5read(h5_path, paste0(group_name, "/data")))
  stopifnot(length(row_names) == shape[[1L]], length(col_names) == shape[[2L]])
  methods::new(
    "dgCMatrix",
    i = idx,
    p = ptr,
    x = dat,
    Dim = shape,
    Dimnames = list(row_names, col_names)
  )
}

collect_versions <- function() {
  pkgs <- c(
    "dreamlet", "crumblr", "lemur", "SingleCellExperiment", "zellkonverter",
    "variancePartition", "limma", "edgeR", "glmGamPoi", "BiocParallel",
    "harmony", "Matrix", "rhdf5"
  )
  vers <- list(R = as.character(getRversion()))
  for (p in pkgs) {
    vers[[p]] <- tryCatch(
      as.character(utils::packageVersion(p)),
      error = function(e) NA_character_
    )
  }
  vers
}

# Subtask 1 & 2: crumblr on Stephenson (6 lineages or 42 fine subtypes) --------
run_crumblr_stephenson <- function(stage_dir, out_dir, resolution, seed) {
  t_total_start <- proc.time()[["elapsed"]]
  suppressPackageStartupMessages({
    library(crumblr)
    library(variancePartition)
    library(BiocParallel)
  })
  set.seed(seed)

  meta <- fread(
    file.path(stage_dir, "steph_meta_donors.csv"),
    colClasses = list(character = "patient_id"),
    data.table = FALSE
  )
  rownames(meta) <- meta$patient_id
  meta$Status <- factor(meta$Status, levels = c("Healthy", "Covid"))
  meta$Site <- factor(meta$Site)
  meta$sex <- factor(meta$sex)

  cnt_file <- if (resolution == "6lin") "steph_counts_6lin.csv" else "steph_counts_42sub.csv"
  cnt_df <- fread(
    file.path(stage_dir, cnt_file),
    colClasses = list(character = "patient_id"),
    data.table = FALSE
  )
  rownames(cnt_df) <- cnt_df$patient_id
  cnt_mat <- as.matrix(cnt_df[, setdiff(colnames(cnt_df), "patient_id"), drop = FALSE])
  storage.mode(cnt_mat) <- "numeric"
  cnt_mat <- cnt_mat[rownames(meta), , drop = FALSE]

  t_fit_start <- proc.time()[["elapsed"]]
  cobj <- crumblr(cnt_mat)
  fit <- dream(cobj, ~ Site + sex + Status, meta, BPPARAM = SerialParam())
  fit <- eBayes(fit)
  tt <- topTable(fit, coef = "StatusCovid", number = Inf, sort.by = "none")
  fit_sec <- proc.time()[["elapsed"]] - t_fit_start

  se_vals <- abs(tt$logFC / tt$t)
  se_vals[!is.finite(se_vals)] <- NA_real_

  res_df <- data.frame(
    identity = rownames(tt),
    logFC = as.numeric(tt$logFC),
    SE = as.numeric(se_vals),
    AveExpr = as.numeric(tt$AveExpr),
    t = as.numeric(tt$t),
    P.Value = as.numeric(tt$P.Value),
    adj.P.Val = as.numeric(tt$adj.P.Val),
    B = as.numeric(tt$B),
    n_cells_total = as.integer(colSums(cnt_mat)[rownames(tt)]),
    n_donors_nonzero = as.integer(colSums(cnt_mat > 0)[rownames(tt)]),
    stringsAsFactors = FALSE
  )
  res_df <- res_df[order(res_df$P.Value), , drop = FALSE]

  raw_csv <- file.path(stage_dir, sprintf("crumblr_%s_raw.csv", resolution))
  fwrite(res_df, raw_csv)

  total_sec <- proc.time()[["elapsed"]] - t_total_start
  metrics <- list(
    task = sprintf("crumblr_%s", resolution),
    n_donors = nrow(cnt_mat),
    n_celltypes = ncol(cnt_mat),
    n_sig_fdr05 = sum(res_df$adj.P.Val < 0.05, na.rm = TRUE),
    fit_sec = fit_sec,
    total_sec = total_sec,
    peak_rss_gib = get_peak_rss_gib(),
    formula = "~ Site + sex + Status",
    pseudocount = 0.5,
    method = "clr"
  )
  write_json_clean(metrics, file.path(stage_dir, sprintf("r_metrics_crumblr_%s.json", resolution)))
  message(sprintf(
    "[crumblr_%s] done: %d types, %d FDR<0.05 | fit=%.2fs total=%.2fs peak_rss=%.3f GiB",
    resolution, ncol(cnt_mat), metrics$n_sig_fdr05, fit_sec, total_sec, metrics$peak_rss_gib
  ))
}

# Subtask 3: dreamlet on Stephenson 6 coarse lineages --------------------------
run_dreamlet_6lin <- function(stage_dir, out_dir, seed) {
  t_total_start <- proc.time()[["elapsed"]]
  suppressPackageStartupMessages({
    library(dreamlet)
    library(SingleCellExperiment)
    library(Matrix)
    library(BiocParallel)
    library(rhdf5)
  })
  set.seed(seed)

  genes <- readLines(file.path(stage_dir, "steph_full_genes.txt"))
  obs <- fread(file.path(stage_dir, "steph_cells_obs.csv"), data.table = FALSE)
  rownames(obs) <- obs$cell_id
  obs$Status <- factor(obs$Status, levels = c("Healthy", "Covid"))
  obs$Site <- factor(obs$Site)
  obs$sex <- factor(obs$sex)
  obs$patient_id <- factor(obs$patient_id)
  obs$pbmc_lineage <- factor(obs$pbmc_lineage)

  counts_mat <- read_h5_dgc(
    file.path(stage_dir, "steph_sce_full.h5"),
    "counts",
    genes,
    obs$cell_id
  )
  sce <- SingleCellExperiment(
    assays = list(counts = counts_mat),
    colData = obs[, c("patient_id", "Site", "sex", "Status", "pbmc_lineage")]
  )
  rm(counts_mat)
  gc(FALSE)

  t0 <- proc.time()[["elapsed"]]
  pb <- aggregateToPseudoBulk(
    sce,
    assay = "counts",
    cluster_id = "pbmc_lineage",
    sample_id = "patient_id",
    verbose = FALSE,
    BPPARAM = SerialParam()
  )
  t1 <- proc.time()[["elapsed"]]
  res_proc <- processAssays(
    pb,
    ~ Site + sex + Status,
    quiet = TRUE,
    BPPARAM = SerialParam()
  )
  t2 <- proc.time()[["elapsed"]]
  res_dl <- dreamlet(
    res_proc,
    ~ Site + sex + Status,
    quiet = TRUE,
    BPPARAM = SerialParam()
  )
  t3 <- proc.time()[["elapsed"]]

  tt <- as.data.frame(topTable(res_dl, coef = "StatusCovid", number = Inf, sort.by = "P"))
  # Also compute within-assay BH FDR for transparent comparison with per-lineage PyDESeq2
  tt$adj_P_within_assay <- NA_real_
  for (a in unique(tt$assay)) {
    idx_a <- which(tt$assay == a)
    tt$adj_P_within_assay[idx_a] <- stats::p.adjust(tt$P.Value[idx_a], method = "BH")
  }
  det_rp <- as.data.frame(details(res_proc))
  det_dl <- as.data.frame(details(res_dl))

  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  fwrite(tt, file.path(out_dir, "dreamlet_6lin.csv"))
  fwrite(det_dl, file.path(stage_dir, "dreamlet_6lin_details.csv"))

  per_lin <- lapply(sort(unique(as.character(tt$assay))), function(a) {
    sub <- tt[tt$assay == a, , drop = FALSE]
    r_det <- det_dl[det_dl$assay == a, , drop = FALSE]
    list(
      lineage = a,
      n_donors_retained = if (nrow(r_det) > 0L) as.integer(r_det$n_retain[[1L]]) else NA_integer_,
      n_tested = nrow(sub),
      n_de_global_fdr05 = sum(sub$adj.P.Val < 0.05, na.rm = TRUE),
      n_de_global_fdr05_lfc05 = sum(sub$adj.P.Val < 0.05 & abs(sub$logFC) >= 0.5, na.rm = TRUE),
      n_de_within_fdr05 = sum(sub$adj_P_within_assay < 0.05, na.rm = TRUE),
      n_de_within_fdr05_lfc05 = sum(
        sub$adj_P_within_assay < 0.05 & abs(sub$logFC) >= 0.5,
        na.rm = TRUE
      )
    )
  })

  total_sec <- proc.time()[["elapsed"]] - t_total_start
  metrics <- list(
    task = "dreamlet_6lin",
    n_cells = ncol(sce),
    n_genes_input = nrow(sce),
    n_assays_input = length(assayNames(pb)),
    n_assays_processed = length(assayNames(res_proc)),
    n_assays_fitted = length(assayNames(res_dl)),
    n_tests_total = nrow(tt),
    n_de_global_fdr05_total = sum(tt$adj.P.Val < 0.05, na.rm = TRUE),
    n_de_within_fdr05_total = sum(tt$adj_P_within_assay < 0.05, na.rm = TRUE),
    aggregate_sec = t1 - t0,
    process_assays_sec = t2 - t1,
    dreamlet_fit_sec = t3 - t2,
    fit_sec = t3 - t0,
    total_sec = total_sec,
    peak_rss_gib = get_peak_rss_gib(),
    per_lineage = per_lin,
    details_processAssays = det_rp,
    details_dreamlet = det_dl
  )
  write_json_clean(metrics, file.path(stage_dir, "r_metrics_dreamlet_6lin.json"))
  message(sprintf(
    "[dreamlet_6lin] done: %d/6 lineages, %d tests, %d global FDR<0.05 | fit=%.2fs (agg=%.2fs proc=%.2fs dl=%.2fs) peak_rss=%.3f GiB",
    metrics$n_assays_fitted, nrow(tt), metrics$n_de_global_fdr05_total,
    metrics$fit_sec, metrics$aggregate_sec, metrics$process_assays_sec,
    metrics$dreamlet_fit_sec, metrics$peak_rss_gib
  ))
}

# Subtask 4: dreamlet on Stephenson 42 fine subtypes (retention & filtering) ---
run_dreamlet_42sub <- function(stage_dir, out_dir, seed) {
  t_total_start <- proc.time()[["elapsed"]]
  suppressPackageStartupMessages({
    library(dreamlet)
    library(SingleCellExperiment)
    library(Matrix)
    library(BiocParallel)
    library(rhdf5)
  })
  set.seed(seed)

  genes <- readLines(file.path(stage_dir, "steph_full_genes.txt"))
  obs <- fread(file.path(stage_dir, "steph_cells_obs.csv"), data.table = FALSE)
  rownames(obs) <- obs$cell_id
  obs$Status <- factor(obs$Status, levels = c("Healthy", "Covid"))
  obs$Site <- factor(obs$Site)
  obs$sex <- factor(obs$sex)
  obs$patient_id <- factor(obs$patient_id)
  obs$author_cell_type <- factor(obs$author_cell_type)

  counts_mat <- read_h5_dgc(
    file.path(stage_dir, "steph_sce_full.h5"),
    "counts",
    genes,
    obs$cell_id
  )
  sce <- SingleCellExperiment(
    assays = list(counts = counts_mat),
    colData = obs[, c("patient_id", "Site", "sex", "Status", "author_cell_type")]
  )
  rm(counts_mat)
  gc(FALSE)

  t0 <- proc.time()[["elapsed"]]
  pb42 <- aggregateToPseudoBulk(
    sce,
    assay = "counts",
    cluster_id = "author_cell_type",
    sample_id = "patient_id",
    verbose = FALSE,
    BPPARAM = SerialParam()
  )
  t1 <- proc.time()[["elapsed"]]
  rp42 <- processAssays(
    pb42,
    ~ Site + sex + Status,
    quiet = TRUE,
    BPPARAM = SerialParam()
  )
  t2 <- proc.time()[["elapsed"]]
  dl42 <- dreamlet(
    rp42,
    ~ Site + sex + Status,
    quiet = TRUE,
    BPPARAM = SerialParam()
  )
  t3 <- proc.time()[["elapsed"]]

  det_rp <- as.data.frame(details(rp42))
  det_dl <- as.data.frame(details(dl42))

  # Check which assays actually have StatusCovid estimated in dreamlet
  all_subtypes <- sort(unique(as.character(obs$author_cell_type)))
  tt42 <- tryCatch(
    as.data.frame(topTable(dl42, coef = "StatusCovid", number = Inf, sort.by = "P")),
    error = function(e) {
      # Fallback: extract per-assay if global topTable fails when a subset lacks StatusCovid
      parts <- lapply(assayNames(dl42), function(a) {
        tryCatch({
          fit_a <- dl42[[a]]
          if ("StatusCovid" %in% colnames(stats::coef(fit_a))) {
            df_a <- as.data.frame(limma::topTable(fit_a, coef = "StatusCovid", number = Inf))
            df_a$ID <- rownames(df_a)
            df_a$assay <- a
            df_a
          } else {
            NULL
          }
        }, error = function(e2) NULL)
      })
      parts <- Filter(Negate(is.null), parts)
      if (length(parts) > 0L) {
        res <- do.call(rbind, parts)
        res$adj_P_within_assay <- res$adj.P.Val
        res$adj.P.Val <- stats::p.adjust(res$P.Value, method = "BH")
        res
      } else {
        data.frame()
      }
    }
  )
  tested_assays <- if (nrow(tt42) > 0L) sort(unique(as.character(tt42$assay))) else character(0)

  # Per-assay status summary (including dropped subtypes & dropped formula terms)
  sub_rows <- lapply(all_subtypes, function(st) {
    r_rp <- det_rp[det_rp$assay == st, , drop = FALSE]
    r_dl <- det_dl[det_dl$assay == st, , drop = FALSE]
    sub_tt <- if (nrow(tt42) > 0L) tt42[tt42$assay == st, , drop = FALSE] else data.frame()
    data.frame(
      subtype = st,
      in_processAssays = st %in% assayNames(rp42),
      n_retain_proc = if (nrow(r_rp) > 0L) as.integer(r_rp$n_retain[[1L]]) else 0L,
      n_genes_proc = if (nrow(r_rp) > 0L) as.integer(r_rp$n_genes[[1L]]) else 0L,
      form_drops_terms_proc = if (nrow(r_rp) > 0L) as.logical(r_rp$formDropsTerms[[1L]]) else NA,
      formula_proc = if (nrow(r_rp) > 0L) as.character(r_rp$formula[[1L]]) else "",
      in_dreamlet = st %in% assayNames(dl42),
      n_retain_dl = if (nrow(r_dl) > 0L) as.integer(r_dl$n_retain[[1L]]) else 0L,
      n_genes_dl = if (nrow(r_dl) > 0L) as.integer(r_dl$n_genes[[1L]]) else 0L,
      form_drops_terms_dl = if (nrow(r_dl) > 0L) as.logical(r_dl$formDropsTerms[[1L]]) else NA,
      formula_dl = if (nrow(r_dl) > 0L) as.character(r_dl$formula[[1L]]) else "",
      has_status_covid_coef = st %in% tested_assays,
      n_genes_tested_status = nrow(sub_tt),
      n_de_global_fdr05 = if (nrow(sub_tt) > 0L) sum(sub_tt$adj.P.Val < 0.05, na.rm = TRUE) else 0L,
      stringsAsFactors = FALSE
    )
  })
  sub_df <- do.call(rbind, sub_rows)
  fwrite(sub_df, file.path(stage_dir, "dreamlet_42sub_details.csv"))

  total_sec <- proc.time()[["elapsed"]] - t_total_start
  metrics <- list(
    task = "dreamlet_42sub",
    n_subtypes_total = length(all_subtypes),
    n_pass_processAssays = sum(sub_df$in_processAssays),
    n_pass_dreamlet = sum(sub_df$in_dreamlet),
    n_with_status_coef = sum(sub_df$has_status_covid_coef),
    n_with_full_formula_no_drops = sum(
      sub_df$has_status_covid_coef &
        !is.na(sub_df$form_drops_terms_dl) &
        !sub_df$form_drops_terms_dl
    ),
    n_dropped_subtypes = length(all_subtypes) - sum(sub_df$has_status_covid_coef),
    dropped_subtypes = sub_df$subtype[!sub_df$has_status_covid_coef],
    formula_dropped_term_subtypes = sub_df$subtype[
      !is.na(sub_df$form_drops_terms_dl) & sub_df$form_drops_terms_dl
    ],
    median_donors_retained_across_tested = stats::median(
      sub_df$n_retain_dl[sub_df$has_status_covid_coef]
    ),
    min_donors_retained_across_tested = min(
      sub_df$n_retain_dl[sub_df$has_status_covid_coef]
    ),
    n_tests_total = nrow(tt42),
    n_de_global_fdr05_total = if (nrow(tt42) > 0L) sum(tt42$adj.P.Val < 0.05, na.rm = TRUE) else 0L,
    aggregate_sec = t1 - t0,
    process_assays_sec = t2 - t1,
    dreamlet_fit_sec = t3 - t2,
    fit_sec = t3 - t0,
    total_sec = total_sec,
    peak_rss_gib = get_peak_rss_gib(),
    default_thresholds = list(
      processAssays_min_cells = 5L,
      processAssays_min_samples = 4L,
      processAssays_min_count = 5L,
      processAssays_min_prop = 0.4,
      dreamlet_min_cells = 5L
    )
  )
  write_json_clean(metrics, file.path(stage_dir, "r_metrics_dreamlet_42sub.json"))
  message(sprintf(
    "[dreamlet_42sub] done: %d/42 pass processAssays, %d/42 pass dreamlet, %d/42 have StatusCovid coef (%d full formula) | fit=%.2fs peak_rss=%.3f GiB",
    metrics$n_pass_processAssays, metrics$n_pass_dreamlet,
    metrics$n_with_status_coef, metrics$n_with_full_formula_no_drops,
    metrics$fit_sec, metrics$peak_rss_gib
  ))
}

# Subtask 5: LEMUR on Stephenson 52,370 baseline cells (top 3,000 HVGs) --------
run_lemur_stephenson <- function(stage_dir, out_dir, seed) {
  t_total_start <- proc.time()[["elapsed"]]
  suppressPackageStartupMessages({
    library(lemur)
    library(SingleCellExperiment)
    library(Matrix)
    library(rhdf5)
  })
  set.seed(seed)

  genes <- readLines(file.path(stage_dir, "steph_lemur_genes.txt"))
  obs <- fread(file.path(stage_dir, "steph_cells_obs.csv"), data.table = FALSE)
  rownames(obs) <- obs$cell_id
  obs$Status <- factor(obs$Status, levels = c("Healthy", "Covid"))
  obs$Site <- factor(obs$Site)
  obs$sex <- factor(obs$sex)
  obs$patient_id <- factor(obs$patient_id)

  h5_path <- file.path(stage_dir, "steph_lemur_hvg.h5")
  counts_mat <- read_h5_dgc(h5_path, "counts", genes, obs$cell_id)
  logcounts_mat <- read_h5_dgc(h5_path, "logcounts", genes, obs$cell_id)

  sce <- SingleCellExperiment(
    assays = list(counts = counts_mat, logcounts = logcounts_mat),
    colData = obs[, c("patient_id", "Site", "sex", "Status", "pbmc_lineage", "author_cell_type")]
  )
  rm(counts_mat, logcounts_mat)
  gc(FALSE)

  t0 <- proc.time()[["elapsed"]]
  fit <- lemur(
    sce,
    design = ~ Site + sex + Status,
    n_embedding = 15L,
    test_fraction = 0.2,
    verbose = FALSE
  )
  t1 <- proc.time()[["elapsed"]]

  # Note: lemur 1.11.1 align_harmony() passes legacy max.iter to harmony 2.0.5 which errors;
  # check dynamically and record cleanly without hiding the issue.
  align_status <- "skipped_standard_lemur"
  t_align_start <- proc.time()[["elapsed"]]
  align_try <- tryCatch(
    {
      fit <- align_harmony(fit, verbose = FALSE)
      align_status <- "align_harmony_applied"
      TRUE
    },
    error = function(e) {
      align_status <<- paste0("standard_lemur_no_harmony: ", conditionMessage(e))
      FALSE
    }
  )
  t_align_sec <- proc.time()[["elapsed"]] - t_align_start

  t2 <- proc.time()[["elapsed"]]
  fit <- test_de(fit, contrast = cond(Status = "Covid") - cond(Status = "Healthy"))
  t3 <- proc.time()[["elapsed"]]

  nei <- find_de_neighborhoods(
    fit,
    group_by = vars(patient_id, Site, sex, Status),
    test_method = "glmGamPoi",
    verbose = FALSE
  )
  t4 <- proc.time()[["elapsed"]]

  # Annotate each discovered neighborhood against coarse (6 lineages) & fine (42 subtypes) labels
  lin_map <- stats::setNames(as.character(obs$pbmc_lineage), obs$cell_id)
  sub_map <- stats::setNames(as.character(obs$author_cell_type), obs$cell_id)
  don_map <- stats::setNames(as.character(obs$patient_id), obs$cell_id)

  n_rows <- nrow(nei)
  dom_lin <- character(n_rows)
  lin_pur <- numeric(n_rows)
  ident_lin <- character(n_rows)
  dom_sub <- character(n_rows)
  sub_pur <- numeric(n_rows)
  n_don_nh <- integer(n_rows)
  n_cells_nh <- integer(n_rows)

  for (idx in seq_len(n_rows)) {
    cells_i <- nei$neighborhood[[idx]]
    if (is.numeric(cells_i) || is.integer(cells_i)) {
      cells_i <- obs$cell_id[as.integer(cells_i)]
    } else {
      cells_i <- as.character(cells_i)
    }
    n_cells_nh[[idx]] <- length(cells_i)
    if (length(cells_i) == 0L) {
      dom_lin[[idx]] <- NA_character_
      lin_pur[[idx]] <- NA_real_
      ident_lin[[idx]] <- "Mixed"
      dom_sub[[idx]] <- NA_character_
      sub_pur[[idx]] <- NA_real_
      n_don_nh[[idx]] <- 0L
      next
    }
    tl <- table(lin_map[cells_i])
    bl <- which.max(tl)
    dom_lin[[idx]] <- names(tl)[[bl]]
    lin_pur[[idx]] <- as.numeric(tl[[bl]]) / length(cells_i)
    ident_lin[[idx]] <- if (lin_pur[[idx]] >= 0.5) dom_lin[[idx]] else "Mixed"

    ts <- table(sub_map[cells_i])
    bs <- which.max(ts)
    dom_sub[[idx]] <- names(ts)[[bs]]
    sub_pur[[idx]] <- as.numeric(ts[[bs]]) / length(cells_i)

    n_don_nh[[idx]] <- length(unique(don_map[cells_i]))
  }

  scalar_cols <- setdiff(colnames(nei), "neighborhood")
  out_df <- as.data.frame(nei[, scalar_cols, drop = FALSE])
  out_df$n_cells_nhood <- n_cells_nh
  out_df$n_donors_nhood <- n_don_nh
  out_df$identity <- ident_lin
  out_df$dominant_lineage <- dom_lin
  out_df$lineage_purity <- lin_pur
  out_df$dominant_subtype <- dom_sub
  out_df$subtype_purity <- sub_pur

  ord <- order(out_df$adj_pval, na.last = TRUE)
  out_df_ord <- out_df[ord, , drop = FALSE]

  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  fwrite(out_df_ord, file.path(out_dir, "lemur_nhoods.csv"))

  # Also export top 25 DE neighborhoods WITH raw cell barcodes so Python can verify adapt_lemur()
  top_idx <- head(ord, 25L)
  raw_sample <- out_df[top_idx, setdiff(colnames(out_df), "identity"), drop = FALSE]
  raw_sample$neighborhood <- vapply(
    top_idx,
    function(ii) paste(as.character(nei$neighborhood[[ii]]), collapse = ","),
    character(1L)
  )
  fwrite(raw_sample, file.path(stage_dir, "lemur_raw_sample.csv"))

  total_sec <- proc.time()[["elapsed"]] - t_total_start
  metrics <- list(
    task = "lemur",
    n_cells = ncol(sce),
    n_hvg = nrow(sce),
    n_embedding = 15L,
    test_fraction = 0.2,
    test_method = "glmGamPoi",
    align_status = align_status,
    n_nhoods_total = nrow(out_df_ord),
    n_sig_adj_pval05 = sum(out_df_ord$adj_pval < 0.05, na.rm = TRUE),
    n_sig_did_adj_pval05 = sum(out_df_ord$did_adj_pval < 0.05, na.rm = TRUE),
    n_sig_both_de_and_did = sum(
      out_df_ord$adj_pval < 0.05 & out_df_ord$did_adj_pval < 0.05,
      na.rm = TRUE
    ),
    n_lineage_pure_ge50 = sum(out_df_ord$identity != "Mixed", na.rm = TRUE),
    n_mixed_lt50 = sum(out_df_ord$identity == "Mixed", na.rm = TRUE),
    median_lineage_purity = stats::median(out_df_ord$lineage_purity, na.rm = TRUE),
    median_nhood_cells = stats::median(out_df_ord$n_cells_nhood, na.rm = TRUE),
    lemur_fit_sec = t1 - t0,
    align_sec = t_align_sec,
    test_de_sec = t3 - t2,
    find_de_nhoods_sec = t4 - t3,
    fit_sec = (t1 - t0) + (t3 - t2) + (t4 - t3),
    total_sec = total_sec,
    peak_rss_gib = get_peak_rss_gib()
  )
  write_json_clean(metrics, file.path(stage_dir, "r_metrics_lemur.json"))
  message(sprintf(
    "[lemur] done: %d HVGs, %d adj_pval<0.05, %d did_adj_pval<0.05, %d pure / %d mixed | fit=%.2fs (lemur=%.2fs de=%.2fs nhoods=%.2fs) peak_rss=%.3f GiB",
    metrics$n_hvg, metrics$n_sig_adj_pval05, metrics$n_sig_did_adj_pval05,
    metrics$n_lineage_pure_ge50, metrics$n_mixed_lt50,
    metrics$fit_sec, metrics$lemur_fit_sec, metrics$test_de_sec,
    metrics$find_de_nhoods_sec, metrics$peak_rss_gib
  ))
}

# Subtask 6: Track 2 simulated NB opposing-shift cohort (dreamlet + crumblr) ---
run_track2_sim <- function(stage_dir, out_dir, seed) {
  t_total_start <- proc.time()[["elapsed"]]
  suppressPackageStartupMessages({
    library(dreamlet)
    library(crumblr)
    library(variancePartition)
    library(SingleCellExperiment)
    library(Matrix)
    library(BiocParallel)
    library(rhdf5)
  })
  set.seed(seed)

  n_reps <- 5L
  genes <- sprintf("G%03d", 0:239)
  idx_cancel <- genes[1:30]
  idx_act <- genes[31:60]
  idx_comp <- genes[61:90]
  idx_null <- genes[91:210]

  rep_rows <- list()
  for (rep_i in 0:(n_reps - 1L)) {
    # 1. crumblr DA on cell counts (D=30 x K=4)
    meta <- fread(
      file.path(stage_dir, sprintf("track2_rep%d_meta.csv", rep_i)),
      data.table = FALSE
    )
    rownames(meta) <- meta$donor
    meta$condition <- factor(meta$condition, levels = c("ctrl", "case"))

    cnt_df <- fread(
      file.path(stage_dir, sprintf("track2_rep%d_counts.csv", rep_i)),
      data.table = FALSE
    )
    rownames(cnt_df) <- cnt_df$donor
    cnt_mat <- as.matrix(cnt_df[, setdiff(colnames(cnt_df), "donor"), drop = FALSE])
    storage.mode(cnt_mat) <- "numeric"
    cnt_mat <- cnt_mat[rownames(meta), , drop = FALSE]

    tc0 <- proc.time()[["elapsed"]]
    cobj <- crumblr(cnt_mat)
    cfit <- dream(cobj, ~ condition, meta, BPPARAM = SerialParam())
    cfit <- eBayes(cfit)
    ctt <- topTable(cfit, coef = "conditioncase", number = Inf, sort.by = "none")
    t_crumblr <- proc.time()[["elapsed"]] - tc0

    mono_da_det <- as.numeric(ctt["Mono", "adj.P.Val"] < 0.05 && ctt["Mono", "logFC"] > 0)
    mono_da_lfc <- as.numeric(ctt["Mono", "logFC"])

    rep_rows[[length(rep_rows) + 1L]] <- data.frame(
      rep = rep_i,
      method = "crumblr (CLR DA)",
      tpr_simpson_cancelled = NA_real_,
      tpr_pure_activity = NA_real_,
      fpr_pure_composition = NA_real_,
      fpr_null = NA_real_,
      da_mono_detected = mono_da_det,
      da_mono_logfc = mono_da_lfc,
      cancellation_decomposed_rate = 0.0,
      n_genes_tested_mono = NA_integer_,
      runtime_sec = t_crumblr,
      stringsAsFactors = FALSE
    )

    # 2. dreamlet DE on cell-level SCE (D=30, K=4, G=240)
    obs <- fread(
      file.path(stage_dir, sprintf("track2_rep%d_obs.csv", rep_i)),
      data.table = FALSE
    )
    rownames(obs) <- obs$cell_id
    obs$donor <- factor(obs$donor)
    obs$cell_type <- factor(obs$cell_type)
    obs$condition <- factor(obs$condition, levels = c("ctrl", "case"))

    cmat <- read_h5_dgc(
      file.path(stage_dir, sprintf("track2_rep%d.h5", rep_i)),
      "counts",
      genes,
      obs$cell_id
    )
    sce <- SingleCellExperiment(
      assays = list(counts = cmat),
      colData = obs[, c("donor", "cell_type", "condition")]
    )

    td0 <- proc.time()[["elapsed"]]
    pb <- aggregateToPseudoBulk(
      sce,
      assay = "counts",
      cluster_id = "cell_type",
      sample_id = "donor",
      verbose = FALSE,
      BPPARAM = SerialParam()
    )
    rp <- processAssays(pb, ~ condition, quiet = TRUE, BPPARAM = SerialParam())
    dl <- dreamlet(rp, ~ condition, quiet = TRUE, BPPARAM = SerialParam())
    tt <- as.data.frame(topTable(dl, coef = "conditioncase", number = Inf, sort.by = "none"))
    t_dreamlet <- proc.time()[["elapsed"]] - td0

    sub_mono <- tt[tt$assay == "Mono", , drop = FALSE]
    rownames(sub_mono) <- sub_mono$ID
    sub_mono$adj_within <- stats::p.adjust(sub_mono$P.Value, method = "BH")

    sig_global <- stats::setNames(rep(FALSE, length(genes)), genes)
    sig_within <- stats::setNames(rep(FALSE, length(genes)), genes)
    sig_global[sub_mono$ID] <- !is.na(sub_mono$adj.P.Val) & (sub_mono$adj.P.Val < 0.05)
    sig_within[sub_mono$ID] <- !is.na(sub_mono$adj_within) & (sub_mono$adj_within < 0.05)

    rep_rows[[length(rep_rows) + 1L]] <- data.frame(
      rep = rep_i,
      method = "dreamlet (Mono, global FDR)",
      tpr_simpson_cancelled = mean(sig_global[idx_cancel]),
      tpr_pure_activity = mean(sig_global[idx_act]),
      fpr_pure_composition = mean(sig_global[idx_comp]),
      fpr_null = mean(sig_global[idx_null]),
      da_mono_detected = NA_real_,
      da_mono_logfc = NA_real_,
      cancellation_decomposed_rate = 0.0,
      n_genes_tested_mono = nrow(sub_mono),
      runtime_sec = t_dreamlet,
      stringsAsFactors = FALSE
    )
    rep_rows[[length(rep_rows) + 1L]] <- data.frame(
      rep = rep_i,
      method = "dreamlet (Mono, within-Mono FDR)",
      tpr_simpson_cancelled = mean(sig_within[idx_cancel]),
      tpr_pure_activity = mean(sig_within[idx_act]),
      fpr_pure_composition = mean(sig_within[idx_comp]),
      fpr_null = mean(sig_within[idx_null]),
      da_mono_detected = NA_real_,
      da_mono_logfc = NA_real_,
      cancellation_decomposed_rate = 0.0,
      n_genes_tested_mono = nrow(sub_mono),
      runtime_sec = t_dreamlet,
      stringsAsFactors = FALSE
    )
  }

  rep_df <- do.call(rbind, rep_rows)
  fwrite(rep_df, file.path(stage_dir, "track2_r_reps.csv"))

  total_sec <- proc.time()[["elapsed"]] - t_total_start
  metrics <- list(
    task = "track2",
    n_reps = n_reps,
    total_sec = total_sec,
    peak_rss_gib = get_peak_rss_gib()
  )
  write_json_clean(metrics, file.path(stage_dir, "r_metrics_track2.json"))
  message(sprintf(
    "[track2] done: %d reps (dreamlet + crumblr) | total=%.2fs peak_rss=%.3f GiB",
    n_reps, total_sec, metrics$peak_rss_gib
  ))
}

# Main dispatcher --------------------------------------------------------------
main <- function() {
  cfg <- parse_args(commandArgs(trailingOnly = TRUE))
  dir.create(cfg$stage_dir, recursive = TRUE, showWarnings = FALSE)
  dir.create(cfg$out_dir, recursive = TRUE, showWarnings = FALSE)

  if (cfg$task == "all") {
    write_json_clean(collect_versions(), file.path(cfg$stage_dir, "r_versions.json"))
    script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
    script_path <- sub("^--file=", "", script_arg[[1L]])
    rscript_bin <- file.path(R.home("bin"), "Rscript")
    subtasks <- c(
      "crumblr_6lin",
      "crumblr_42sub",
      "dreamlet_6lin",
      "dreamlet_42sub",
      "lemur",
      "track2"
    )
    for (st in subtasks) {
      message(sprintf("=== Launching isolated R subtask: %s ===", st))
      status <- system2(
        rscript_bin,
        args = c(
          script_path,
          "--stage-dir", cfg$stage_dir,
          "--out-dir", cfg$out_dir,
          "--task", st,
          "--seed", as.character(cfg$seed)
        ),
        env = c(
          "OMP_NUM_THREADS=1",
          "OPENBLAS_NUM_THREADS=1",
          "MKL_NUM_THREADS=1"
        )
      )
      if (!identical(status, 0L)) {
        stop(sprintf("Subtask %s failed with exit code %d", st, status))
      }
    }
    return(invisible(0L))
  }

  if (cfg$task == "versions") {
    write_json_clean(collect_versions(), file.path(cfg$stage_dir, "r_versions.json"))
  } else if (cfg$task == "crumblr_6lin") {
    run_crumblr_stephenson(cfg$stage_dir, cfg$out_dir, "6lin", cfg$seed)
  } else if (cfg$task == "crumblr_42sub") {
    run_crumblr_stephenson(cfg$stage_dir, cfg$out_dir, "42sub", cfg$seed)
  } else if (cfg$task == "dreamlet_6lin") {
    run_dreamlet_6lin(cfg$stage_dir, cfg$out_dir, cfg$seed)
  } else if (cfg$task == "dreamlet_42sub") {
    run_dreamlet_42sub(cfg$stage_dir, cfg$out_dir, cfg$seed)
  } else if (cfg$task == "lemur") {
    run_lemur_stephenson(cfg$stage_dir, cfg$out_dir, cfg$seed)
  } else if (cfg$task == "track2") {
    run_track2_sim(cfg$stage_dir, cfg$out_dir, cfg$seed)
  } else {
    stop(sprintf("Unknown --task: %s", cfg$task))
  }
}

main()
