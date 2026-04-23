# Preprocessing pipeline for a single GEO dataset.
# Step 1 of 2: normalize, apply ComBat batch correction, run PCA, save clean matrix.
#
# Usage (from project root):
#   Rscript scripts/02_preprocessing/01_preprocess_single_dataset.R GSE164196
#
# Inputs:
#   data/raw/<GSE_ID>/          - GEO soft/matrix files (downloaded by download_geo.py)
#   data/metadata/<GSE_ID>_metadata.csv
#
# Outputs:
#   data/processed/<GSE_ID>_counts_normalized.csv
#   data/processed/<GSE_ID>_metadata_clean.csv
#   results/figures/<GSE_ID>_pca_before_correction.pdf
#   results/figures/<GSE_ID>_pca_after_correction.pdf

suppressPackageStartupMessages({
  library(GEOquery)
  library(DESeq2)
  library(sva)         # ComBat
  library(ggplot2)
  library(dplyr)
})

args <- commandArgs(trailingOnly = TRUE)
GSE_ID <- if (length(args) >= 1) args[1] else "GSE164196"
message("Processing: ", GSE_ID)

RAW_DIR   <- file.path("data", "raw",       GSE_ID)
META_FILE <- file.path("data", "metadata",  paste0(GSE_ID, "_metadata.csv"))
PROC_DIR  <- file.path("data", "processed")
FIG_DIR   <- file.path("results", "figures")
dir.create(PROC_DIR, showWarnings = FALSE, recursive = TRUE)
dir.create(FIG_DIR,  showWarnings = FALSE, recursive = TRUE)

# ---------- 1. Load GEO data --------------------------------------------------
message("Loading GEO series...")
gse <- getGEO(filename = list.files(RAW_DIR, pattern = "\\.soft\\.gz$", full.names = TRUE)[1])

eset <- gse[[1]]  # ExpressionSet
expr_mat <- exprs(eset)          # genes x samples
pheno    <- pData(eset)

message(sprintf("Loaded: %d genes × %d samples", nrow(expr_mat), ncol(expr_mat)))

# ---------- 2. Attach metadata ------------------------------------------------
if (file.exists(META_FILE)) {
  meta <- read.csv(META_FILE, stringsAsFactors = FALSE)
  message("Metadata loaded from: ", META_FILE)
} else {
  meta <- as.data.frame(pheno)
  message("Using phenotype data embedded in GEO series file")
}

# ---------- 3. Basic QC -------------------------------------------------------
# Remove genes with zero variance
var_genes <- apply(expr_mat, 1, var)
expr_mat  <- expr_mat[var_genes > 0, ]
message(sprintf("After zero-variance filter: %d genes remain", nrow(expr_mat)))

# ---------- 4. Normalization --------------------------------------------------
# If raw counts: use DESeq2 VST.  If already log2: skip.
is_count_data <- all(expr_mat == floor(expr_mat), na.rm = TRUE)

if (is_count_data) {
  message("Detected count data — applying DESeq2 VST normalization")
  col_data <- data.frame(row.names = colnames(expr_mat), condition = "unknown")
  dds      <- DESeqDataSetFromMatrix(countData = round(expr_mat), colData = col_data, design = ~1)
  dds      <- estimateSizeFactors(dds)
  norm_mat <- assay(vst(dds, blind = TRUE))
} else {
  message("Data appears pre-normalized — using as-is (log2 scale assumed)")
  norm_mat <- expr_mat
}

# ---------- 5. Batch correction (ComBat) --------------------------------------
# Requires a batch variable in metadata.  Use platform/series_matrix origin
# as a proxy when no explicit batch column is present.
batch_col <- intersect(c("batch", "platform_id", "data_processing"), colnames(meta))

if (length(batch_col) > 0) {
  batch_var <- as.factor(meta[[batch_col[1]]])
  message("Applying ComBat using batch variable: ", batch_col[1])
  norm_mat <- ComBat(dat = norm_mat, batch = batch_var, mod = NULL, par.prior = TRUE)
} else {
  message("No batch variable found — skipping ComBat (single-batch dataset)")
}

# ---------- 6. PCA plot helper ------------------------------------------------
plot_pca <- function(mat, meta_df, title_str, out_path) {
  pca    <- prcomp(t(mat), scale. = TRUE)
  pct    <- round(summary(pca)$importance[2, 1:2] * 100, 1)
  df_pca <- data.frame(
    PC1    = pca$x[, 1],
    PC2    = pca$x[, 2],
    sample = rownames(pca$x)
  )
  # attach any ancestry/race column if it exists
  anc_col <- intersect(c("race", "ancestry", "ethnicity", "Race"), colnames(meta_df))
  if (length(anc_col) > 0) {
    df_pca$group <- meta_df[[anc_col[1]]][match(df_pca$sample, meta_df$sample_id)]
  } else {
    df_pca$group <- "unknown"
  }

  p <- ggplot(df_pca, aes(PC1, PC2, color = group)) +
    geom_point(size = 2.5, alpha = 0.8) +
    labs(
      title   = title_str,
      x       = paste0("PC1 (", pct[1], "%)"),
      y       = paste0("PC2 (", pct[2], "%)"),
      color   = "Group"
    ) +
    theme_bw()

  ggsave(out_path, p, width = 7, height = 5)
  message("PCA plot saved → ", out_path)
}

plot_pca(
  norm_mat, meta,
  paste0(GSE_ID, " — After normalization / batch correction"),
  file.path(FIG_DIR, paste0(GSE_ID, "_pca_after_correction.pdf"))
)

# ---------- 7. Save outputs ---------------------------------------------------
out_expr <- file.path(PROC_DIR, paste0(GSE_ID, "_counts_normalized.csv"))
write.csv(norm_mat, out_expr)
message("Normalized expression matrix saved → ", out_expr)

out_meta <- file.path(PROC_DIR, paste0(GSE_ID, "_metadata_clean.csv"))
write.csv(meta, out_meta, row.names = FALSE)
message("Clean metadata saved → ", out_meta)

message("\n=== Done: ", GSE_ID, " ===\n")
