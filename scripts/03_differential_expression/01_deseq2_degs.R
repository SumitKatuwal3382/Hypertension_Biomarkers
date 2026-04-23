# Differential expression analysis with DESeq2, stratified by ancestry group.
#
# Usage:
#   Rscript scripts/03_differential_expression/01_deseq2_degs.R GSE164196
#
# Inputs:
#   data/processed/<GSE_ID>_counts_normalized.csv
#   data/processed/<GSE_ID>_metadata_clean.csv
#
# Outputs:
#   results/tables/<GSE_ID>_DEGs_<group>_vs_control.csv  (one per ancestry group)
#   results/figures/<GSE_ID>_volcano_<group>.pdf

suppressPackageStartupMessages({
  library(DESeq2)
  library(ggplot2)
  library(dplyr)
  library(ggrepel)
})

args   <- commandArgs(trailingOnly = TRUE)
GSE_ID <- if (length(args) >= 1) args[1] else "GSE164196"
message("DEG analysis: ", GSE_ID)

PROC_DIR <- file.path("data", "processed")
FIG_DIR  <- file.path("results", "figures")
TAB_DIR  <- file.path("results", "tables")
dir.create(TAB_DIR, showWarnings = FALSE, recursive = TRUE)

# ---------- Load data ---------------------------------------------------------
expr_file <- file.path(PROC_DIR, paste0(GSE_ID, "_counts_normalized.csv"))
meta_file <- file.path(PROC_DIR, paste0(GSE_ID, "_metadata_clean.csv"))

expr_mat <- as.matrix(read.csv(expr_file, row.names = 1))
meta     <- read.csv(meta_file, stringsAsFactors = FALSE)

# Ensure sample order matches
common_samples <- intersect(colnames(expr_mat), meta$sample_id)
expr_mat <- expr_mat[, common_samples]
meta     <- meta[match(common_samples, meta$sample_id), ]

# ---------- Identify key columns ----------------------------------------------
# Hypertensive status column
status_col <- intersect(c("hypertension", "disease_status", "condition", "status"), colnames(meta))[1]
# Ancestry column
anc_col    <- intersect(c("race", "ancestry", "ethnicity", "Race"), colnames(meta))[1]

if (is.na(status_col)) stop("Cannot find hypertension status column in metadata. Check column names.")
message("Using condition column: ", status_col)
message("Using ancestry column:  ", if (is.na(anc_col)) "none (unstratified)" else anc_col)

# ---------- Volcano plot helper -----------------------------------------------
volcano_plot <- function(res_df, title_str, out_path,
                         fc_cut = 1, fdr_cut = 0.05) {
  res_df <- res_df %>%
    mutate(
      sig = case_when(
        abs(log2FoldChange) >= fc_cut & padj < fdr_cut ~ "Significant",
        TRUE ~ "NS"
      ),
      label = ifelse(sig == "Significant" & abs(log2FoldChange) > 2, gene, NA_character_)
    )

  p <- ggplot(res_df, aes(log2FoldChange, -log10(pvalue), color = sig)) +
    geom_point(alpha = 0.6, size = 1.2) +
    geom_label_repel(aes(label = label), size = 2.5, max.overlaps = 20) +
    scale_color_manual(values = c(NS = "grey70", Significant = "firebrick")) +
    geom_vline(xintercept = c(-fc_cut, fc_cut), linetype = "dashed", alpha = 0.4) +
    geom_hline(yintercept = -log10(fdr_cut), linetype = "dashed", alpha = 0.4) +
    labs(title = title_str, x = "log2 Fold Change", y = "-log10(p-value)", color = NULL) +
    theme_bw()

  ggsave(out_path, p, width = 8, height = 6)
  message("Volcano saved → ", out_path)
}

# ---------- Run DESeq2 --------------------------------------------------------
run_deseq2 <- function(count_mat, sample_meta, group_label) {
  count_mat <- round(count_mat)
  col_data  <- data.frame(
    row.names = colnames(count_mat),
    condition = factor(sample_meta[[status_col]])
  )

  dds <- DESeqDataSetFromMatrix(countData = count_mat, colData = col_data, design = ~condition)
  dds <- dds[rowSums(counts(dds)) >= 10, ]   # low-count filter
  dds <- DESeq(dds, quiet = TRUE)

  res <- results(dds, contrast = c("condition", "hypertensive", "normotensive"),
                 alpha = 0.05, pAdjustMethod = "BH")
  res_df <- as.data.frame(res) %>%
    tibble::rownames_to_column("gene") %>%
    filter(!is.na(padj)) %>%
    arrange(padj)

  message(sprintf("[%s] Total DEGs (FDR<0.05, |FC|>1): %d",
    group_label,
    sum(res_df$padj < 0.05 & abs(res_df$log2FoldChange) > 1, na.rm = TRUE)
  ))

  res_df
}

# ---------- Stratified analysis -----------------------------------------------
if (!is.na(anc_col)) {
  groups <- unique(meta[[anc_col]])
  groups <- groups[!is.na(groups) & groups != ""]
  message("Ancestry groups found: ", paste(groups, collapse = ", "))

  for (grp in groups) {
    grp_samples <- meta$sample_id[meta[[anc_col]] == grp]
    grp_mat     <- expr_mat[, grp_samples, drop = FALSE]
    grp_meta    <- meta[meta[[anc_col]] == grp, ]

    if (ncol(grp_mat) < 6) {
      message("Skipping ", grp, " — fewer than 6 samples")
      next
    }

    res_df <- run_deseq2(grp_mat, grp_meta, grp)

    tag <- gsub("[^A-Za-z0-9]", "_", grp)
    csv_out <- file.path(TAB_DIR, paste0(GSE_ID, "_DEGs_", tag, ".csv"))
    write.csv(res_df, csv_out, row.names = FALSE)
    message("DEG table saved → ", csv_out)

    volcano_plot(
      res_df,
      paste0(GSE_ID, " — ", grp, " (hypertensive vs normotensive)"),
      file.path(FIG_DIR, paste0(GSE_ID, "_volcano_", tag, ".pdf"))
    )
  }
} else {
  # unstratified
  res_df <- run_deseq2(expr_mat, meta, "all")
  csv_out <- file.path(TAB_DIR, paste0(GSE_ID, "_DEGs_all.csv"))
  write.csv(res_df, csv_out, row.names = FALSE)
  volcano_plot(res_df, paste0(GSE_ID, " — all samples"), file.path(FIG_DIR, paste0(GSE_ID, "_volcano_all.pdf")))
}

message("\n=== DEG analysis complete: ", GSE_ID, " ===\n")
