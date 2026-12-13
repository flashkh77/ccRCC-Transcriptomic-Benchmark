args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Usage: export_frozen_rds.R <input.rds> <output_dir>")

input_rds <- normalizePath(args[[1]], winslash = "\\", mustWork = TRUE)
output_dir <- args[[2]]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

required <- c("metadata", "pca", "harmony", "umap")
obj <- readRDS(input_rds)
if (!is.list(obj) || !all(required %in% names(obj))) {
  stop("Frozen RDS does not contain the required list components")
}

md <- obj$metadata
pca <- as.matrix(obj$pca)
harmony <- as.matrix(obj$harmony)
umap <- as.matrix(obj$umap)

if (is.null(rownames(md)) || anyDuplicated(rownames(md))) stop("Metadata row names are missing or duplicated")
if (!all(c("sample_id", "raw_barcode") %in% colnames(md))) stop("sample_id/raw_barcode absent")
if (nrow(md) != nrow(pca) || nrow(md) != nrow(harmony) || nrow(md) != nrow(umap)) stop("Reduction row counts differ")
if (!identical(rownames(md), rownames(pca)) || !identical(rownames(md), rownames(harmony)) || !identical(rownames(md), rownames(umap))) {
  stop("Metadata and reduction row orders are not identical")
}
if (any(!is.finite(pca)) || any(!is.finite(harmony)) || any(!is.finite(umap))) stop("Non-finite reduction values")

compound_key <- paste(as.character(md$sample_id), as.character(md$raw_barcode), sep = "::")
if (anyDuplicated(compound_key)) stop("Derived compound keys are duplicated")

md_out <- data.frame(
  compound_cell_key = compound_key,
  rds_rowname = rownames(md),
  md,
  check.names = FALSE,
  stringsAsFactors = FALSE
)

matrix_frame <- function(x, prefix) {
  out <- as.data.frame(x, check.names = FALSE, stringsAsFactors = FALSE)
  colnames(out) <- paste0(prefix, seq_len(ncol(out)))
  data.frame(compound_cell_key = compound_key, out, check.names = FALSE)
}

paths <- file.path(output_dir, c(
  "frozen_metadata.tsv.gz",
  "frozen_pca.tsv.gz",
  "frozen_harmony.tsv.gz",
  "frozen_umap.tsv.gz",
  "rds_export_summary.tsv"
))
if (any(file.exists(paths))) stop("Refusing to overwrite an existing RDS export")

options(digits = 17)
write_table_gz <- function(x, path) {
  con <- gzfile(path, open = "wt", compression = 6)
  on.exit(close(con), add = TRUE)
  write.table(x, file = con, sep = "\t", quote = FALSE, row.names = FALSE, col.names = TRUE, na = "NA")
}

write_table_gz(md_out, paths[[1]])
write_table_gz(matrix_frame(pca, "PC_"), paths[[2]])
write_table_gz(matrix_frame(harmony, "HARMONY_"), paths[[3]])
write_table_gz(matrix_frame(umap, "UMAP_"), paths[[4]])

summary <- data.frame(
  item = c("input_rds", "cells", "metadata_fields", "pca_dimensions", "harmony_dimensions", "umap_dimensions", "compound_key_unique", "row_order_identical"),
  value = c(input_rds, nrow(md), ncol(md), paste(dim(pca), collapse = "x"), paste(dim(harmony), collapse = "x"), paste(dim(umap), collapse = "x"), !anyDuplicated(compound_key), TRUE),
  status = "PASS",
  stringsAsFactors = FALSE
)
write.table(summary, paths[[5]], sep = "\t", quote = FALSE, row.names = FALSE, col.names = TRUE)

cat(sprintf("Exported %d frozen cells\n", nrow(md)))
