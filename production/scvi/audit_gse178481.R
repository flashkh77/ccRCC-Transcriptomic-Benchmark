args <- commandArgs(trailingOnly = TRUE)
audit_root <- args[[1]]
benchmark_root <- args[[2]]

suppressPackageStartupMessages(library(Matrix))
suppressPackageStartupMessages(library(readxl))

counts_path <- file.path(audit_root, "downloads", "count.matrices.rds")
annotation_path <- file.path(audit_root, "downloads", "cell.annotations.xlsx")
report_dir <- file.path(audit_root, "reports")
dir.create(report_dir, recursive = TRUE, showWarnings = FALSE)

obj <- readRDS(counts_path)
anno <- as.data.frame(read_excel(annotation_path, sheet = 1), stringsAsFactors = FALSE)
stopifnot(is.list(obj), all(c("Barcode", "ano.l1", "ano.l2") %in% names(anno)))

library_rows <- list()
all_keys <- character()
reference_genes <- NULL
gene_order_consistent <- TRUE
for (i in seq_along(obj)) {
  sample_id <- names(obj)[[i]]
  x <- obj[[i]]
  d <- dim(x)
  dim_valid <- length(d) == 2
  valid_object <- tryCatch(isTRUE(validObject(x, test = TRUE)), error = function(e) FALSE)
  n_genes <- if (dim_valid) d[[1]] else NA_integer_
  n_cells <- if (dim_valid) d[[2]] else NA_integer_
  xx <- tryCatch(x@x, error = function(e) numeric())
  finite <- all(is.finite(xx))
  nonnegative <- length(xx) == 0 || min(xx) >= 0
  integer_values <- length(xx) == 0 || all(abs(xx - round(xx)) < 1e-8)
  genes <- if (dim_valid) rownames(x) else NULL
  if (!is.null(genes) && is.null(reference_genes)) reference_genes <- genes
  if (!is.null(genes) && !identical(genes, reference_genes)) gene_order_consistent <- FALSE
  keys <- if (dim_valid) colnames(x) else character()
  all_keys <- c(all_keys, keys)
  patient_id <- sub("^RCC-((PR|BM)[0-9]+).*$", "\\1", sample_id)
  tissue_class <- if (grepl("PTumor", sample_id, fixed = TRUE)) "TUMOR_LIBRARY" else if (grepl("Normal", sample_id, fixed = TRUE)) "NORMAL_LIBRARY" else "OTHER"
  library_rows[[i]] <- data.frame(
    library_id = sample_id,
    patient_id = patient_id,
    tissue_class = tissue_class,
    matrix_class = paste(class(x), collapse = "|"),
    n_genes = n_genes,
    n_cells = n_cells,
    nnz = length(xx),
    finite = finite,
    nonnegative = nonnegative,
    integer_values = integer_values,
    valid_object = valid_object,
    dim_valid = dim_valid,
    status = if (dim_valid && valid_object && finite && nonnegative && integer_values) "PASS" else "FAIL",
    stringsAsFactors = FALSE
  )
}
library_df <- do.call(rbind, library_rows)
write.csv(library_df, file.path(report_dir, "GSE178481_LIBRARY_AUDIT.csv"), row.names = FALSE, quote = TRUE)

anno$sample_id <- sub("_([^_]+)$", "", anno$Barcode)
anno$patient_id <- sub("^RCC-((PR|BM)[0-9]+).*$", "\\1", anno$sample_id)
anno$tissue_class <- ifelse(grepl("PTumor", anno$sample_id, fixed = TRUE), "TUMOR_LIBRARY", ifelse(grepl("Normal", anno$sample_id, fixed = TRUE), "NORMAL_LIBRARY", "OTHER"))
anno$author_tumor <- toupper(trimws(anno$ano.l1)) == "TUMOR"
anno$key_in_counts <- anno$Barcode %in% all_keys
tumor_summary <- aggregate(
  cbind(total_annotated_cells = rep(1L, nrow(anno)), author_tumor_cells = as.integer(anno$author_tumor), mapped_to_counts = as.integer(anno$key_in_counts)) ~ patient_id + tissue_class,
  data = anno,
  FUN = sum
)
write.csv(tumor_summary, file.path(report_dir, "GSE178481_TUMOR_IDENTITY_AUDIT.csv"), row.names = FALSE, quote = TRUE)

inference_genes <- readLines(file.path(benchmark_root, "features", "shared", "INFERENCE_GENES.txt"), warn = FALSE)
score_genes <- readLines(file.path(benchmark_root, "sealed_scoring", "SCORE_GENES.txt"), warn = FALSE)
upper_reference <- toupper(reference_genes)
gene_rows <- data.frame(
  gene_set = c("INFERENCE_GENES", "SCORE_GENES"),
  required = c(length(inference_genes), length(score_genes)),
  matched_unique_symbol = c(sum(toupper(inference_genes) %in% upper_reference), sum(toupper(score_genes) %in% upper_reference)),
  missing = c(sum(!toupper(inference_genes) %in% upper_reference), sum(!toupper(score_genes) %in% upper_reference)),
  coverage = c(mean(toupper(inference_genes) %in% upper_reference), mean(toupper(score_genes) %in% upper_reference)),
  reference_features = length(reference_genes),
  reference_duplicate_symbols = sum(duplicated(upper_reference)),
  gene_order_consistent_across_libraries = gene_order_consistent,
  stringsAsFactors = FALSE
)
write.csv(gene_rows, file.path(report_dir, "GSE178481_GENE_MATCH_AUDIT.csv"), row.names = FALSE, quote = TRUE)

readiness <- data.frame(
  item = c(
    "RAW_UMI_COUNTS", "PATIENT_MAPPING", "AUTHOR_TUMOR_IDENTITY",
    "INFERENCE_GENE_MATCH", "SCORE_GENE_MATCH", "PATIENT_INDEPENDENCE",
    "DATA_USE_CONDITION", "EXTERNAL_PREDICTION_AUTHORIZATION"
  ),
  status = c(
    if (all(library_df$status == "PASS")) "PASS" else "BLOCKED_SOURCE_MATRIX_DEFECT",
    if (all(nzchar(library_df$patient_id))) "PASS" else "FAIL",
    if (any(anno$author_tumor)) "PASS" else "FAIL",
    if (gene_rows$coverage[1] == 1) "PASS" else "CONDITIONAL_PASS_PARTIAL_MATCH",
    if (gene_rows$coverage[2] == 1) "PASS" else "CONDITIONAL_PASS_PARTIAL_MATCH",
    "CONDITIONAL_PASS_DEIDENTIFIED_NO_DIRECT_LINKAGE",
    "PASS_ZENODO_CC_BY_4_0_PUBLIC_DATA",
    "NOT_AUTHORIZED"
  ),
  evidence = c(
    paste0("26-list matrices; failed libraries=", sum(library_df$status != "PASS")),
    paste0(length(unique(library_df$patient_id)), " patient identifiers"),
    paste0(sum(anno$author_tumor), " author Tumor cells"),
    paste0(gene_rows$matched_unique_symbol[1], "/", gene_rows$required[1]),
    paste0(gene_rows$matched_unique_symbol[2], "/", gene_rows$required[2]),
    "GSE178481 PR/BM identifiers differ from GSE207493 RCC numeric identifiers; deidentification prevents absolute proof",
    "Zenodo record 7061983 declares CC BY 4.0",
    "This task authorizes qualification audit and protocol freeze only"
  ),
  stringsAsFactors = FALSE
)
write.csv(readiness, file.path(report_dir, "GSE178481_READINESS.csv"), row.names = FALSE, quote = TRUE)

cat("LIBRARIES", nrow(library_df), "\n")
cat("TOTAL_MATRIX_CELLS", sum(library_df$n_cells, na.rm = TRUE), "\n")
cat("ANNOTATION_CELLS", nrow(anno), "\n")
cat("AUTHOR_TUMOR_CELLS", sum(anno$author_tumor), "\n")
cat("MAPPED_ANNOTATIONS", sum(anno$key_in_counts), "\n")
cat("FAILED_LIBRARIES", paste(library_df$library_id[library_df$status != "PASS"], collapse = "|"), "\n")
cat("INFERENCE_COVERAGE", gene_rows$coverage[1], "\n")
cat("SCORE_COVERAGE", gene_rows$coverage[2], "\n")
