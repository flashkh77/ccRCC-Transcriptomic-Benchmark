args <- commandArgs(trailingOnly = TRUE)
root <- args[[1]]
counts_path <- file.path(root, "downloads", "count.matrices.rds")
annotation_path <- file.path(root, "downloads", "cell.annotations.xlsx")

obj <- readRDS(counts_path)
cat("COUNTS_CLASS\t", paste(class(obj), collapse = "|"), "\n", sep = "")
cat("COUNTS_LENGTH\t", length(obj), "\n", sep = "")
cat("COUNTS_NAMES\t", paste(names(obj), collapse = "|"), "\n", sep = "")
if (is.list(obj)) {
  for (nm in names(obj)) {
    x <- obj[[nm]]
    d <- dim(x)
    cat("ITEM\t", nm, "\t", paste(class(x), collapse = "|"), "\t", paste(d, collapse = "x"), "\n", sep = "")
  }
} else {
  cat("COUNTS_DIM\t", paste(dim(obj), collapse = "x"), "\n", sep = "")
}

cat("READXL_AVAILABLE\t", requireNamespace("readxl", quietly = TRUE), "\n", sep = "")
if (requireNamespace("readxl", quietly = TRUE)) {
  sheets <- readxl::excel_sheets(annotation_path)
  cat("ANNOTATION_SHEETS\t", paste(sheets, collapse = "|"), "\n", sep = "")
  for (sheet in sheets) {
    a <- readxl::read_excel(annotation_path, sheet = sheet)
    cat("ANNOTATION\t", sheet, "\t", nrow(a), "x", ncol(a), "\t", paste(names(a), collapse = "|"), "\n", sep = "")
    print(utils::head(a, 3))
  }
  cat("FIRST_COLNAMES\t", paste(head(colnames(obj[[1]]), 5), collapse = "|"), "\n", sep = "")
}
