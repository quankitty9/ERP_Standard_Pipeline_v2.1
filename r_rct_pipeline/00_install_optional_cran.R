#!/usr/bin/env Rscript
# ==============================================================================
# Optional CRAN Package Installer (Local Project Library `.r_libs/`)
# Note: The entire `r_rct_pipeline/` ALREADY runs 100% out-of-the-box on base R
# + built-in `nlme` (Unstructured & ARH1 MMRM + Piecewise LME) + `boot`!
# Run this script ONLY if you wish to additionally install optional CRAN packages
# (`mmrm`, `emmeans`, `lme4`, `lmerTest`, `lavaan`, `readxl`) when online.
# ==============================================================================

args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
script_dir <- if (length(file_arg) > 0) dirname(normalizePath(sub("^--file=", "", file_arg[1]))) else getwd()
proj_root <- normalizePath(file.path(script_dir, ".."))
local_lib <- file.path(proj_root, ".r_libs")
dir.create(local_lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(local_lib, .libPaths()))

opt_pkgs <- c("mmrm", "emmeans", "lme4", "lmerTest", "lavaan", "readxl")
missing_pkgs <- setdiff(opt_pkgs, rownames(installed.packages()))

if (length(missing_pkgs) == 0) {
  cat("✅ All optional CRAN packages are already installed in:", local_lib, "\n")
} else {
  cat("📦 Installing optional CRAN packages into", local_lib, ":", paste(missing_pkgs, collapse = ", "), "\n")
  install.packages(missing_pkgs, lib = local_lib, repos = "https://cloud.r-project.org")
}
