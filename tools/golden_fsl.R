#!/usr/bin/env Rscript
# Golden values for threebrainpy `vox2fsl()` and `ct_trans_mat(space = "fsl")`,
# computed with R `threeBrain` internals:
#   - `threeBrain:::read_nii2(path, head_only = TRUE)$get_IJK_to_FSL()`
#     (R/zzz.R, `get_IJK_to_FSL`)
#   - the "fsl" branch of `brain$localize()` (R/class_brain.R), with the same
#     Norig / Torig / transform as the Python test
#
# Usage (from the repository root):
#   python tests/test_coregistration.py --write-golden-inputs DIR
#   Rscript tools/golden_fsl.R DIR
# then paste the printed JSON into GOLDEN_FSL in tests/test_coregistration.py.
#
# DIR must hold pos.nii.gz (positive determinant), neg.nii.gz (negative
# determinant) and inputs.json (norig, torig, transform; row-major 4x4).

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) {
  stop("usage: Rscript tools/golden_fsl.R DIR")
}
dir <- args[[1]]

inputs <- jsonlite::read_json(file.path(dir, "inputs.json"), simplifyVector = TRUE)
Norig <- inputs$norig
Torig <- inputs$torig
transform_matrix <- inputs$transform
stopifnot(identical(dim(Norig), c(4L, 4L)))

read_nii2 <- threeBrain:::read_nii2
pos <- read_nii2(file.path(dir, "pos.nii.gz"), head_only = TRUE)
neg <- read_nii2(file.path(dir, "neg.nii.gz"), head_only = TRUE)

# `brain$localize()`, transform_space = "fsl" (class_brain.R)
fsl_trans_mat <- function(ct, mri) {
  mri_ijk2fsl <- mri$get_IJK_to_FSL()
  mri_ijk2ras <- mri$get_IJK_to_RAS()$matrix
  ct_ijk2fsl <- ct$get_IJK_to_FSL()
  ct_ijk2ras <- ct$get_IJK_to_RAS()$matrix
  Torig %*%
    solve(Norig) %*%
    mri_ijk2ras %*%
    solve(mri_ijk2fsl) %*%
    transform_matrix %*%
    ct_ijk2fsl %*%
    solve(ct_ijk2ras)
}

image_info <- function(nii) {
  list(
    vox2ras = unname(nii$get_IJK_to_RAS()$matrix),
    vox2fsl = unname(nii$get_IJK_to_FSL())
  )
}

result <- list(
  threeBrain = as.character(utils::packageVersion("threeBrain")),
  pos = image_info(pos),
  neg = image_info(neg),
  trans_mat_ct_pos_mri_neg = unname(fsl_trans_mat(ct = pos, mri = neg)),
  trans_mat_ct_neg_mri_pos = unname(fsl_trans_mat(ct = neg, mri = pos))
)

# matrices are written as lists of rows
cat(jsonlite::toJSON(result, digits = NA, auto_unbox = TRUE, pretty = TRUE), "\n")
