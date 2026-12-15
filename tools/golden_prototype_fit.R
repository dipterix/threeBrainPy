#!/usr/bin/env Rscript
# Golden values for the electrode prototype fit in tests/test_prototypes.py.
#
# Runs the R implementation (threeBrain ElectrodePrototype$set_transform_from_points
# and $get_contact_positions) on a few cases and prints the inputs and results as
# JSON. Needs jsonlite and an installed threeBrain that has the internal
# `register_points_rigid` (values pinned with threeBrain 1.3.0.92).
#
# Regenerate the pinned values with (from the repository root):
#   Rscript tools/golden_prototype_fit.R > golden.json
# then replace GOLDEN_JSON in tests/test_prototypes.py with the printed text.
#
# World points are model control points moved by a known rigid transform, plus a
# small deterministic perturbation (`noise`) so the fit is not exact. Missing
# control points are NA rows (null in the JSON).

suppressPackageStartupMessages({
  library(threeBrain)
})

# Prototypes are read from the copy vendored in threebrainpy (not from the R
# search paths, where a user folder may hold edited versions)
script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
repo_root <- if (length(script_arg)) {
  dirname(dirname(normalizePath(sub("^--file=", "", script_arg[[1]]))))
} else {
  getwd()
}
proto_dir <- file.path(repo_root, "threebrainpy", "prototypes")

# Rotation matrix about `axis` by `angle` (radians), Rodrigues formula
rotation <- function(axis, angle) {
  axis <- axis / sqrt(sum(axis^2))
  k <- matrix(c(
    0, -axis[3], axis[2],
    axis[3], 0, -axis[1],
    -axis[2], axis[1], 0
  ), nrow = 3, byrow = TRUE)
  diag(3) + sin(angle) * k + (1 - cos(angle)) * (k %*% k)
}

rigid <- function(axis, angle, translation) {
  m <- diag(4)
  m[1:3, 1:3] <- rotation(axis, angle)
  m[1:3, 4] <- translation
  m
}

run_case <- function(label, type, known, rows = NULL, noise = 0, up = NULL,
                     previous = NULL, mcp = NULL, fixed = NULL, orders = NULL) {
  proto <- new_electrode_prototype(file.path(proto_dir, paste0(type, ".json")))
  priv <- proto$.__enclos_env__$private
  if (!is.null(mcp)) {
    proto$set_model_control_points(mcp[, 1], mcp[, 2], mcp[, 3],
                                   fixed_point = fixed, order = orders)
  }
  if (!is.null(previous)) {
    proto$set_transform(previous)
  }
  m_cp <- priv$.model_control_points
  world <- t(known %*% t(cbind(m_cp, 1)))[, 1:3, drop = FALSE]
  world <- world + noise * matrix(sin(seq_along(world)), ncol = 3)
  if (!is.null(rows)) {
    world[-rows, ] <- NA
  }
  proto$set_transform_from_points(world[, 1], world[, 2], world[, 3], up = up)
  # Without channel numbers R returns NA for every contact; number them 1..n
  proto$set_contact_channels(seq_len(proto$n_channels))
  contacts <- proto$get_contact_positions()
  proto$reset_world_control_points()
  contacts_model <- proto$get_contact_positions()
  list(
    label = label,
    type = type,
    known = known,
    previous = previous,
    up = up,
    model_control_points = if (is.null(mcp)) NULL else mcp,
    fix_control_index = fixed,
    model_control_point_orders = orders,
    points = world,
    transform = proto$transform,
    contacts = contacts,
    contacts_model = contacts_model
  )
}

known <- rigid(c(1, 2, 3), 0.7, c(10, -20, 30))
previous <- rigid(c(0.3, -1, 0.5), 1.1, c(-5, 7, 2))
tilted <- rigid(c(1, 0, 0), 1.3, c(20, 15, -10))

seeg <- "SEEG-ADTECH-SD12R-SP05X-000"
dbs <- "DBS-MEDTRONIC-3387"
dbs_dir <- "DBS-BSC-DB-2202"

cases <- list(
  # sEEG, all 12 contacts localized (collinear control points, no model_up)
  run_case("seeg_full", seeg, known, noise = 0.2),
  # sEEG, only first and last contact localized (2-point, rank 1)
  run_case("seeg_2pt", seeg, known, rows = c(1, 12), noise = 0.2),
  # DBS lead, all 4 contacts
  run_case("dbs_full", dbs, known, noise = 0.1),
  # directional DBS lead, 2 control points: rank-1 Euler handling
  run_case("dbs_dir_2pt", dbs_dir, known),
  # same, starting from a non-identity transform
  run_case("dbs_dir_previous", dbs_dir, known, noise = 0.1, previous = previous),
  # same, with a world `up` direction
  run_case("dbs_dir_up", dbs_dir, known, noise = 0.1, up = c(0.2, 1, 0.1)),
  # same, lead tilted 74 degrees
  run_case("dbs_dir_tilted", dbs_dir, tilted),
  # same, tilted so that the Euler angle a_y is about 1.2 (> 0.9999999): R
  # takes its "gimbal lock" branch here
  run_case("dbs_dir_gimbal_branch", dbs_dir, rigid(c(1, -1, 0), 1.3, c(20, 15, -10))),
  # non-collinear control points, fixed point 2, two of them are contacts
  run_case("custom_3d", seeg, known, noise = 0.3,
           mcp = rbind(c(0, 0, 3.205), c(2, 0, 8.205), c(0, 3, 13.205), c(-1, -1, 20)),
           fixed = 2L, orders = c(1L, NA, 3L, NA))
)

cat(jsonlite::toJSON(
  cases,
  digits = NA,
  matrix = "rowmajor",
  na = "null",
  null = "null",
  auto_unbox = TRUE,
  pretty = TRUE
), "\n")
