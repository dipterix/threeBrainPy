"""Coregistration pipelines: which files each one needs (pure Python, no shiny).

YAEL does not run any image pipeline. It reads what a pipeline left behind and
works out how the CT maps onto the subject's T1 (the ``space`` argument of
``threebrainpy.core.Brain.add_ct``).
"""

import os
from typing import Dict, List, Optional

from ...core.constants import CONSTANTS

# key -> settings; "fields" lists the file choosers shown on the start screen
PIPELINES = {
    "rave": {
        "label": "RAVE (YAEL coregistration)",
        "fields": ("ct", "transform", "mri"),
        "space": None,  # from the transform file name
        "help": ("CT: rave-imaging/coregistration/CT_RAW.nii.gz (with a transform) or ct_in_t1.nii.gz "
                 "(no transform). Transform: CT_IJK_to_MR_RAS.txt, CT_RAS_to_MR_RAS.txt or ct2t1.mat "
                 "(the last one also needs the MRI given to flirt)."),
    },
    "spm": {
        "label": "SPM (Coregister: Estimate or Estimate & Reslice)",
        "fields": ("ct",),
        "space": "resampled",
        "help": "CT: the coregistered CT (header updated by Estimate) or the resliced r*.nii.",
    },
    "ielvis": {
        "label": "iELVis",
        "fields": ("ct",),
        "space": "resampled",
        "help": "CT: elec_recon/postInPre.nii.gz (the CT resliced to the pre-implant MRI).",
    },
    "fsl": {
        "label": "FSL (flirt)",
        "fields": ("ct", "mri", "transform"),
        "space": "fsl",
        "help": "CT: the raw CT given to flirt -in. MRI: the image given to flirt -ref. Transform: the -omat .mat file.",
    },
    "ants": {
        "label": "ANTs (antsRegistration)",
        "fields": ("ct", "transform"),
        "space": "ants",
        "help": ("CT: the raw CT. Transform: *0GenericAffine.mat (or an ITK .txt) from a run with the MRI as "
                 "the fixed image; tick the box if the CT was the fixed image."),
    },
    "none": {
        "label": "No CT (localize on MRI slices)",
        "fields": (),
        "space": None,
        "help": "Contacts are placed on the T1 slices.",
    },
}

SPACE_LABELS = {
    "resampled": "CT already in MRI space (resampled)",
    "ijk2ras": "CT voxel -> MRI RAS",
    "ras2ras": "CT RAS -> MRI RAS",
    "fsl": "FSL flirt matrix",
    "ants": "ANTs/ITK affine",
}


def pipeline_choices() -> Dict[str, str]:
    return {key: value["label"] for key, value in PIPELINES.items()}


def infer_rave_space(transform: Optional[str]) -> str:
    """Transform convention of a RAVE coregistration output, from the file name."""
    if not transform:
        return "resampled"
    name = os.path.basename(str(transform)).lower()
    if name.startswith("ct_ijk_to_mr_ras"):
        return "ijk2ras"
    if name.startswith("ct_ras_to_mr_ras"):
        return "ras2ras"
    if name.startswith("ct2t1") or name.endswith(".mat") and "genericaffine" not in name:
        return "fsl"
    if "genericaffine" in name:
        return "ants"
    return "ijk2ras"


def visible_fields(pipeline: str, space: Optional[str] = None) -> List[str]:
    """File choosers to show for a pipeline (the RAVE MRI chooser only for FSL matrices)."""
    fields = list(PIPELINES.get(pipeline, PIPELINES["none"])["fields"])
    if pipeline == "rave" and space != "fsl":
        fields = [f for f in fields if f != "mri"]
    return fields


def resolve_inputs(pipeline: str, ct: Optional[str] = None, mri: Optional[str] = None,
                   transform: Optional[str] = None, space: Optional[str] = None,
                   ct_is_fixed: bool = False) -> dict:
    """Check the files for a pipeline and return the `Brain.localize()` arguments.

    Args:
        pipeline: A key of `PIPELINES`.
        ct, mri, transform: Paths (empty or None when not given).
        space: Override of the transform convention (RAVE only).
        ct_is_fixed: ANTs only: the CT was the fixed image.
    Returns:
        ``{"ct", "space", "transform", "mri", "invert", "errors": [...]}``;
        ``ct`` is None for MRI-slice localization.
    """
    if pipeline not in PIPELINES:
        return {"errors": ["Unknown pipeline: {}".format(pipeline)]}
    ct, mri, transform = (_clean(x) for x in (ct, mri, transform))
    errors = []
    result = {"ct": None, "space": "resampled", "transform": None, "mri": None, "invert": False, "errors": errors}
    if pipeline == "none":
        return result
    settings = PIPELINES[pipeline]
    if pipeline == "rave":
        resolved_space = space or infer_rave_space(transform)
    else:
        resolved_space = settings["space"]
    fields = visible_fields(pipeline, resolved_space)
    if not ct:
        errors.append("Choose the CT file.")
    elif not os.path.isfile(ct):
        errors.append("CT file not found: {}".format(ct))
    needs_transform = resolved_space in ("ijk2ras", "ras2ras", "fsl", "ants")
    if needs_transform:
        if not transform:
            errors.append("Choose the transform file.")
        elif not os.path.isfile(transform):
            errors.append("Transform file not found: {}".format(transform))
    if resolved_space == "fsl" and "mri" in fields:
        if not mri:
            errors.append("Choose the MRI that was used as the flirt reference (-ref).")
        elif not os.path.isfile(mri):
            errors.append("MRI file not found: {}".format(mri))
    result.update({
        "ct": ct,
        "space": resolved_space,
        "transform": transform if needs_transform else None,
        "mri": mri if resolved_space == "fsl" else None,
        "invert": bool(ct_is_fixed) if resolved_space == "ants" else False,
    })
    return result


def check_freesurfer_dir(path: Optional[str]) -> List[str]:
    """Problems with a FreeSurfer subject folder (empty list when usable)."""
    path = _clean(path)
    if not path:
        return ["Choose the FreeSurfer subject folder."]
    if not os.path.isdir(path):
        return ["Folder not found: {}".format(path)]
    problems = []
    if not os.path.isdir(os.path.join(path, "mri")):
        problems.append("{} has no mri/ folder.".format(path))
    else:
        names = {n.lower() for n in os.listdir(os.path.join(path, "mri"))}
        wanted = ["{}{}".format(prefix.lower(), ext) for prefix in CONSTANTS.DEFAULT_SLICE_PREFIXIES
                  for ext in (".mgz", ".nii.gz", ".nii")]
        if not names.intersection(wanted):
            problems.append("mri/ has no T1 image ({}; .mgz or .nii).".format(
                ", ".join(CONSTANTS.DEFAULT_SLICE_PREFIXIES)))
    if not os.path.isdir(os.path.join(path, "surf")):
        problems.append("{} has no surf/ folder.".format(path))
    return problems


def missing_optional_files(path: str) -> List[str]:
    """Files that improve localization but are optional (for warnings)."""
    missing = []
    surf = os.path.join(path, "surf")
    for hemi in ("lh", "rh"):
        if not os.path.isfile(os.path.join(surf, hemi + ".pial-outer-smoothed")):
            missing.append("surf/{}.pial-outer-smoothed".format(hemi))
    mri = os.path.join(path, "mri")
    for atlas in ("aparc+aseg", "aseg"):
        if not any(os.path.isfile(os.path.join(mri, atlas + ext)) for ext in (".mgz", ".nii.gz", ".nii")):
            missing.append("mri/{}".format(atlas))
    return missing


def default_output_dir(fs_dir: Optional[str]) -> str:
    fs_dir = _clean(fs_dir)
    if not fs_dir:
        return ""
    return os.path.join(os.path.dirname(os.path.abspath(fs_dir.rstrip("/\\"))), "electrode_localization")


def _clean(path):
    if path is None:
        return None
    path = str(path).strip()
    if not path:
        return None
    return os.path.abspath(os.path.expanduser(path))
