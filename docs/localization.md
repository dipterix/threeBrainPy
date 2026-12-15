# Electrode localization (YAEL app)

The YAEL app localizes iEEG electrodes on a subject's CT or T1 in the browser. It is a
[Shiny for Python](https://shiny.posit.co/py/){:target="_blank"} app that ships with `threebrainpy` and
needs the optional extra:

```sh
pip install "threebrainpy[shiny]"
```

The app does not run FreeSurfer or any coregistration. It reads what your imaging pipeline produced.

## Start the app

From a terminal:

```sh
python -m threebrainpy.apps.yael
```

The app opens in your browser. Every start-screen field can be filled from the command line:

```sh
python -m threebrainpy.apps.yael --subject sub01 --fs-dir /data/sub01/fs --pipeline rave \
  --ct /data/sub01/coregistration/CT_RAW.nii.gz \
  --transform /data/sub01/coregistration/CT_IJK_to_MR_RAS.txt
```

| Option | Meaning |
|---|---|
| `--subject` | subject code |
| `--fs-dir` | FreeSurfer subject folder (with `mri/` and `surf/`) |
| `--pipeline` | `rave`, `spm`, `ielvis`, `fsl`, `ants` or `none` (see below) |
| `--ct`, `--transform`, `--mri` | coregistration files |
| `--out` | output folder; default `<parent of the FreeSurfer folder>/electrode_localization` |
| `--root` | files must lie in this folder (default: your home folder) |
| `--host`, `--port` | where to serve (default `127.0.0.1` and a free port) |
| `--no-browser` | do not open the browser |

From Python (for example at the end of a processing script), `launch()` does the same:

```py
from threebrainpy.apps.yael import launch
launch(subject="sub01", fs_dir="/data/sub01/fs", pipeline="none")
```

`create_app(prefill, root)` returns the Shiny app object instead, for example for
`shiny run threebrainpy.apps.yael.app:app` or hosting.

## Workflow

1. **Start**: choose the subject, the FreeSurfer folder, the pipeline and its files, and the output
   folder; then "Load subject".
2. **Plan**: list the electrode groups. Each group has a label prefix (`LA`), channels, a type and a
   hemisphere.
    - Channels use RAVE's syntax: `12` (twelve channels, numbered on from the previous groups), `4x5`
      (twenty), `1-6,8` (explicit), `NAx2,1-6` (two unplugged contacts first, so channels 1-6 are
      contacts 3-8), `5,` (channel 5).
    - Types are `iEEG`, `sEEG`, `ECoG`, `EEG`, `Others`, or a device model such as
      `DBS-MEDTRONIC-3387`.
    - Plans can be imported and exported as CSV (`LabelPrefix, Channels, Type, Hemisphere`; RAVE's
      `GroupLabel` column and electrode tables are also read).
3. **Localize**: pick a group and click its contacts in channel order in the viewer.
    - "Interpolate" in the viewer fills the contacts between the last two clicks.
    - "Undo last", "Re-localize selected" (select a row, then click the new position) and "Reset group"
      fix mistakes.
    - For a device, click its control points in order. The device model is fitted to them, and every
      contact follows from the fit; key 4 in the viewer rotates the shaft.
    - Every change is saved to `electrodes_unsaved.csv` in the output folder.
4. **Save** writes `electrodes.csv` and `electrode_plan.csv`.

Loading a subject whose output folder already has `electrodes_unsaved.csv` or `electrodes.csv` resumes
that work. When the plan changes, contacts whose channel or group changed are listed and dropped, after
`electrodes_unsaved.csv` is copied to a dated backup.

## Pipelines

| Pipeline | CT | Transform | Other |
|---|---|---|---|
| RAVE | `CT_RAW.nii.gz`, or `ct_in_t1.nii.gz` without a transform | `CT_IJK_to_MR_RAS.txt`, `CT_RAS_to_MR_RAS.txt` or `ct2t1.mat` | `ct2t1.mat` also needs the MRI given to flirt |
| SPM | the coregistered CT, or the resliced `r*.nii` | - | - |
| iELVis | `elec_recon/postInPre.nii.gz` | - | - |
| FSL | the CT given to `flirt -in` | the `-omat` `.mat` file | the MRI given to `flirt -ref` |
| ANTs | the raw CT | `*0GenericAffine.mat` or an ITK `.txt` | tick "The CT was the fixed image" if so |
| No CT | - | - | contacts are placed on the T1 slices |

## Output

`electrodes.csv` has RAVE's columns, so it can be read by RAVE, by R `threeBrain`, and by
`Brain.add_electrodes()`:

- `Coord_x/y/z`: FreeSurfer tkrRAS (mm); all zero means "not localized"
- `T1R/T1A/T1S`: T1 scanner RAS; `MNI305_*`, `MNI152_*`: affine MNI coordinates (from `talairach.xfm`)
- `MRVoxel_I/J/K`: T1 voxel indices
- `FSIndex`, `FSLabel`, and `FSLabel_<atlas>` for `aparc+aseg`, `aparc.DKTatlas+aseg`, `aparc.a2009s+aseg` and `aseg` (empty when the subject lacks that atlas)
- `Label`, `LabelPrefix`, `ContactOrder`, `Dimension`, `LocationType`, `Prototype`, `Radius`, `Hemisphere`,
  and the brain-shift columns for surface (ECoG) contacts

## Device models

Device models (sEEG and DBS leads, grids) come from the `threeBrain` R package and ship with
`threebrainpy`. Models in `~/rave_data/others/three_brain/prototypes`, or in R `threeBrain`'s template
folder, take precedence, as in R.

## Without the app

`Brain.localize()` sets up the same viewer for a quick look without Shiny:

```py
from threebrainpy.core import Brain
brain = Brain("sub01", "/data/sub01/fs")
brain.localize(ct="/data/sub01/coregistration/CT_RAW.nii.gz", space="ijk2ras",
               transform="/data/sub01/coregistration/CT_IJK_to_MR_RAS.txt")
brain.render()
```

The static page can click and export contacts ("Download Current as CSV"), but it does not keep a plan or
save results.

## Hosting on a lab server

`--host 0.0.0.0` serves the app to other computers; `--root` limits which folders users can open. The app
has no log-in, so put it behind the lab's HTTPS reverse proxy with access control. Over plain HTTP from
another computer the viewer uses WebGL2 instead of WebGPU.

## Not included

- Running FreeSurfer, coregistration or brain-shift surface generation. Brain-shift correction of ECoG
  contacts needs `surf/?h.pial-outer-smoothed` (FreeSurfer makes it with `-localGI`); without it, ECoG
  contacts keep their clicked positions.
- RAVE's nonlinear MNI mapping, writing contacts into the T1, and BIDS export.
