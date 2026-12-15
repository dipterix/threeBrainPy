# WebGL-based 3D Brain for Python

The project is part of [YAEL](https://yael.wiki/). 

[![Check out live demo](docs/assets/images/showcase-01.png)](https://dipterix.org/threeBrainPy/showcase-viewer/)

## Installation

### Install from `pypi`:

```sh
# Bare minimal
pip install threebrainpy

# With the optional Shiny apps (electrode localization, viewer in Shiny for Python)
pip install "threebrainpy[shiny]"
```


### Install from `Github`:

```sh
pip install pandas matplotlib
pip install git+https://github.com/dipterix/threebrainpy
```

### Test the installation

Launch Python with your favorite editor, run the following Python commands. If you don't have `FreeSurfer` installed, replace `path` with any fs subject. If you don't have any, go to [sample templates](https://github.com/dipterix/threeBrain-sample/releases) and download one.

```python
import os
from threebrainpy.core import Brain

# You can replace `path` with any FreeSurfer-generated subject folder
path = os.path.join(os.environ["FREESURFER_HOME"], "subjects", "fsaverage")

brain = Brain(os.path.basename(path), path)
brain.add_slice("brain")
brain.add_slice("brain.finalsurf")
brain.add_surfaces("pial")
brain.render()
```

## Electrode localization

`threebrainpy` ships an electrode localization app built with [Shiny for Python](https://shiny.posit.co/py/). It needs the optional extra, `pip install "threebrainpy[shiny]"`; the rest of the package never imports `shiny`.

```sh
python -m threebrainpy.apps.yael --subject sub01 --fs-dir /path/to/freesurfer/sub01
```

The app opens in the browser. Choose the coregistration pipeline (RAVE, SPM, iElVis, FSL, ANTs, or no CT) and the CT, MRI and transform files it needs, plan the electrode groups, click the contacts in the viewer, and save `electrodes.csv` with the same columns RAVE writes. The app does not run any imaging pipeline: coregister the CT to the MRI first. See [docs/localization.md](docs/localization.md).

To show the viewer in your own Shiny app, use `output_brain`, `render_brain` and `BrainProxy` from `threebrainpy.apps`; see [docs/shiny.md](docs/shiny.md).

## Documentation

Please check the documentation [here](https://dipterix.org/threeBrainPy/).


## Other implementations

This Python package implements the core functionalities. More advanced features will come soon. 

The core script is written in [JavaScript](https://github.com/dipterix/three-brain-js). The R implementation [threeBrain](https://github.com/dipterix/threeBrain) is available on [CRAN](https://cran.r-project.org/package=threeBrain).

Here is a comparison of the Python vs R packages:

| Feature | R | Python |
|---------|--------|---|
| 3D Brain | :white_check_mark: | :white_check_mark: |
| 3D Electrodes | :white_check_mark: | :white_check_mark: |
| Electrode Localization | :white_check_mark: | :white_check_mark: (optional `shiny` extra) |
| Dashboard Integration  | :white_check_mark: | :white_check_mark: (Shiny for Python, optional) |

* :white_check_mark: = implemented
* :heart: = will implement if I get enough requests or I get grants to do so

## Development

```sh
pip install -e ".[shiny]"
pip install -r requirements-dev.txt
pytest
```

The viewer engine (`@rave-ieeg/three-brain` on npm) and the electrode prototypes (`inst/prototypes` in [threeBrain](https://github.com/dipterix/threeBrain)) are vendored copies. `python tools/sync_engine.py <version>` and `python tools/sync_prototypes.py` update them; with `--check`, both only verify the shipped files and change nothing. A GitHub Action runs both checks on every push and weekly. It reports inconsistencies and never blocks a commit.

# Sponsor

We are actively looking for grant fundings. It is super hard for software projects to apply for fundings. Your support will be greatly appreciated. Please email `help` at `rave.wiki` to join our slack channel if you want to:

* Request a demos
* Ask questions
* Use our software
* Collaborate with us


