# Shiny for Python

`threebrainpy.apps` puts the 3D viewer into [Shiny for Python](https://shiny.posit.co/py/){:target="_blank"}
apps. Shiny is an optional extra; the rest of `threebrainpy` never imports it:

```sh
pip install "threebrainpy[shiny]"
```

Without the extra, `import threebrainpy` works as before; using `threebrainpy.apps.output_brain`,
`render_brain` or `BrainProxy` raises an `ImportError` with the install command.

## Example

```py
from shiny import App, reactive, ui
from threebrainpy.apps import BrainProxy, output_brain, render_brain
from threebrainpy.core import Brain

app_ui = ui.page_fillable(
    ui.input_action_button("dark", "Dark background"),
    output_brain("viewer", height="600px"),
)

def server(input, output, session):
    proxy = BrainProxy("viewer")

    @render_brain
    def viewer():
        brain = Brain("N27", "/path/to/N27")
        brain.add_slice("brain.finalsurfs")
        brain.add_surfaces("pial")
        return brain

    @reactive.effect
    @reactive.event(input.dark)
    async def _():
        await proxy.set_background("#000000")

app = App(app_ui, server)
```

Run it with `shiny run app.py`.

## API

### `output_brain(id, width="100%", height="600px")`

The viewer container for the UI. It carries the engine, so nothing else needs to be added to the page.

### `render_brain`

Decorates a function that returns a `threebrainpy.core.Brain` (or `None` to show nothing). The viewer
data are built into a private folder for the session, served by the app, and removed when the output
re-renders or the session ends. No static folder needs to be configured.

### `BrainProxy(id, session=None)`

Sends commands to a rendered viewer and reads its state. Commands are coroutines (`await` them):

| Command | What it does |
|---|---|
| `set_controllers({...})` | set control panel values, e.g. `{"Edit Mode": "CT/volume"}` |
| `set_background(color)`, `set_title(text)`, `set_zoom_level(z)` | appearance |
| `set_camera(position, up)` | camera position |
| `set_plane(x, y, z)` | move the slices to a tkrRAS position |
| `focus_electrode(subject_code, electrode)` | select a contact |
| `clear_localization()`, `add_localization_electrode(params)`, `set_localization_electrode(which, params)` | edit localized contacts |
| `refresh_localization_table()` | ask the viewer to report `localization_table` |
| `set_incoming_localization_hemisphere(hemisphere)` | hemisphere of new contacts |
| `set_matrix_world(name, m44)` | move an object (row-major 4x4) |
| `set_text_decoration(id, text, position)`, `delete_text_decoration(id)` | text labels in the scene |
| `send(name, value)` | any other engine command |

Reactive reads (inside reactive contexts): `controllers()`, `localization_table()` (a pandas data frame),
`mouse_clicked()`, `mouse_dblclicked()`, `current_subject()`, `localization_add_quaternion()`,
`data_loaded()`, and `get(name)` for any other viewer input. The viewer reports its state as the Shiny
input `<id>_<name>`, the same names as R `threeBrain::brain_proxy()`.

## Notes

- One viewer per output id; several outputs can share a page.
- Each open session keeps one copy of its viewer data (surfaces, volumes) on disk until it ends.
- The engine uses WebGPU where the browser offers it and WebGL2 otherwise. Browsers only offer WebGPU on
  `localhost` or HTTPS, so serve shared apps over HTTPS.
