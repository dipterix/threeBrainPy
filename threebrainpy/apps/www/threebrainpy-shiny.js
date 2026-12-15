/*
 * Shiny for Python output binding for three-brain-js viewers (threebrainpy).
 * Mirrors the R htmlwidgets binding (threejs_brain.js): one ViewerWrapper per
 * output element, data passed to receiveData(), and the engine's own Shiny
 * driver attached once. The driver listens on the custom message
 * "threeBrain-RtoJS-<output id>" and reports inputs "<output id>_<name>".
 */
(function () {
  "use strict";
  if (typeof window.Shiny === "undefined" || typeof window.threeBrain === "undefined") {
    console.warn("threebrainpy: Shiny or threeBrain is not loaded; the viewer binding is not registered.");
    return;
  }
  window.global_cache = window.global_cache || new window.threeBrain.StorageCache();
  window.THREE = window.THREE || window.threeBrain.ExternLibs.THREE;

  class ThreeBrainOutputBinding extends window.Shiny.OutputBinding {
    find(scope) {
      return $(scope).find(".threebrainpy-output");
    }

    renderValue(el, payload) {
      if (!payload) { return; }
      let widget = el.__threebrainpyWidget;
      if (!widget) {
        widget = new window.threeBrain.ViewerWrapper({
          $container: el,
          cache: window.global_cache,
          width: el.clientWidth,
          height: el.clientHeight,
          viewerMode: false
        });
        el.__threebrainpyWidget = widget;
      }
      widget.receiveData({ data: payload, reset: false });
      if (widget.viewer && !widget.viewer.shinyDriver) {
        widget.viewer.shinyDriver = new window.threeBrain.Drivers.Shiny(widget.viewer);
        // Report "<output id>_data_loaded" each time the viewer finishes loading
        // data, so the server knows when commands can be sent.
        widget.viewer.$wrapper.addEventListener("viewerApp.updateData.end", function () {
          window.Shiny.setInputValue(el.id + "_data_loaded", Date.now(), { priority: "event" });
        });
      }
    }

    resize(el, width, height) {
      const widget = el.__threebrainpyWidget;
      if (widget) { widget.resize(width, height); }
    }
  }

  window.Shiny.outputBindings.register(new ThreeBrainOutputBinding(), "threebrainpy.brain");
})();
