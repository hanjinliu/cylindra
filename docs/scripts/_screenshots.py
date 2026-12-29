"""Generate the GUI screenshots used in the documentation.

Run this script before building the documentation:

    python docs/scripts/_screenshots.py
    zensical build

Images are saved to `docs/images/`. They are build artifacts and are ignored by
git (see `.gitignore`).
"""

import gc
import tempfile
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from magicclass import get_button, get_function_gui, logging
from magicgui import magicgui
from qtpy import QtWidgets as QtW

from cylindra import _config, start
from cylindra.project import CylindraProject
from cylindra.widget_utils import find_dock_widget
from cylindra.widgets import CylindraMainWidget
from cylindra.widgets.subwidgets.measure import LOCAL_CFT, LOCAL_CFT_UP

DOCS = Path(__file__).parent.parent
IMAGES = DOCS / "images"
PATH_13_3 = DOCS.parent / "tests" / "13pf_MT.tif"
PATH_TEMP = DOCS.parent / "tests" / "beta-tubulin.mrc"

assert PATH_13_3.exists()

_Logger = logging.getLogger("cylindra")


def _image_path(name: str) -> str:
    return str(IMAGES / f"{name}.png")


def _imsave(widget: QtW.QWidget, name: str):
    if not widget.grab().save(_image_path(name), "png"):
        raise OSError(f"Failed to save screenshot {name!r}.")


def _viewer_screenshot(ui: CylindraMainWidget, name: str, canvas_only: bool = True):
    ui.parent_viewer.screenshot(
        _image_path(name), canvas_only=canvas_only, flash=False
    )


def _batch_constructor(ui: CylindraMainWidget):
    """Save the batch constructor widget with two projects in the list."""
    constructor = ui.batch.constructor
    mole = ui.mole_layers[0].molecules
    with tempfile.TemporaryDirectory() as tmpdir:
        paths = [Path(tmpdir) / f"project-{i}" for i in range(2)]
        for path in paths:
            CylindraProject.new(PATH_13_3, scale=ui.tomogram.scale).save(
                path,
                splines=list(ui.splines),
                molecules={"Mole-0": mole, "Mole-1": mole},
            )
        constructor.add_projects(paths, clear=True)
        for path, prj in zip(paths, constructor.projects, strict=True):
            # show short paths that don't depend on where this script is executed
            prj.Header.path.value = f"path/to/{path.name}"
        ui.batch.show()
        ui.batch.native.resize(360, 660)  # large enough to show both projects
        QtW.QApplication.processEvents()
        _imsave(constructor.native, "batch_constructor")
        ui.batch.close()
        constructor.clear_projects()


def main(ui: CylindraMainWidget):
    ui.clear_all()
    _Logger.widget.clear()
    mpl.use("Agg")
    ui.open_image(PATH_13_3)

    # Image loader
    _imsave(ui.FileMenu.open_image_loader().native, "open_image_dialog")
    _imsave(ui.FileMenu.open_tilt_series_loader().native, "open_tilt_series_dialog")

    # Tool buttons
    for action in ui.Toolbar:
        btn = ui.Toolbar.native.widgetForAction(action.native)
        if not isinstance(btn, QtW.QToolButton) or len(action.name) == 0:
            continue
        _imsave(btn, f"toolbutton_{action.name}")

    ui.ImageMenu.open_simulator()
    for action in ui.simulator.SimulatorTools:
        btn = ui.simulator.SimulatorTools.native.widgetForAction(action.native)
        if not isinstance(btn, QtW.QToolButton) or len(action.name) == 0:
            continue
        _imsave(btn, f"toolbutton_{action.name}")

    # Open image -> screenshot viewer state
    ui.GeneralInfo.image_info.value = ""  # hide
    ui.parent_viewer.window.resize(1200, 600)
    QtW.QApplication.processEvents()
    _viewer_screenshot(ui, "viewer_00_open_image", canvas_only=False)

    # Fit splines manually window
    ui.register_path(coords=[[18.0, 192.6, 24.3], [18.0, 34.2, 83.8]])
    ui.SplinesMenu.Fitting.fit_splines_manually()
    _imsave(ui.spline_fitter.native, "fit_splines_manually")

    if (dock_inner := ui.parent_viewer.window.dock_widgets.get("workflow_gui")) is None:

        @magicgui
        def _workflow_gui(path: Path, tilt_range: tuple[float, float] = (-60, 60)):
            pass

        _qdock = ui.parent_viewer.window.add_dock_widget(
            _workflow_gui, name="workflow_gui"
        )
        dock_inner = _qdock.inner_widget()

    dock = find_dock_widget(dock_inner)
    assert isinstance(dock, QtW.QDockWidget)
    dock.setFloating(True)
    _imsave(dock.widget(), "workflow_with_args")

    ui.sta.show()
    _imsave(ui.sta.native, "sta_widget")
    ui.sta.close()

    ui.config_edit.show()
    _imsave(ui.config_edit.native, "config_editor")
    ui.config_edit.close()

    # Workflow editor
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        _config.patch_workflow_path(tmpdir),
    ):
        code = _config.WORKFLOW_TEMPLATE.format(
            "ui.logger.print('test workflow')"
        )
        ui.workflow_edit.define_workflow("my-workflow", code)
        ui.OthersMenu.Workflows.open_workflow_edit()
        ui.workflow_edit.reset_choices()

        _imsave(ui.workflow_edit.native, "workflow_editor")
        ui.workflow_edit.close()

    ui._runner.run(interval=12, n_refine=0, map_monomers=True)

    ### inspect local CFT ###
    ui.spectra_inspector.show()
    ui.spectra_inspector.load_spline(0)
    ui.spectra_inspector.peak_viewer.show_what = LOCAL_CFT
    ui.spectra_inspector.width = 500
    ui.spectra_inspector.height = 525
    QtW.QApplication.processEvents()
    ui.spectra_inspector.peak_viewer.canvas.ylim = (16, 33)
    ui.spectra_inspector.peak_viewer.canvas.xlim = (28, 52)
    QtW.QApplication.processEvents()
    _imsave(ui.spectra_inspector.native, "inspect_local_cft")
    ui.spectra_inspector.peak_viewer.show_what = LOCAL_CFT_UP
    ui.spectra_inspector.peak_viewer.canvas.xlim = (41, 49)
    ui.spectra_inspector.peak_viewer.canvas.ylim = (18, 28)
    QtW.QApplication.processEvents()
    _imsave(ui.spectra_inspector.native, "inspect_local_cft_upsampled")
    ui.spectra_inspector.peak_viewer.show_what = "Global-CFT"  # will be used later
    ui.copy_spline(0)
    ui.spline_fitter.fit(1, [[1, 0.5], [-0.2, 0.8], [1, 0.3]])
    ui.measure_radius(1)
    ui.local_cft_analysis(1, interval=50)
    ui.spectra_inspector.load_spline(1)
    ui.spectra_inspector.peak_viewer.show_what = LOCAL_CFT
    ui.spectra_inspector.width = 500
    ui.spectra_inspector.height = 525
    ui.spectra_inspector.peak_viewer.canvas.xlim = (41, 49)
    ui.spectra_inspector.peak_viewer.canvas.ylim = (18, 28)
    QtW.QApplication.processEvents()
    _imsave(ui.spectra_inspector.native, "inspect_local_cft_bad")

    ### magicgui widgets ###
    for meth in [
        ui.load_project,
        # fit, CFT, etc.
        ui.fit_splines,
        ui.refine_splines,
        ui.measure_radius,
        ui.set_radius,
        ui.measure_local_radius,
        ui.local_cft_analysis,
        ui.global_cft_analysis,
        # spline
        ui.clip_spline,
        # spline -> molecules
        ui.map_monomers,
        ui.map_along_spline,
        ui.map_along_spline_helical_symmetry,
        ui.map_along_pf,
        # molecules
        ui.filter_molecules,
        ui.paint_molecules,
        ui.split_molecules,
        ui.concatenate_molecules,
        ui.merge_molecule_info,
        ui.copy_molecules_features,
        # others
        ui.OthersMenu.configure_cylindra,
    ]:
        get_button(meth).changed.emit()
        gui = get_function_gui(meth)
        _imsave(gui.native, meth.__name__)
        gui.close()

    ### canvas with monomers ###
    ui.parent_viewer.dims.ndisplay = 3
    ui.parent_viewer.reset_view()
    _viewer_screenshot(ui, "viewer_01_monomer_mapped", canvas_only=True)
    ui.parent_viewer.dims.ndisplay = 2

    ### magicgui widgets ###
    for meth in [
        ui.sta.average_all,
        ui.sta.calculate_fsc,
        ui.sta.align_averaged,
        ui.sta.classify_em,
        ui.sta.classify_em_template_free,
        # align
        ui.sta.align_all,
        ui.sta.align_all_template_free,
        ui.sta.align_all_viterbi,
        ui.sta.align_all_rma,
        ui.sta.align_all_rfa,
        # seam search
        ui.sta.seam_search,
        # landscape
        ui.sta.construct_landscape,
        ui.sta.run_align_on_landscape,
        ui.sta.run_viterbi_on_landscape,
        ui.sta.run_rma_on_landscape,
        ui.sta.run_rfa_on_landscape,
        # simulator
        ui.simulator.create_empty_image,
        ui.simulator.generate_molecules,
    ]:
        get_button(meth).changed.emit()
        gui = get_function_gui(meth)
        _imsave(gui.native, meth.__name__)
        gui.close()

    ### Bigger widgets ###
    # Runner
    ui._runner.show()
    _imsave(ui._runner.native, "run_workflow_dialog")
    # Spline control
    _imsave(ui.SplineControl.native, "spline_control")
    # Local props
    _imsave(ui.LocalProperties.native, "local_props_gui")
    # Clipper
    ui.SplinesMenu.open_spline_clipper()
    _imsave(ui.spline_clipper.native, "spline_clipper")
    # Spectra inspector
    ui.AnalysisMenu.open_spectra_inspector()
    _imsave(ui.spectra_inspector.native, "spectra_inspector")
    # Spline 3D interactor
    ui.SplinesMenu.open_spline_3d_interactor()
    _imsave(ui.spline_3d_interactor.native, "spline_3d_interactor")

    # Image processor
    ui.image_processor.show()
    _imsave(ui.image_processor.native, "image_processor")

    # batch analyzer
    _batch_constructor(ui)

    # For the figures in "Learning CFT"
    length = 60.0
    ui.simulator.create_image_with_straight_line(
        length=length,
        size=(40.0, length, 40.0),
        scale=1.0,
        yxrotation=20.0,
    )
    ui.simulator.generate_molecules(
        spline=0, spacing=4.1, twist=-0.3, start=3, npf=14, radius=11.0
    )
    ui.parent_viewer.reset_view()
    ui.parent_viewer.screenshot(_image_path("learning_cft-line"))
    mole_layer = ui.mole_layers[-1]  # the just added molecules layer
    ui.simulator.simulate_tomogram_and_open(
        components=[(mole_layer, PATH_TEMP)],
        noise_sd_relative=3.0,
        tilt_range=(-60.0, 60.0),
        n_tilt=21,
        interpolation=1,
    )
    ui.mole_layers[0].visible = False
    ui.parent_viewer.screenshot(_image_path("learning_cft-tomogram"))
    pw = ui.spline_slicer.get_cylindric_power_spectrum(spline=0, pos=length / 2)
    fig, axes = plt.subplots()
    axes.imshow(pw, cmap="gray")
    axes.set_axis_off()
    fig.tight_layout()
    fig.savefig(_image_path("learning_cft-cft"), dpi=300)
    plt.close(fig)

    # to avoid OpenGL rendering error
    for _ in range(10):
        QtW.QApplication.processEvents()
    gc.collect()


if __name__ == "__main__":
    warnings.simplefilter("ignore", DeprecationWarning)
    ui = start(run=False)
    try:
        main(ui)
    finally:
        try:
            ui.parent_viewer.close()
        except (AttributeError, RuntimeError):
            pass
