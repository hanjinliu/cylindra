from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Annotated, Any, Literal, Sequence

import impy as ip
import macrokit as mk
import numpy as np
import polars as pl
from acryo import Molecules
from acryo.ctf import CTFModel
from acryo.loader import LoaderBase
from magicclass import (
    MagicTemplate,
    bind_key,
    box,
    confirm,
    do_not_record,
    field,
    get_function_gui,
    magicclass,
    nogui,
    set_design,
)
from magicclass.command_palette import register_actions_to_napari
from magicclass.ext.dask import dask_thread_worker
from magicclass.ext.pyqtgraph import QtImageCanvas
from magicclass.logging import getLogger
from magicclass.types import Colormap as ColormapType
from magicclass.types import Optional, Path
from magicclass.undo import undo_callback
from magicclass.utils import thread_worker
from magicclass.widgets import ToggleButtons
from napari.layers import Labels, Layer
from napari.utils.colormaps import label_colormap
from napari.utils.notifications import show_info as _napari_show_info

from cylindra import _config, _shared_doc, cylfilters, cylmeasure, utils, widget_utils
from cylindra._cylindra_ext import labels_to_segments
from cylindra._napari import InteractionVector, LandscapeSurface, MoleculesLayer
from cylindra.components import CylSpline, CylTomogram, SplineConfig
from cylindra.components.interaction import InterMoleculeNet, align_molecules_to_spline
from cylindra.components.landscape import Landscape
from cylindra.const import (
    POLARS_INTEGER_DTYPES,
    PREVIEW_LAYER_NAME,
    FileFilter,
    ImageFilter,
    Ori,
    SplineColor,
    nm,
)
from cylindra.const import MoleculesHeader as Mole
from cylindra.const import PropertyNames as H
from cylindra.plugin.core import load_plugin
from cylindra.project import CylindraProject, extract
from cylindra.types import binsize_choices, get_available_binsize
from cylindra.widget_utils import (
    ClusteringExprStr,
    PolarsExprStr,
    PolarsExprStrOrScalar,
    ValueExprStr,
    add_molecules,
    capitalize,
    change_viewer_focus,
    timer,
)
from cylindra.widgets import _progress_desc as _pdesc
from cylindra.widgets import subwidgets as _sw
from cylindra.widgets._accessors import MoleculesLayerAccessor
from cylindra.widgets._annotated import (
    BinSizeType,
    MoleculesLayersType,
    MoleculesLayerType,
    PlusOrMinusOrNoneType,
    PlusOrMinusType,
    SplinesType,
    SplineType,
    assert_layer,
    assert_list_of_layers,
)
from cylindra.widgets._callbacks import (
    on_ctf_finished,
)
from cylindra.widgets._main_utils import (
    AutoSaver,
    SplineTracker,
    degrees_to_rotator,
    fast_percentile,
    normalize_offsets,
    normalize_radius,
    rescale_molecules,
)
from cylindra.widgets._reserved_layers import ReservedLayers
from cylindra.widgets._widget_ext import (
    CheckBoxes,
    IndexEdit,
    JsonValueEdit,
    KernelEdit,
    OffsetEdit,
    ProtofilamentEdit,
    SingleRotationEdit,
)
from cylindra.widgets.events import MainWidgetEvents
from cylindra.widgets.sta import SubtomogramAveraging

if TYPE_CHECKING:
    import napari
    from napari.utils.events import Event
    from numpy.typing import NDArray

    from cylindra.components._base import BaseComponent
    from cylindra.plugin import CylindraPluginFunction
    from cylindra.widgets.batch import CylindraBatchWidget

DEFAULT_COLORMAP = {
    0.00: "#0B0000",  # black
    0.30: "#872D9D",  # purple
    0.68: "#FF0000",  # red
    1.00: "#FFFF00",  # yellow
}
_Logger = getLogger("cylindra")  # The GUI logger

# annotated types
_OffsetType = Annotated[
    tuple[nm, float] | Literal["by_phase"] | None, {"widget_type": OffsetEdit}
]

_CorrectMirrorImage = Annotated[
    bool, {"text": "Correct the mirror image by the missing wedge"}
]
_Interval = Annotated[
    Optional[nm],
    {
        "text": "Use existing anchors",
        "options": {"min": 1.0, "step": 0.5, "value": 50.0},
    },
]

_TranslateType = Annotated[
    tuple[nm, nm, nm],
    {
        "options": {"min": -1000, "max": 1000, "step": 0.1},
        "label": "translation Z, Y, X (nm)",
    },
]


def _validate_colormap(self, val):
    if isinstance(val, dict):
        val = {round(k, 3): utils.str_color(v) for k, v in val.items()}
    return val


_CmapType = Annotated[ColormapType, {"validator": _validate_colormap}]


def _get_interaction_vectors(self: "CylindraMainWidget", w=None) -> list[str]:
    return [
        layer.name
        for layer in self.parent_viewer.layers
        if isinstance(layer, InteractionVector)
    ]


def _validate_interaction_vectors(self: "SubtomogramAveraging", layer) -> str:
    if isinstance(layer, InteractionVector):
        return layer.name
    elif isinstance(layer, str):
        if layer not in self.parent_viewer.layers:
            raise ValueError(f"{layer!r} does not exist in the viewer.")
        return layer
    else:
        raise TypeError(f"{layer!r} is not a valid landscape.")


def assert_interaction_vectors(
    layer: Layer | str, viewer: "napari.Viewer"
) -> InteractionVector:
    if isinstance(layer, str):
        return viewer.layers[layer]
    if not isinstance(layer, InteractionVector):
        raise TypeError(f"{layer!r} is not an interaction vector.")
    return layer


_InteractionNetType = Annotated[
    InteractionVector,
    {
        "choices": _get_interaction_vectors,
        "validator": _validate_interaction_vectors,
    },
]

_OPEN_IMAGE_PREFIXES = (
    "ui.open_image(",
    "ui.open_image_with_reference(",
    "ui.open_tilt_series(",
    "ui.open_tilt_series_with_reference(",
)

# stylesheet
_WIDGETS_PATH = Path(__file__).parent
_STYLE = (
    _WIDGETS_PATH.joinpath("style.qss")
    .read_text()
    .replace("%QSS_PATH%", _WIDGETS_PATH.as_posix())
)
_NSPLINES = (
    "len(self.splines) if splines is None or isinstance(splines, str) else len(splines)"
)


def _choice_getter(method_name: str, dtype_kind: str = "", nullable: bool = False):
    """Make a choice getter function from molecules feature using the first widget."""

    def _get_choice(self: "CylindraMainWidget", w=None) -> list[str]:
        # don't use get_function_gui. It causes RecursionError.
        gui = self[method_name].mgui
        if gui is None or gui[0].value is None:
            return [""] if nullable else []
        features = gui[0].value.features
        if dtype_kind == "":
            choices = features.columns
        else:
            choices = [
                c for c in features.columns if features[c].dtype.kind in dtype_kind
            ]
        if nullable:
            choices = [""] + choices
        return choices

    _get_choice.__qualname__ = "CylindraMainWidget._get_choice"
    return _get_choice


def _spline_choice_getter(method_name: str):
    def _get_spline_choice(self: "CylindraMainWidget", w=None) -> list[tuple[str, int]]:
        gui = self[method_name].mgui
        if gui is None or not isinstance(i := gui[0].value, int):
            return []
        spl = self.splines[i]
        return [(str(seg), k) for k, seg in enumerate(spl.segments)]

    _get_spline_choice.__qualname__ = "CylindraMainWidget._get_spline_choice"
    return _get_spline_choice


############################################################################################
#   The Main Widget of cylindra
############################################################################################


@magicclass(
    widget_type="scrollable",
    stylesheet=_STYLE,
    name="cylindra",
    use_native_menubar=False,
)
@_shared_doc.update_cls
class CylindraMainWidget(MagicTemplate):
    # Main GUI class.

    # Widget for manual spline fitting
    spline_fitter = field(_sw.SplineFitter, name="_Spline fitter")
    # Widget for manual spline clipping
    spline_clipper = field(_sw.SplineClipper, name="_Spline clipper")
    # Widget for sweeping along splines
    spline_slicer = field(_sw.SplineSlicer, name="_Spline slicer")
    # Widget for manual picking along splines
    manual_picker = field(_sw.ManualPicker, name="_Manual picker")
    # Widget for pre-filtering/pre-processing
    image_processor = field(_sw.ImageProcessor, name="_Image Processor")
    # Widget for tomogram simulator
    simulator = field(_sw.Simulator, name="_Simulator")
    # Widget for spline config
    config_edit = field(_sw.ConfigEdit, name="_Config editor")
    # Widget for editing workflows
    workflow_edit = field(_sw.WorkflowEdit, name="_Workflow editor")
    # Widget for spline 3D interaction
    spline_3d_interactor = field(_sw.Spline3DInteractor, name="_Spline 3D Interactor")
    # Widget for measuring FFT parameters from a 2D power spectra
    spectra_inspector = field(_sw.SpectraInspector, name="_SpectraInspector")
    # Widget for subtomogram analysis
    sta = field(SubtomogramAveraging, name="_STA widget")

    mole_layers = MoleculesLayerAccessor()

    @property
    def batch(self) -> "CylindraBatchWidget":
        """Return the batch analyzer."""
        return self.AnalysisMenu.open_project_batch_analyzer(show=False)

    # Menu bar
    FileMenu = field(_sw.FileMenu, name="File")
    ImageMenu = field(_sw.ImageMenu, name="Image")
    SplinesMenu = field(_sw.SplinesMenu, name="Splines")
    MoleculesMenu = field(_sw.MoleculesMenu, name="Molecules")
    AnalysisMenu = field(_sw.AnalysisMenu, name="Analysis")
    PluginsMenu = field(_sw.PluginsMenu, name="Plugins")
    OthersMenu = field(_sw.OthersMenu, name="Others")

    # Toolbar
    Toolbar = field(_sw.CylindraToolbar)

    # Child widgets
    GeneralInfo = field(_sw.GeneralInfo)
    # Widget for controling splines
    SplineControl = field(_sw.SplineControl)
    # Widget for summary of local properties
    LocalProperties = box.collapsible(field(_sw.LocalPropertiesWidget), text="Local Properties")  # fmt: skip
    # Widget for summary of glocal properties
    GlobalProperties = field(_sw.GlobalPropertiesWidget, name="Global Properties")  # fmt: skip
    # Widget for 2D overview of splines
    Overview = field(QtImageCanvas).with_options(tooltip="Overview of splines")  # fmt: skip

    ### methods ###

    def __init__(self):
        self._tomogram = CylTomogram.dummy(binsize=[1])
        self._reserved_layers = ReservedLayers()
        self._macro_offset: int = 1
        self._macro_image_load_offset: int = 1
        self._plugins_called: list[CylindraPluginFunction] = []
        self._need_save: bool = False
        self._batch: CylindraBatchWidget | None = None
        self._project_dir: Path | None = None
        self._current_binsize: int | float = 1
        self._project_metadata = dict[str, Any]()
        self._events = MainWidgetEvents()
        self.objectName()  # load napari types

    def __post_init__(self):
        self.min_width = 400
        self.LocalProperties.collapsed = False
        self.GlobalProperties.collapsed = False
        self.Overview.min_height = 300

        self.LocalProperties._props_changed.connect(
            lambda: self._update_local_properties_in_widget(replot=True)
        )
        self.LocalProperties._pos_line_moved.connect(
            self.SplineControl._move_to_nearest_anchor
        )

        # load all the workflows
        cfg = _config.get_config()
        for file in cfg.list_workflow_paths():
            try:
                self.workflow_edit.append_workflow(file)
            except Exception as e:
                _Logger.exception(f"Failed to load workflow {file.stem}: {e}")

        self.LocalProperties._set_properties_to_plot(cfg.default_localprops_to_plot)

        # setup auto saver
        self._auto_saver = AutoSaver(self, sec=cfg.autosave_interval)

        @self.macro.on_appended.append
        def _on_appended(expr: mk.Expr):
            self._need_save = not str(expr).startswith(_OPEN_IMAGE_PREFIXES)
            self._auto_saver.save()

        @self.macro.on_popped.append
        def _on_popped(*_):
            self._need_save = len(self.macro) >= self._macro_offset and not str(
                self.macro[-1]
            ).startswith(_OPEN_IMAGE_PREFIXES)
            self._auto_saver.save()

        self.default_config = SplineConfig.from_file(cfg.default_spline_config_path)
        self.config_edit.config_new.set_config(
            self.config_edit.config_current.get_config()
        )
        self.events.tomogram_initialized.connect(
            self.manual_picker.refresh_widget_state
        )

        # load plugins
        load_plugin(self)

        # register methods to napari command palette
        register_actions_to_napari(
            self,
            title=_sw.menus._command_palette_title_fmt,
            filter=_sw.menus._command_palette_filter,
            prefix="cylindra",
        )

    def _apply_app_config(self, viewer: "napari.Viewer | None" = None):
        cfg = _config.get_config()
        viewer = viewer or self.parent_viewer

        # dask worker number
        if cfg.default_dask_n_workers is not None:
            if cfg.default_dask_n_workers <= 0:
                _Logger.warning("Invalid dask worker number. Set to default.")
            else:
                self.OthersMenu.configure_dask(cfg.default_dask_n_workers)

        match cfg.camera_orientation_style:
            case "napari":
                viewer.scene.camera.orientation2d = ("down", "right")
            case "3dmod":
                viewer.scene.camera.orientation2d = ("up", "right")

        self._reserved_layers.set_light_background(cfg.use_light_background_colormap)

    @property
    def events(self) -> MainWidgetEvents:
        """The event signals for the main widget."""
        return self._events

    @property
    def tomogram(self) -> CylTomogram:
        """The current tomogram instance."""
        return self._tomogram

    @property
    def splines(self):
        """The spline list."""
        return self.tomogram.splines

    @property
    def logger(self):
        """The GUI logger instance."""
        return _Logger

    @property
    def default_config(self) -> SplineConfig:
        """Default spline configuration."""
        return self.config_edit.config_current.get_config()

    @default_config.setter
    def default_config(self, cfg: SplineConfig | dict[str, Any]):
        if not isinstance(cfg, SplineConfig):
            cfg = SplineConfig.from_dict(cfg, unknown="error")
        self.config_edit.config_current.set_config(cfg)

    @property
    def sub_viewer(self) -> "napari.Viewer":
        """The sub-viewer for subtomogram averages."""
        return self.sta.sub_viewer

    @property
    def project_dir(self) -> Path | None:
        """The project directory."""
        return self._project_dir

    @property
    def project_metadata(self) -> dict[str, Any]:
        """The project metadata."""
        return self._project_metadata

    def _init_macro_state(self):
        self._macro_offset = len(self.macro)
        self._plugins_called.clear()

    def _get_splines(self, widget=None) -> list[tuple[str, int]]:
        """Get list of spline objects for categorical widgets."""
        tomo = self.tomogram
        return [(f"({i}) {spl}", i) for i, spl in enumerate(tomo.splines)]

    def _get_spline_coordinates(self, coords=None) -> np.ndarray:
        """Get coordinates of the manually picked spline."""
        if coords is None:
            coords = self._reserved_layers.work.data
        out = np.round(coords, 3)
        if out.ndim != 2 or out.shape[1] != 3 or out.dtype.kind not in "iuf":
            raise ValueError("Input coordinates must be a (N, 3) numeric array.")
        return out

    def _get_available_binsize(self, w=None) -> list[tuple[str, int]]:
        return get_available_binsize(w)

    def _get_displayable_binsize(self, w=None) -> list[tuple[str, int | float]]:
        """Bin sizes of the images that can be shown in the viewer."""
        tomo = self.tomogram
        binsizes = {b for b, _ in tomo.multiscaled}
        if (ts := tomo.tilt_series) is not None and ts.reference is not None:
            binsizes.add(ts.reference_binsize)
        return binsize_choices(tomo.scale, binsizes)

    def _get_default_config(self, config):
        if config is None:
            config = self.default_config.asdict()
        elif isinstance(config, dict):
            config = self.default_config.updated(**config).asdict()
        elif isinstance(config, SplineConfig):
            config = config.asdict()
        else:
            raise TypeError(f"Invalid config type: {type(config)}")
        config.pop("note", None)  # this is not needed for recording
        return config

    def _norm_splines(self, splines: list[int] | Literal["all"]) -> list[int]:
        if isinstance(splines, str):
            indices = list(range(self.splines.count()))
            if splines == "all":
                return indices
            else:
                expr = widget_utils.norm_polars_expr(splines)
                df_glob = self.splines.collect_globalprops(indices)
                cname = ".index"
                return (
                    df_glob.with_columns(pl.Series(cname, indices))
                    .filter(expr)[cname]
                    .to_list()
                )
        return splines

    def _get_register_path_err_max(self, *_) -> float:
        return self.Toolbar.Adjust.err_max

    @set_design(icon="iconoir:curve-array", location=Toolbar)
    @bind_key("F1")
    def register_path(
        self,
        coords: Annotated[np.ndarray, {"validator": _get_spline_coordinates}] = None,
        config: Annotated[dict[str, Any] | SplineConfig, {"validator": _get_default_config}] = None,
        err_max: Annotated[nm, {"bind": _get_register_path_err_max}] = 0.5,
    ):  # fmt: skip
        """Register points as a spline path."""
        if coords is None or coords.size == 0:
            raise ValueError("No points are given.")

        tomo = self.tomogram
        tomo.add_spline(coords, config=config, err_max=err_max)
        self._add_spline_instance(tomo.splines[-1])
        return undo_callback(self.delete_spline).with_args(-1)

    def _add_spline_instance(self, spl: "CylSpline"):
        # draw path
        tomo = self.tomogram
        self._add_spline_to_images(spl, len(tomo.splines) - 1)
        self._reserved_layers.work.data = []
        self._reserved_layers.prof.selected_data = set()
        self.reset_choices()
        self.SplineControl.num = len(tomo.splines) - 1

    _runner = field(_sw.Runner)
    _image_loader = _sw.ImageLoader
    _ts_loader = _sw.TiltSeriesLoader

    def _confirm_delete(self):
        if self._reserved_layers.work.data.size > 0:
            return False
        i = self.SplineControl.num
        if i is None:
            # If user is writing the first spline, there's no spline registered.
            return False
        spl = self.tomogram.splines[i]
        return len(spl.props.loc) > 0 or len(spl.props.glob) > 0

    @set_design(icon="solar:eraser-bold", location=Toolbar)
    @confirm(text="Spline has properties. Are you sure to delete it?", condition=_confirm_delete)  # fmt: skip
    @do_not_record(recursive=False)
    def clear_current(self):
        """Clear current selection."""
        if self._reserved_layers.work.data.size > 0:
            self._reserved_layers.work.data = []
        else:
            self.delete_spline(self.SplineControl.num)

    @set_design(icon="material-symbols:bomb", location=Toolbar)
    @confirm(text="Are you sure to clear all?\nYou cannot undo this.")
    @do_not_record
    def clear_all(self):
        """Clear all the splines and results."""
        self.macro.clear_undo_stack()
        self.Overview.layers.clear()
        self.tomogram.splines.clear()
        self._init_widget_state()
        self._init_layers()
        del self.macro[self._macro_image_load_offset + 1 :]
        self._need_save = False
        self.reset_choices()
        self.events.cleared.emit()

    def _format_macro(self, macro: "mk.Macro | None" = None):
        if macro is None:
            macro = self.macro
        v = mk.Expr("getattr", [mk.symbol(self), "parent_viewer"])
        return macro.format([(mk.symbol(self.parent_viewer), v)])

    @do_not_record(recursive=False)
    @nogui
    def run_workflow(self, filename: str, *args, **kwargs):
        """Run a user-defined workflow.

        This method will run a .py file that was defined by the user from
        `Workflow > Define workflow`. *args and **kwargs follow the signature of the
        main function of the workflow.
        """
        main = _config.get_main_function(filename)
        out = main(self, *args, **kwargs)
        return out

    @set_design(text="Open", location=_image_loader)
    @dask_thread_worker.with_progress(desc="Reading image")
    @confirm(text="You may have unsaved data. Open a new tomogram?", condition="self._need_save")  # fmt: skip
    def open_image(
        self,
        path: Annotated[str | Path, {"bind": _image_loader.path}],
        scale: Annotated[nm, {"bind": _image_loader.scale.scale_value}] = None,
        tilt_range: Annotated[Any, {"bind": _image_loader.tilt_model}] = None,
        bin_size: Annotated[int | Sequence[int], {"bind": _image_loader.bin_size}] = [1],
        filter: Annotated[ImageFilter | None, {"bind": _image_loader.filter}] = ImageFilter.Lowpass,
        invert: Annotated[bool, {"bind": _image_loader.invert}] = False,
        eager: Annotated[bool, {"bind": _image_loader.eager}] = False,
        cache_image: Annotated[bool, {"bind": _image_loader.cache_image}] = False,
    ):  # fmt: skip
        """Load an image file and process it before sending it to the viewer.

        Parameters
        ----------
        path : Path
            Path to the tomogram. Must be 3-D image.
        scale : float, default 1.0
            Pixel size in nm/pixel unit.
        tilt_range : tuple of float, default None
            Range of tilt angles in degrees.
        bin_size : int or list of int, default [1]
            Initial bin size of image. Binned image will be used for visualization in
            the viewer. You can use both binned and non-binned image for analysis.
        {filter}
        invert : bool, default False
            If true, invert the intensity of the image.
        eager : bool, default False
            If true, the image will be loaded immediately. Otherwise, it will be loaded
            lazily.
        cache_image : bool, default False
            If true, the image will first be copied to the cache directory before
            loading.
        """
        tomo = widget_utils.prep_tomogram(
            path, scale, bin_size, tilt_range, eager, cache_image
        )
        self._init_macro_state()
        self._project_dir = None
        return self._send_tomogram_to_viewer.with_args(tomo, filter, invert=invert)

    @set_design(text="Open with reference", location=_image_loader)
    @thread_worker.with_progress(desc="Reading image")
    def open_image_with_reference(
        self,
        path: Annotated[str | Path, {"bind": _image_loader.path}],
        reference_path: Annotated[str | Path, {"bind": _image_loader.reference_path}],
        scale: Annotated[nm, {"bind": _image_loader.scale.scale_value}] = None,
        tilt_range: Annotated[Any, {"bind": _image_loader.tilt_model}] = None,
        bin_size: Annotated[int | Sequence[int], {"bind": _image_loader.bin_size}] = [1],
        filter: Annotated[ImageFilter | None, {"bind": _image_loader.filter}] = ImageFilter.Lowpass,
        invert: Annotated[bool, {"bind": _image_loader.invert}] = False,
        invert_reference: Annotated[bool, {"bind": _image_loader.invert_reference}] = False,
        fix_reference_scale: Annotated[bool, {"bind": _image_loader.fix_reference_scale}] = True,
        cache_image: Annotated[bool, {"bind": _image_loader.cache_image}] = False,
    ):  # fmt: skip
        """Load a raw image file and a user-supplied reference image file.

        Parameters
        ----------
        path : Path
            Path to the tomogram. Must be 3-D image.
        reference_path : Path
            Path to the reference image. Must be a 3-D image.
        scale : float, default 1.0
            Pixel size in nm/pixel unit.
        tilt_range : tuple of float, default None
            Range of tilt angles in degrees.
        bin_size : int or list of int, default [1]
            Initial bin size of image. Binned image will be used for visualization in
            the viewer. You can use both binned and non-binned image for analysis.
        {filter}
        invert : bool, default False
            If true, invert the intensity of the raw image.
        invert_reference : bool, default False
            If true, invert the intensity of the reference image.
        fix_reference_scale : bool, default True
            Fix the pixel size of the reference image if the scale of the raw tomogram
            was overridden.
        cache_image : bool, default False
            If true, the image will first be copied to the cache directory before
            loading.
        """
        tomo = widget_utils.prep_tomogram(
            path, scale, bin_size, tilt_range, cache_image=cache_image, compute=False
        )
        self._init_macro_state()
        cb = self._send_tomogram_to_viewer.with_args(tomo, filt=None, invert=invert)
        yield cb
        cb.await_call()
        img_ref = ip.imread(reference_path)
        if fix_reference_scale:
            img_ref = widget_utils.fix_reference_scale(img_ref, tomo)
        cb = thread_worker.callback(self._update_reference_image).with_args(img_ref)
        yield cb
        cb.await_call()
        self._project_dir = None
        self._reserved_layers.ref_inverted = False  # initialize

        @thread_worker.callback
        def _on_return():
            if filter is not None:
                self.filter_reference_image(filter)
            if invert_reference:
                self._invert_image_callback(reference_only=True)()

        return _on_return

    @set_design(text="Open tilt series", location=_ts_loader)
    @thread_worker.with_progress(desc="Preparing reference tomogram")
    @confirm(text="You may have unsaved data. Open a new tilt series?", condition="self._need_save")  # fmt: skip
    def open_tilt_series(
        self,
        path: Annotated[Path, {"bind": _ts_loader.path}],
        scale: Annotated[nm, {"bind": _ts_loader.scale.scale_value}] = None,
        reference_scale: Annotated[nm, {"bind": _ts_loader.reference_scale}] = 2.0,
        tomo_hand: Annotated[Literal[-1, 1], {"bind": _ts_loader.tomo_hand}] = -1,
        tomo_height: Annotated[nm, {"bind": _ts_loader.tomo_height}] = 300.0,
        ctf: Annotated[bool, {"bind": _ts_loader.ctf}] = True,
        bin_size: Annotated[list[int], {"bind": _ts_loader.bin_size}] = [2, 4],
        filter: Annotated[ImageFilter | None, {"bind": _ts_loader.filter}] = None,
        save_coarse_tomogram: Annotated[bool, {"bind": _ts_loader.save_reference}] = False,
        halves: Annotated[Literal["odd_even", "checkerboard"] | None, {"bind": _ts_loader.halves}] = None,
        dose_per_tilt: Annotated[float, {"bind": _ts_loader.dose_per_tilt}] = None,
    ):  # fmt: skip
        """Open a tilt series and reconstruct its coarse tomogram.

        The bin-1 tomogram is not reconstructed as a whole. Subtomograms are directly
        reconstructed from the tilt series, and the image regions needed for analysis
        are reconstructed on demand. The coarse tomogram is reconstructed from the tilt
        series only for visualization, and shown with inverted intensity. Tilt images
        are preprocessed for each bin size when it is first needed, and cached until
        another tomogram or tilt series is opened.

        Parameters
        ----------
        path : Path
            Path to the tilt series. A JSON file of `acryo.projection.TiltSeries`, an
            IMOD directive file (.edf) or a STAR file of RELION 5 tilt series.
        scale : float, optional
            Pixel size of the tilt images in nm. Required for IMOD, which does not store
            the pixel size.
        reference_scale : nm, default 2.0
            Pixel size of the coarse tomogram in nm. It does not need to be an integer
            multiple of the pixel size of the tilt series.
        tomo_hand : Literal[-1, 1], default -1
            Handedness of the tomogram.
        tomo_height : nm, default 300.0
            Height (thickness along z) of the tomogram in nm. The bin-1 tomogram covers
            the tilt images in the (y, x) plane, and its center is the origin of the
            tomogram space of the tilt series.
        ctf : bool, default True
            Whether to perform CTF correction.
        bin_size : list of int, default [2, 4]
            Bin sizes available for analysis.
        {filter}
        save_coarse_tomogram : bool, default False
            If true, the coarse tomogram is saved next to the tilt series file, together
            with the default settings (".cylindra-defaults.toml") to open it later. Note
            that you can also save the coarse tomogram when saving the project.
        halves : str, optional
            If given ("odd_even"), split the tilt series into halves by this method to
            use the methods that need half tomograms, such as `detect_defects`. See
            `CylTomogram.with_halves` for details ("checkerboard" is not supported yet).
        dose_per_tilt : float, optional
            Electron dose per tilt image in e⁻/Å², used to weight the tilt images. By
            default, the dose recorded in the file is used, if any. Tilt images are not
            weighted if 0. Set 0 if the tilt images are already dose-weighted.
        """
        from cylindra.components.tomogram import _tilt_series as _ts

        _ts.check_halves_method(halves)  # before the reconstruction
        path = Path(path)
        ref = _ts.prep_reference_tomogram(
            path, scale, reference_scale, tomo_hand, tomo_height,
            save_coarse_tomogram=save_coarse_tomogram, ctf=ctf,
        )  # fmt: skip

        yield thread_worker.description("Reading tilt series")
        # The bin-1 tomogram is of the given height, which is not limited by the bin
        # size of the coarse tomogram.
        shape = _ts.default_tomogram_shape(
            _ts.read_tilt_series(path, scale, ctf=False), tomo_height
        )
        tomo = CylTomogram.from_tilt_series(
            path, ref, scale=scale, tomo_hand=tomo_hand, binsize=bin_size, shape=shape,
            ctf=ctf, dose_per_tilt=dose_per_tilt,
        )  # fmt: skip
        if halves is not None:
            tomo.with_halves(halves)
        if save_coarse_tomogram:
            # prepare cylindra-default
            dose_line = (
                f"dose_per_tilt = {dose_per_tilt}\n"
                if dose_per_tilt is not None
                else ""
            )
            path.with_name(".cylindra-defaults.toml").write_text(
                f"scale = {tomo.scale:.4f}\n"
                'image_reference = "{}_rec_bin*.mrc"\n'
                "invert_reference = true\n"
                "\n"
                "[tilt_series]\n"
                f"tomo_hand = {tomo_hand}\n"
                f"tomo_height = {tomo_height}\n"
                f"reference_scale = {reference_scale}\n"
                f"{dose_line}"
            )
        self._init_macro_state()
        cb = self._send_tomogram_to_viewer.with_args(tomo, filter)
        yield cb
        cb.await_call()
        self._project_dir = None
        self._reserved_layers.ref_inverted = False  # initialize

        @thread_worker.callback
        def _on_return():
            self._invert_image_callback(reference_only=True)()

        return _on_return

    @set_design(text="Open tilt series with reference", location=_ts_loader)
    @thread_worker.with_progress(desc="Reading tilt series")
    @confirm(text="You may have unsaved data. Open a new tilt series?", condition="self._need_save")  # fmt: skip
    def open_tilt_series_with_reference(
        self,
        path: Annotated[Path, {"bind": _ts_loader.path}],
        scale: Annotated[nm, {"bind": _ts_loader.scale.scale_value}],
        reference_path: Annotated[Path, {"bind": _ts_loader.reference_path}],
        tomo_hand: Annotated[Literal[-1, 1], {"bind": _ts_loader.tomo_hand}] = -1,
        ctf: Annotated[bool, {"bind": _ts_loader.ctf}] = True,
        bin_size: Annotated[list[int], {"bind": _ts_loader.bin_size}] = [2, 4],
        filter: Annotated[ImageFilter | None, {"bind": _ts_loader.filter}] = None,
        invert_reference: Annotated[bool, {"bind": _ts_loader.invert_reference}] = True,
        halves: Annotated[Literal["odd_even", "checkerboard"] | None, {"bind": _ts_loader.halves}] = None,
        dose_per_tilt: Annotated[float | None, {"bind": _ts_loader.dose_per_tilt}] = None,
    ):  # fmt: skip
        """Open a tilt series with its coarse tomogram.

        Tomogram is not reconstructed as a whole. Subtomograms are directly
        reconstructed from the tilt series, and the image regions needed for analysis
        are reconstructed on demand. The reference tomogram is only used for
        visualization. Tilt images are preprocessed for each bin size when it is first
        needed, and cached until another tomogram or tilt series is opened.

        Parameters
        ----------
        path : Path
            Path to the tilt series json file.
        reference_path : Path
            Path to the coarse (binned) tomogram reconstructed from the tilt series,
            such as the one created by `BackProjectionLoader.reconstruct_tomogram`.
            Its bin size, which can be non-integer, is inferred from the pixel sizes.
        scale : nm, required
            Scale of the tilt series in nm/pixel.
        tomo_hand : Literal[-1, 1], default -1
            Handedness of the tomogram.
        ctf : bool, default True
            Whether to perform CTF correction.
        bin_size : list of int, default [2, 4]
            Bin sizes available for analysis.
        {filter}
        invert_reference : bool, default True
            If true, invert the intensity of the reference tomogram. Images
            reconstructed from the tilt series are always dark-background, so check this
            if the reference tomogram is light-background.
        halves : str, optional
            If given ("odd_even"), split the tilt series into halves by this method to
            use the methods that need half tomograms, such as `detect_defects`. See
            `CylTomogram.with_halves` for details ("checkerboard" is not supported yet).
        dose_per_tilt : float, optional
            Electron dose per tilt image in e⁻/Å², used to weight the tilt images. By
            default, the dose recorded in the file is used, if any. Tilt images are not
            weighted if 0. Set 0 if the tilt images are already dose-weighted.
        """
        from cylindra.components.tomogram import _tilt_series as _ts

        _ts.check_halves_method(halves)
        tomo = CylTomogram.from_tilt_series(
            path,
            ip.imread(reference_path),
            scale=scale,
            tomo_hand=tomo_hand,
            binsize=bin_size,
            ctf=ctf,
            dose_per_tilt=dose_per_tilt,
        )
        if halves is not None:
            tomo.with_halves(halves)
        self._init_macro_state()
        cb = self._send_tomogram_to_viewer.with_args(tomo, filter)
        yield cb
        cb.await_call()
        self._project_dir = None
        self._reserved_layers.ref_inverted = False  # initialize

        @thread_worker.callback
        def _on_return():
            if invert_reference:
                self._invert_image_callback(reference_only=True)()

        return _on_return

    @open_image.started.connect
    @open_image_with_reference.started.connect
    @open_tilt_series.started.connect
    @open_tilt_series_with_reference.started.connect
    def _open_image_on_start(self):
        self._image_loader.close()
        self._ts_loader.close()

    @set_design(text=capitalize, location=_sw.FileMenu)
    @thread_worker.with_progress(desc="Reading project", total=0)
    @confirm(text="You may have unsaved data. Open a new project?", condition="self._need_save")  # fmt: skip
    @do_not_record
    @bind_key("Ctrl+K, Ctrl+P")
    def load_project(
        self,
        path: Path.Read[FileFilter.PROJECT],
        filter: Annotated[ImageFilter | None, {"widget_type": ToggleButtons}] = ImageFilter.Lowpass,
        read_image: Annotated[bool, {"label": "read image data"}] = True,
        read_reference: Annotated[bool, {"label": "read reference image"}] = True,
        update_config: bool = False,
    ):  # fmt: skip
        """Load a project file (project.json, tar file or zip file).

        Parameters
        ----------
        path : path-like or CylindraProject
            Path to the project file, or the project directory that contains a project
            file, or a CylindraProject object.
        {filter}
        read_image : bool, default True
            Whether to read image data from the project directory. If false, image data
            will be memory-mapped and will not be shown in the viewer, or the reference
            image will be shown instead if `read_reference` is true. Unchecking this is
            useful to decrease loading time.
        read_reference : bool, default True
            Whether to read the reference image instead of calculating it from the
            loaded image data, if available.
        update_config : bool, default False
            Whether to update the default spline configuration with the one described
            in the project.
        """
        if isinstance(path, CylindraProject):
            project = path
            project_path = project.project_path
        else:
            project = CylindraProject.from_file(path)
            project_path = project.project_path
        _Logger.print_html(
            f"<code>ui.load_project('{Path(project_path).as_posix()}', "
            f"filter={str(filter)!r}, {read_image=}, {read_reference=}, "
            f"{update_config=})</code>"
        )
        yield from project._to_gui(
            self,
            filter=filter,
            read_image=read_image,
            read_reference=read_reference,
            update_config=update_config,
        )
        if project_path is not None:
            self._project_dir = project_path

        @thread_worker.callback
        def _on_loaded():
            self.events.project_loaded.emit()
            _Logger.print(f"Project loaded: {project_path.as_posix()}")

        yield _on_loaded

    @set_design(text=capitalize, location=_sw.FileMenu)
    @do_not_record
    @bind_key("Ctrl+K, Ctrl+S")
    def save_project(
        self,
        path: Path.Save,
        molecules_ext: Annotated[Literal[".csv", ".parquet"], {"widget_type": ToggleButtons}] = ".csv",
        save_landscape: Annotated[bool, {"label": "Save landscape layers"}] = False,
        save_coarse_tomogram: bool = True,
    ):  # fmt: skip
        """Save current project state and the results in a directory.

        The output project.json file contains paths of images and results, parameters of
        splines, scales and version. Local and global properties will be exported as csv
        files. Molecule coordinates and features will be exported as the `molecules_ext`
        format. If results are saved at the default directory, they will be
        written as relative paths in the project json file so that moving root
        directory does not affect the loading behavior.

        Parameters
        ----------
        path : Path
            Path to the project.
        molecules_ext : str, default ".csv"
            Extension of the molecule file. Can be ".csv" or ".parquet".
        save_landscape : bool, default False
            Save landscape layers if any. False by default because landscape layers are
            usually large.
        save_coarse_tomogram : bool, default True
            If the tomogram is opened from a tilt series and its coarse tomogram was
            reconstructed from the tilt series (not read from a file), save the coarse
            tomogram in the project. Otherwise, it will be reconstructed again when the
            project is opened.
        """
        path = Path(path)
        if path.name == "project.json":
            path = path.parent
        CylindraProject.save_gui(
            self, path, molecules_ext, save_landscape, save_coarse_tomogram
        )
        _Logger.print(f"Project saved: {path.as_posix()}")
        self._need_save = False
        self._project_dir = path
        autosave_path = _config.autosave_path()
        if autosave_path.exists():
            with suppress(Exception):
                autosave_path.unlink()

        # update the spline/molecules list in the batch analyzer
        if batch := self._batch:
            for proj in batch.constructor.projects:
                if self._project_dir and Path(proj.path).samefile(self._project_dir):
                    proj._update_from_project()

        # if the drawing layer has non-registered points, notify the user
        if self._reserved_layers.work.data.size > 0:
            _name = self._reserved_layers.work.name
            _napari_show_info(f"Points in the {_name!r} is not registered yet.")

    @set_design(text=capitalize, location=_sw.FileMenu)
    @do_not_record
    @bind_key("Ctrl+K, Ctrl+Shift+S")
    def overwrite_project(self):
        """Overwrite currently opened project."""
        if self._project_dir is None:
            raise ValueError(
                "No project is loaded. You can use `Save project` "
                "(ui.save_project(...)) to save the current session."
            )
        project = CylindraProject.from_file(self._project_dir)
        if project.molecules_info:
            ext = Path(project.molecules_info[0].name).suffix
        else:
            ext = ".csv"
        # keep whether the coarse tomogram of the tilt series is saved
        ts_info = project.tilt_series
        save_coarse = ts_info is None or ts_info.reference is not None
        return self.save_project(
            self._project_dir, ext, save_coarse_tomogram=save_coarse
        )

    @set_design(text=capitalize, location=_sw.FileMenu)
    def save_reference_image(self, path: Path.Save[FileFilter.IMAGE]):
        """Save the current reference image to a file."""
        path = Path(path)
        img_ref = self._reserved_layers.image_data
        img_ref.imsave(path)
        img_ref.source = path
        _Logger.print(f"Reference image saved: {path.as_posix()}")

    @set_design(text=capitalize, location=_sw.FileMenu)
    def load_splines(self, paths: Path.Multiple[FileFilter.JSON]):
        """Load splines from a list of json paths.

        Parameters
        ----------
        paths : list of path-like objects
            Paths to json files that describe spline parameters in the correct format.
        """
        if isinstance(paths, str | Path | bytes):
            paths = [paths]
        splines = [CylSpline.from_json(path) for path in paths]
        self.tomogram.splines.extend(splines)
        self._update_splines_in_images()
        self.reset_choices()

    @set_design(text=capitalize, location=_sw.FileMenu)
    def load_molecules(self, paths: Path.Multiple[FileFilter.MOLE]):
        """Load molecules from a csv file."""
        if isinstance(paths, str | Path | bytes):
            paths = [paths]
        moles = [Molecules.from_file(path) for path in paths]
        for mole, path in zip(moles, paths, strict=False):
            name = Path(path).stem
            add_molecules(self.parent_viewer, mole, name)

    @set_design(text=capitalize, location=_sw.FileMenu)
    def load_volumes(self, paths: Path.Multiple[FileFilter.IMAGE]):
        """Load 3D volume(s) to the sub-viewer."""
        for path in paths:
            img = ip.imread(path)
            if img.ndim != 3:
                raise ValueError("Input image must be 3-D.")
            self.sta._show_rec(img, name=img.name)

    @set_design(text=capitalize, location=_sw.FileMenu)
    @do_not_record
    def save_spline(
        self,
        spline: SplineType,
        save_path: Path.Save[FileFilter.JSON],
    ):
        """Save splines as a json file."""
        spl = self.tomogram.splines[spline]
        spl.to_json(save_path)

    @do_not_record
    @set_design(text=capitalize, location=_sw.FileMenu)
    def save_molecules(
        self, layer: MoleculesLayerType, save_path: Path.Save[FileFilter.MOLE]
    ):
        """Save monomer coordinates, orientation and features to a file.

        Parameters
        ----------
        {layer}
        save_path : Path
            Where to save the molecules.
        """
        return assert_layer(layer, self.parent_viewer).molecules.to_csv(save_path)

    @set_design(text=capitalize, location=_sw.FileMenu)
    @do_not_record
    def open_reference_image(self, path: Path.Read[FileFilter.IMAGE]):
        """Open an image as a reference image of the current tomogram.

        The input image is usually a denoised image created by other softwares, or
        simply a filtered image. Please note that this method does not check that the
        input image is appropriate as a reference of the current tomogram, as
        potentially any 3D image can be used. Make sure that the input image is dark
        background.

        Parameters
        ----------
        path : path-like
            Path to the image file. The image must be 3-D.
        """
        img = ip.imread(path)
        self._update_reference_image(img)
        self._reserved_layers.ref_inverted = False

    @set_design(text=capitalize, location=_sw.FileMenu)
    def open_label_image(self, path: Path.Read[FileFilter.IMAGE]):
        """Open an image file as a label image of the current tomogram."""
        label = ip.imread(path)
        if label.ndim != 3:
            raise ValueError("Label image must be 3-D.")
        tr = self._translation_of_image(label)
        label_layer = widget_utils.add_labels(self.parent_viewer, label, tr)
        self._reserved_layers.to_be_removed.add(label_layer)
        return label_layer

    @set_design(text=capitalize, location=_sw.ImageMenu)
    @dask_thread_worker.with_progress(desc=_pdesc.filter_image_fmt)
    @do_not_record
    def filter_reference_image(
        self,
        method: Annotated[ImageFilter, {"widget_type": ToggleButtons}] = ImageFilter.Lowpass,
        resolution: Annotated[float, {"label": "Resolution (nm)", "min": 0.1, "step": 0.1, "max": 100.0}] = 1.6,
    ):  # fmt: skip
        """Apply filter to enhance contrast of the reference image.

        Parameters
        ----------
        method : "lowpass", "gaussian", "dog", or "log", default "lowpass"
            Method to filter the reference image.
        resolution : float, default 1.6
            The approximate resolution after filtering in nm. Larger value means
            stronger filtering.
        """
        if _is_dummy_tomogram(self):
            return
        method = ImageFilter(method)
        t0 = timer()
        with utils.set_gpu():
            img = self._reserved_layers.image_data
            overlap = [min(s, 32) for s in img.shape]
            _tiled = img.tiled(chunks=(224, 224, 224), overlap=overlap)
            sigma = resolution / self._reserved_layers.scale
            match method:
                case ImageFilter.Lowpass:
                    img_filt = _tiled.lowpass_filter(cutoff=0.33 / sigma)
                case ImageFilter.Gaussian:
                    img_filt = _tiled.gaussian_filter(sigma=sigma, fourier=True)
                case ImageFilter.DoG:
                    img_filt = _tiled.dog_filter(low_sigma=sigma, fourier=True)
                case ImageFilter.LoG:
                    img_filt = _tiled.log_filter(sigma=sigma)
                case _:  # pragma: no cover
                    raise ValueError(f"No method matches {method!r}")

        t0.toc()
        self._reserved_layers.ref_filter = (method, resolution)
        return self._reference_updated_callback.with_args(img_filt)

    @set_design(text="Z-project reference image", location=_sw.ImageMenu)
    @thread_worker.with_progress(desc="Projecting reference image")
    @do_not_record
    def z_project_reference_image(
        self,
        method: Annotated[
            Literal["max", "min", "mean"], {"widget_type": ToggleButtons}
        ] = "max",
        colormap: Annotated[
            Literal["twilight", "cyan", "magenta", "gray"],
            {"widget_type": ToggleButtons},
        ] = "twilight",
        overlay: bool = True,
    ):
        """Z-project the reference image and overlay it on the viewer.

        This method is useful to visualize the overall distribution of specific features
        in the tomogram during particle picking.

        Parameters
        ----------
        method : str, default "max"
            Method to use for z-projection. Can be "max", "min" or "mean".
        colormap : str, default "twilight"
            Colormap to use for the projected image.
        overlay : bool, default True
            If true, the new image layer will be setup to be overlayed on the
            tomogram.
        """
        if _is_dummy_tomogram(self):
            return
        img_ref = self._reserved_layers.image_data
        img_proj = img_ref.proj(axis="z", method=method)

        @thread_worker.callback
        def _z_project_on_return(img_proj):
            layer_proj = self.parent_viewer.add_image(
                img_proj,
                name=f"Z-projection ({method})",
                scale=self._reserved_layers.image.scale[-2:],
                translate=self._reserved_layers.image.translate[-2:],
                opacity=0.5 if overlay else 1.0,
                colormap=colormap,
                blending="additive" if overlay else "translucent_no_depth",
                projection_mode="none",
            )
            self._reserved_layers.to_be_removed.add(layer_proj)

        return _z_project_on_return.with_args(img_proj)

    @set_design(text=capitalize, location=_sw.ImageMenu)
    @thread_worker.with_progress(desc="Deconvolving reference image ...")
    @do_not_record
    def deconvolve_reference_image(
        self,
        kv: Annotated[float, {"label": "Voltage [kV]"}] = 300.0,
        cs: Annotated[float, {"label": "Cs [mm]"}] = 2.7,
        defocus: Annotated[float, {"label": "Defocus [um]", "min": -100, "max": 100}] = -3.0,
        bfactor: Annotated[float, {"label": "B-factor [nm^2]"}] = 0.0,
        amplitude: Annotated[float, {"label": "Amplitude contrast", "max": 1.0, "step": 0.01}] = 0.07,
        snr_falloff: Annotated[float, {"label": "SNR fall-off", "max": 10.0}] = 0.7,
        phase_flipped: Annotated[bool, {"text": "Phase flipped"}] = True,
    ):  # fmt: skip
        """Deconvolve the reference image using CTF info with Wiener filter.

        Parameters
        ----------
        kv : float, default 300.0
            Accelerating voltage in kV.
        cs : float, default 2.7
            Spherical aberration in mm.
        defocus : float, default -3.0
            Defocus value in micrometers. For the standard image acquisition method,
            this value should be negative.
        bfactor : float, default 0.0
            B-factor for the decay of the CTF amplitude in nm².
        amplitude : float, default 0.07
            Fraction of amplitude contrast, between 0 and 1.
        snr_falloff : float, default 0.7
            SNR fall-off factor, for the Wiener filter. Larger value means more
            smoothing.
        phase_flipped : bool, default True
            If the tomogram is reconstructed from phase-flipped tilt series, check this.
        """
        if _is_dummy_tomogram(self):
            return
        t0 = timer()
        ctf = CTFModel.from_kv(
            kv, cs, defocus=defocus, bfactor=bfactor, amplitude=amplitude
        )
        scale = self._reserved_layers.scale
        yield on_ctf_finished.with_args(ctf, scale)
        img_deconv = ctf.deconvolve(
            self._reserved_layers.image_data.value,
            scale=scale,
            snr_falloff=snr_falloff,
            phaseflipped=phase_flipped,
        )
        img_deconv = ip.asarray(img_deconv, axes="zyx").set_scale(zyx=scale)

        t0.toc()
        return self._reference_updated_callback.with_args(img_deconv)

    @thread_worker.with_progress(desc="Inverting image")
    @set_design(text=capitalize, location=_sw.ImageMenu)
    def invert_image(self, reference_only: Annotated[bool, {"bind": False}] = False):
        """Invert the intensity of the images."""
        return self._invert_image_callback(reference_only)

    def _invert_image_callback(self, reference_only: bool = False):
        """Invert the images and return the callback that updates the viewer.

        Use this method instead of `invert_image` inside other methods, so that the
        inversion is never recorded in the macro.
        """
        t0 = timer("invert_image")
        if not reference_only:
            self.tomogram.invert()
        if self._reserved_layers.is_lazy:

            @thread_worker.callback
            def _invert_image_on_return():
                return undo_callback(self.invert_image)

        else:
            img_inv = -self._reserved_layers.image.data
            cmin, cmax = fast_percentile(img_inv, [1, 99.9])
            if cmin >= cmax:
                cmax = cmin + 1

            @thread_worker.callback
            def _invert_image_on_return():
                self._reserved_layers.image.data = img_inv
                self._reserved_layers.image.contrast_limits = (cmin, cmax)
                self._reserved_layers.ref_inverted = (
                    not self._reserved_layers.ref_inverted
                )
                if self.Overview.image is not None:
                    self.Overview.image = -self.Overview.image
                return undo_callback(self.invert_image)

            t0.toc()
        return _invert_image_on_return

    @set_design(text=capitalize, location=_sw.ImageMenu.LabelsMenu)
    def new_labels(
        self,
        name: str = "Labels",
        bin_size: BinSizeType = 1,
    ):
        """Create an empty labels layer."""
        shape = tuple(np.array(self.tomogram.shape) // bin_size)
        labels_data = ip.aslabel(np.zeros(shape, dtype=np.int8), axes="zyx", name=name)
        new_layer = widget_utils.add_labels(
            self.parent_viewer,
            labels_data,
            self.tomogram.multiscale_translation(bin_size),
        )
        self._reserved_layers.to_be_removed.add(new_layer)

    @set_design(text=capitalize, location=_sw.ImageMenu.LabelsMenu)
    def splines_to_labels(
        self,
        splines: SplinesType,
        target_layer: Labels,
        label_id: int = 1,
        radius_override: Annotated[Optional[nm], {"label": "radius override (nm)", "text": "Use spline global property"}] = None,
    ):  # fmt: skip
        """Update a Labels layer by masking the splines.

        Parameters
        ----------
        {splines}
        target_layer : Labels
            Target Labels layer to be updated.
        label_id : int, default 1
            Label ID to assign to the masked region.
        radius_override : float, optional
            If given, override the radius of splines (without updating the spline
            properties) for masking.
        """
        target_label_arr = target_layer.data
        for i in self._norm_splines(splines):
            spl = self.splines[i]
            num = utils.roundint(spl.length() / target_layer.scale[-1] / 2)
            mole = spl.anchors_to_molecules(np.linspace(0, 1, num))
            if radius_override is not None:
                radius = radius_override
            else:
                radius = spl.radius
            mask = _mole_to_mask(mole, size=radius * 2, shape=target_layer.data.shape)
            target_label_arr[mask] = label_id
        target_layer.data = target_label_arr

    @set_design(text=capitalize, location=_sw.ImageMenu.LabelsMenu)
    def molecules_to_labels(
        self,
        layers: MoleculesLayersType,
        target_layer: Labels,
        label_id: int = 1,
        radius: Annotated[nm, {"label": "radius (nm)"}] = 3.0,
    ):
        """Update a Labels layer by masking the molecules

        Parameters
        ----------
        {layers}
        target_layer : Labels
            Target Labels layer to be updated.
        label_id : int, default 1
            Label ID to assign to the masked region.
        radius : nm, optional
            Point radius of molecules for masking.
        """
        layers = assert_list_of_layers(layers, self.parent_viewer)
        target_label_arr = target_layer.data
        for layer in layers:
            mask = _mole_to_mask(
                layer.molecules, size=radius * 2, shape=target_label_arr.shape
            )
            target_label_arr[mask] = label_id
        target_layer.data = target_label_arr

    @set_design(text=capitalize, location=_sw.ImageMenu.LabelsMenu)
    def add_molecule_feature_from_labels_layer(
        self,
        layers: MoleculesLayersType,
        labels_layer: Labels,
        column_name: str = "label-id",
    ):
        """Add a new column to the molecules feature by an existing napari Labels layer.

        Parameters
        ----------
        {layers}
        labels_layer : Labels
            The napari Labels layer to get the label IDs.
        column_name : str, optional
            Name of the new feature column.
        """
        layers = assert_list_of_layers(layers, self.parent_viewer)
        labels_val = labels_layer.data
        for layer in layers:
            pos = (layer.molecules.pos - labels_layer.translate) / labels_layer.scale
            pos_int = pos.astype(np.int32)
            ids = pl.Series(column_name, utils.nd_take(labels_val, pos_int))
            layer.features = layer.molecules.features.with_columns(ids)
        self.reset_choices()  # choices regarding to features need update

    @set_design(text=capitalize, location=_sw.ImageMenu.LabelsMenu)
    def add_spline_segments_from_labels_layer(
        self,
        splines: SplinesType,
        labels_layer: Labels,
        interval: Annotated[nm, {"label": "sampling interval (nm)"}] = 1.0,
        background_label: Annotated[int, {"label": "background label ID"}] = 0,
        min_length: Annotated[nm, {"label": "min segment length (nm)"}] = 5.0,
    ):
        """Add segments to splines based on a napari Labels layer.

        This method will add segments to the specified splines by sampling points along
        the splines at regular intervals, checking the corresponding label IDs in the
        provided Labels layer, and creating segments for continuous regions with the
        same label ID (excluding the background label).

        Parameters
        ----------
        {splines}
        labels_layer : Labels
            The napari Labels layer to get the label IDs.
        interval : nm, default 1.0
            Sampling interval along the spline in nanometers.
        background_label : int, default 0
            Label ID to be considered as background and ignored when adding segments.
        min_length : nm, default 5.0
            Minimum length of segments to be added in nanometers.
        """
        splines = self._norm_splines(splines)
        labels_val = labels_layer.data
        for i in splines:
            spl = self.splines[i]
            num = utils.roundint(spl.length() / interval)
            pos = spl.map(np.linspace(0, 1, num)) / labels_layer.scale
            pos_int = pos.astype(np.int32)
            ids = utils.nd_take(labels_val, pos_int, default=background_label)
            num_segments = 0
            for start, end, label_id in labels_to_segments(
                ids, background_label, int(min_length / interval)
            ):
                if label_id == background_label:
                    continue
                t_start = start / (pos_int.shape[0] - 1)
                t_end = end / (pos_int.shape[0] - 1)
                spl.segments._append(t_start, t_end, int(label_id))
                num_segments += 1
            _Logger.print(f"Added {num_segments} segments to spline {i}")
        self._update_splines_in_images()
        self.reset_choices()

    @set_design(text="Add multi-scale", location=_sw.ImageMenu)
    @dask_thread_worker.with_progress(desc=lambda bin_size: f"Adding multiscale (bin = {bin_size})")  # fmt: skip
    def add_multiscale(
        self,
        bin_size: Annotated[int, {"choices": list(range(2, 17))}] = 4,
    ):
        """Add a new multi-scale image of current tomogram.

        Parameters
        ----------
        bin_size : int, default 4
            Bin size of the new image
        """
        tomo = self.tomogram
        tomo.get_multiscale(binsize=bin_size, add=True)
        return thread_worker.callback(self.set_multiscale).with_args(bin_size)

    @set_design(text="Set multi-scale", location=_sw.ImageMenu)
    def set_multiscale(self, bin_size: Annotated[float, {"choices": _get_displayable_binsize}]):  # fmt: skip
        """Set multiscale used for image display.

        If the tomogram is opened from a tilt series, its coarse tomogram can also be
        shown.

        Parameters
        ----------
        bin_size: float
            Bin size of multiscaled image. The bin size of the coarse tomogram can be
            non-integer.
        """
        tomo = self.tomogram
        _old_bin_size = self._current_binsize
        ts = tomo.tilt_series
        if any(b == bin_size for b, _ in tomo.multiscaled):
            imgb = tomo.get_multiscale(bin_size)
            tr = tomo.multiscale_translation(bin_size)
        elif ts is not None and ts.reference is not None and bin_size == ts.reference_binsize:  # fmt: skip
            # the coarse tomogram of the tilt series, shown with the same contrast
            inverted = self._reserved_layers.ref_inverted
            imgb = -ts.reference if inverted else ts.reference
            tr = ts.reference_translation
        else:
            imgb = tomo.get_multiscale(bin_size)  # raise an error
            tr = tomo.multiscale_translation(bin_size)
        factor = self._reserved_layers.scale / imgb.scale.x
        self._reserved_layers.update_image(imgb, tr)
        current_z = self.parent_viewer.dims.current_step[0]
        self.parent_viewer.dims.set_current_step(axis=0, value=current_z * factor)

        # update overview
        self.Overview.image = imgb.max(axis="z")
        self.Overview.xlim = [x * factor for x in self.Overview.xlim]
        self.Overview.ylim = [y * factor for y in self.Overview.ylim]
        self._current_binsize = bin_size
        self.reset_choices()
        return undo_callback(self.set_multiscale).with_args(_old_bin_size)

    @set_design(text=capitalize, location=_sw.ImageMenu)
    def sample_subtomograms(self):
        """Sample subtomograms at the anchor points on splines"""
        self.spline_fitter.close()

        # initialize GUI
        if len(self.tomogram.splines) == 0:
            raise ValueError("No spline found.")
        spl = self.tomogram.splines[0]
        if spl.has_anchors:
            self.SplineControl["pos"].max = spl.anchors.size - 1
        self.SplineControl._num_changed()
        self._reserved_layers.work.mode = "pan_zoom"

        self._update_local_properties_in_widget()
        self._update_global_properties_in_widget()
        self._highlight_spline()

        # reset contrast limits
        self.SplineControl._reset_contrast_limits()

    def _get_spline_idx(self, *_) -> int:
        return self.SplineControl.num

    @set_design(text=capitalize, location=_sw.SplinesMenu.Orientation)
    def invert_spline(self, spline: Annotated[int, {"bind": _get_spline_idx}] = None):
        """Invert current displayed spline **in place**.

        Parameters
        ----------
        spline : int, optional
            ID of splines to be inverted.
        """
        if spline is None:
            return
        spl = self.tomogram.splines[spline]
        self.tomogram.splines[spline] = spl.invert()
        self._update_splines_in_images()
        self.reset_choices()

        need_resample = self.SplineControl.need_resample
        self._init_widget_state()
        if need_resample:
            self.sample_subtomograms()
        self._set_orientation_marker(spline)
        return undo_callback(self.invert_spline).with_args(spline)

    @set_design(text=capitalize, location=_sw.SplinesMenu.Orientation)
    def align_to_polarity(
        self,
        orientation: PlusOrMinusType = "MinusToPlus"
    ):  # fmt: skip
        """Align all the splines in the direction parallel to the cylinder polarity.

        Parameters
        ----------
        orientation : Ori, default Ori.MinusToPlus
            To which direction splines will be aligned.
        """
        need_resample = self.SplineControl.need_resample
        _old_orientations = [spl.orientation for spl in self.tomogram.splines]
        self.tomogram.align_to_polarity(orientation=orientation)
        self._update_splines_in_images()
        self._init_widget_state()
        self.reset_choices()
        if need_resample:
            self.sample_subtomograms()
        for i in range(len(self.tomogram.splines)):
            self._set_orientation_marker(i)
        _new_orientations = [spl.orientation for spl in self.tomogram.splines]
        return (
            undo_callback(self._set_orientations)
            .with_args(_old_orientations, need_resample)
            .with_redo(lambda: self._set_orientations(_new_orientations))
        )

    @set_design(text=capitalize, location=_sw.SplinesMenu.Orientation)
    @thread_worker.with_progress(desc="Auto-detecting polarities...", total=_NSPLINES)
    def infer_polarity(
        self,
        splines: SplinesType = None,
        depth: Annotated[nm, {"label": "depth (nm)", "min": 5.0, "max": 500.0, "step": 5.0}] = 40,
        bin_size: BinSizeType = 1,
        sample_every: Annotated[nm, {"label": "sample every (nm)", "min": 10.0, "max": 9999, "step": 1.0}] = 9999,
    ):  # fmt: skip
        """Automatically detect the cylinder polarities.

        This function uses Fourier vorticity to detect the polarities of the splines.
        The subtomogram at the center of the spline will be sampled in the cylindric
        coordinate and the power spectra in (radius, angle) space will be calculated.
        The peak position of the `angle = nPF` line scan will be used to detect the
        polarity of the spline.

        Parameters
        ----------
        {splines}{depth}{bin_size}
        sample_every : float, default 9999
            Sample the spline every this length (nm) for polarity inference. If the
            spline is not fitted well, or the tilt series alignment is not good,
            decreasing this value may help to get more accurate result.
        """
        tomo = self.tomogram
        _old_orientations = [spl.orientation for spl in self.tomogram.splines]
        for i in self._norm_splines(splines):
            tomo.infer_polarity(
                i=i, binsize=bin_size, depth=depth, sample_every=sample_every,
                update=True
            )  # fmt: skip
            yield
        _new_orientations = [spl.orientation for spl in self.tomogram.splines]

        @thread_worker.callback
        def _on_return():
            self._update_splines_in_images()
            for i in range(len(tomo.splines)):
                self._set_orientation_marker(i)

            self.SplineControl._update_canvas()
            return (
                undo_callback(self._set_orientations)
                .with_args(_old_orientations)
                .with_redo(lambda: self._set_orientations(_new_orientations))
            )

        return _on_return

    def _set_orientations(self, orientations: list[Ori], resample: bool = True):
        for spl, ori in zip(self.tomogram.splines, orientations, strict=True):
            spl.orientation = ori
        self._update_splines_in_images()
        self._init_widget_state()
        self.reset_choices()
        for i in range(len(self.tomogram.splines)):
            self._set_orientation_marker(i)
        if resample:
            self.sample_subtomograms()
        return None

    @set_design(text=capitalize, location=_sw.SplinesMenu)
    @bind_key("Ctrl+K, Ctrl+X")
    def clip_spline(
        self,
        spline: SplineType,
        lengths: Annotated[tuple[nm, nm], {"options": {"min": -1000.0, "max": 1000.0, "step": 0.1, "label": "clip length (nm)"}}] = (0.0, 0.0),
    ):  # fmt: skip
        """Clip selected spline at its edges by given lengths.

        Parameters
        ----------
        spline : int
            The ID of spline to be clipped.
        lengths : tuple of float, default (0., 0.)
            The length in nm to be clipped at the start and end of the spline.
        """
        if spline is None:
            return
        spl = self.tomogram.splines[spline]
        _old_spl = spl.copy()
        length = spl.length()
        start, stop = np.array(lengths) / length
        self.tomogram.splines[spline] = spl.clip(start, 1 - stop)
        self._update_splines_in_images()
        # current layer will be removed. Select another layer.
        self.parent_viewer.layers.selection = {self._reserved_layers.work}

        @undo_callback
        def out():
            self.tomogram.splines[spline] = _old_spl
            self._update_splines_in_images()

        return out

    @set_design(text=capitalize, location=_sw.SplinesMenu)
    def split_spline(
        self,
        spline: SplineType,
        at: Annotated[nm, {"min": 0.0, "max": 10000.0, "step": 0.1, "label": "split at (nm)"}] = 100.0,
        from_start: bool = True,
        trim: Annotated[nm, {"min": 0.0, "max": 100.0, "step": 0.1, "label": "trim (nm)"}] = 0.0,
    ):  # fmt: skip
        """Split the spline into two at the given position.

        Parameters
        ----------
        {spline}
        at : float, default 100.0
            Position to split the spline in nm.
        from_start : bool, default True
            If True, the split position will be measured from the start of the spline,
            otherwise from the end.
        trim : float, default 0.0
            Trim the split parts by this length (nm).
        """
        spl = self.splines[spline]
        spls = spl.split(at, from_start=from_start, trim=trim)
        self.splines.pop(spline)
        for new_spl in reversed(spls):
            self.splines.insert(spline, new_spl)
        self._update_splines_in_images()
        self.reset_choices()

        @undo_callback
        def _out():
            del self.splines[spline : spline + len(spls)]
            self.splines.insert(spline, spl)
            self._update_splines_in_images()
            self.reset_choices()

        return _out

    @set_design(text=capitalize, location=_sw.SplinesMenu)
    def split_splines_at_changing_point(
        self,
        splines: SplinesType = None,
        estimate_by: str = "radius",
        diff_cutoff: Annotated[float, {"min": 0.0, "max": 1000.0, "step": 0.01}] = 0.4,
        trim: Annotated[nm, {"min": 0.0, "max": 1000.0, "step": 0.1, "label": "trim (nm)"}] = 0.0,
    ):  # fmt: skip
        """Detect the changing point of the spline and split it there.

        This method is useful when (1) there's a change in the protofilament number, or
        (2) microtubules were polymerized from seeds.

        Parameters
        ----------
        {splines}
        estimate_by : str, default "radius"
            Local property to estimate the changing point. Must be one of the local
            property of the splines.
        diff_cutoff : float, default 2.0
            The cutoff value of the absolute difference between the two regions to be
            considered as a changing point.
        trim : float, default 0.0
            Trim the split parts by this length (nm). If any of the split parts is
            shorter than this length, the part will be discarded.
        """
        splines = self._norm_splines(splines)
        spl_map = dict[int, list[CylSpline]]()
        _Logger.print("`split_spine_at_changing_point`")
        for i in splines:
            spl = self.splines[i]
            if (loc := spl.props.get_loc(estimate_by, None)) is None:
                raise ValueError(
                    f"Spline-{i} does not have {estimate_by!r} local property. Call "
                    "`measure_local_radius` or `local_cft_analysis` first."
                )
            idx = utils.find_changing_point(loc)
            mean_diff = float(abs(loc[:idx].mean() - loc[idx:].mean()))
            _log = f"spline-{i}: {mean_diff=:.3g}"
            if mean_diff < diff_cutoff:
                _Logger.print(f"{_log} ==> skip")
                continue
            at = spl.length(0, (spl.anchors[idx - 1] + spl.anchors[idx]) / 2)
            _Logger.print(f"{_log} ==> split at {at:.1f} nm")
            spl_map[i] = spl.split(at, from_start=True, trim=trim, allow_discard=True)

        for i, new_spls in sorted(spl_map.items(), key=lambda x: x[0], reverse=True):
            self.splines.pop(i)
            for new_spl in reversed(new_spls):
                self.splines.insert(i, new_spl)

        self._update_splines_in_images()
        self.reset_choices()
        return None

    @set_design(text=capitalize, location=_sw.SplinesMenu)
    @confirm(
        text="Spline has properties. Are you sure to delete it?",
        condition=_confirm_delete,
    )
    def delete_spline(self, i: Annotated[int, {"bind": _get_spline_idx}]):
        """Delete currently selected spline."""
        if i < 0:
            i = len(self.tomogram.splines) - 1
        spl = self.tomogram.splines.pop(i)
        self.reset_choices()

        # update layer
        features = self._reserved_layers.prof.features
        old_data = self._reserved_layers.prof.data
        self._reserved_layers.select_spline(i, len(self.tomogram.splines))
        self._update_splines_in_images()
        if self.SplineControl.need_resample and len(self.tomogram.splines) > 0:
            self.sample_subtomograms()

        @undo_callback
        def out():
            self.tomogram.splines.insert(i, spl)
            self._reserved_layers.prof.data = old_data
            self._reserved_layers.prof.features = features
            self._add_spline_to_images(spl, i)
            self._update_splines_in_images()
            self.reset_choices()

        return out

    @set_design(text=capitalize, location=_sw.SplinesMenu)
    def copy_spline(self, i: Annotated[int, {"bind": _get_spline_idx}]):
        """Make a copy of the current spline"""
        spl = self.tomogram.splines[i]
        self.tomogram.splines.append(spl.copy())
        self.reset_choices()
        self.SplineControl.num = len(self.tomogram.splines) - 1
        return undo_callback(self.delete_spline).with_args(-1)

    @nogui
    def update_spline_config(
        self,
        splines: SplinesType = None,
        npf_range: Annotated[tuple[int, int], {"options": {"min": 2, "max": 100}}] = (11, 17),
        spacing_range: Annotated[tuple[nm, nm], {"options": {"step": 0.05}}] = (3.9, 4.3),
        twist_range: Annotated[tuple[float, float], {"options": {"min": -45.0, "max": 45.0, "step": 0.05}}] = (-1.0, 1.0),
        rise_range: Annotated[tuple[float, float], {"options": {"min": -45.0, "max": 45.0, "step": 0.1}}] = (0.0, 45.0),
        rise_sign: Literal[-1, 1] = -1,
        clockwise: PlusOrMinusType = "MinusToPlus",
        thickness_inner: Annotated[nm, {"min": 0.0, "step": 0.1}] = 2.8,
        thickness_outer: Annotated[nm, {"min": 0.0, "step": 0.1}] = 2.8,
        fit_depth: Annotated[nm, {"min": 4.0, "step": 1}] = 48.0,
        fit_width: Annotated[nm, {"min": 4.0, "step": 1}] = 44.0,
    ):  # fmt: skip
        config = locals()
        del config["splines"], config["self"]
        _splines = self._norm_splines(splines)
        _old_spls = {i: self.tomogram.splines[i].copy() for i in _splines}
        for i in _splines:
            spl = self.tomogram.splines[i]
            spl_new = spl.with_config(config, copy_props=True)
            self.tomogram.splines[i] = spl_new
        self._update_splines_in_images()

        @undo_callback
        def out():
            for i, old_spl in _old_spls.items():
                self.tomogram.splines[i] = old_spl
            self._update_splines_in_images()

        return out

    @set_design(text=capitalize, location=_sw.SplinesMenu.Fitting)
    @thread_worker.with_progress(desc="Spline Fitting", total=_NSPLINES)
    def fit_splines(
        self,
        splines: SplinesType = None,
        max_interval: Annotated[nm, {"label": "max interval (nm)"}] = 30,
        bin_size: BinSizeType = 1,
        err_max: Annotated[nm, {"label": "max fit error (nm)", "step": 0.1}] = 0.8,
        degree_precision: float = 0.5,
        edge_sigma: Annotated[Optional[nm], {"text": "Do not mask image", "label": "edge σ"}] = 2.0,
        max_shift: nm = 5.0,
    ):  # fmt: skip
        """Fit splines to the cylinder by auto-correlation.

        Parameters
        ----------
        {splines}{max_interval}{bin_size}{err_max}
        degree_precision : float, default 0.5
            Precision of xy-tilt degree in angular correlation.
        edge_sigma : bool, default 2.0
            Check if cylindric structures are densely packed. Initial spline position
            must be "almost" fitted in dense mode.
        max_shift : nm, default 5.0
            Maximum shift to be applied to each point of splines.
        """
        tomo = self.tomogram
        splines = self._norm_splines(splines)
        with SplineTracker(widget=self, indices=splines) as tracker:
            for i in splines:
                tomo.fit(
                    i,
                    max_interval=max_interval,
                    binsize=bin_size,
                    err_max=err_max,
                    degree_precision=degree_precision,
                    edge_sigma=edge_sigma,
                    max_shift=max_shift,
                )
                yield thread_worker.callback(self._update_splines_in_images)

            @thread_worker.callback
            def out():
                self._init_widget_state()
                self._update_splines_in_images()
                return tracker.as_undo_callback()

        return out

    @set_design(text=capitalize, location=_sw.SplinesMenu.Fitting)
    @thread_worker.with_progress(desc="Spline Fitting", total=_NSPLINES)
    def fit_splines_by_centroid(
        self,
        splines: SplinesType = None,
        max_interval: Annotated[nm, {"label": "max interval (nm)"}] = 30,
        bin_size: BinSizeType = 1.0,
        err_max: Annotated[nm, {"label": "max fit error (nm)", "step": 0.1}] = 0.8,
        max_shift: nm = 5.0,
    ):  # fmt: skip
        """Fit splines to the cylinder by centroid of sub-volumes.

        Parameters
        ----------
        {splines}{max_interval}{bin_size}{err_max}
        max_shift : nm, default 5.0
            Maximum shift to be applied to each point of splines.
        """
        tomo = self.tomogram
        splines = self._norm_splines(splines)
        with SplineTracker(widget=self, indices=splines) as tracker:
            for i in splines:
                tomo.fit_centroid(
                    i,
                    max_interval=max_interval,
                    binsize=bin_size,
                    err_max=err_max,
                    max_shift=max_shift,
                )
                yield thread_worker.callback(self._update_splines_in_images)

            @thread_worker.callback
            def out():
                self._init_widget_state()
                self._update_splines_in_images()
                return tracker.as_undo_callback()

        return out

    @set_design(text=capitalize, location=_sw.SplinesMenu)
    def add_anchors(
        self,
        splines: SplinesType = None,
        interval: Annotated[nm, {"label": "Interval between anchors (nm)", "min": 1.0}] = 25.0,
        how: Annotated[Literal["pack", "equal"], {"widget_type": ToggleButtons}] = "pack",
    ):  # fmt: skip
        """Add anchors to splines.

        Parameters
        ----------
        {splines}{interval}
        how : str, default "pack"
            How to add anchors.

            - "pack": (x———x———x—) Pack anchors from the starting point of splines.
            - "equal": (x——x——x——x) Equally distribute anchors between the starting
              point and the end point of splines. Actual intervals will be smaller.
        """
        tomo = self.tomogram
        splines = self._norm_splines(splines)
        with SplineTracker(widget=self, indices=splines) as tracker:
            match how:
                case "pack":
                    tomo.make_anchors(splines, interval=interval)
                case "equal":
                    tomo.make_anchors(splines, max_interval=interval)
                case _:  # pragma: no cover
                    raise ValueError(f"Unknown method: {how}")

            self._update_splines_in_images()
            return tracker.as_undo_callback()

    @set_design(text=capitalize, location=_sw.SplinesMenu.Segments)
    def add_segment(
        self,
        spline: SplineType,
        start_position: Annotated[nm, {"label": "start position (nm)"}] = 0.0,
        end_position: Annotated[nm, {"label": "end position (nm)", "max": 1e6}] = 100.0,
        value: Annotated[Any, {"widget_type": JsonValueEdit}] = "Unnamed",
    ):
        """Add a spline segment to the selected spline.

        Parameters
        ----------
        {spline}
        start_position : float, default 0.0
            Start position of the new segment in nm.
        end_position : float, default 100.0
            End position of the new segment in nm.
        value : Any, default "Unnamed"
            Value of the new segment. Must be JSON serializable.
        """
        spl = self.splines[spline]
        length = spl.length()
        start = float(max(start_position / length, 0.0))
        end = float(min(end_position / length, 1.0))
        if start >= end:
            raise ValueError("start_position must be smaller than end_position.")
        spl.segments._append(start, end, value)
        self._update_splines_in_images()

        @undo_callback
        def out():
            spl.segments._segments.pop()
            self._update_splines_in_images()

        return out

    @set_design(text=capitalize, location=_sw.SplinesMenu.Segments)
    def delete_segments(
        self,
        spline: SplineType,
        indices: Annotated[list[int], {"widget_type": CheckBoxes, "choices": _spline_choice_getter("delete_segments")}],
    ):  # fmt: skip
        """Delete a spline segment from the current spline.

        Parameters
        ----------
        {spline}
        indices : int
            Indices of the segment to be deleted.
        """
        spl = self.splines[spline]
        old_segments = spl.segments.copy()
        spl.segments._remove(indices)
        self._update_splines_in_images()

        @undo_callback
        def out():
            spl._segments = old_segments.copy()
            self._update_splines_in_images()

        return out

    @set_design(text="Segments to local properties", location=_sw.SplinesMenu.Segments)
    def segments_to_localprops(
        self,
        splines: SplinesType = None,
        column_name: str = "segment_value",
        filter_expr: ValueExprStr = "",
        eval_expr: ValueExprStr = "",
        default: Annotated[Any, {"widget_type": JsonValueEdit}] = None,
    ):  # fmt: skip
        """Assign segment values to spline local properties.

        Parameters
        ----------
        {splines}
        column_name : str, default "segment_value"
            Name of the new column that stores the segment values.
        {filter_expr}{eval_expr}
        default : Any, optional
            Default value for positions that do not belong to any segment. Default value
            will NOT be evaluated by `eval_expr`; it will be directly assigned.
        """
        splines = self._norm_splines(splines)
        _to_be_updated: list[tuple[CylSpline, pl.Series | None]] = []
        for i in splines:
            spl = self.splines[i]
            ser = spl._segments_to_series(
                spl.anchors,
                column_name=column_name,
                default=default,
                filter_expr=filter_expr,
                eval_expr=eval_expr,
            )
            _to_be_updated.append((spl, ser))
        dtype = _unique_dtype(_to_be_updated)
        for spl, ser in _to_be_updated:
            if ser is None:
                ser = pl.Series(column_name, [default] * spl.anchors.size, dtype=dtype)
            spl.props.update_loc(ser, window_size=0.0)

    @set_design(text=capitalize, location=_sw.SplinesMenu.Segments)
    def segments_to_feature(
        self,
        layers: MoleculesLayersType,
        column_name: str = "segment_value",
        filter_expr: ValueExprStr = "",
        eval_expr: ValueExprStr = "",
        default: Annotated[Any, {"widget_type": JsonValueEdit}] = None,
    ):
        """Assign segment values to molecules as a new feature column.

        Parameters
        ----------
        {layers}
        column_name : str, default "segment_value"
            Name of the new column that stores the segment values.
        {filter_expr}{eval_expr}
        default : Any, optional
            Default value for molecules that do not belong to any segment. Default value
            will NOT be evaluated by `eval_expr`; it will be directly assigned.
        """
        layers = assert_list_of_layers(layers, self.parent_viewer)
        _to_be_updated: list[tuple[MoleculesLayer, pl.Series | None]] = []
        for layer in layers:
            spl = _assert_source_spline_exists(layer)
            ser = spl._segments_to_series(
                layer.molecules.features[Mole.position].to_numpy() / spl.length(),
                column_name=column_name,
                default=default,
                filter_expr=filter_expr,
                eval_expr=eval_expr,
            )
            _to_be_updated.append((layer, ser))
        dtype = _unique_dtype(_to_be_updated)
        for layer, ser in _to_be_updated:
            if ser is None:
                ser = pl.Series(
                    column_name, [default] * layer.molecules.count(), dtype=dtype
                )
            layer.molecules = layer.molecules.with_features(ser)
        self.reset_choices()  # choices regarding of features need update

    @set_design(text=capitalize, location=_sw.SplinesMenu.Fitting)
    @thread_worker.with_progress(desc="Refining splines", total=_NSPLINES)
    def refine_splines(
        self,
        splines: SplinesType = None,
        max_interval: Annotated[nm, {"label": "maximum interval (nm)"}] = 30,
        err_max: Annotated[nm, {"label": "max fit error (nm)", "step": 0.1}] = 0.5,
        corr_allowed: Annotated[float, {"label": "correlation allowed", "max": 1.0, "step": 0.1}] = 0.9,
        bin_size: BinSizeType = 1,
        monomer_diameter_prior: Annotated[Optional[nm], {"text": "No prior", "options": {"value": 5.35, "step": 0.01, "min": 0.1}, "label": "monomer diameter prior (nm)"}] = None,
    ):  # fmt: skip
        """Refine splines using the global cylindric structural parameters.

        Parameters
        ----------
        {splines}{max_interval}{err_max}
        corr_allowed : float, default 0.9
            How many images will be used to make template for alignment. If 0.9, then
            top 90% will be used.
        {bin_size}{monomer_diameter_prior}
        """
        tomo = self.tomogram
        splines = self._norm_splines(splines)
        with SplineTracker(widget=self, indices=splines) as tracker:
            for i in splines:
                spl = tomo.splines[i]
                radius = spl.radius
                if monomer_diameter_prior is not None and radius is None:
                    # radius is usually not measured yet before refinement
                    radius = tomo.measure_radius(i=i, binsize=bin_size, update=False)
                npf_prior_mean_sd = _norm_npf_prior(
                    monomer_diameter_prior, spl, radius=radius
                )
                tomo.refine(
                    i, max_interval=max_interval, corr_allowed=corr_allowed,
                    err_max=err_max, binsize=bin_size,
                    npf_prior_mean_sd=npf_prior_mean_sd,
                )  # fmt: skip
                yield thread_worker.callback(self._update_splines_in_images)

            @thread_worker.callback
            def out():
                self._init_widget_state()
                self._update_splines_in_images()
                self._update_local_properties_in_widget()
                return tracker.as_undo_callback()

        return out

    @set_design(text="Set spline properties", location=_sw.SplinesMenu)
    def set_spline_props(
        self,
        spline: Annotated[int, {"bind": _get_spline_idx}],
        npf: Annotated[Optional[int], {"label": "number of PF", "text": "Do not update"}] = None,
        start: Annotated[Optional[int], {"label": "start number", "text": "Do not update", "options": {"min": -100}}] = None,
        orientation: Annotated[Optional[PlusOrMinusType], {"text": "Do not update"}] = None,
    ):  # fmt: skip
        """Set spline global properties.

        This method will overwrite spline properties with the user input. You should
        not call this method unless there's a good reason to do so, e.g. the number
        of protofilaments is obviously wrong.

        Parameters
        ----------
        npf : int, optional
            If given, update the number of protofilaments.
        start : int, optional
            If given, update the start number of the spline.
        orientation : str, optional
            If given, update the spline orientation.
        """
        spl = self.tomogram.splines[spline]
        old_spl = spl.copy()
        spl.update_props(npf=npf, start=start, orientation=orientation)
        self.sample_subtomograms()
        self._update_splines_in_images()

        @undo_callback
        def out():
            self.tomogram.splines[spline] = old_spl
            self.sample_subtomograms()
            self._update_splines_in_images()

        return out

    @set_design(text=capitalize, location=_sw.MoleculesMenu.FromToSpline)
    def molecules_to_spline(
        self,
        layers: MoleculesLayersType = (),
        err_max: Annotated[nm, {"label": "Max fit error (nm)", "step": 0.1}] = 0.8,
        delete_old: Annotated[bool, {"label": "Delete old splines"}] = True,
        inherits: Annotated[Optional[list[str]], {"label": "Properties to inherit", "text": "All properties"}] = None,
        missing_ok: Annotated[bool, {"label": "Missing OK"}] = False,
        update_sources: Annotated[bool, {"label": "Update all the spline sources"}] = True,
    ):  # fmt: skip
        """Create splines from molecules.

        This function is useful to refine splines using results of subtomogram
        alignment. If the molecules layer alreadly has a source spline, replace
        it with the new one.
        Note that this function only works with molecules that is correctly
        assembled by such as :func:`map_monomers`.

        Parameters
        ----------
        {layers}{err_max}
        delete_old : bool, default True
            If True, delete the old spline if the molecules has one. For instance, if
            "Mole-0" has the spline "Spline-0" as the source, and a spline "Spline-1" is
            created from "Mole-0", then "Spline-0" will be deleted from the list.
        inherits : bool, optional
            Which global properties to be copied to the new one. If None, all the properties
            will be copied. The phases of the global CFT peaks are never copied because
            they are not correct for the new spline.
        missing_ok : bool, default False
            If False, raise an error if the source spline is not found in the tomogram.
        update_sources : bool, default True
            If True, all the molecules with the out-of-date source spline will be updated
            to the newly created splines. For instance, if "Mole-0" and "Mole-1" have the
            spline "Spline-0" as the source, and a spline "Spline-1" is created from
            "Mole-1", then the source of "Mole-1" will be updated to "Spline-1" as well.
        """
        tomo = self.tomogram
        layers = assert_list_of_layers(layers, self.parent_viewer)

        # first check missing_ok=False case
        if not missing_ok:
            for layer in layers:
                # NOTE: The source spline may not exist in the list
                if _s := layer.source_spline:
                    tomo.splines.index(_s)  # raise error here if not found

        for layer in layers:
            if _s := layer.source_spline:
                _config = _s.config
            else:
                _config = self.default_config
            _shape = (*layer.regular_shape(), 3)
            coords = layer.molecules.pos.reshape(_shape).mean(axis=1)
            spl = CylSpline(config=_config).fit(coords, err_max=err_max)
            try:
                idx = tomo.splines.index(layer.source_spline)
            except ValueError:
                tomo.splines.append(spl)
                idx = len(tomo.splines) - 1
            else:
                old_spl = tomo.splines[idx]
                if inherits is None:
                    spl.props.glob = old_spl.props.glob.clone()
                else:
                    glob = old_spl.props.glob
                    spl.props.glob = {k: glob[k] for k in glob.columns if k in inherits}
                spl._drop_phases()

                # Must be updated here, otherwise each.source_component may return
                # None since GC may delete the old spline.
                if update_sources:
                    for each in self.mole_layers:
                        if each.source_component is old_spl:
                            each.source_component = spl
                if delete_old:
                    tomo.splines[idx] = spl
                else:
                    tomo.splines.append(spl)
            layer.source_component = spl
            _Logger.print(f"Layer {layer.name} generated spline-{idx}.")

        self.reset_choices()
        self.sample_subtomograms()
        self._update_splines_in_images()

    @set_design(text=capitalize, location=_sw.MoleculesMenu.FromToSpline)
    def protofilaments_to_spline(
        self,
        layer: MoleculesLayerType,
        err_max: Annotated[nm, {"label": "Max fit error (nm)", "step": 0.1}] = 0.8,
        ids: list[int] = (0,),
        config: Annotated[dict[str, Any] | SplineConfig, {"validator": _get_default_config}] = None,
    ):  # fmt: skip
        """Convert protofilaments to splines.

        If no IDs are given, all the molecules will be fitted to a spline, therefore
        essentially the same as manual filament picking. If IDs are given, selected
        protofilaments will be fitted to a spline separately.

        Parameters
        ----------
        {layer}{err_max}
        ids : list of int, default (0,)
            Protofilament IDs to be converted.
        """
        layer = assert_layer(layer, self.parent_viewer)
        tomo = self.tomogram
        mole = layer.molecules
        if len(ids) == 0:
            tomo.add_spline(mole.pos, err_max=err_max, config=config)
            _Logger.print(
                f"Layer {layer.name} generated spline-{len(tomo.splines) - 1}."
            )
        for i in ids:
            sub = mole.filter(pl.col(Mole.pf) == i)
            if sub.count() == 0:
                continue
            tomo.add_spline(sub.sort(Mole.nth).pos, err_max=err_max, config=config)
            _Logger.print(
                f"{i}-th protofilament of layer {layer.name} generated spline-{len(tomo.splines) - 1}."
            )
        self.reset_choices()
        self._update_splines_in_images()

    @set_design(text=capitalize, location=_sw.MoleculesMenu.FromToSpline)
    def filament_to_spline(
        self,
        layer: MoleculesLayerType,
        err_max: Annotated[nm, {"label": "Max fit error (nm)", "step": 0.1}] = 0.8,
        config: Annotated[dict[str, Any] | SplineConfig, {"validator": _get_default_config}] = None,
    ):  # fmt: skip
        """Convert a filament to splines.

        Parameters
        ----------
        {layer}{err_max}
        """
        return self.protofilaments_to_spline(
            layer, err_max=err_max, ids=(), config=config
        )

    @set_design(text=capitalize, location=_sw.AnalysisMenu.Radius)
    @thread_worker.with_progress(desc="Measuring Radius", total=_NSPLINES)
    def measure_radius(
        self,
        splines: SplinesType = None,
        bin_size: BinSizeType = 1,
        min_radius: Annotated[nm, {"min": 0.1, "step": 0.1}] = 1.0,
        max_radius: Annotated[nm, {"min": 0.1, "step": 0.1}] = 100.0,
    ):  # fmt: skip
        """Measure cylinder radius for each spline curve.

        Parameters
        ----------
        {splines}{bin_size}{min_radius}{max_radius}
        """
        splines = self._norm_splines(splines)
        with SplineTracker(widget=self, indices=splines, sample=True) as tracker:
            for i in splines:
                self.tomogram.measure_radius(
                    i, binsize=bin_size, min_radius=min_radius, max_radius=max_radius
                )
                yield

            return tracker.as_undo_callback()

    @set_design(text=capitalize, location=_sw.AnalysisMenu.Radius)
    def set_radius(
        self,
        splines: SplinesType = None,
        radius: PolarsExprStrOrScalar = 10.0,
    ):  # fmt: skip
        """Manually set radius of the splines.

        Parameters
        ----------
        {splines}
        radius : float or str expression
            Radius of the spline. If a string expression is given, it will be evaluated
            to get the polars.Expr object. The returned expression will be evaluated
            with the global properties of the spline as the context.
        """
        radius_expr = widget_utils.norm_scalar_expr(radius)
        splines = self._norm_splines(splines)
        rdict = dict[int, float]()
        for i in splines:
            _radius = self.splines[i].props.get_glob(radius_expr)
            if not isinstance(_radius, int | float):
                raise ValueError(
                    f"Radius must be converted into a number, got {_radius!r}."
                )
            if _radius <= 0:
                raise ValueError(f"Radius must be positive, got {_radius}.")
            rdict[i] = _radius
        with SplineTracker(widget=self, indices=splines, sample=True) as tracker:
            for i in splines:
                self.splines[i].radius = rdict[i]
                _Logger.print(f"Spline-{i} radius set to {rdict[i]:.2f} nm.")
            return tracker.as_undo_callback()

    @set_design(text=capitalize, location=_sw.AnalysisMenu.Radius)
    @thread_worker.with_progress(desc="Measuring local radii", total=_NSPLINES)
    def measure_local_radius(
        self,
        splines: SplinesType = None,
        interval: _Interval = None,
        depth: Annotated[nm, {"label": "depth (nm)", "min": 2.0, "step": 0.5}] = 50.0,
        bin_size: BinSizeType = 1,
        min_radius: Annotated[nm, {"label": "min radius (nm)", "min": 0.1, "step": 0.1}] = 1.0,
        max_radius: Annotated[nm, {"label": "max radius (nm)", "min": 0.1, "step": 0.1}] = 100.0,
        update_glob: Annotated[bool, {"text": "Also update the global radius"}] = True,
    ):  # fmt: skip
        """Measure radius for each local region along splines.

        Parameters
        ----------
        {splines}{interval}{depth}{bin_size}{min_radius}{max_radius}{update_glob}
        """
        tomo = self.tomogram
        splines = self._norm_splines(splines)

        @thread_worker.callback
        def _on_yield():
            self._update_local_properties_in_widget(replot=True)

        with SplineTracker(widget=self, indices=splines) as tracker:
            for i in splines:
                if interval is not None:
                    tomo.make_anchors(i=i, interval=interval)
                tomo.local_radii(
                    i=i,
                    depth=depth,
                    binsize=bin_size,
                    min_radius=min_radius,
                    max_radius=max_radius,
                    update_glob=update_glob,
                )
                if i == splines[-1]:
                    yield _on_yield
                else:
                    yield

            return tracker.as_undo_callback()

    @set_design(text=capitalize, location=_sw.AnalysisMenu.Radius)
    def measure_radius_by_molecules(
        self,
        layers: MoleculesLayersType = (),
        interval: _Interval = None,
        depth: Annotated[nm, {"label": "depth (nm)", "min": 2.0, "step": 0.5}] = 50.0,
        update_glob: Annotated[bool, {"text": "Also update the global radius"}] = True,
    ):  # fmt: skip
        """Measure local and global radius for each layer.

        Please note that the radius defined by the peak of the radial profile is not
        always the same as the radius measured by this method. If the molecules are
        aligned using a template image whose mass density is not centered, these radii
        may differ a lot.

        Parameters
        ----------
        {layers}{interval}{depth}{update_glob}
        """
        layers = assert_list_of_layers(layers, self.parent_viewer)

        # check duplicated spline sources
        _splines = list[CylSpline]()
        _radius_df = list[pl.DataFrame]()
        _duplicated = list[CylSpline]()
        for layer in layers:
            spl = _assert_source_spline_exists(layer)
            if any(spl is each for each in _splines):
                _duplicated.append(spl)
            _splines.append(spl)
            mole = layer.molecules
            df = mole.features
            _radius_df.append(df.with_columns(cylmeasure.calc_radius(mole, spl)))

        if _duplicated:
            _layer_names = ", ".join(repr(l.name) for l in layers)
            raise ValueError(f"Layers {_layer_names} have duplicated spline sources.")

        indices = [self.tomogram.splines.index(spl) for spl in _splines]
        with SplineTracker(widget=self, indices=indices) as tracker:
            for i, spl, df in zip(indices, _splines, _radius_df, strict=True):
                if interval is not None:
                    self.tomogram.make_anchors(i=i, interval=interval)
                radii = list[float]()
                for pos in spl.anchors * spl.length():
                    lower, upper = pos - depth / 2, pos + depth / 2
                    pred = pl.col(Mole.position).is_between(lower, upper, closed="left")
                    radii.append(df.filter(pred)[Mole.radius].mean())
                radii = pl.Series(H.radius, radii, dtype=pl.Float32)
                if radii.is_nan().any():
                    _Logger.print_html(f"<b>Spline-{i} contains NaN radius.</b>")
                spl.props.update_loc([radii], depth, bin_size=1)
                if update_glob:
                    spl.radius = df[Mole.radius].mean()
            self._update_local_properties_in_widget(replot=True)
            return tracker.as_undo_callback()

    @set_design(text="Local CFT analysis", location=_sw.AnalysisMenu)
    @thread_worker.with_progress(desc="Local Cylindrical Fourier transform", total=_NSPLINES)  # fmt: skip
    def local_cft_analysis(
        self,
        splines: SplinesType = None,
        interval: _Interval = None,
        depth: Annotated[nm, {"label": "depth (nm)", "min": 2.0, "step": 0.5}] = 50.0,
        bin_size: BinSizeType = 1,
        radius: Annotated[Literal["local", "global"], {"widget_type": ToggleButtons}] = "global",
        update_glob: Annotated[bool, {"text": "Also update the global properties"}] = False,
        monomer_diameter_prior: Annotated[Optional[nm], {"text": "No prior", "options": {"value": 5.35, "step": 0.01, "min": 0.1}, "label": "monomer diameter prior (nm)"}] = None,
        correct_mirror_image: _CorrectMirrorImage = False,
    ):  # fmt: skip
        """Determine local lattice parameters by local cylindric Fourier transformation.

        This method will sample subtomograms at given intervals and calculate the power
        spectra in a cylindrical coordinate. The peak position of the power spectra will
        be used to determine the lattice parameters. Note that if the interval differs
        from the current spline anchors, the old local properties will be dropped.

        Parameters
        ----------
        {splines}{interval}{depth}{bin_size}
        radius : str, default "global"
            If "local", use the local radius for the analysis. If "global", use the
            global radius.
        {update_glob}{monomer_diameter_prior}{correct_mirror_image}
        """
        tomo = self.tomogram
        splines = self._norm_splines(splines)

        # first check radius
        _check_params_local_cft(radius, splines, tomo, interval)

        @thread_worker.callback
        def _local_cft_analysis_on_yield(i: int):
            self._update_splines_in_images()
            if i == self.SplineControl.num:
                self.sample_subtomograms()

        with SplineTracker(widget=self, indices=splines, sample=True) as tracker:
            for i in splines:
                if interval is not None:
                    tomo.make_anchors(i=i, interval=interval)
                npf_prior_mean_sd = _norm_npf_prior(
                    monomer_diameter_prior, tomo.splines[i]
                )
                tomo.local_cft_params(
                    i=i, depth=depth, binsize=bin_size, radius=radius,
                    update_glob=update_glob, npf_prior_mean_sd=npf_prior_mean_sd,
                    correct_mirror_image=correct_mirror_image,
                )  # fmt: skip
                yield _local_cft_analysis_on_yield.with_args(i)
            return tracker.as_undo_callback()

    @set_design(text="Global CFT analysis", location=_sw.AnalysisMenu)
    @thread_worker.with_progress(desc="Global Cylindrical Fourier transform", total=_NSPLINES)  # fmt: skip
    def global_cft_analysis(
        self,
        splines: SplinesType = None,
        bin_size: BinSizeType = 1,
        monomer_diameter_prior: Annotated[Optional[nm], {"text": "No prior", "options": {"value": 5.35, "step": 0.01, "min": 0.1}, "label": "monomer diameter prior (nm)"}] = None,
        correct_mirror_image: _CorrectMirrorImage = False,
    ):  # fmt: skip
        """Determine cylindrical global structural parameters by Fourier transformation.

        Parameters
        ----------
        {splines}{bin_size}{monomer_diameter_prior}{correct_mirror_image}
        """
        tomo = self.tomogram
        splines = self._norm_splines(splines)
        with SplineTracker(widget=self, indices=splines, sample=True) as tracker:
            for i in splines:
                spl = tomo.splines[i]
                if spl.radius is None:
                    tomo.measure_radius(i=i)
                npf_prior_mean_sd = _norm_npf_prior(monomer_diameter_prior, spl)
                tomo.global_cft_params(
                    i=i,
                    binsize=bin_size,
                    npf_prior_mean_sd=npf_prior_mean_sd,
                    correct_mirror_image=correct_mirror_image,
                )
                yield

            # show all in a table
            @thread_worker.callback
            def _global_cft_analysis_on_return():
                df = _safe_concat_global_props(tomo, splines)
                self.sample_subtomograms()
                _Logger.print_table(df, precision=3)
                self._update_global_properties_in_widget()

                return tracker.as_undo_callback()

        return _global_cft_analysis_on_return

    @set_design(text="Local FT analysis", location=_sw.AnalysisMenu)
    @thread_worker.with_progress(desc="Local Fourier transform", total=_NSPLINES)
    def local_ft_analysis(
        self,
        splines: SplinesType = None,
        interval: _Interval = None,
        depth: Annotated[nm, {"label": "depth (nm)", "min": 2.0, "step": 0.5}] = 50.0,
        bin_size: BinSizeType = 1,
        radius: Annotated[Literal["local", "global"], {"widget_type": ToggleButtons}] = "global",
        mask_cylinder: Annotated[bool, {"text": "Mask cylinder in real space"}] = True,
        update_glob: Annotated[bool, {"text": "Also update the global properties"}] = False,
    ):  # fmt: skip
        """Determine local lattice parameters by canonical local Fourier transformation.

        Unlike the cylindrical Fourier transform, this method will only measure the
        `pitch` parameter.

        Parameters
        ----------
        {splines}{interval}{depth}{bin_size}
        radius : str, default "global"
            If "local", use the local radius for the analysis. If "global", use the
            global radius.
        mask_cylinder : bool, default True
            If True, mask the cylinder in real space before Fourier transformation. This
            option will reduce the noise from the background and reduce the signals from
            the bound proteins.
        {update_glob}
        """
        tomo = self.tomogram
        splines = self._norm_splines(splines)

        # first check radius
        _check_params_local_cft(radius, splines, tomo, interval)

        @thread_worker.callback
        def _local_ft_analysis_on_yield(i: int):
            self._update_splines_in_images()
            if i == self.SplineControl.num:
                self.sample_subtomograms()

        with SplineTracker(widget=self, indices=splines, sample=True) as tracker:
            for i in splines:
                if interval is not None:
                    tomo.make_anchors(i=i, interval=interval)
                tomo.local_ft_params(
                    i=i, depth=depth, binsize=bin_size, radius=radius,
                    update_glob=update_glob, mask_cylinder=mask_cylinder,
                )  # fmt: skip
                yield _local_ft_analysis_on_yield.with_args(i)
            return tracker.as_undo_callback()

    @set_design(text="Global FT analysis", location=_sw.AnalysisMenu)
    @thread_worker.with_progress(desc="Global Fourier transform", total=_NSPLINES)
    def global_ft_analysis(
        self,
        splines: SplinesType = None,
        bin_size: BinSizeType = 1,
        mask_cylinder: Annotated[bool, {"text": "Mask cylinder in real space"}] = True,
    ):  # fmt: skip
        """Determine global structural parameters by canonical Fourier transformation.

        Unlike the cylindrical Fourier transform, this method will only measure the
        `pitch` parameter.

        Parameters
        ----------
        {splines}{bin_size}
        mask_cylinder : bool, default True
            If True, mask the cylinder in real space before Fourier transformation. This
            option will reduce the noise from the background and reduce the signals from
            the bound proteins.
        """
        tomo = self.tomogram
        splines = self._norm_splines(splines)

        with SplineTracker(widget=self, indices=splines, sample=True) as tracker:
            for i in splines:
                spl = tomo.splines[i]
                if spl.radius is None:
                    tomo.measure_radius(i=i)
                tomo.global_ft_params(
                    i=i, binsize=bin_size, mask_cylinder=mask_cylinder
                )
                yield

            # show all in a table
            @thread_worker.callback
            def _global_ft_analysis_on_return():
                df = _safe_concat_global_props(tomo, splines)
                self.sample_subtomograms()
                _Logger.print_table(df, precision=3)
                self._update_global_properties_in_widget()

                return tracker.as_undo_callback()

        return _global_ft_analysis_on_return

    def _get_reanalysis_macro(self, path: Path):
        """Get the macro expression for reanalysis in the given project path."""
        _ui_sym = mk.symbol(self)
        project = CylindraProject.from_file(path)
        with project.open_project() as _dir:
            macro_path = _dir / "script.py"
            macro_expr = extract(macro_path.read_text())
        return _filter_macro_for_reanalysis(macro_expr, _ui_sym)

    @set_design(text="Re-analyze current tomogram", location=_sw.AnalysisMenu)
    @do_not_record
    def reanalyze_image(self):
        """Reanalyze the current tomogram.

        This method will extract the first manual operations from current session.
        """
        _ui_sym = mk.symbol(self)
        macro_expr = self._format_macro()[self._macro_image_load_offset :]
        macro = _filter_macro_for_reanalysis(macro_expr, _ui_sym)
        self.clear_all()
        mk.Expr(mk.Head.block, macro.args[1:]).eval({_ui_sym: self})
        return self.macro.clear_undo_stack()

    @set_design(text="Re-analyze with new config", location=_sw.AnalysisMenu)
    @do_not_record
    def reanalyze_image_config_updated(self):
        """Reanalyze the current tomogram with newly set default spline config.

        This method is useful when you have mistakenly drawn splines with wrong spline
        config.
        """
        _ui_sym = mk.symbol(self)
        macro_expr = self._format_macro()[self._macro_image_load_offset :]
        macro = _filter_macro_for_reanalysis(macro_expr, _ui_sym)
        macro = _remove_config_kwargs(macro)
        self.clear_all()
        mk.Expr(mk.Head.block, macro.args[1:]).eval({_ui_sym: self})
        return self.macro.clear_undo_stack()

    @set_design(text="Re-analyze project", location=_sw.AnalysisMenu)
    @do_not_record
    @bind_key("Ctrl+K, Ctrl+L")
    def load_project_for_reanalysis(self, path: Path.Read[FileFilter.PROJECT]):
        """Load a project file to re-analyze the data.

        This method will extract the first manual operations from a project file and
        run them. This is useful when you want to re-analyze the data with a different
        parameter set, or when there were some improvements in cylindra.
        """
        macro = self._get_reanalysis_macro(path)
        macro.eval({mk.symbol(self): self})
        self.macro.clear_undo_stack()
        self.events.project_loaded.emit()

    @set_design(text=capitalize, location=_sw.AnalysisMenu.Interaction)
    def construct_molecule_interaction(
        self,
        origin_molecules: MoleculesLayerType,
        target_molecules: MoleculesLayerType,
        dist_range: Annotated[tuple[nm, nm], {"label": "distance between (nm)", "options": {"min": 0.0, "step": 0.01}}] = (0.2, 10.0),
        layer_name: str = "Interactions",
        standard_features: bool = True,
    ):  # fmt: skip
        """Construct all the possible inter-molecule interaction network.

        All the possible interactions between the origin and target molecule layers will
        be added. Alternatively, you can set both origin and target layers to the same
        layer to get the self-interaction.

        Parameters
        ----------
        origin_molecules : MoleculesLayer
            The layer of origin molecules. Interactions are defined by origin->target.
        target_molecules : MoleculesLayer
            The layer of target molecules. Interactions are defined by origin->target.
        dist_range : tuple of float, default (0.2, 10.0)
            The range of distance to consider for the interaction. Note that wide
            distance range may cause a very dense interaction map.
        layer_name : str, default "Interactions"
            Name of the returned layer.
        standard_features : bool, default True
            If True, add standard features to the interaction network.
        """
        origin_molecules = assert_layer(origin_molecules, self.parent_viewer)
        target_molecules = assert_layer(target_molecules, self.parent_viewer)
        net = InterMoleculeNet.from_molecules(
            origin_molecules.molecules,
            target_molecules.molecules,
            min_distance=dist_range[0],
            max_distance=dist_range[1],
        )
        if standard_features:
            net = net.with_standard_features()
        layer = InteractionVector(net, name=layer_name)
        _Logger.print(f"{net.count()} interactions constructed.")
        return self._undo_callback_for_layer(self.parent_viewer.add_layer(layer))

    @set_design(text=capitalize, location=_sw.AnalysisMenu.Interaction)
    def construct_closest_molecule_interaction(
        self,
        origin_molecules: MoleculesLayerType,
        target_molecules: MoleculesLayerType,
        layer_name: str = "Interaction",
        standard_features: bool = True,
    ):
        """Construct the closest inter-molecule interaction network."""
        origin_molecules = assert_layer(origin_molecules, self.parent_viewer)
        target_molecules = assert_layer(target_molecules, self.parent_viewer)
        net = InterMoleculeNet.from_molecules_closest(
            origin_molecules.molecules, target_molecules.molecules
        )
        if standard_features:
            net = net.with_standard_features()
        layer = InteractionVector(net, name=layer_name)
        _Logger.print(f"{net.count()} interactions constructed.")
        return self._undo_callback_for_layer(self.parent_viewer.add_layer(layer))

    @set_design(text=capitalize, location=_sw.AnalysisMenu.Interaction)
    def filter_molecule_interaction(
        self,
        interaction: _InteractionNetType,
        predicate: PolarsExprStr,
    ):
        """Filter the interaction network by the feature.

        Parameters
        ----------
        interaction : InteractionVector
            The layer of interaction network.
        predicate : ExprStr
            A polars-style filter predicate, such as `col("projection-origin-x") > 0`.
        """
        layer = assert_interaction_vectors(interaction, self.parent_viewer)
        out_net = layer.net.filter(widget_utils.norm_polars_expr(predicate))
        new_layer = InteractionVector(out_net, name=f"{layer.name}-Filt")
        _Logger.print(f"{out_net.count()} interactions left after filtering.")
        _Logger.print_html(f"{layer.name} &#8594; {new_layer.name}")
        return self._undo_callback_for_layer(self.parent_viewer.add_layer(new_layer))

    @set_design(text=capitalize, location=_sw.AnalysisMenu.Interaction)
    def interaction_to_molecules(
        self,
        interaction: _InteractionNetType,
        which: Annotated[Literal["origin", "target", "both"], {"widget_type": ToggleButtons}] = "origin",
    ):  # fmt: skip
        """Make a molecules layer from the interaction network.

        Parameters
        ----------
        interaction : InteractionVector
            The layer of interaction network.
        which : "origin", "target" or "both", optional
            Specify which molecules will be added.
        """
        layer = assert_interaction_vectors(interaction, self.parent_viewer)
        m0 = layer.net.molecules_origin.subset(layer.net.indices_origin)
        m1 = layer.net.molecules_target.subset(layer.net.indices_target)
        match which:
            case "origin":
                mole = m0
            case "target":
                mole = m1
            case "both":
                mole = m0.concat_with(m1)
            case _:  # pragma: no cover
                raise ValueError(f"Unknown option: {which!r}.")
        return self.add_molecules(mole, name=f"{which} of {layer.name}")

    @set_design(text=capitalize, location=_sw.AnalysisMenu.Interaction)
    def label_molecules_by_interaction(
        self,
        layer: MoleculesLayerType,
        interaction: _InteractionNetType,
        column_name: str = "interacting",
        label_id: Annotated[int, {"min": 1}] = 1,
    ):
        """Label molecules by the interaction network.

        Parameters
        ----------
        layer : MoleculesLayer
            The layer of molecules to be labeled.
        interaction : InteractionVector
            The layer of interaction network.
        column_name : str, default "interacting"
            Name of the new feature column.
        label_id : int, default 1
            The label ID to be assigned to the interacting molecules.
        """
        layer = assert_layer(layer, self.parent_viewer)
        net = assert_interaction_vectors(interaction, self.parent_viewer).net
        if net.molecules_origin is layer.molecules:
            indices = net.indices_origin
        elif net.molecules_target is layer.molecules:
            indices = net.indices_target
        else:
            raise ValueError(
                "Neither origin nor target of the interaction are the molecules from "
                "the molecules layer. Two layers must share the reference to the same "
                "molecules."
            )
        feat = layer.molecules.features
        if column_name in feat:
            new_column = feat[column_name].to_numpy()
        else:
            new_column = np.zeros(len(layer.molecules), dtype=np.uint8)
        new_column[indices] = label_id
        new_feat = pl.Series(column_name, new_column)
        layer.molecules = layer.molecules.with_features(new_feat)
        self.reset_choices()  # choices regarding of features need update
        return undo_callback(layer.feature_setter(feat))

    # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
    #   Monomer mapping methods
    # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

    @set_design(text=capitalize, location=_sw.MoleculesMenu.FromToSpline)
    @bind_key("M")
    @thread_worker.with_progress(desc="Mapping monomers", total=_NSPLINES)
    def map_monomers(
        self,
        splines: SplinesType = None,
        orientation: PlusOrMinusOrNoneType = None,
        offsets: _OffsetType = "by_phase",
        radius: Optional[nm] = None,
        extensions: Annotated[tuple[int, int], {"options": {"min": -100}}] = (0, 0),
        prop_to_use: Annotated[Literal["local", "global", "both"], {"label": "properties to use", "widget_type": ToggleButtons}] = "global",
        edge_processing: Annotated[Literal["none", "flat"], {"widget_type": ToggleButtons}] = "none",
        prefix: str = "Mole",
    ):  # fmt: skip
        """Map monomers as a regular cylindrical grid assembly.

        This method uses the spline global properties and/or local properties to locate
        molecules along the cylinder surface.

        Parameters
        ----------
        {splines}{orientation}{offsets}
        radius : nm, optional
            Radius of the cylinder to position monomers.
        extensions : (int, int), default (0, 0)
            Number of molecules to extend. Should be a tuple of (prepend, append).
            Negative values will remove molecules.
        prop_to_use : str, default "global"
            Which spline properties to use for mapping. If "global", use the global
            properties to map monomers in a regular grid; if "local", use the local
            properties to map monomers in a heterogeneous manner. If the lattice
            parameters are accurately estimated, using "local" usually gives better
            initial resolution.
        edge_processing : str, default "none"
            How to process the edge of the mapped monomers.
            - "none": do not process the edge, which may cause some molecules to be
              mapped outside the spline region.
            - "flat": flatten the edge of the mapped monomers so that all the molecules
              are mapped within the spline region.
        {prefix}
        """
        _Logger.print_html("<code>map_monomers</code>")
        _added_layers = list[MoleculesLayer]()

        @thread_worker.callback
        def _add_molecules(mol: Molecules, name: str, spl: CylSpline):
            layer = self.add_molecules(mol, name, source=spl)
            _added_layers.append(layer)
            _Logger.print(f"{name!r}: n = {len(mol)}")

        for i in self._norm_splines(splines):
            spl = self.tomogram.splines[i]
            mol = self.tomogram.map_monomers(
                i=i,
                orientation=orientation,
                offsets=normalize_offsets(offsets, spl),
                radius=normalize_radius(radius, spl),
                extensions=extensions,
                prop_to_use=prop_to_use,
                edge_processing=edge_processing,
            )

            cb = _add_molecules.with_args(mol, f"{prefix}-{i}", spl)
            yield cb
            cb.await_call()

        return self._undo_callback_for_layer(_added_layers)

    @set_design(text=capitalize, location=_sw.MoleculesMenu.FromToSpline)
    def map_monomers_with_extensions(
        self,
        spline: SplineType,
        n_extend: Annotated[dict[int, tuple[int, int]], {"label": "prepend/append", "widget_type": ProtofilamentEdit}] = {},
        orientation: PlusOrMinusOrNoneType = None,
        offsets: _OffsetType = "by_phase",
        radius: Optional[nm] = None,
        prefix: str = "Mole",
    ):  # fmt: skip
        """Map monomers as a regular cylindric grid assembly.

        This method uses the spline global properties.

        Parameters
        ----------
        {spline}
        n_extend : dict[int, (int, int)]
            Number of molecules to extend. Should be mapping from the PF index to the (prepend,
            append) number of molecules to add. Remove molecules if negative values are given.
        {orientation}{offsets}
        radius : nm, optional
            Radius of the cylinder to position monomers.
        {prefix}
        """
        tomo = self.tomogram
        spl = tomo.splines[spline]
        coords = widget_utils.coordinates_with_extensions(spl, n_extend)
        mole = tomo.map_on_grid(
            i=spline,
            coords=coords,
            orientation=orientation,
            offsets=normalize_offsets(offsets, spl),
            radius=normalize_radius(radius, spl),
        )
        layer = self.add_molecules(mole, f"{prefix}-{spline}", source=spl)
        return self._undo_callback_for_layer(layer)

    @set_design(text=capitalize, location=_sw.MoleculesMenu.FromToSpline)
    def map_along_spline(
        self,
        splines: SplinesType = None,
        molecule_interval: PolarsExprStrOrScalar = "col('spacing')",
        orientation: PlusOrMinusOrNoneType = None,
        rotate_molecules: Annotated[bool, {"label": "rotate molecules by twist"}] = True,
        prefix: str = "Center",
    ):  # fmt: skip
        """Map molecules along splines. Each molecule is rotated by skewing.

        Parameters
        ----------
        {splines}{molecule_interval}{orientation}
        rotate_molecules : bool, default True
            If True, rotate molecules by the "twist" parameter of each spline.
        {prefix}
        """
        tomo = self.tomogram
        interv_expr = widget_utils.norm_scalar_expr(molecule_interval)
        splines = self._norm_splines(splines)
        _Logger.print_html("<code>map_along_spline</code>")
        _added_layers = list[MoleculesLayer]()
        for idx in splines:
            spl = tomo.splines[idx]
            interv = spl.props.get_glob(interv_expr)
            mole = tomo.map_centers(
                i=idx,
                interval=interv,
                orientation=orientation,
                rotate_molecules=rotate_molecules,
            )
            _name = f"{prefix}-{idx}"
            layer = self.add_molecules(mole, _name, source=spl)
            _added_layers.append(layer)
            _Logger.print(f"{_name!r}: n = {mole.count()}")
        return self._undo_callback_for_layer(_added_layers)

    @set_design(
        text="Map along spline (helical symmetry)",
        location=_sw.MoleculesMenu.FromToSpline,
    )
    def map_along_spline_helical_symmetry(
        self,
        splines: SplinesType = None,
        orientation: PlusOrMinusOrNoneType = None,
        prefix: str = "Center",
    ):
        """Map molecules along splines considering helical symmetry.

        This method is mainly used for subtomogram averaging of a structure with helical
        symmetry. For example, if the cylindrical structure is a 14_3 microtubule, this
        method will map molecules at 4 nm / 14 interval with proper rotations.

        Parameters
        ----------
        {splines}{orientation}{prefix}
        """
        tomo = self.tomogram
        splines = self._norm_splines(splines)
        _Logger.print_html("<code>map_along_spline_helical_symmetry</code>")
        _added_layers = list[MoleculesLayer]()
        for idx in splines:
            spl = tomo.splines[idx]
            mole = tomo.map_centers_helical_symmetry(i=idx, orientation=orientation)
            _name = f"{prefix}-{idx}"
            layer = self.add_molecules(mole, _name, source=spl)
            _added_layers.append(layer)
            _Logger.print(f"{_name!r}: n = {mole.count()}")
        return self._undo_callback_for_layer(_added_layers)

    @set_design(text="Map alogn PF", location=_sw.MoleculesMenu.FromToSpline)
    def map_along_pf(
        self,
        spline: SplineType,
        molecule_interval: PolarsExprStrOrScalar = "col('spacing')",
        offsets: _OffsetType = "by_phase",
        orientation: PlusOrMinusOrNoneType = None,
        prefix: str = "PF",
    ):  # fmt: skip
        """Map molecules along the line of a protofilament.

        Parameters
        ----------
        {spline}{molecule_interval}{offsets}{orientation}{prefix}
        """
        tomo = self.tomogram
        interv_expr = widget_utils.norm_scalar_expr(molecule_interval)
        spl = tomo.splines[spline]
        _Logger.print_html("<code>map_along_PF</code>")
        mol = tomo.map_pf_line(
            i=spline,
            interval=spl.props.get_glob(interv_expr),
            offsets=normalize_offsets(offsets, spl),
            radius=normalize_radius(None, spl),
            orientation=orientation,
        )
        _name = f"{prefix}-{spline}"
        layer = self.add_molecules(mol, _name, source=spl)
        _Logger.print(f"{_name!r}: n = {len(mol)}")
        return self._undo_callback_for_layer(layer)

    @set_design(text=capitalize, location=_sw.MoleculesMenu.FromToSpline)
    @thread_worker.with_progress(desc="Mapping monomers", total=_NSPLINES)
    def map_monomers_arbitrary(
        self,
        splines: SplinesType = None,
        radius: Annotated[Optional[nm], {"value": 10.0, "text": "Use spline properties"}] = None,
        twist: float = 0.0,
        rise_angle: float = 0.0,
        monomer_diameter: Annotated[nm, {"label": "Monomer diameter (nm)", "min": 0.1, "max": 100.0, "step": 0.1}] = 4.0,
        extensions: Annotated[tuple[int, int], {"options": {"min": -100}}] = (0, 0),
        prefix: str = "Mole",
    ):  # fmt: skip
        """Map molecules on the cylinder surface with arbitrary pattern.

        This method does not require lattice parameters, and will only locate molecules
        at regular intervals. This method is mainly used for particle picking for
        map refinement in such as RELION.

        Parameters
        ----------
        {splines}
        radius : nm, optional
            Radius of the cylinder to position monomers.
        twist : float, default 0.0
            Twist angle in degree.
        rise_angle : float, default 0.0
            Rise angle in degree.
        monomer_diameter : nm, default 4.0
            Diameter of the monomer. This will determine the interval of the molecules.
        extensions : (int, int), default (0, 0)
            Number of molecules to extend. Should be a tuple of (prepend, append).
            Negative values will remove molecules.
        {prefix}
        """
        _Logger.print_html("<code>map_monomers_arbitrary</code>")
        _added_layers = list[MoleculesLayer]()

        @thread_worker.callback
        def _add_molecules(mol: Molecules, name: str, spl: CylSpline):
            layer = self.add_molecules(mol, name, source=spl)
            _added_layers.append(layer)
            _Logger.print(f"{name!r}: n = {len(mol)}")

        for i in self._norm_splines(splines):
            spl = self.tomogram.splines[i]
            spl0 = spl.copy(copy_props=False, copy_segments=False)
            radius_normed = normalize_radius(radius, spl)
            model = spl0.cylinder_model(
                pitch=monomer_diameter,
                npf=int(round(2 * np.pi * radius_normed / monomer_diameter)),
                twist=twist,
                rise_angle=rise_angle,
                radius=radius_normed,
            )
            mole = spl0.map_monomers_by_cylinder_model(
                model,
                extensions,
                edge_processing="flat",
            )
            cb = _add_molecules.with_args(mole, f"{prefix}-{i}", spl)
            yield cb
            cb.await_call()

        return self._undo_callback_for_layer(_added_layers)

    @set_design(text=capitalize, location=_sw.MoleculesMenu.FromToSpline)
    def set_source_spline(
        self,
        layer: MoleculesLayerType,
        spline: SplineType,
    ):
        """Set source spline for a molecules layer.

        Parameters
        ----------
        {layer}{spline}
        """
        layer = assert_layer(layer, self.parent_viewer)
        old_spl = layer.source_component
        layer.source_component = self.tomogram.splines[spline]

        @undo_callback
        def _undo():
            layer.source_component = old_spl

        return _undo

    @set_design(text=capitalize, location=_sw.MoleculesMenu.Extend)
    def extend_longitudinally(
        self,
        layer: MoleculesLayerType,
        n_extend: Annotated[dict[int, tuple[int, int]], {"label": "prepend/append", "widget_type": ProtofilamentEdit}] = {},
        n_to_fit: Annotated[int, {"min": 2}] = 5,
    ):  # fmt: skip
        """Extend the tips of existing molecules layer.

        Parameters
        ----------
        {layer}
        n_extend : dict[int, (int, int)] or (int, int)
            Number of molecules to extend. Should be mapping from the PF index to the (prepend,
            append) number of molecules to add. Negative values are not allowed.
        n_to_fit : int
            Number of molecules at the tips of every protofilament used to calculate
            linear extensions.
        """
        _layer = assert_layer(layer, self.parent_viewer)
        # normalize n_extend
        if isinstance(n_extend, tuple):
            n_extend = dict.fromkeys(
                _layer.molecules.features[Mole.pf].unique(), n_extend
            )
        source_spl = _assert_source_spline_exists(_layer)
        mole = utils.extend_longitudinally(
            source_spl,
            _layer.molecules,
            n_extend,
            n_to_fit,
        )

        layer_new = self.add_molecules(
            mole, f"{_layer.name}-Extended", source=source_spl
        )
        _layer.visible = False
        return self._undo_callback_for_layer(layer_new)

    @set_design(text=capitalize, location=_sw.MoleculesMenu.Extend)
    def extend_laterally(
        self,
        layer: MoleculesLayerType,
        pre_rotation: Annotated[float, {"min": -180, "max": 180, "step": 1.0, "label": "pre-rotation (deg)"}] = 0.0,
        translation: _TranslateType = (-1.2, -1.2, 4.9),
        n_extend_left: int = 1,
        n_extend_right: int = 1,
    ):  # fmt: skip
        """Extend molecules to create a sheet-like lattice.

        Parameters
        ----------
        {layer}
        pre_rotation : float
            Angle of rotation around the y-axis (the spline tangent vector) in degree
            that will be applied first.
        translation : (float, float, float)
            A unit of translation that will be applied to create the neighboring
            protofilament. (z, y, x) is defined in the coordinate system of the
            individual molecules.
        n_extend_left : int
            Number of extension toward the left side (opposite to the x-axis of each
            molecule)
        n_extend_right : int
            Number of extension toward the right side (the x-axis side of each
            molecule)
        """
        _layer = assert_layer(layer, self.parent_viewer)
        mole = _layer.molecules
        mole_out = utils.extend_laterally(
            mole,
            pre_rotation,
            translation,
            n_extend_left,
            n_extend_right,
        )

        layer_new = self.add_molecules(mole_out, f"{_layer.name}-Extended")
        _layer.visible = False
        return self._undo_callback_for_layer(layer_new)

    @set_design(text=capitalize, location=_sw.MoleculesMenu.Combine)
    def concatenate_molecules(
        self,
        layers: MoleculesLayersType,
        name: str = "Mole-concat",
    ):  # fmt: skip
        """Concatenate selected molecules.

        Concatenated molecules have a new feature column named "molecules-layer-name"
        that indicates the original layer name.

        Parameters
        ----------
        {layers}
        name : str, default "Mole-concat"
            Name of the new molecules layer.
        """
        viewer = self.parent_viewer
        layers = assert_list_of_layers(layers, viewer)
        cname = "molecules-layer-name"
        all_molecules = Molecules.concat(
            [
                layer.molecules.with_features(pl.lit(layer.name).alias(cname))
                for layer in layers
            ]
        )
        points = add_molecules(viewer, all_molecules, name=name)
        name_concat = points.name

        # remove and log
        layer_names = list[str]()
        layer_name_to_source_map = {}
        for layer in layers:
            viewer.layers.remove(layer)
            layer_names.append(layer.name)
            if layer.source_component is not None:
                layer_name_to_source_map[layer.name] = layer.source_component

        _Logger.print_html("<code>concatenate_molecules</code>")
        _Logger.print("Concatenated:", ", ".join(layer_names))
        _Logger.print(f"{name_concat!r}: n = {len(all_molecules)}")

        @undo_callback
        def _undo():
            layer_concat = self.mole_layers[name_concat]
            for layer_name, each_mole in layer_concat.molecules.group_by(cname):
                add_molecules(
                    viewer,
                    each_mole.drop_features(cname),
                    name=layer_name,
                    source=layer_name_to_source_map.get(layer_name, None),
                )
            viewer.layers.remove(layer_concat)

        return _undo

    @set_design(text=capitalize, location=_sw.MoleculesMenu.Combine)
    def merge_molecule_info(
        self,
        pos: MoleculesLayerType,
        rotation: MoleculesLayerType,
        features: MoleculesLayerType,
    ):
        """Merge molecule info from different molecules.

        Parameters
        ----------
        pos : MoleculesLayer
            Molecules whose positions are used.
        rotation : MoleculesLayer
            Molecules whose rotations are used.
        features : MoleculesLayer
            Molecules whose features are used.
        """
        pos = assert_layer(pos, self.parent_viewer)
        rotation = assert_layer(rotation, self.parent_viewer)
        features = assert_layer(features, self.parent_viewer)
        _pos = pos.molecules
        _rot = rotation.molecules
        _feat = features.molecules
        mole = Molecules(_pos.pos, _rot.rotator, features=_feat.features)
        layer = self.add_molecules(
            mole, name="Mole-merged", source=pos.source_component
        )
        return self._undo_callback_for_layer(layer)

    @set_design(text=capitalize, location=_sw.MoleculesMenu.Combine)
    def copy_molecules_features(
        self,
        source: MoleculesLayerType,
        destinations: MoleculesLayersType,
        column: Annotated[str, {"choices": _choice_getter("copy_molecules_features")}],
        alias: str = "",
    ):  # fmt: skip
        """Copy molecules features from one layer to another.

        This method is useful when a layer feature (such as seam search result) should be
        shared by multiple molecules layers that were aligned in a different parameters.

        Parameters
        ----------
        source : MoleculesLayer
            Layer whose features will be copied.
        destinations : MoleculesLayersType
            To which layers the features should be copied.
        column : str
            Column name of the feature to be copied.
        alias : str, optional
            If given, the copied feature will be renamed to this name.
        """
        source = assert_layer(source, self.parent_viewer)
        destinations = assert_list_of_layers(destinations, self.parent_viewer)
        series = source.molecules.features[column]
        if alias:
            series = series.alias(alias)
        for dest in destinations:
            dest.molecules = dest.molecules.with_features([series])
        return None

    @set_design(text="Split molecules by feature", location=_sw.MoleculesMenu)
    def split_molecules(
        self,
        layer: MoleculesLayerType,
        by: Annotated[str, {"choices": _choice_getter("split_molecules")}],
    ):
        """Split molecules by a feature column.

        Parameters
        ----------
        {layer}
        by : str
            Name of the feature to split by.
        """
        layer = assert_layer(layer, self.parent_viewer)
        utils.assert_column_exists(layer.molecules.features, by)
        _added_layers = list[MoleculesLayer]()
        n_uni = layer.molecules.features[by].n_unique()
        if n_uni > 48 or layer.molecules.count() / n_uni < 3:
            raise ValueError(
                f"Too many unique values in {by!r} ({n_uni}). Please double check the "
                "feature is correctly set."
            )
        for _key, mole in layer.molecules.groupby(by):
            new = self.add_molecules(
                mole, name=f"{layer.name}_{_key}", source=layer.source_component
            )
            _added_layers.append(new)
        return self._undo_callback_for_layer(_added_layers)

    @set_design(text=capitalize, location=_sw.MoleculesMenu)
    def register_molecules(
        self,
        coords: Annotated[np.ndarray, {"validator": _get_spline_coordinates}] = None,
    ):
        """Register manually added points as molecules."""
        if coords is None or coords.size == 0:
            raise ValueError("No points are given.")
        mole = Molecules(
            coords, features={Mole.nth: np.arange(len(coords), dtype=np.int32)}
        )
        layer = self.add_molecules(mole, name="Mole-manual")
        self._reserved_layers.work.data = []
        return self._undo_callback_for_layer(layer)

    @set_design(text=capitalize, location=_sw.MoleculesMenu)
    def translate_molecules(
        self,
        layers: MoleculesLayersType,
        translation: _TranslateType,
        internal: bool = True,
        inherit_source: Annotated[bool, {"label": "Inherit source spline"}] = True,
    ):  # fmt: skip
        """Translate molecule coordinates without changing their rotations.

        Output molecules layer will be named as "<original name>-Shift".

        Parameters
        ----------
        {layers}
        translation : tuple of float
            Translation (nm) of the molecules in (Z, Y, X) order. Whether the world
            coordinate or the internal coordinate is used depends on the `internal`
            argument.
        internal : bool, default True
            If true, the translation is applied to the internal coordinates, i.e.
            molecules with different rotations are translated differently.
        {inherit_source}
        """
        layers = assert_list_of_layers(layers, self.parent_viewer)
        new_layers = list[MoleculesLayer]()
        for layer in layers:
            mole = layer.molecules
            if internal:
                out = mole.translate_internal(translation)
                if Mole.position in out.features.columns:
                    # update spline position feature
                    dy = translation[1]
                    out = out.with_features([pl.col(Mole.position) + dy])
            else:
                out = mole.translate(translation)
                if Mole.position in out.features.columns:
                    # spline position is not predictable.
                    out = out.drop_features([Mole.position])
            source = layer.source_component if inherit_source else None
            new = self.add_molecules(out, name=f"{layer.name}-Shift", source=source)
            new_layers.append(new)
            _Logger.print_html(f"{layer.name!r} &#8594; {new.name!r}")
        return self._undo_callback_for_layer(new_layers)

    @set_design(text=capitalize, location=_sw.MoleculesMenu)
    def rotate_molecules(
        self,
        layers: MoleculesLayersType,
        degrees: Annotated[
            list[tuple[Literal["z", "y", "x"], float]],
            {"layout": "vertical", "options": {"widget_type": SingleRotationEdit}},
        ],
        inherit_source: Annotated[bool, {"label": "Inherit source spline"}] = True,
    ):
        """Rotate molecules without changing their positions.

        Output molecules layer will be named as "<original name>-Rot".

        Parameters
        ----------
        {layers}
        degrees : list of (str, float)
            Rotation axes and degrees. For example, `[("z", 20), ("y", -10)]` means
            rotation by 20 degrees around the molecule Z axis and then by -10 degrees
            around the Y axis.
        {inherit_source}
        """
        layers = assert_list_of_layers(layers, self.parent_viewer)
        new_layers = list[MoleculesLayer]()
        rotvec = degrees_to_rotator(degrees).as_rotvec()
        for layer in layers:
            mole = layer.molecules.rotate_by_rotvec_internal(rotvec)
            source = layer.source_component if inherit_source else None
            new = self.add_molecules(mole, name=f"{layer.name}-Rot", source=source)
            new_layers.append(new)
            _Logger.print_html(f"{layer.name!r} &#8594; {new.name!r}")
            layer.visible = False
        return self._undo_callback_for_layer(new_layers)

    @set_design(text=capitalize, location=_sw.MoleculesMenu)
    def rotate_molecule_toward_spline(
        self,
        layer: MoleculesLayerType,
        spline_id_column: Annotated[str, {"choices": _choice_getter( "rotate_molecule_toward_spline", "iu", nullable=True)}] = "",
        inherit_source: Annotated[bool, {"label": "Inherit source spline"}] = True,
        orientation: PlusOrMinusOrNoneType = None,
    ):  # fmt: skip
        """Rotate molecules to align its orientation to the spline.

        This method is useful to rotate picked binding proteins so that they faces to
        the cylinder center. Output molecules layer will be named as
        "<original name>-Rot".

        Parameters
        ----------
        {layer}{inherit_source}{orientation}
        spline_id_column : str, optional
            If given, the column name of the molecule feature that indicates the spline
            ID to which each molecule will be aligned. If not given, the spline ID will
            be automatically determined by the closest distance between the molecule and
            the splines.
        """
        layer = assert_layer(layer, self.parent_viewer)
        if self.splines.count() == 0:
            raise ValueError("No spline exists in the tomogram.")
        mole = layer.molecules
        if spline_id_column == "":
            dist_stack = []
            for spl in self.splines:
                # dist[i] is the distance from the i-th molecule to the spline
                dist = spl.distance_matrix(mole.pos).matrix.min(axis=0)
                dist_stack.append(dist)
            spline_id = np.stack(dist_stack, axis=0).argmin(axis=0)
            spline_id_column = ".spline_id"
            mole = mole.with_features(
                pl.Series(spline_id_column, spline_id, dtype=pl.Int32)
            )
        else:
            if (
                _dtype := mole.features[spline_id_column].dtype
            ) not in POLARS_INTEGER_DTYPES:
                raise ValueError(
                    f"Column {spline_id_column!r} must be of integer type, got {_dtype}."
                )
        _temp_col = ".temp_rotate_molecule_toward_spline"
        mole = mole.with_features(pl.arange(pl.len()).alias(_temp_col))
        mole_rot_list: list[Molecules] = []
        for spl_id, sub_mole in mole.group_by(spline_id_column):
            assert isinstance(spl_id, int)
            spl = self.splines[spl_id]
            _mole_rot = align_molecules_to_spline(sub_mole, spl)
            if spl._need_rotation(orientation):
                _mole_rot = _mole_rot.rotate_by_rotvec_internal([np.pi, 0, 0])
            mole_rot_list.append(_mole_rot)
        mole_rot = Molecules.concat(mole_rot_list).sort(_temp_col)
        if ".spline_id" in mole_rot.features.columns:
            _to_drop = [".spline_id", _temp_col]
        else:
            _to_drop = [_temp_col]
        mole_rot = mole_rot.drop_features(_to_drop)
        source = layer.source_component if inherit_source else None
        new = self.add_molecules(mole_rot, name=f"{layer.name}-Rot", source=source)
        layer.visible = False
        return self._undo_callback_for_layer(new)

    @set_design(text="Rename molecule layers", location=_sw.MoleculesMenu)
    @do_not_record(recursive=False)
    def rename_molecules(
        self,
        old: str,
        new: str,
        include: str = "",
        exclude: str = "",
        pattern: str = "",
    ):
        """Rename multiple molecules layers at once.

        Parameters
        ----------
        old : str
            Old string to be replaced.
        new : str
            New string to replace `old`.
        include : str, optional
            Delete layers whose names contain this string.
        exclude : str, optional
            Delete layers whose names do not contain this string.
        pattern : str, optional
            String pattern to match the layer names. Use `*`, `?`, `[seq]` or `[!seq]`
            for linux shell-style wildcard.
        """
        _check_arg_given(old, "old")
        _check_arg_given(new, "new")
        return self.mole_layers.rename(
            old, new, include=include, exclude=exclude, pattern=pattern
        )

    @set_design(text="Delete molecule layers", location=_sw.MoleculesMenu)
    @do_not_record(recursive=False)
    def delete_molecules(
        self,
        include: str = "",
        exclude: str = "",
        pattern: str = "",
    ):
        """Delete molecules by the layer names.

        Parameters
        ----------
        include : str, optional
            Delete layers whose names contain this string.
        exclude : str, optional
            Delete layers whose names do not contain this string.
        pattern : str, optional
            String pattern to match the layer names. Use `*`, `?`, `[seq]` or `[!seq]`
            for linux shell-style wildcard.
        """
        self.mole_layers.delete(include=include, exclude=exclude, pattern=pattern)

    @set_design(text=capitalize, location=_sw.MoleculesMenu)
    def filter_molecules(
        self,
        layer: MoleculesLayerType,
        predicate: PolarsExprStr,
        inherit_source: Annotated[bool, {"label": "Inherit source spline"}] = True,
    ):
        """Filter molecules by their features.

        Parameters
        ----------
        {layer}
        predicate : ExprStr
            A polars-style filter predicate, such as `pl.col("pf-id") == 3`
        {inherit_source}
        """
        layer = assert_layer(layer, self.parent_viewer)
        mole = layer.molecules
        out = mole.filter(widget_utils.norm_polars_expr(predicate))
        _Logger.print(f"Filter molecules resulted in {out.count()} molecules.")
        source = layer.source_component if inherit_source else None
        new = self.add_molecules(out, name=f"{layer.name}-Filt", source=source)
        _Logger.print_html(f"{layer.name!r} &#8594; {new.name!r}")
        return self._undo_callback_for_layer(new)

    @set_design(text=capitalize, location=_sw.MoleculesMenu)
    def drop_molecules(
        self,
        layer: MoleculesLayerType,
        indices: Annotated[str | Sequence[int | slice], {"widget_type": IndexEdit}] = "",
        inherit_source: Annotated[bool, {"label": "Inherit source spline"}] = True,
    ):  # fmt: skip
        """Drop a subset of molecules from a molecules layer by indices.

        Note that the indices start from 0. `ui.drop_molecules(layer, [0, 2, 6])` will
        drop 0th, 2nd, and 6th molecules.

        Parameters
        ----------
        {layer}
        indices : str, int, slice or sequence of int or slice, optional
            A sequence of molecule indices to drop. You can use `npf` for the number
            of protofilaments and `N` for the number of molecules. `slice` is also
            allowed for dropping a range of indices. In GUI, this parameter must a
            string of comma-separated integers/slices (e.g. `3, N - 3`,
            `1, slice(12, 12 + npf)`).
        {inherit_source}
        """
        layer = assert_layer(layer, self.parent_viewer)
        mole = layer.molecules
        if spl := layer.source_spline:
            npf = spl.props.get_glob(H.npf, None)
        else:
            npf = None
        _to_drop = IndexEdit.parse_indices(indices, count=mole.count(), npf=npf)
        sl = np.array([i for i in range(mole.count()) if i not in _to_drop])
        out = mole.subset(sl)
        source = layer.source_component if inherit_source else None
        new = self.add_molecules(out, name=f"{layer.name}-Drop", source=source)
        return self._undo_callback_for_layer(new)

    @set_design(text=capitalize, location=_sw.MoleculesMenu.View)
    @bind_key("Ctrl+K, C")
    def paint_molecules(
        self,
        layer: MoleculesLayerType,
        color_by: Annotated[str, {"choices": _choice_getter("paint_molecules")}],
        cmap: _CmapType = DEFAULT_COLORMAP,
        limits: Annotated[tuple[float, float], {"options": {"min": -20, "max": 20, "step": 0.01}}] = (4.00, 4.24),
        colorbar: Annotated[bool, {"text": "Show colorbar"}] = False,
    ):  # fmt: skip
        """Paint molecules by a feature.

        Parameters
        ----------
        {layer}{color_by}{cmap}{limits}
        """
        layer = assert_layer(layer, self.parent_viewer)
        info = layer.colormap_info
        layer.set_colormap(color_by, limits, cmap)
        if colorbar:
            layer.face_colorbar.visible = True

        match info:
            case str(color):
                return undo_callback(layer.face_color_setter).with_args(color)
            case info:
                return undo_callback(layer.set_colormap).with_args(
                    by=info.name, limits=info.clim, cmap=info.cmap
                )

    @set_design(text=capitalize, location=_sw.MoleculesMenu.Features)
    @confirm(
        text="Column already exists. Overwrite?",
        condition="column_name in layer.molecules.features.columns",
    )
    def calculate_molecule_features(
        self,
        layer: MoleculesLayerType,
        column_name: str,
        expression: PolarsExprStr,
    ):
        """Calculate a new feature from the existing features.

        This method is identical to running `with_columns` on the features dataframe
        as a `polars.DataFrame`. For example,
        >>> ui.calculate_molecule_features(layer, "Y", "pl.col('X') + 1")
        is equivalent to
        >>> layer.features = layer.features.with_columns([(pl.col("X") + 1).alias("Y")])

        Parameters
        ----------
        {layer}
        column_name : str
            Name of the new column.
        expression : pl.Expr or str
            polars expression to calculate the new column.
        """
        layer = assert_layer(layer, self.parent_viewer)
        feat = layer.molecules.features
        expr = widget_utils.norm_polars_expr(expression)
        new_feat = feat.with_columns(expr.alias(column_name))
        layer.features = new_feat
        self.reset_choices()  # choices regarding to features need update
        return undo_callback(layer.feature_setter(feat, layer.colormap_info))

    @set_design(text=capitalize, location=_sw.MoleculesMenu.Features)
    def interpolate_spline_properties(
        self,
        layer: MoleculesLayerType,
        interpolation: int = 3,
        suffix: str = "_spl",
    ):
        """Add new features by interpolating spline local properties.

        Parameters
        ----------
        {layer}{interpolation}
        suffix : str, default "_spl"
            Suffix of the new feature column names.
        """
        layer = assert_layer(layer, self.parent_viewer)
        spl = _assert_source_spline_exists(layer)
        feat = layer.molecules.features
        anc = spl.anchors
        interp = utils.interp(
            anc, spl.props.loc.to_numpy(), order=interpolation, axis=0
        )
        pos_nm = feat[Mole.position].to_numpy()
        values = interp(spl.y_to_position(pos_nm).clip(anc.min(), anc.max()))
        layer.molecules = layer.molecules.with_features(
            [
                pl.Series(f"{c}{suffix}", values[:, i])
                for i, c in enumerate(spl.props.loc.columns)
            ]
        )
        self.reset_choices()  # choices regarding of features need update
        _napari_show_info(
            "Spline properties are interpolated to molecule features. Call "
            "paint_molecules (Ctrl+K, C) to visualize them."
        )
        return undo_callback(layer.feature_setter(feat, layer.colormap_info))

    @set_design(text=capitalize, location=_sw.MoleculesMenu.Features)
    def calculate_lattice_structure(
        self,
        layer: MoleculesLayerType,
        props: Annotated[list[str], {"widget_type": CheckBoxes, "choices": cylmeasure.LatticeParameters.choices()}] = ("spacing",),
    ):  # fmt: skip
        """Calculate lattice structures and store the results as new feature columns.

        Parameters
        ----------
        {layer}
        props : list of str, optional
            Properties to calculate.
        """
        layer = assert_layer(layer, self.parent_viewer)
        spl = _assert_source_spline_exists(layer)
        mole = layer.molecules
        feat = mole.features

        def _calculate(p: str):
            return cylmeasure.LatticeParameters(p).calculate(mole, spl)

        layer.molecules = layer.molecules.with_features([_calculate(p) for p in props])
        self.reset_choices()  # choices regarding of features need update
        _napari_show_info(
            "Molecule features updated. Call "
            "paint_molecules (Ctrl+K, C) to visualize them."
        )
        return undo_callback(layer.feature_setter(feat))

    @set_design(text=capitalize, location=_sw.MoleculesMenu.Features)
    def convolve_feature(
        self,
        layer: MoleculesLayerType,
        target: Annotated[str, {"choices": _choice_getter("convolve_feature", dtype_kind="uifb")}],
        method: Annotated[Literal["mean", "max", "min", "median"], {"widget_type": ToggleButtons}] = "mean",
        footprint: Annotated[Any, {"widget_type": KernelEdit}] = [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
    ):  # fmt: skip
        """Run a convolution on the lattice.

        The convolution is similar to that in the context of image analysis, except for
        the cylindric boundary. During the convolution, the edges will not be considered,
        i.e., NaN value will be ignored and convolution will be the convolution of valid
        regions.

        Parameters
        ----------
        {layer}
        method : str
            Convolution method.
        {target}{footprint}
        """
        from cylindra import cylfilters

        layer = assert_layer(layer, self.parent_viewer)
        utils.assert_column_exists(layer.molecules.features, target)
        feat, cmap_info = layer.molecules.features, layer.colormap_info
        nrise = _assert_source_spline_exists(layer).nrise()
        out = cylfilters.run_filter(
            layer.molecules.features, footprint, target, nrise, method
        )
        feature_name = f"{target}_{method}"
        layer.molecules = layer.molecules.with_features(out.alias(feature_name))
        self.reset_choices()
        match layer.colormap_info:
            case str(color):
                layer.face_color = color
            case info:
                layer.set_colormap(feature_name, info.clim, info.cmap)
        return undo_callback(layer.feature_setter(feat, cmap_info))

    @set_design(text=capitalize, location=_sw.MoleculesMenu.Features)
    def count_neighbors(
        self,
        layer: MoleculesLayerType,
        footprint: Annotated[Any, {"widget_type": KernelEdit}] = [[0, 1, 0], [1, 0, 1], [0, 1, 0]],
        column_name: str = "neighbor_count",
    ):  # fmt: skip
        """Count the number of neighbors for each molecules.

        Parameters
        ----------
        {layer}{footprint}
        column_name : str
            Name of the new column that stores the number of counts.
        """
        from cylindra import cylfilters

        layer = assert_layer(layer, self.parent_viewer)
        feat, cmap_info = layer.molecules.features, layer.colormap_info
        nrise = _assert_source_spline_exists(layer).nrise()
        out = cylfilters.count_neighbors(layer.molecules.features, footprint, nrise)
        layer.molecules = layer.molecules.with_features(out.alias(column_name))
        self.reset_choices()
        return undo_callback(layer.feature_setter(feat, cmap_info))

    @set_design(text=capitalize, location=_sw.MoleculesMenu.Clustering)
    def cluster_molecules(
        self,
        layers: MoleculesLayersType = None,
        expr_long: ClusteringExprStr = "(3.5 <= d <= 5) and (abs(x/d) < 0.3) and (-0.3 < z/d < 0.5)",
        expr_lat: ClusteringExprStr = "(5.0 <= d <= 5.4) and (-0.5 < z/d < 0.2)",
        min_long_connections: int = 1,
        min_lat_connections: int = 2,
    ):  # fmt: skip
        """Geometrical clustering of molecules.

        Parameters
        ----------
        {layers}{expr_long}{expr_lat}{min_long_connections}{min_lat_connections}
        """
        layers = assert_list_of_layers(layers, self.parent_viewer)
        for layer in layers:
            if (spl := layer.source_spline) is None:
                raise ValueError(f"Layer {layer.name!r} has no source spline.")
            cyl = spl.cylinder_model()
            nrise = cyl.nrise
            npf = spl.props.get_glob(H.npf)
            labels = utils.cluster_molecules(
                layer.molecules,
                npf,
                nrise,
                expr_long,
                expr_lat,
                min_long_connections,
                min_lat_connections,
            )
            layer.molecules = layer.molecules.with_features(
                pl.Series("cluster_labels", labels)
            )
            label_max = np.unique(labels).size
            cmap = label_colormap(label_max, seed=0.9414, background_value=-1)
            layer.set_colormap("cluster_labels", (0, label_max - 1), cmap)

    @set_design(text="assign spline ID", location=_sw.MoleculesMenu.Clustering)
    def assign_spline_id(
        self,
        layers: MoleculesLayersType = None,
        dist_range: tuple[float, float] = (0, 5),
        angle_range: tuple[float, float] = (0, 180),
    ):
        """Assign spline ID to molecules.

        This method will add a new column "spline-id" to the molecules. Spline ID will
        be determined based on the proximity and orientation of the molecules relative
        to the splines.

        Molecules that were not assigned to any spline will have a spline ID of -1.
        Molecules that are ambiguously assigned to multiple splines will have a spline
        ID of -2.

        Parameters
        ----------
        {layers}
        dist_range : tuple of float, default (0, 5)
            The acceptable distance range from the spline cylinder surface (in nm).
        angle_range : tuple of float, default (0, 180)
            The acceptable angle range between the molecule z-axis and the vector from
            the spline to the molecule.
        """
        layers = assert_list_of_layers(layers, self.parent_viewer)
        new_columns: list[pl.Series] = []
        ID_UNASSIGNED = -1
        ID_AMBIGUOUS = -2
        _table = []
        for layer in layers:
            mole = layer.molecules
            mole_spl_id = np.full(mole.count(), ID_UNASSIGNED)
            is_ambiguous = np.zeros(mole.count(), dtype=bool)
            for ith, spl in enumerate(self.splines):
                df = cylmeasure.calc_is_on_surface(mole, spl, dist_range, angle_range)
                is_bound = df["is_on_surface"].to_numpy()
                if np.any(mole_spl_id[is_bound] >= 0):
                    is_ambiguous[is_bound & (mole_spl_id[is_bound] >= 0)] = True
                mole_spl_id[is_bound] = ith
            mole_spl_id[is_ambiguous] = ID_AMBIGUOUS
            new_columns.append(pl.Series(Mole.spline_id, mole_spl_id))
            num_ambiguous = np.sum(is_ambiguous)
            num_unassigned = np.sum(mole_spl_id == ID_UNASSIGNED)
            _table.append((layer.name, num_unassigned, num_ambiguous))
        for col, layer in zip(new_columns, layers, strict=False):
            layer.molecules = layer.molecules.with_features(col)

        _Logger.print_table(
            pl.DataFrame(_table, schema=["Layer", "Unassigned", "Ambiguous"]),
            index=False,
        )

    @set_design(text=capitalize, location=_sw.MoleculesMenu.Clustering)
    def split_clusters(
        self,
        layers: MoleculesLayersType = None,
        expr_long: ClusteringExprStr = "(3.5 <= d <= 5) and (abs(x/d) < 0.3) and (-0.3 < z/d < 0.5)",
        expr_lat: ClusteringExprStr = "(5.0 <= d <= 5.4) and (-0.5 < z/d < 0.2)",
        min_long_connections: int = 1,
        min_lat_connections: int = 2,
        min_cluster_size: int = 40,
        largest_only: bool = False,
    ):  # fmt: skip
        """Geometrical clustering and splitting of molecular clusters.

        Parameters
        ----------
        {layers}{expr_long}{expr_lat}{min_long_connections}{min_lat_connections}
        min_cluster_size : int, default 40
            Minimum number of molecules required for a cluster to be considered.
            Clusters with fewer molecules than this threshold will be removed from the
            result.
        largest_only : bool, default False
            If True, only the largest cluster will be kept and the `min_cluster_size`
            parameter will be ignored.
        """
        layers = assert_list_of_layers(layers, self.parent_viewer)
        for layer in layers:
            if (spl := layer.source_spline) is None:
                raise ValueError(f"Layer {layer.name!r} has no source spline.")
            cyl = spl.cylinder_model()
            nrise = cyl.nrise
            npf = spl.props.get_glob(H.npf)
            labels = utils.cluster_molecules(
                layer.molecules,
                npf,
                nrise,
                expr_long,
                expr_lat,
                min_long_connections,
                min_lat_connections,
            )
            arr_unique, counts = np.unique(labels, return_counts=True)
            if largest_only:
                idx = np.argmax(counts)
                major_clusters = arr_unique[idx : idx + 1]
            else:
                major_clusters = arr_unique[counts >= min_cluster_size]
            for i in major_clusters:
                self.add_molecules(
                    layer.molecules.subset(labels == i),
                    name=f"{layer.name}-Cluster_{i}",
                    source=layer.source_component,
                )

    @set_design(text=capitalize, location=_sw.MoleculesMenu.Features)
    def distance_from_spline(
        self,
        layer: MoleculesLayerType,
        spline: SplineType,
        column_name: str = "distance",
        interval: Annotated[nm, {"label": "interval (nm)"}] = 1.0,
        extrapolation: Annotated[tuple[nm, nm], {"label": "extrapolation (nm)"}] = (0.0, 0.0),
    ):  # fmt: skip
        """Add a new column that stores the shortest distance from the given spline.

        Parameters
        ----------
        {layer}{spline}
        column_name : str, default "distance"
            Name of the new column.
        interval: nm, default 1.0
            Sampling interval along the spline. Note that small value will increase the
            memory usage and computation time.
        extrapolation : tuple of float, default (0.0, 0.0)
            Extrapolation distance at the start and end of the spline.
        """
        spl = self.tomogram.splines[spline]
        layer = assert_layer(layer, self.parent_viewer)
        feat, cmap_info = layer.molecules.features, layer.colormap_info
        dist = spl.distance_matrix(layer.molecules.pos, interval, extrapolation)
        dist_min = pl.Series(column_name, np.min(dist.matrix, axis=0))
        layer.molecules = layer.molecules.with_features(dist_min)
        self.reset_choices()  # choices regarding of features need update
        return undo_callback(layer.feature_setter(feat, cmap_info))

    @set_design(text=capitalize, location=_sw.MoleculesMenu.Features)
    def distance_from_closest_molecule(
        self,
        layer: MoleculesLayerType,
        other_layers: MoleculesLayersType,
        column_name: str = "distance",
    ):
        """Add a new column that stores the distance from the closest molecule.

        Parameters
        ----------
        {layer}
        other_layers : MoleculesLayersType
            Layers to search for the closest molecules. Closest distance between `layer`
            and all `other_layers` will be added as a column to `layer`.
        column_name : str, default "distance"
            Name of the new column.
        """
        layer = assert_layer(layer, self.parent_viewer)
        other_layers = assert_list_of_layers(other_layers, self.parent_viewer)
        feat, cmap_info = layer.molecules.features, layer.colormap_info
        other_moles = Molecules.concat([l.molecules for l in other_layers])
        net = InterMoleculeNet.from_molecules_closest(layer.molecules, other_moles)
        dist = net.distances()
        layer.molecules = layer.molecules.with_features(pl.Series(column_name, dist))
        self.reset_choices()  # choices regarding of features need update
        return undo_callback(layer.feature_setter(feat, cmap_info))

    @set_design(text=capitalize, location=_sw.MoleculesMenu.Features)
    def binarize_feature(
        self,
        layer: MoleculesLayerType,
        target: Annotated[str, {"choices": _choice_getter("binarize_feature", dtype_kind="uif")}],
        threshold: Annotated[float, {"widget_type": "FloatSlider"}] = 0.0,
        larger_true: bool = True,
        suffix: str = "_binarize",
    ):  # fmt: skip
        """Binarization of a layer feature by thresholding.

        Parameters
        ----------
        {layer}{target}
        threshold : float, optional
            Threshold value used for binarization.
        larger_true : bool, optional
            If true, values larger than `threshold` will be True.
        suffix : str, default "_binarize"
            Suffix of the new feature column name.
        """
        from cylindra import cylfilters

        layer = assert_layer(layer, self.parent_viewer)
        utils.assert_column_exists(layer.molecules.features, target)
        if suffix == "":
            raise ValueError("`suffix` cannot be empty.")
        feat, cmap_info = layer.molecules.features, layer.colormap_info
        ser = cylfilters.binarize(layer.molecules.features, threshold, target)
        if not larger_true:
            ser = -ser
        feature_name = f"{target}{suffix}"
        layer.molecules = layer.molecules.with_features(
            ser.alias(feature_name).cast(pl.Boolean)
        )
        self.reset_choices()
        layer.set_colormap(feature_name, (0, 1), {0: "#A5A5A5", 1: "#FF0000"})
        return undo_callback(layer.feature_setter(feat, cmap_info))

    @set_design(text=capitalize, location=_sw.MoleculesMenu.Features)
    def label_feature_clusters(
        self,
        layer: MoleculesLayerType,
        target: Annotated[str, {"choices": _choice_getter("label_feature_clusters", dtype_kind="b")}],
        suffix: str = "_label",
    ):  # fmt: skip
        """Label a binarized feature column based on the molecules structure.

        This method does the similar task as `scipy.ndimage.label`, where the isolated
        "islands" of True values will be labeled by position integers.

        Parameters
        ----------
        {layer}{target}
        suffix : str, default "_binarize"
            Suffix of the new feature column name.
        """
        layer = assert_layer(layer, self.parent_viewer)
        utils.assert_column_exists(feat := layer.molecules.features, target)
        if suffix == "":
            raise ValueError("`suffix` cannot be empty.")
        cmap_info = layer.colormap_info
        nrise = _assert_source_spline_exists(layer).nrise()
        out = cylfilters.label(feat, target, nrise)
        feature_name = f"{target}{suffix}"
        layer.molecules = layer.molecules.with_features(out.alias(feature_name))
        label_max = int(out.max())
        cmap = label_colormap(label_max, seed=0.9414)
        layer.set_colormap(feature_name, (0, label_max), cmap)
        self.reset_choices()  # choices regarding of features need update
        return undo_callback(layer.feature_setter(feat, cmap_info))

    @set_design(text=capitalize, location=_sw.MoleculesMenu.Features)
    def correlation_heatmap_for_feature(
        self,
        layer: MoleculesLayerType,
        target: Annotated[str, {"choices": _choice_getter("correlation_heatmap_for_feature", dtype_kind="biuf")}],
        max_offset_longitudinal: int = 3,
        max_offset_lateral: int = 2,
        is_binary_data: bool = False,
        save_path: Annotated[Optional[Path.Save[FileFilter.CSV]], {"text": "Just show in table widget"}] = None,
    ):  # fmt: skip
        """Calculate a correlation heatmap for a binarized feature column.

        Correlation heatmap shows how likely two molecules with the same relative
        positioning will have the save value.

        Parameters
        ----------
        {layer}{target}
        max_offset_longitudinal : int, default 3
            Maximum longitudinal offset to consider for the correlation. For example,
            if `max_offset_longitudinal` is 3, the correlation will be calculated for
            molecules with longitudinal offsets from -3 to 3.
        max_offset_lateral : int, default 2
            Maximum lateral offset to consider for the correlation. For example, if
            `max_offset_lateral` is 2, the correlation will be calculated for molecules
            with lateral offsets from -2 to 2.
        is_binary_data : bool, default False
            If true, the correlation will be calculated as the binary correlation, i.e.,
            how likely two molecules with the same relative positioning will have the
            same true value. Therefore, the small number of true-true correlation will
            not be buried by the false values.
        """
        from magicclass.ext.polars import DataFrameView

        layer = assert_layer(layer, self.parent_viewer)
        utils.assert_column_exists(feat := layer.molecules.features, target)
        nrise = _assert_source_spline_exists(layer).nrise()
        footprint = np.ones(
            (2 * max_offset_longitudinal + 1, 2 * max_offset_lateral + 1), dtype=int
        )
        if is_binary_data:
            out = cylfilters.build_binary_heatmap(feat, target, nrise, footprint)
        else:
            out = cylfilters.build_correlation_heatmap(feat, target, nrise, footprint)

        title = f"Heatmap of {target} in {layer.name}"
        with self.logger.set_plt():
            widget_utils.plot_heatmap(out, title=title)
        if save_path is None:
            view = DataFrameView(value=pl.DataFrame(out))
            widget_utils.show_widget(view, title, self)
        else:
            with open(save_path, "w", encoding="utf-8") as f:
                np.savetxt(f, out, fmt="%.6f", delimiter=",")
        return out

    @set_design(text="Analyze region properties", location=_sw.MoleculesMenu.Features)
    def regionprops_features(
        self,
        layer: MoleculesLayerType,
        target: Annotated[str, {"choices": _choice_getter("regionprops_features", dtype_kind="uif")}],
        label: Annotated[str, {"choices": _choice_getter("regionprops_features", dtype_kind="ui")}],
        properties: Annotated[list[str], {"choices": cylmeasure.RegionProfiler.CHOICES, "widget_type": CheckBoxes}] = ("area", "mean"),
        save_path: Annotated[Optional[Path.Save[FileFilter.CSV]], {"text": "Just show in table widget"}] = None,
    ):  # fmt: skip
        """Analyze region properties using another feature column as the labels.

        For instance, if the target data is `[0, 1, 2, 3, 4]` and the labels are
        `[0, 1, 1, 2, 2]`, the the property "mean" will be `[1.5, 3.5]`. For some
        properties such as "length" and "width", the monomer connection will be
        considered.

        Parameters
        ----------
        {layer}{target}
        label: str
            The feature name that will be used as the labels.
        properties : list of str
            Properties to calculate.
        """
        from magicclass.ext.polars import DataFrameView

        layer = assert_layer(layer, self.parent_viewer)
        utils.assert_column_exists(
            layer.molecules.features, [target, label, Mole.nth, Mole.pf]
        )
        spl = _assert_source_spline_exists(layer)
        reg = cylmeasure.RegionProfiler.from_components(
            layer.molecules, spl, target, label
        )
        df = reg.calculate(properties)
        if save_path is None:
            view = DataFrameView(value=df)
            widget_utils.show_widget(view, "Region properties", self)
        else:
            df.write_csv(save_path)
        return df

    @set_design(text="Update pixel scale", location=_sw.ImageMenu)
    def update_scale(
        self,
        new_scale: Annotated[nm, {"min": 0.01, "step": 0.0001}] = 1.0,
        drop_unsafe_props: bool = True,
    ):
        """Update the scale of the tomogram and rescale all related components.

        Parameters
        ----------
        new_scale : nm, default 1.0
            New scale of the tomogram in nm/pixel.
        drop_unsafe_props : bool, default True
            If True, all the spline properties and molecule features that may be
            affected by this operation will be dropped.
        """
        if new_scale <= 0:
            raise ValueError("New scale must be greater than zero.")
        factor = new_scale / self.tomogram.scale
        new_splines = [spl.rescale(factor) for spl in self.tomogram.splines]
        new_splines: list[CylSpline] = []
        # udpate spline scales
        for spl in self.tomogram.splines:
            new_spl = spl.rescale(factor)
            if drop_unsafe_props:
                new_spl.props.clear_loc()
                new_spl.props.clear_glob()
            new_splines.append(new_spl)
        # update molecules, landscape and interaction layers
        for layer in self.parent_viewer.layers:
            if isinstance(layer, MoleculesLayer):
                mole_new = rescale_molecules(layer.molecules, factor, drop_unsafe_props)
                layer.molecules = mole_new
            elif isinstance(layer, LandscapeSurface):
                verts, faces, values = layer.data
                layer.data = verts * factor, faces, values
                layer.landscape = Landscape(
                    energies=layer.landscape.energies,
                    molecules=rescale_molecules(
                        layer.landscape.molecules, factor, drop_unsafe_props
                    ),
                    argmax=layer.landscape.argmax,
                    quaternions=layer.landscape.quaternions,
                    scale_factor=layer.landscape.scale_factor * factor,
                    num_templates=layer.landscape.num_templates,
                )
            elif isinstance(layer, InteractionVector):
                layer.net = InterMoleculeNet(
                    rescale_molecules(
                        layer.net.molecules_origin, factor, drop_unsafe_props
                    ),
                    rescale_molecules(
                        layer.net.molecules_target, factor, drop_unsafe_props
                    ),
                    layer.net.indices_origin,
                    layer.net.indices_target,
                    features=layer.net.features,
                )
        self.tomogram.splines.clear()
        self.tomogram.splines.extend(new_splines)
        self.tomogram.update_scale(new_scale)
        self._reserved_layers.rescale_layers(factor)
        self.GeneralInfo._refer_tomogram(self.tomogram)

    @set_design(text=capitalize, location=_sw.ImageMenu.PreprocessingMenu)
    @thread_worker.with_progress(desc="Finding beads")
    def find_beads(
        self,
        diameter: Annotated[nm, {"label": "beads diameter (nm)"}] = 10.0,
        highpass_cutoff_size_relative: Annotated[float, {"min": 2.0}] = 10.0,
    ):
        """Find gold beads in the coarse tomogram of the tilt series.

        The beads are added as a molecules layer. Check the layer, and remove false
        positives if any, before running `erase_beads`.

        Parameters
        ----------
        diameter : nm, default 10.0
            Approximate diameter of the beads in nm.
        highpass_cutoff_size_relative : float, default 10.0
            Bead diameter x this value gives the highpass filter cutoff size.
        """
        from cylindra.preprocessing import find_beads

        pos = find_beads(
            self.tomogram,
            diameter=diameter,
            highpass_cutoff_size_relative=highpass_cutoff_size_relative,
        )

        @thread_worker.callback
        def _out():
            _Logger.print(f"{len(pos)} beads found")
            layer = self.add_molecules(
                Molecules(pos),
                name="Beads",
                face_color="#00000000",
                size=diameter * 1.6,
                border_width=0.2,
            )
            layer.view_ndim = 2
            layer.border_color = "cyan"

        return _out

    @set_design(text=capitalize, location=_sw.ImageMenu.PreprocessingMenu)
    @do_not_record(recursive=False)
    @thread_worker.with_progress(desc="Erasing beads")
    @confirm(
        text="The tilt series will be opened again. Splines and molecules will be discarded. Run anyway?",
        condition="len(self.splines) > 0 or len(self.mole_layers) > 1",
    )  # fmt: skip
    def erase_beads(
        self,
        # NOTE: `MoleculesLayerType` has a validator, with which magicclass does not run
        # the unrecorded methods in the worker.
        layer: MoleculesLayer,
        save_path: Path.Save[FileFilter.JSON] = "{}/beads_erased.json",
        diameter_erase: Annotated[nm, {"label": "diameter to erase (nm)"}] = 13.0,
    ):
        """Erase gold beads from the tilt images.

        The positions of the beads in each tilt image are saved in a new tilt series
        JSON file and the file will be reopened. The image files will not be modified.
        The beads are erased every time the JSON file is opened.

        Parameters
        ----------
        layer : MoleculesLayer
            Layer of the beads, such as the one created by `find_beads`.
        save_path : Path
            Path to the new tilt series JSON file. The path can start with `{}` to
            indicate the directory of the original tilt series file.
        diameter_erase : nm, default 10.0
            Diameter of the disks erased from the tilt images in nm. It should be
            slightly larger than that of the beads.
        """
        from cylindra.components.tomogram._tilt_series import save_tilt_series
        from cylindra.preprocessing import erase_beads

        layer = assert_layer(layer, self.parent_viewer)
        save_path = Path(save_path)
        if save_path.as_posix().startswith("{}"):
            save_path = Path(
                save_path.as_posix().format(self.tomogram.source.parent.as_posix())
            )
        ts = erase_beads(self.tomogram, layer.molecules.pos, diameter=diameter_erase)
        save_tilt_series(ts, save_path)
        src = self.tomogram.tilt_series
        ref_filter = self._reserved_layers.ref_filter
        yield from self.open_tilt_series.arun(
            save_path,
            scale=src.scale,
            reference_scale=src.scale * src.reference_binsize,
            tomo_hand=src.loader.tomo_hand,
            tomo_height=src.shape[0] * src.scale,
            ctf=src.ctf,
            bin_size=src.binsizes,
            filter=None if ref_filter is None else ref_filter[0],
            halves=src.halves_method,
        )

    # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
    #   Non-GUI methods
    # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

    @nogui
    @do_not_record
    def add_molecules(
        self,
        molecules: Molecules,
        name: "str | None" = None,
        source: "BaseComponent | None" = None,
        metadata: "dict[str, Any]" = {},
        cmap=None,
        **kwargs,
    ) -> MoleculesLayer:
        """Add molecules as a points layer to the viewer."""
        return add_molecules(
            self.parent_viewer, molecules, name, source=source, metadata=metadata,
            cmap=cmap, **kwargs,
        )  # fmt: skip

    @nogui
    @do_not_record
    def get_loader(
        self,
        name: str,
        output_shape: "tuple[nm, nm, nm] | None" = None,
        order: int = 1,
    ) -> LoaderBase:
        """Create a subtomogram loader using current tomogram and a molecules layer.

        Parameters
        ----------
        name : str, optional
            Name of the molecules layer.
        order : int, default 1
            Interpolation order of the subtomogram loader.
        """
        mole = self.mole_layers[name].molecules
        return self.tomogram.get_subtomogram_loader(mole, output_shape, order=order)

    def _init_widget_state(self, _=None):
        """Initialize widget state of spline control and local properties for new plot."""
        self.SplineControl._init_widget()
        self.LocalProperties._init_text()
        self.LocalProperties._init_plot()

    def _try_removing_layer(self, layer: Layer):
        try:
            self.parent_viewer.layers.remove(layer)
        except ValueError as e:
            _Logger.print(f"ValueError: {e}")

    def _try_removing_layers(self, layers: "Layer | list[Layer]"):
        if isinstance(layers, Layer):
            layers = [layers]
        for layer in layers:
            self._try_removing_layer(layer)

    def _add_layers_future(self, layers: "Layer | list[Layer]"):
        def future_func():
            nonlocal layers
            if isinstance(layers, Layer):
                layers = [layers]
            with self._pend_reset_choices():
                for layer in layers:
                    self.parent_viewer.add_layer(layer)
            self.reset_choices()

        return future_func

    def _undo_callback_for_layer(self, layer: "Layer | list[Layer]"):
        return (
            undo_callback(self._try_removing_layers)
            .with_args(layer)
            .with_redo(self._add_layers_future(layer))
        )

    @thread_worker.callback
    def _reference_updated_callback(self, ref: np.ndarray):
        contrast_limits = fast_percentile(ref, [1, 99.9])
        self._reserved_layers.image.data = ref
        self._reserved_layers.image.contrast_limits = contrast_limits
        proj = self._reserved_layers.image.data.mean(axis="z")
        self.Overview.image = proj
        self.Overview.contrast_limits = contrast_limits

    @thread_worker.callback
    def _send_tomogram_to_viewer(
        self,
        tomo: CylTomogram,
        filt: "ImageFilter | None" = None,
        invert: bool = False,
    ):
        viewer = self.parent_viewer
        if (ts := tomo.tilt_series) is not None and ts.reference is not None:
            # the coarse tomogram is only for visualization
            bin_size = ts.reference_binsize
            imgb = ts.reference
        elif tomo.multiscaled:
            bin_size = max(x[0] for x in tomo.multiscaled)
            imgb = tomo.get_multiscale(bin_size)
        elif ts is None:
            # no multi-scale image, such as a tomogram created by the API
            bin_size = 1
            imgb = tomo.image
        else:
            raise ValueError(
                "Tomogram from a tilt series needs a coarse tomogram to be shown."
            )
        old_tomo = self._tomogram
        self._tomogram = tomo
        self.GeneralInfo._refer_tomogram(tomo)

        self._current_binsize = bin_size
        self._update_reference_image(imgb)
        if old_tomo is not tomo and (old_ts := old_tomo.tilt_series) is not None:
            # release the preprocessed tilt images of the old tilt series
            old_ts.release_cache()
        old_source = old_tomo.metadata.get("source", None)
        if old_source is not None and old_source != tomo.metadata.get("source", None):
            # delete old cache, because it will not be used anymore.
            _config.uncache_tomogram(old_source)

        # update viewer dimensions
        viewer.dims.axis_labels = ("z", "y", "x")
        self._set_default_dims_margin()
        change_viewer_focus(viewer, np.asarray(imgb.shape) / 2, imgb.scale.x)

        if fp := tomo._orig_or_read_path():
            _names = []
            for fp_each in fp.split(";"):
                parts = Path(fp_each).parts
                if len(parts) > 2:
                    _name_each = "…/" + Path(*parts[-2:]).as_posix()
                else:
                    _name_each = tomo.source.as_posix()
                _names.append(_name_each)
            _name = " + ".join(_names)
        else:
            _name = "Tomogram from unknown source"
        _Logger.print_html("<hr>")
        _Logger.print_html(f"<h2>{_name}</h2>")

        self.macro.clear_undo_stack()
        self.Overview.layers.clear()
        with self._pend_reset_choices():
            self._init_widget_state()
            self._init_layers()

            # backward compatibility
            if isinstance(filt, bool):
                if filt:
                    filt = ImageFilter.Lowpass
                else:
                    filt = None
            if filt is not None and not isinstance(imgb, ip.LazyImgArray):
                self.filter_reference_image(method=filt)
            if invert:
                self._invert_image_callback()()
        self.reset_choices()
        self.GeneralInfo.project_desc.value = ""  # clear the project description
        self._need_save = False
        self._macro_image_load_offset = len(self.macro)

        _spacing_range = self.default_config.spacing_range
        if tomo.scale >= _spacing_range.center / 2:
            _napari_show_info(
                f"Tomogram scale ({tomo.scale:.3f} nm/pixel) is too large to measure "
                f"lattice spacing of range {_spacing_range.astuple_rounded()}. Please "
                "use finer tomogram (or modify spline config if appropriate)."
            )

        self.events.tomogram_initialized.emit()

    def _show_coarse_tomogram(self, img: ip.ImgArray):
        """Show the coarse tomogram with the current filter and inversion."""
        filt = self._reserved_layers.ref_filter
        inverted = self._reserved_layers.ref_inverted
        self._update_reference_image(-img if inverted else img)
        self._reserved_layers.ref_inverted = inverted
        if filt is not None:
            self.filter_reference_image(*filt)

    def _set_default_dims_margin(self):
        """Set the default slice thickness (dims margins) of the viewer.

        Points layers with "rescale_spherical" projection mode (molecules, splines
        etc.) are only rendered if they are inside the thick slice. Margins are set
        to cover the default marker sizes. Image and labels layers are not affected
        because their projection mode is "none".
        """
        viewer = self.parent_viewer
        size_max = max(
            _config.get_config().point_size * 1.2,
            self._reserved_layers.prof._size_spline,
        )
        margin = (size_max / 2,) * viewer.dims.ndim
        viewer.dims.margin_left = margin
        viewer.dims.margin_right = margin

    def _translation_of_image(self, img: ip.ImgArray) -> "float | NDArray[np.float64]":
        """Position (nm) of the first voxel of a (binned) image of the tomogram.

        Images of the same grid as the coarse tomogram of the tilt series, such as the
        denoised or segmented ones, are at the same position as the coarse tomogram.
        Other images are considered to be binned from the bin-1 tomogram.
        """
        tomo = self.tomogram
        ts = tomo.tilt_series
        if (
            ts is not None
            and ts.reference is not None
            and img.shape == ts.reference.shape
            and np.isclose(img.scale.x, ts.reference.scale.x, rtol=1e-3, atol=0)
        ):
            return ts.reference_translation
        return tomo.multiscale_translation(img.scale.x / tomo.scale)

    def _update_reference_image(
        self,
        img: ip.ImgArray | ip.LazyImgArray,
    ):
        viewer = self.parent_viewer
        tr = self._translation_of_image(img)
        _is_lazy = isinstance(img, ip.LazyImgArray)
        self._reserved_layers.is_lazy = _is_lazy
        self._reserved_layers.ref_filter = None
        if _is_lazy:
            img = ip.zeros(img.shape, dtype=np.int8, like=img)
            img[0, [0, 0, 1, 1], [0, 1, 0, 1]] = 1
            img[1, [0, 0, 1, 1], [0, 1, 0, 1]] = 1
        # update image layer
        if self._reserved_layers.image not in viewer.layers:
            self._reserved_layers.reset_image(img, tr)
            with self._pend_reset_choices():
                viewer.add_layer(self._reserved_layers.image)
        else:
            self._reserved_layers.update_image(img, tr)
        for _layer in [self._reserved_layers.highlight, self._reserved_layers.plane]:
            if _layer in viewer.layers:
                viewer.layers.remove(_layer)
        self._reserved_layers.image.bounding_box.visible = _is_lazy

        # update overview
        if _is_lazy:
            self.Overview.image = np.zeros((1, 1), dtype=np.float32)
        else:
            self.Overview.image = img.max(axis="z")
        self.Overview.ylim = (0, img.shape[1])

    def _on_layer_removing(self, event: "Event"):
        # NOTE: To make recorded macro completely reproducible, removing molecules
        # from the viewer layer list must always be monitored.
        if self.parent_viewer is None:
            return  # may happen during cleanup
        layer: Layer = self.parent_viewer.layers[event.index]
        if (
            isinstance(layer, MoleculesLayer)
            and self.macro.active
            and layer.name != PREVIEW_LAYER_NAME  # ignore preview layer
        ):
            expr = mk.Mock(mk.symbol(self)).parent_viewer.layers[layer.name].expr
            undo = self._add_layers_future(layer)
            self.macro.append_with_undo(mk.Expr("del", [expr]), undo)

    def _on_molecules_layer_renamed(self, event: "Event"):
        """When layer name is renamed, record `ui.parent_viewer["old"].name = "new"`"""
        layer: MoleculesLayer = event.source
        if layer._undo_renaming or not self.macro.active:
            return
        old_name = layer._old_name
        new_name = layer.name
        assert old_name is not None
        viewer_ = mk.Mock(mk.symbol(self)).parent_viewer
        expr = mk.Expr(mk.Head.assign, [viewer_.layers[old_name].name.expr, layer.name])
        return self.macro.append_with_undo(
            expr,
            undo=lambda: layer._rename(old_name),
            redo=lambda: layer._rename(new_name),
        )

    def _on_layer_inserted(self, event: "Event"):
        layer: Layer = event.value
        layer.events.name.connect(self.reset_choices)
        if isinstance(layer, MoleculesLayer):
            layer.events.name.connect(self._on_molecules_layer_renamed)

    def _disconnect_layerlist_events(self):
        viewer = self.parent_viewer
        viewer.layers.events.removing.disconnect(self._on_layer_removing)
        viewer.layers.events.inserted.disconnect(self._on_layer_inserted)

    def _init_layers(self):
        viewer = self.parent_viewer
        self._disconnect_layerlist_events()

        # remove all the molecules layers
        _layers_to_remove = list[str]()
        for layer in viewer.layers:
            if isinstance(layer, MoleculesLayer | LandscapeSurface | InteractionVector):
                _layers_to_remove.append(layer.name)
            elif layer in (self._reserved_layers.prof, self._reserved_layers.work):
                _layers_to_remove.append(layer.name)

        with self._pend_reset_choices():
            for name in _layers_to_remove:
                layer: Layer = viewer.layers[name]
                viewer.layers.remove(layer)

            self._reserved_layers.init_layers()
            for layer in self._reserved_layers.to_be_removed:
                if layer in viewer.layers:
                    viewer.layers.remove(layer)

            viewer.add_layer(self._reserved_layers.prof)
            viewer.add_layer(self._reserved_layers.work)
            if self.spline_3d_interactor.visible:
                self.spline_3d_interactor._add_mouse_callback()
        self.GlobalProperties._init_text()
        self.reset_choices()

        # Connect layer events.
        viewer.layers.events.removing.connect(self._on_layer_removing)
        viewer.layers.events.inserted.connect(self._on_layer_inserted)

    @contextmanager
    def _pend_reset_choices(self):
        """Temporarily disable the reset_choices method for better performance."""
        reset_choices = self.reset_choices
        self.reset_choices = lambda *_: None
        try:
            yield
        finally:
            self.reset_choices = reset_choices

    def _highlight_spline(self):
        i = self.SplineControl.num
        if i is None:
            return

        for layer in self.Overview.layers:
            if f"spline-{i}" in layer.name:
                layer.color = SplineColor.SELECTED
            else:
                layer.color = SplineColor.DEFAULT

        self._reserved_layers.highlight_spline(i)

    def _update_global_properties_in_widget(self):
        """Show global property values in widgets."""
        i = self.SplineControl.num
        if i is None:
            return
        self.GlobalProperties._set_text(self.splines[i])

    def _update_local_properties_in_widget(self, *, replot: bool = False):
        i = self.SplineControl.num
        tomo = self.tomogram
        if i is None or i >= len(tomo.splines):
            return
        j = self.SplineControl.pos
        spl = tomo.splines[i]
        if spl.props.has_loc([H.spacing, H.twist, H.npf, H.start]):
            self.LocalProperties._set_text(spl, j)
        else:
            self.LocalProperties._init_plot()
            self.LocalProperties._init_text()
        if replot:
            self.LocalProperties._plot_properties(spl)

    def _add_spline_to_images(self, spl: CylSpline, i: int):
        scale = self._reserved_layers.scale
        fit = self._reserved_layers.add_spline(i, spl)
        self.Overview.add_curve(
            fit[:, 2] / scale,
            fit[:, 1] / scale,
            color=SplineColor.DEFAULT,
            lw=2,
            name=f"spline-{i}",
            antialias=True,
        )
        self._set_orientation_marker(i)

    def _set_orientation_marker(self, idx: int):
        spl = self.tomogram.splines[idx]
        return self._reserved_layers.set_orientation(idx, spl.orientation)

    def _update_splines_in_images(self, _=None):
        """Refresh splines in overview canvas and napari canvas."""
        self.Overview.layers.clear()
        self._reserved_layers.prof.data = []
        scale = self._reserved_layers.scale
        for i, spl in enumerate(self.tomogram.splines):
            self._add_spline_to_images(spl, i)
            if spl._anchors is None:
                continue
            coords = spl.map()
            self.Overview.add_scatter(
                coords[:, 2] / scale,
                coords[:, 1] / scale,
                color=SplineColor.DEFAULT,
                symbol="x",
                lw=2,
                size=10,
                name=f"spline-{i}-anc",
            )
        self._highlight_spline()

    def _refer_spline_config(self, cfg: SplineConfig):
        """Update GUI states that are related to global variables."""
        self.config_edit.Header.config_current.value = cfg
        fgui = get_function_gui(self.set_spline_props)
        fgui.npf.min, fgui.npf.max = cfg.npf_range.astuple()
        fgui.npf.value = int(cfg.npf_range.center)
        fgui.npf.value = None

        # update GUI default values
        fgui = get_function_gui(self.simulator.generate_molecules)
        fgui.spacing.value = cfg.spacing_range.center
        fgui.twist.value = cfg.twist_range.center
        fgui.npf.value = int(cfg.npf_range.center)

        for method in [
            self.map_monomers,
            self.map_monomers_with_extensions,
            self.map_along_pf,
            self.map_along_spline,
            self.map_along_spline_helical_symmetry,
        ]:
            get_function_gui(method)["orientation"].value = cfg.clockwise


############################################################################################
#   Other helper functions
############################################################################################


def _filter_macro_for_reanalysis(macro_expr: mk.Expr, ui_sym: mk.Symbol):
    _manual_operations = {
        "open_image",
        "open_image_with_reference",
        "open_tilt_series",
        "open_tilt_series_with_reference",
        "register_path",
        "load_splines",
        "load_molecules",
        "delete_spline",
        "add_multiscale",
        "set_multiscale",
        "spline_fitter.fit",
    }
    exprs = list[mk.Expr]()
    breaked_line: mk.Expr | None = None
    if len(macro_expr.args) == 0:
        raise ValueError("Macro is empty.")
    for line_id, line in enumerate(macro_expr.args):
        if line.head is not mk.Head.call:
            breaked_line = line
            break
        _fn, *_ = line.split_call()
        if _fn.head is not mk.Head.getattr:
            breaked_line = line
            break
        first, *attrs = _fn.split_getattr()
        if first != ui_sym:
            breaked_line = line
            break
        func_full_name = ".".join(map(str, attrs))
        if line_id == 0 and func_full_name not in (
            "open_image",
            "open_image_with_reference",
            "open_tilt_series",
            "open_tilt_series_with_reference",
        ):
            raise ValueError("The first line of macro must be `ui.open_image`.")
        if func_full_name not in _manual_operations:
            breaked_line = line
            break
        exprs.append(line)
    if breaked_line is not None:
        exprs.append(mk.Expr(mk.Head.comment, [str(breaked_line) + " ... break here."]))

    return mk.Expr(mk.Head.block, exprs)


def _remove_config_kwargs(macro: mk.Macro) -> mk.Macro:
    macro_args_new = []
    for line in macro.args:
        if line.head is mk.Head.comment:
            continue
        _fn, _args, _kwargs = line.split_call()
        if "config" in _kwargs:
            _kwargs.pop("config")
        line_new = mk.Expr.unsplit_call(_fn, _args, _kwargs)
        macro_args_new.append(line_new)
    return mk.Macro(macro_args_new)


def _assert_source_spline_exists(layer: MoleculesLayer) -> "CylSpline":
    if (spl := layer.source_spline) is None:
        raise ValueError(f"Cannot find the source spline of layer {layer.name!r}.")
    return spl


def _norm_npf_prior(
    monomer_diameter_prior: float | None,
    spl: "CylSpline",
    sd: float = 2.0,
    radius: nm | None = None,
):
    if monomer_diameter_prior is None:
        npf_prior_mean_sd = None
    else:
        if radius is None:
            radius = spl.radius
        mean = np.pi * radius * 2 / monomer_diameter_prior
        npf_prior_mean_sd = (mean, sd)
    return npf_prior_mean_sd


def _check_params_local_cft(
    radius: str,
    splines: list[int],
    tomo: CylTomogram,
    interval: nm | None,
):
    match radius:
        case "global":
            for i in splines:
                if tomo.splines[i].radius is None:
                    raise ValueError(
                        f"Global Radius of {i}-th spline is not measured yet. Please "
                        "measure the radius first from `Analysis > Radius`."
                    )
        case "local":
            for i in splines:
                if not tomo.splines[i].props.has_loc(H.radius):
                    raise ValueError(
                        f"Local Radius of {i}-th spline is not measured yet. Please "
                        "measure the radius first from `Analysis > Radius`."
                    )
            if interval is not None:
                raise ValueError(
                    "With `interval`, local radius values will be dropped. Please "
                    "set `radius='global'` or `interval=None`."
                )
        case _:
            raise ValueError(f"radius must be 'local' or 'global', got {radius!r}.")


def _is_dummy_tomogram(ui: "CylindraMainWidget") -> bool:
    if ui.tomogram.is_dummy:
        _Logger.print("No tomogram is loaded. Skip this operation.")
        return True
    return False


def _mole_to_mask(mole: Molecules, size: float, shape: tuple[int, int, int]):
    return MoleculesLayer(mole, size=size).to_mask(shape=shape)


def _unique_dtype(to_be_updated: list[tuple[CylSpline, pl.Series | None]]):
    dtypes = {ser.dtype for _, ser in to_be_updated if ser is not None}
    if len(dtypes) > 1:
        raise ValueError(f"Segment values have different data types: {dtypes!r}")
    elif len(dtypes) == 0:
        raise ValueError("No valid segment data to be updated.")
    return dtypes.pop()


def _check_arg_given(a: str, name: str):
    if a == "":
        raise ValueError(f"Argument {name!r} must be given.")


def _safe_concat_global_props(tomo: CylTomogram, splines: list[int]):
    dfs = [tomo.splines[i].props.glob for i in splines]
    common_columns = set(dfs[0].columns)
    for df in dfs[1:]:
        common_columns &= set(df.columns)
    # reorder
    common_columns = [col for col in dfs[0].columns if col in common_columns]
    dfs = [df.select(common_columns) for df in dfs]
    df = pl.concat(dfs, how="vertical_relaxed").to_pandas().astype(object).transpose()
    df.columns = [f"Spline-{i}" for i in splines]
    return df
