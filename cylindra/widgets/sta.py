import re
import tempfile
import weakref
from contextlib import suppress
from enum import Enum
from typing import TYPE_CHECKING, Annotated, Any, Literal

import impy as ip
import matplotlib.pyplot as plt
import napari
import numpy as np
import polars as pl
from acryo import Molecules, alignment, pipe
from acryo.loader import LoaderBase
from magicclass import (
    MagicTemplate,
    abstractapi,
    do_not_record,
    field,
    impl_preview,
    magicclass,
    magicmenu,
    magictoolbar,
    nogui,
    set_design,
    set_preprocessor,
    vfield,
)
from magicclass.ext.dask import dask_thread_worker as dask_worker
from magicclass.logging import getLogger
from magicclass.types import Optional, Path
from magicclass.undo import undo_callback
from magicclass.utils import thread_worker
from magicclass.widgets import HistoryFileEdit, ToggleButtons
from magicgui.types import Separator

from cylindra import (
    _config,
    _image_gen,
    _shared_doc,
    cylalign,
    cylmeasure,
    template_free,
    utils,
    widget_utils,
)
from cylindra._napari import LandscapeSurface
from cylindra.components import CylSpline
from cylindra.components.landscape import Landscape
from cylindra.components.seam_search import (
    BooleanSeamSearcher,
    CorrelationSeamSearcher,
    ManualSeamSearcher,
    TiltScoreSeamSearcher,
    prep_seam_search_input,
)
from cylindra.components.spline import SplineConfig
from cylindra.components.tomogram._tilt_series import AverageNormalizer
from cylindra.const import (
    ALN_SUFFIX,
    ANNEALING_RESULT,
    INTERPOLATION_CHOICES,
    LANDSCAPE_PREFIX,
    SEAM_SEARCH_RESULT,
    FileFilter,
    Ori,
    nm,
)
from cylindra.const import MoleculesHeader as Mole
from cylindra.const import PropertyNames as H
from cylindra.types import MoleculesLayer
from cylindra.widget_utils import (
    DistExprStr,
    PolarsExprStr,
    PolarsExprStrOrScalar,
    capitalize,
    timer,
)
from cylindra.widgets import _annealing
from cylindra.widgets import _progress_desc as _pdesc
from cylindra.widgets._annotated import (
    BinSizeType,
    FSCFreq,
    LandscapeLayerType,
    MoleculesLayersType,
    MoleculesLayerType,
    PlusOrMinusType,
    SplinesType,
    SplineType,
    assert_layer,
    assert_list_of_layers,
)
from cylindra.widgets._process_template import TemplateImage
from cylindra.widgets._widget_ext import MultiFileEdit, RotationsEdit
from cylindra.widgets.subwidgets._child_widget import ChildWidget

if TYPE_CHECKING:
    from acryo.loader import ExtractedSubvolumeLoader
    from acryo.projection import TiltSeries
    from dask.array.core import Array
    from napari.layers import Image
    from numpy.typing import NDArray

    from cylindra.components.landscape import AnnealingResult
    from cylindra.components.tomogram._tilt_series import TiltSeriesSource


def _get_template_shape(
    self: "SubtomogramAveraging", size: nm | None, others: dict
) -> nm:
    if size is not None:
        return size
    if "template_path" in others:
        # for `calculate_fsc`
        main = self._get_main()
        loader = main.tomogram.get_subtomogram_loader(Molecules.empty())
        template, mask = loader.normalize_input(
            template=self.params._norm_template_param(
                others.get("template_path"), allow_none=True
            ),
            mask=self.params._get_mask(params=others.get("mask_params")),
        )
        _size = max(template.shape) * loader.scale
    else:
        _size = max(self._get_shape_in_nm(size))
    return _size


def _deprecate_mask_params(kwargs: dict):
    if "mask_params" in kwargs:
        p = kwargs.pop("mask_params", None)
        _Logger.warning(
            f"The 'mask_params' argument no longer has any effect (got {p!r})",
        )
    return kwargs


def _deprecate_align_averaged_params(kwargs: dict):
    if "rotations" in kwargs:
        p = kwargs.pop("rotations")
        _Logger.warning(
            "The 'rotations' argument no longer has any effect, because the rotation "
            f"is determined by the shift along the cylinder surface (got {p!r})",
        )
    return _deprecate_mask_params(kwargs)


_PathOrNone = str | Path | None
_PathOrPathsOrNone = str | Path | list[str | Path] | None

# annotated types
_CutoffFreq = Annotated[float, {"min": 0.0, "max": 1.0, "step": 0.05}]
_Rotations = Annotated[
    tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    {"widget_type": RotationsEdit},
]
_MaxShifts = Annotated[
    tuple[nm, nm, nm],
    {
        "options": {"max": 10.0, "step": 0.1},
        "label": "max shifts (nm)",
    },
]
_MaxRotations = Annotated[
    tuple[float, float, float],
    {
        "options": {"max": 180.0, "step": 0.1},
        "label": "max rotations (ZYX deg)",
    },
]
_SubVolumeSize = Annotated[
    Optional[nm],
    {
        "text": "use template or mask shape",
        "options": {"value": 12.0, "max": 100.0},
        "label": "size (nm)",
        "validator": _get_template_shape,
    },
]
_DistRangeLon = Annotated[
    tuple[DistExprStr, DistExprStr],
    {"label": "longitudinal range (nm)"},
]
_DistRangeLat = Annotated[
    tuple[DistExprStr, DistExprStr],
    {"label": "lateral range (nm)"},
]
_AngleMaxLon = Annotated[
    float, {"max": 90.0, "step": 0.5, "label": "maximum angle (deg)"}
]
_AngleMinLon = Annotated[float, {"min": -90, "max": 0.0, "step": 0.5}]
_AngleRange = Annotated[
    tuple[_AngleMinLon, _AngleMaxLon],
    {"label": "angle range (deg)"},
]
_MinNumMoleculesPerClass = Annotated[
    Optional[int],
    {
        "options": {"min": 1, "max": 1000000, "value": 500},
        "text": "Use all molecules",
        "label": "Min molecules/class",
    },
]
_SeedType = Annotated[
    int,
    {
        "min": 0,
        "max": 1_000_000,
        "step": 1,
    },
]

# choices
METHOD_CHOICES = (
    ("Phase Cross Correlation", "pcc"),
    ("Normalized Cross Correlation", "ncc"),
    ("Zero-mean Normalized Cross Correlation", "zncc"),
)
_Logger = getLogger("cylindra")
_Logger.widget._image_default_width = 520


def _get_alignment(method: str) -> "type[alignment.BaseAlignmentModel]":
    match method:
        case "zncc":
            return alignment.ZNCCAlignment
        case "ncc":
            return alignment.NCCAlignment
        case "pcc":
            return alignment.PCCAlignment
        case _:  # pragma: no cover
            raise ValueError(f"Method {method!r} is unknown.")


class TemplateChoice(Enum):
    last_average = "Use last averaged image"
    from_file = "From file"
    from_files = "From files"


class MaskChoice(Enum):
    no_mask = "no mask"
    blur_template = "blur template"
    from_file = "from file"
    spherical = "spherical"
    cylinder = "cylinder"


def _prep_mask_coords(shape):
    lz, ly, lx = shape
    zz, yy, xx = np.indices((lz, ly, lx), dtype=np.float32)
    zz -= (lz - 1) / 2
    yy -= (ly - 1) / 2
    xx -= (lx - 1) / 2
    return zz, yy, xx


@pipe.converter_function
def spherical_mask(
    img: "NDArray[np.float32]",
    scale: nm,
    radius: nm,
    sigma: nm = 0.8,
) -> "NDArray[np.float32]":
    """Generate a spherical soft mask that matches the input image shape."""
    zz, yy, xx = _prep_mask_coords(img.shape)
    binary = zz**2 + yy**2 + xx**2 <= (radius / scale) ** 2
    return pipe.gaussian_smooth(sigma).convert(binary, scale)


@pipe.converter_function
def cylinder_mask(
    img: "NDArray[np.float32]",
    scale: nm,
    radius_min: nm,
    radius_max: nm,
    length: nm,
    sigma: nm = 0.8,
) -> "NDArray[np.float32]":
    """Generate a cylindrical soft mask that matches the input image shape."""
    zz, yy, xx = _prep_mask_coords(img.shape)
    rr2 = yy**2 + xx**2
    binary = (
        (zz**2 <= (length / scale / 2) ** 2)
        & (rr2 >= (radius_min / scale) ** 2)
        & (rr2 <= (radius_max / scale) ** 2)
    )
    return pipe.gaussian_smooth(sigma).convert(binary, scale)


def _drop_kind(d: dict[str, Any]) -> dict[str, Any]:
    out = d.copy()
    out.pop("kind", None)
    return out


def _choice_getter(method_name: str, dtype_kind: str = ""):
    def _get_choice(self: "SubtomogramAveraging", w=None) -> list[str]:
        # don't use get_function_gui. It causes RecursionError.
        gui = self[method_name].mgui
        if gui is None or gui.layer.value is None:
            return []
        features = gui.layer.value.features
        if dtype_kind == "":
            return features.columns
        return [c for c in features.columns if features[c].dtype.kind in dtype_kind]

    _get_choice.__qualname__ = "SubtomogramAveraging._get_choice"
    return _get_choice


@magicclass(layout="horizontal", widget_type="groupbox", visible=False, record=False)
class MaskParameters(MagicTemplate):
    """Parameters for soft mask creation.

    Soft mask creation has three steps.
    (1) Create binary mask by applying thresholding to the template image.
    (2) Morphological dilation of the binary mask.
    (3) Gaussian filtering the mask.

    Attributes
    ----------
    dilate_radius : nm
        Radius of dilation (nm) applied to binarized template.
    sigma : nm
        Standard deviation (nm) of Gaussian blur applied to the edge of binary image.
    """

    dilate_radius = vfield(0.3, record=False).with_options(min=-20, max=20, step=0.1)
    sigma = vfield(0.8, record=False).with_options(max=20, step=0.1)

    def _to_params(self) -> tuple[nm, nm]:
        return (self.dilate_radius, self.sigma)


@magicclass(layout="horizontal", widget_type="frame", visible=False, record=False)
class mask_path(MagicTemplate):
    """Path to the mask image."""

    mask_path = vfield(Path.Read[FileFilter.IMAGE])

    def _to_params(self) -> Path:
        return self.mask_path


@magicclass(layout="horizontal", widget_type="groupbox", visible=False, record=False)
class SphericalParameters(MagicTemplate):
    """Parameters for spherical mask creation.

    Attributes
    ----------
    radius : nm
        Radius of the sphere (nm).
    sigma : nm
        Standard deviation (nm) of Gaussian blur applied to the edge of the sphere.
    """

    radius = vfield(2.0, record=False).with_options(min=0, max=50, step=0.05)
    sigma = vfield(0.8, record=False).with_options(max=20, step=0.1)

    def _to_params(self) -> dict[str, Any]:
        return {"kind": "spherical", "radius": self.radius, "sigma": self.sigma}


@magicclass(widget_type="groupbox", visible=False, record=False)
class CylinderParameters(MagicTemplate):
    """Parameters for cylindrical mask creation.

    Attributes
    ----------
    radius : tuple[nm, nm]
        Minimum and maximum radius of the cylinder (nm).
    length : nm
        Axial length of the cylinder (nm).
    sigma : nm
        Standard deviation (nm) of Gaussian blur applied to the edge of the cylinder.
    """

    radius = vfield((0.0, 15.0)).with_options(
        options={"min": 0, "max": 100, "step": 0.1}
    )

    @magicclass(layout="horizontal", properties={"margins": (0, 0, 0, 0)})
    class OtherParams(MagicTemplate):
        length = abstractapi()
        sigma = abstractapi()

    length = vfield(12.0, location=OtherParams).with_options(min=0.1, max=200, step=0.1)
    sigma = vfield(0.8, location=OtherParams).with_options(max=20, step=0.1)

    def _to_params(self) -> dict[str, Any]:
        return {
            "kind": "cylinder",
            "radius_min": self.radius[0],
            "radius_max": self.radius[1],
            "length": self.length,
            "sigma": self.sigma,
        }


@magicmenu
class Averaging(MagicTemplate):
    """Average subtomograms."""

    extract_subtomograms = abstractapi()
    sep0 = Separator
    average_all = abstractapi()
    average_subset = abstractapi()
    average_groups = abstractapi()
    average_filtered = abstractapi()


@magicmenu
class STAnalysis(MagicTemplate):
    """Analysis of subtomograms."""

    calculate_correlation = abstractapi()
    calculate_fsc = abstractapi()
    classify_em = abstractapi()
    classify_em_template_free = abstractapi()
    sep0 = Separator

    calculate_signal_noise_profiles = abstractapi()
    detect_defects = abstractapi()

    @magicmenu(name="Seam search")
    class SeamSearch(MagicTemplate):
        seam_search = abstractapi()
        seam_search_on_tilt = abstractapi()
        seam_search_by_feature = abstractapi()
        seam_search_manually = abstractapi()

    sep1 = Separator
    save_last_average = abstractapi()


@magicmenu
class Alignment(MagicTemplate):
    """Alignment of subtomograms."""

    align_averaged = abstractapi()
    align_all = abstractapi()
    align_all_template_free = abstractapi()
    sep0 = Separator
    align_all_viterbi = abstractapi()
    align_all_rma = abstractapi()
    align_all_rfa = abstractapi()
    align_all_mt_rma = abstractapi()
    save_annealing_scores = abstractapi()
    sep1 = Separator
    TemplateImage = TemplateImage
    sep2 = Separator
    fit_spline_rfa = abstractapi()
    align_tilt_series = abstractapi()
    refine_tilt_series = abstractapi()


@magicmenu
class LandscapeMenu(MagicTemplate):
    """Construct and analyze correlation landscape."""

    construct_landscape = abstractapi()
    run_align_on_landscape = abstractapi()
    run_viterbi_on_landscape = abstractapi()
    run_rma_on_landscape = abstractapi()
    run_rfa_on_landscape = abstractapi()
    sep0 = Separator
    remove_landscape_outliers = abstractapi()
    normalize_landscape = abstractapi()


@magicclass(record=False, properties={"margins": (0, 0, 0, 0)})
class StaParameters(MagicTemplate):
    """Parameters for subtomogram averaging/alignment.

    Attributes
    ----------
    template_path : Path
        Path to the template (reference) image file, or layer name of reconstruction.
    mask_path : str
        Select how to create a mask.
    """

    template_choice = vfield(TemplateChoice.from_file, label="Template")
    avg_info = field("No image", label="info").with_options(
        visible=False, enabled=False
    )
    template_path = field(
        Path.Read[FileFilter.IMAGE], widget_type=HistoryFileEdit, label="path"
    )
    template_paths = field(
        list[Path], widget_type=MultiFileEdit, label="paths"
    ).with_options(filter=FileFilter.IMAGE, visible=False)

    mask_choice = vfield(MaskChoice.no_mask, label="Mask")
    params = field(MaskParameters, name="blur parameters")
    mask_path = field(mask_path)
    params_spherical = field(SphericalParameters, name="sphere parameters")
    params_cylinder = field(CylinderParameters, name="cylinder parameters")

    _last_average: ip.ImgArray | None = None  # the global average result
    _viewer: "napari.Viewer | None" = None

    def __post_init__(self):
        self._template: ip.ImgArray | None = None

        # load history
        line = self.template_path
        for fp in _config.get_template_path_hist():
            if fp.exists():
                line.append_history(str(fp))

        self.min_width = 350

    @template_choice.connect
    def _on_template_switch(self):
        v = self.template_choice
        self.avg_info.visible = v is TemplateChoice.last_average
        self.template_path.visible = v is TemplateChoice.from_file
        self.template_paths.visible = v is TemplateChoice.from_files

    @mask_choice.connect
    def _on_mask_switch(self):
        v = self.mask_choice
        self.params.visible = v is MaskChoice.blur_template
        self.mask_path.visible = v is MaskChoice.from_file
        self.params_spherical.visible = v is MaskChoice.spherical
        self.params_cylinder.visible = v is MaskChoice.cylinder

    def _set_last_average(self, img: ip.ImgArray):
        assert img.ndim in (3, 4)
        StaParameters._last_average = img
        self.avg_info.value = f"Image of shape {tuple(img.shape)}"

    def _save_history(self):
        try:
            line = self.template_path
            _hist = [str(p) for p in line.get_history()[-20:]]
            _config.set_template_path_hist(_hist)
        except Exception:
            pass

    def _norm_template_param(
        self,
        path: _PathOrPathsOrNone = None,
        allow_none: bool = False,
        allow_multiple: bool = False,
    ) -> pipe.ImageProvider:
        if path is None:
            if (avg := StaParameters._last_average) is None:
                if allow_none:
                    return None
                raise ValueError("No average image available.")
            if avg.ndim == 3:
                return pipe.from_array(avg, avg.scale.x)
            elif avg.ndim == 4:
                if not allow_multiple:
                    raise ValueError(
                        "Cannot provide multiple template images, but the last average "
                        "image has multiple images."
                    )
                return pipe.from_arrays(list(avg), avg.scale.x)
            raise ValueError(f"Invalid shape of average image: {avg.shape}.")
        elif isinstance(path, (str, Path)):
            path = Path(path)
            self._save_history()
            if path.is_dir():
                if allow_none:
                    return None
                raise ValueError(f"Template image must be a file, got {path}.")
            return pipe.from_file(path)
        else:
            if not allow_multiple:
                raise ValueError(f"Cannot provide multiple template images: {path}.")
            return pipe.from_files(path)

    def _get_template_input(
        self, allow_multiple: bool = False
    ) -> None | Path | list[Path]:
        match self.template_choice:
            case TemplateChoice.last_average:
                return None
            case TemplateChoice.from_file:
                return Path(self.template_path.value)
            case TemplateChoice.from_files:
                if not allow_multiple:
                    raise ValueError("Cannot provide multiple template images.")
                out = self.template_paths.value
                if len(out) == 0:
                    raise ValueError("No template image provided.")
                elif len(out) == 1:
                    return Path(out[0])
                return [Path(f) for f in out]
            case v:  # pragma: no cover
                raise ValueError(f"Unknown template choice: {v!r}")

    def _get_mask_params(self, params=None) -> str | tuple[nm, nm] | None:
        match self.mask_choice:
            case MaskChoice.no_mask:
                params = None
            case MaskChoice.blur_template:
                params = self.params._to_params()
            case MaskChoice.from_file:
                params = self.mask_path._to_params()
            case MaskChoice.spherical:
                params = self.params_spherical._to_params()
            case MaskChoice.cylinder:
                params = self.params_cylinder._to_params()
            case v:  # pragma: no cover
                raise ValueError(f"Unknown mask choice: {v!r}")
        return params

    _sentinel = object()

    def _get_mask(self, params: "str | tuple[nm, nm] | None" = _sentinel):
        if params is self._sentinel:
            params = self._get_mask_params()
        if params is None:
            return None
        elif isinstance(params, tuple):
            radius, sigma = params
            return pipe.soft_otsu(radius=radius, sigma=sigma)
        elif isinstance(params, dict):
            match params.get("kind"):
                case "spherical":
                    return spherical_mask(**_drop_kind(params))
                case "cylinder":
                    return cylinder_mask(**_drop_kind(params))
                case _:  # pragma: no cover
                    raise ValueError(f"Unknown mask kind: {params.get('kind')!r}")
        else:
            return pipe.from_file(params)

    def _show_reconstruction(
        self,
        image: ip.ImgArray | ip.LazyImgArray,
        name: str,
        store: bool = True,
        threshold: float | None = None,
    ) -> "Image":
        if StaParameters._viewer is not None:
            try:
                # This line will raise RuntimeError if viewer window had been closed by user.
                StaParameters._viewer.window.activate()
            except (RuntimeError, AttributeError):
                StaParameters._viewer = None
        if StaParameters._viewer is None:
            from cylindra.widgets.subwidgets import Volume

            if qt_window := getattr(self.parent_viewer.window, "_qt_window", None):
                show = qt_window.isVisible()
            else:
                show = False
            StaParameters._viewer = viewer = napari.Viewer(
                title=name,
                axis_labels=("z", "y", "x"),
                ndisplay=3,
                show=show,
            )
            Volume(viewer)
            viewer.window.resize(720, 600)
            viewer.window.activate()
            with suppress(Exception):  # napari>=0.6.0
                viewer.camera.orientation = ("away", "down", "right")
        if store and isinstance(image, ip.ImgArray):
            self._set_last_average(image)
        return widget_utils.add_image_to_sub_viewer(
            StaParameters._viewer, image, name=name, threshold=threshold
        )


@magicclass(widget_type="scrollable", use_native_menubar=False)
@_shared_doc.update_cls
class SubtomogramAveraging(ChildWidget):
    """Widget for subtomogram averaging."""

    AveragingMenu = field(Averaging, name="Averaging")
    STAnalysisMenu = field(STAnalysis, name="Analysis")
    AlignmentMenu = field(Alignment, name="Alignment")
    LandscapeMenu = field(LandscapeMenu, name="Landscape")
    params = field(StaParameters)

    @property
    def sub_viewer(self) -> "napari.Viewer | None":
        """The napari viewer for subtomogram averaging."""
        return StaParameters._viewer

    def _template_param(self, *_) -> Path | None:  # for bind
        return self.params._get_template_input(allow_multiple=False)

    def _template_params(self, *_) -> Path | list[Path] | None:  # for bind
        return self.params._get_template_input(allow_multiple=True)

    def _get_mask_params(self, *_):  # for bind
        return self.params._get_mask_params()

    def _get_template_image(self) -> ip.ImgArray:
        scale = self._get_dummy_loader().scale
        template = self.params._norm_template_param(
            self._template_params(),
            allow_none=False,
            allow_multiple=True,
        ).provide(scale)
        if isinstance(template, list):
            template = ip.asarray(np.stack(template, axis=0), axes="pzyx")
        else:
            template = ip.asarray(template, axes="zyx")
        return template.set_scale(zyx=scale, unit="nm")

    def _get_mask_image(self, template_params) -> ip.ImgArray:
        loader = self._get_dummy_loader()
        _, mask = loader.normalize_input(
            self.params._norm_template_param(
                template_params, allow_none=True, allow_multiple=True
            ),
            self.params._get_mask(),
        )
        if mask is None:
            raise ValueError("Mask is None.")
        return ip.asarray(mask, axes="zyx").set_scale(zyx=loader.scale, unit="nm")

    @magictoolbar
    class STATools(MagicTemplate):
        show_template = abstractapi()
        show_template_original = abstractapi()
        show_mask = abstractapi()

    @set_design(icon="ic:baseline-view-in-ar", location=STATools)
    @do_not_record
    def show_template(self):
        """Load and show template image in the scale of the tomogram."""
        template = self._get_template_image()
        self._show_rec(template, name="Template image", store=False)

    @set_design(icon="material-symbols:view-in-ar", location=STATools)
    @do_not_record
    def show_template_original(self):
        """Load and show template image in the original scale."""
        _input = self._template_params()
        if _input is None:
            raise ValueError("No template path provided.")
        elif isinstance(_input, Path):
            self._show_rec(ip.imread(_input), name="Template image", store=False)
        else:
            for i, fp in enumerate(_input):
                img = ip.imread(fp)
                self._show_rec(img, name=f"Template image [{i}]", store=False)

    @set_design(icon="fluent:shape-organic-20-filled", location=STATools)
    @do_not_record
    def show_mask(self):
        """Load and show mask image in the scale of the tomogram."""
        mask = self._get_mask_image(self._template_params())
        self._show_rec(mask, name="Mask image", store=False, threshold=0.5)

    @property
    def last_average(self) -> "ip.ImgArray | None":
        """Last averaged image if exists."""
        return StaParameters._last_average

    def _get_shape_in_nm(self, default: int | None = None) -> tuple[nm, nm, nm]:
        if default is None:
            tmp = self._get_template_image()
            return tuple(np.array(tmp.sizesof("zyx")) * tmp.scale.x)
        else:
            return (default,) * 3

    @thread_worker.callback
    def _show_rec(self, img: ip.ImgArray, name: str, store=True, threshold=None):
        return self.params._show_reconstruction(img, name, store, threshold=threshold)

    def _get_loader(
        self,
        binsize: int,
        molecules: Molecules,
        shape: tuple[nm, nm, nm] = None,
        order: int = 1,
    ) -> LoaderBase:
        """
        Returns proper subtomogram loader, template image and mask image that matche the
        bin size.
        """
        return self._get_main().tomogram.get_subtomogram_loader(
            molecules,
            binsize=binsize,
            order=order,
            output_shape=shape,
        )

    def _get_dummy_loader(self):
        return self._get_loader(binsize=1, molecules=Molecules.empty())

    def _get_available_binsize(self, _=None) -> list[tuple[str, int]]:
        return self._get_main()._get_available_binsize()

    @set_design(text="Extract subtomograms", location=Averaging)
    @dask_worker.with_progress(desc=_pdesc.fmt_layers("Extract subtomograms of {!r}"))
    def extract_subtomograms(
        self,
        layers: MoleculesLayersType,
        size: _SubVolumeSize = None,
        interpolation: Annotated[int, {"choices": INTERPOLATION_CHOICES}] = 1,
        bin_size: BinSizeType = 1,
        compute: bool = False,
    ):
        """Extract subtomograms around molecules in the selected layer(s).

        Extracted 3D images will be sent to the sub-viewer. Note that this extraction
        operation is NOT needed for subsequent averaging/alignment operations, as they
        internally extract subtomograms by themselves.

        Parameters
        ----------
        {layers}{size}{interpolation}{bin_size}
        compute : bool, default: False
            If True, the subtomograms will be computed immediately, and in-memory data
            will be sent to the sub-viewer.
        """
        layers = assert_list_of_layers(layers, self.parent_viewer)
        parent = self._get_main()
        tomo = parent.tomogram
        shape = self._get_shape_in_nm(size)
        loader = tomo.get_subtomogram_loader(
            _concat_molecules(layers), shape, binsize=bin_size, order=interpolation
        )
        subtomos = ip.lazy.asarray(loader.construct_dask(), axes="pzyx")
        if compute:
            subtomos = subtomos.compute()
        return self._show_rec.with_args(
            subtomos, f"[Subtomos]{_avg_name(layers)}", store=False
        )

    @set_design(text="Average all molecules", location=Averaging)
    @dask_worker.with_progress(desc=_pdesc.fmt_layers("Subtomogram averaging of {!r}"))
    def average_all(
        self,
        layers: MoleculesLayersType,
        size: _SubVolumeSize = None,
        interpolation: Annotated[int, {"choices": INTERPOLATION_CHOICES}] = 1,
        bin_size: BinSizeType = 1,
        wedge_weighting: bool = True,
    ):
        """Subtomogram averaging using all the molecules in the selected layer(s).

        If multiple layers are selected, subtomograms around all the molecules will
        be averaged.

        Parameters
        ----------
        {layers}{size}{interpolation}{bin_size}{wedge_weighting}
        """
        t0 = timer()
        layers = assert_list_of_layers(layers, self.parent_viewer)
        parent = self._get_main()
        tomo = parent.tomogram
        shape = self._get_shape_in_nm(size)
        loader = tomo.get_subtomogram_loader(
            _concat_molecules(layers), shape, binsize=bin_size, order=interpolation
        )
        avg = loader.order_optimize().average(wedge_weighting=wedge_weighting)
        img = ip.asarray(_normalize_average(avg, loader), axes="zyx")
        img.set_scale(zyx=loader.scale, unit="nm")
        t0.toc()
        _Logger.print_html(
            f"{loader.molecules.count()} molecules. Image size: {shape[0]:.2f} nm ({img.shape[0]} pixel)"
        )
        return self._show_rec.with_args(img, f"[AVG]{_avg_name(layers)}")

    @set_design(text="Average subset of molecules", location=Averaging)
    @dask_worker.with_progress(desc=_pdesc.fmt_layers("Subtomogram averaging (subset) of {!r}"))  # fmt: skip
    def average_subset(
        self,
        layers: MoleculesLayersType,
        size: _SubVolumeSize = None,
        method: Literal["steps", "first", "last", "random"] = "steps",
        number: int = 64,
        bin_size: BinSizeType = 1,
        wedge_weighting: bool = True,
    ):
        """Subtomogram averaging using a subset of subvolumes.

        If multiple layers are selected, subtomograms around all the molecules will
        be concatenated before choosing a subset.

        Parameters
        ----------
        {layers}{size}
        method : str, optional
            How to choose subtomogram subset.
            (1) steps: Each 'steps' subtomograms from the tip of spline.
            (2) first: First subtomograms.
            (3) last: Last subtomograms.
            (4) random: choose randomly.
        number : int, default
            Number of subtomograms to use.
        {bin_size}{wedge_weighting}
        """
        t0 = timer()
        layers = assert_list_of_layers(layers, self.parent_viewer)
        parent = self._get_main()
        molecules = _concat_molecules(layers)
        nmole = len(molecules)
        shape = self._get_shape_in_nm(size)
        sl = _get_slice_for_average_subset(method, nmole, number)
        mole = molecules.subset(sl)
        loader = parent.tomogram.get_subtomogram_loader(
            mole, shape, binsize=bin_size, order=1
        ).order_optimize()
        avg = loader.average(wedge_weighting=wedge_weighting)
        img = ip.asarray(_normalize_average(avg, loader), axes="zyx")
        img.set_scale(zyx=loader.scale)
        t0.toc()
        return self._show_rec.with_args(img, f"[AVG(n={number})]{_avg_name(layers)}")

    @set_design(text="Average group-wise", location=Averaging)
    @dask_worker.with_progress(desc=_pdesc.fmt_layers("Grouped subtomogram averaging of {!r}"))  # fmt: skip
    def average_groups(
        self,
        layers: MoleculesLayersType,
        size: _SubVolumeSize = None,
        by: PolarsExprStr = "col('pf-id')",
        interpolation: Annotated[int, {"choices": INTERPOLATION_CHOICES}] = 1,
        bin_size: BinSizeType = 1,
        wedge_weighting: bool = True,
    ):
        """Group-wise subtomogram averaging.

        This method first group molecules by its features, and then average each group.
        This method is useful for such as get average of each protofilament and segmented
        subtomogram averaging.

        Parameters
        ----------
        {layers}{size}
        by : str or polars expression
            Expression to group molecules.
        {interpolation}{bin_size}{wedge_weighting}
        """
        t0 = timer()
        layers = assert_list_of_layers(layers, self.parent_viewer)
        parent = self._get_main()
        tomo = parent.tomogram
        shape = self._get_shape_in_nm(size)
        loader = tomo.get_subtomogram_loader(
            _concat_molecules(layers), shape, binsize=bin_size, order=interpolation
        )
        expr = widget_utils.norm_polars_expr(by)
        groups = loader.order_optimize().groupby(expr)
        avg_dict = groups.average(wedge_weighting=wedge_weighting)
        avgs = np.stack([avg_dict[k] for k in sorted(avg_dict.keys())], axis=0)
        img = ip.asarray(_normalize_average(avgs, loader), axes="pzyx")
        img.set_scale(zyx=loader.scale, unit="nm")
        t0.toc()
        mole_counts = [sub.molecules.count() for _, sub in groups]
        _Logger.print_html(
            f"Averages of {len(avg_dict)} groups, {mole_counts} molecules "
            f"respectively.\nImage size: {shape[0]:.2f} nm ({img.shape[-1]} pixel)"
        )
        return self._show_rec.with_args(img, f"[AVG]{_avg_name(layers)}")

    @set_design(text="Average filtered", location=Averaging)
    @dask_worker.with_progress(desc=_pdesc.fmt_layers("Filtered subtomogram averaging of {!r}"))  # fmt: skip
    def average_filtered(
        self,
        layers: MoleculesLayersType,
        size: _SubVolumeSize = None,
        predicate: PolarsExprStr = "col('pf-id') == 0",
        interpolation: Annotated[int, {"choices": INTERPOLATION_CHOICES}] = 1,
        bin_size: BinSizeType = 1,
        wedge_weighting: bool = True,
    ):
        """Subtomogram averaging using molecules filtered by the given expression.

        This method first concatenate molecules in the selected layers, and then filter them
        by the predicate.

        Parameters
        ----------
        {layers}{size}
        predicate : str or polars expression
            Filter expression to select molecules.
        {interpolation}{bin_size}{wedge_weighting}
        """
        t0 = timer()
        layers = assert_list_of_layers(layers, self.parent_viewer)
        parent = self._get_main()
        tomo = parent.tomogram
        shape = self._get_shape_in_nm(size)
        loader = tomo.get_subtomogram_loader(
            _concat_molecules(layers), shape, binsize=bin_size, order=interpolation
        ).filter(widget_utils.norm_polars_expr(predicate))
        avg = loader.order_optimize().average(wedge_weighting=wedge_weighting)
        img = ip.asarray(_normalize_average(avg, loader), axes="zyx")
        img.set_scale(zyx=loader.scale, unit="nm")
        t0.toc()
        _Logger.print_html(
            f"Average of {loader.molecules.count()} molecules. Image size: {shape[0]:.2f} nm ({img.shape[0]} pixel)"
        )
        return self._show_rec.with_args(img, f"[AVG]{_avg_name(layers)}")

    @set_design(text="Align average to template", location=Alignment)
    @dask_worker.with_progress()
    @set_preprocessor(_deprecate_align_averaged_params)
    def align_averaged(
        self,
        layers: MoleculesLayersType,
        template_path: Annotated[_PathOrNone, {"bind": _template_param}],
        max_shifts: Annotated[Optional[_MaxShifts], {"label": "max shifts (r, y, θ)", "text": "Determine by the lattice parameters"}] = None,
        bin_size: BinSizeType = 1,
        method: Annotated[str, {"choices": METHOD_CHOICES}] = "zncc",
        cylindrical_mask: Annotated[bool, {"text": "Use cylindrical mask"}] = False,
    ):  # fmt: skip
        """Align the averaged image at current molecules to the template image.

        This function creates a new layer with transformed molecules, which should
        align well with the template image. Users usually run this function after using
        `map_monomers` on microtubules etc, because the initial coordinates have
        correct periodicity but the centers may not align well with the actual
        structure.

        Both images are converted into the polar coordinates around the cylinder axis,
        so that the molecules only move along the cylinder surface (rotation around the
        axis and translation along the axis). The template image is weighted by the
        Fourier shell correlation of the average image. A template of a single subunit
        is enough.

        Parameters
        ----------
        {layers}{template_path}
        max_shifts : (float, float, float), optional
            Maximum shifts in nm, in the radial, axial and lateral (length of the arc)
            directions. By default, the molecules do not move in the radial direction,
            and the other values are determined by the distances between the molecules.
        {bin_size}{method}
        cylindrical_mask : bool, default: False
            If True, apply a cylindrical mask to the averaged image before alignment.
            This option is useful if the averaged image contains a lot of background
            density that may interfere with the alignment (e.g., MAPs decoration, in
            situ data, etc).
        """
        t0 = timer()
        layers = assert_list_of_layers(layers, self.parent_viewer)
        parent = self._get_main()

        new_layers = list[MoleculesLayer]()
        total = 2 * len(layers) + 1
        yield thread_worker.description(_pdesc.align_averaged_0(total))

        @thread_worker.callback
        def _on_yield(mole_trans: Molecules, layer: MoleculesLayer):
            points = parent.add_molecules(
                mole_trans,
                name=_coerce_aligned_name(layer.name, self.parent_viewer),
                source=layer.source_component,
            )
            new_layers.append(points)
            layer.visible = False
            _Logger.print_html(f"{layer.name!r} &#8594; {points.name!r}")

        mole = layers[0].molecules
        loader = self._get_loader(bin_size, mole, order=1)
        template = loader.normalize_template(
            self.params._norm_template_param(template_path, allow_multiple=False)
        )
        temp_norm = utils.normalize_image(template)
        if max_shifts is None:
            max_shifts = _default_align_averaged_shifts(mole)

        model = _get_alignment(method)
        type _RDD = tuple[weakref.ReferenceType[CylSpline], pl.DataFrame, pl.DataFrame]
        _spl_globs: list[_RDD] = []
        for i, layer in enumerate(layers):
            mole = layer.molecules
            if mole.count() < 2:
                raise ValueError(f"Too few molecules in layer {layer.name!r}.")
            spl = layer.source_spline
            loader = self._get_loader(bin_size, mole, order=1)
            yield thread_worker.description(_pdesc.align_averaged_1(i, total, layer))
            aligner = cylalign.SurfaceAligner(
                np.asarray(template),
                scale=loader.scale,
                radius=_radius_of_molecules(layer),
                max_shifts=max_shifts,
            )
            _shape = aligner.average_shape
            _cyl_mask = _image_gen.make_cylindrical_mask(
                aligner.radius,
                spl.config if spl else SplineConfig(),
                _shape,
                loader.scale,
            )
            halves = loader.order_optimize().average_split(output_shape=_shape)
            avg = np.mean(halves, axis=0)
            fsc = cylalign.fsc_of_halves(halves, loader.scale, _cyl_mask)
            yield thread_worker.description(_pdesc.align_averaged_2(i, total, layer))

            # apply cylindrical mask
            if cylindrical_mask:
                avg = avg * _cyl_mask

            result = aligner.fit(avg, model, fsc=fsc)
            _img_trans = result.transform_image(avg, loader.scale, template.shape)
            svec = result.shift
            _mole_trans = result.transform_molecules(mole)

            # write offsets to spline globalprops if available
            if spl:
                _Logger.print(
                    f"Layer {layer.name} has a source spline, update its globalprops."
                )
                _mole_trans = widget_utils.update_mole_pos(_mole_trans, mole, spl)
                _glob_old = spl.props.glob.clone()
                _glob_new = _update_offset(spl, svec, result.radius, mole)
                spl.props.glob = _glob_new
                _spl_globs.append((weakref.ref(spl), _glob_old, _glob_new))

            yield _on_yield.with_args(_mole_trans, layer)

            # create images for visualization in the logger. Image is magenta, template is green
            img_norm = utils.normalize_image(_img_trans)
            merge = np.stack([img_norm, temp_norm, img_norm], axis=-1)
            with _Logger.set_plt():
                widget_utils.plot_projections(merge)

            # logging
            if fsc is not None:
                _res = fsc.get_resolution(0.143)
                _Logger.print_html(f"Resolution at FSC=0.143 ... <b>{_res:.3f} nm</b>")
            _Logger.print(
                "Shift in polar coordinates:\n(dr, dy, dθ) = "
                f"({result.radial:.2f} nm, {result.axial:.2f} nm, "
                f"{result.radius * result.angle:.2f} nm)"
            )

        t0.toc()

        @thread_worker.callback
        def _align_averaged_on_return():
            @undo_callback
            def _out():
                parent._try_removing_layers(new_layers)
                for spl_ref, old, _ in _spl_globs:
                    if spl := spl_ref():
                        spl.props.glob = old

            @_out.with_redo
            def _out():
                parent._add_layers_future(new_layers)()
                for spl_ref, _, new in _spl_globs:
                    if spl := spl_ref():
                        spl.props.glob = new

            return _out

        return _align_averaged_on_return.with_desc("Finished")

    sep0 = Separator

    @set_design(text="Align all molecules", location=Alignment)
    @dask_worker.with_progress(descs=_pdesc.align_all_fmt)
    def align_all(
        self,
        layers: MoleculesLayersType,
        template_path: Annotated[_PathOrPathsOrNone, {"bind": _template_params}],
        mask_params: Annotated[Any, {"bind": _get_mask_params}],
        max_shifts: _MaxShifts = (1.0, 1.0, 1.0),
        rotations: _Rotations = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        cutoff: _CutoffFreq = 0.5,
        interpolation: Annotated[int, {"choices": INTERPOLATION_CHOICES}] = 3,
        method: Annotated[str, {"choices": METHOD_CHOICES}] = "zncc",
        bin_size: BinSizeType = 1,
    ):  # fmt: skip
        """Align the input template image to all the molecules.

        Parameters
        ----------
        {layers}{template_path}{mask_params}{max_shifts}{rotations}{cutoff}
        {interpolation}{method}{bin_size}
        """
        t0 = timer()
        layers = assert_list_of_layers(layers, self.parent_viewer)
        main = self._get_main()

        combiner = widget_utils.MoleculesCombiner()

        loader = self._get_loader(
            binsize=bin_size,
            molecules=combiner.concat(layer.molecules for layer in layers),
            order=interpolation,
        )
        _Logger.print(f"Aligning {loader.molecules.count()} molecules ...")
        aligned_loader = (
            loader.order_optimize()
            .align(
                template=self.params._norm_template_param(
                    template_path, allow_multiple=True
                ),
                mask=self.params._get_mask(params=mask_params),
                max_shifts=max_shifts,
                rotations=rotations,
                cutoff=cutoff,
                alignment_model=_get_alignment(method),
                tilt=main.tomogram.tilt_model,
            )
            .order_restore()
        )
        molecules = combiner.split(aligned_loader.molecules, layers)
        t0.toc()
        return self._align_all_on_return.with_args(molecules, layers)

    @set_design(text="Align all (template-free)", location=Alignment)
    @dask_worker.with_progress()
    def align_all_template_free(
        self,
        layers: MoleculesLayersType,
        mask_params: Annotated[Any, {"bind": _get_mask_params}],
        size: _SubVolumeSize = 12.0,
        max_shifts: _MaxShifts = (0.8, 0.8, 0.8),
        max_rotations: _MaxRotations = (3.0, 3.0, 3.0),
        min_rotation_step: Annotated[float, {"min": 0.1, "step": 0.1}] = 0.4,
        interpolation: Annotated[int, {"choices": INTERPOLATION_CHOICES}] = 3,
        method: Annotated[str, {"choices": METHOD_CHOICES}] = "zncc",
        bin_size: BinSizeType = 1,
        max_num_iters: Annotated[int, {"min": 3, "max": 100}] = 20,
    ):  # fmt: skip
        """Iteratively align molecules and validate using FSC without template.

        Molecules are randomly split into two half sets, and the molecules of each half
        set are aligned to the average of the same half set (gold-standard). As FSC
        between the half sets is not inflated by the noise shared through the same
        template, the templates are weighted by FSC.

        Parameters
        ----------
        {layers}{mask_params}{size}{max_shifts}{max_rotations}{min_rotation_step}
        {interpolation}{method}{bin_size}{max_num_iters}
        """
        t0 = timer()
        rng = np.random.default_rng(5926)
        layers = assert_list_of_layers(layers, self.parent_viewer)
        main = self._get_main()
        combiner = widget_utils.MoleculesCombiner()
        molecules = combiner.concat(layer.molecules for layer in layers)
        mask = self.params._get_mask(params=mask_params)
        if size is None:
            raise NotImplementedError("'size' must be given.")
        else:
            shape = tuple(
                main.tomogram.nm2pixel(self._get_shape_in_nm(size), binsize=bin_size)
            )
        loader = (
            self._get_loader(binsize=bin_size, molecules=molecules, order=interpolation)
            .reshape(shape=shape)
            .order_optimize()
        )
        _alignment_state = template_free.AlignmentState(
            rng=rng,
            mask=mask,
            alignment_model=_get_alignment(method),
            min_rotation_step=min_rotation_step,
            normalizer=AverageNormalizer.from_loader(loader),
        )
        _Logger.print(f"Starting template-free alignment ({loader.molecules.count()} molecules in total) ...")  # fmt: skip
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            # Subtomograms are extracted to files only once, as spline coefficients so
            # that they can be resampled without the prefilter. In each iteration, the
            # extracted subtomograms are resampled at the aligned molecules for both
            # alignment and FSC calculation.
            yield thread_worker.description("Extracting subtomograms")
            extracted = loader.extract_subtomograms(
                Path(tmpdir) / "subtomograms", chunksize=64, apply_prefilter=True
            )
            inputs = template_free.assign_halves(extracted, rng)
            yield thread_worker.description(_pdesc.align_tf_0(_alignment_state))
            result = _alignment_state.fsc_step_init(inputs, max_shifts, max_rotations)
            _Logger.print(f"Iteration {int(_alignment_state.num_iter)}")
            yield _plot_current_fsc.with_args(result.fsc, result.avg).with_desc(_pdesc.align_tf_1(_alignment_state))  # fmt: skip
            while True:
                _exceeded = max_num_iters <= _alignment_state.num_iter
                if _alignment_state.is_converged() or _exceeded:
                    _Logger.print("Maximum iteration exceeded" if _exceeded else "FSC converged.")  # fmt: skip
                    break
                _Logger.print(_alignment_state.results[-1].params.format())
                inputs = _alignment_state.align_step(inputs)
                yield thread_worker.description(_pdesc.align_tf_0(_alignment_state))
                result = _alignment_state.fsc_step(inputs)
                _Logger.print(f"Iteration {int(_alignment_state.num_iter)}")
                yield _plot_current_fsc.with_args(result.fsc, result.avg).with_desc(_pdesc.align_tf_1(_alignment_state))  # fmt: skip

        @thread_worker.callback
        def _show_average():
            layer = self._show_rec(result.avg, f"[Aligned]{_avg_name(layers)}")
            _store_halfmaps(layer, result)

        yield _show_average
        mole_aligned = template_free.as_alignment_output(
            loader.molecules, [inputs.molecules]
        )
        loader = loader.replace(molecules=mole_aligned).order_restore()
        molecules = combiner.split(loader.molecules, layers)
        t0.toc()
        return self._align_all_on_return.with_args(molecules, layers)

    sep1 = Separator

    @set_design(text="Viterbi Alignment", location=Alignment)
    @dask_worker.with_progress(descs=_pdesc.align_viterbi_fmt)
    def align_all_viterbi(
        self,
        layer: MoleculesLayerType,
        template_path: Annotated[_PathOrPathsOrNone, {"bind": _template_params}],
        mask_params: Annotated[Any, {"bind": _get_mask_params}] = None,
        max_shifts: _MaxShifts = (0.8, 0.8, 0.8),
        rotations: _Rotations = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        cutoff: _CutoffFreq = 0.5,
        interpolation: Annotated[int, {"choices": INTERPOLATION_CHOICES}] = 3,
        range_long: _DistRangeLon = (4.0, 4.28),
        angle_max: _AngleMaxLon = 5.0,
        bin_size: BinSizeType = 1,
        upsample_factor: Annotated[int, {"min": 1, "max": 20}] = 5,
    ):  # fmt: skip
        """Subtomogram alignment using 1D Viterbi alignment.

        1D Viterbi alignment is an alignment algorithm that considers the distance and
        the skew angle between every longitudinally adjacent monomers. The classical
        Viterbi algorithm is used to find the global optimal solution of the alignment.
        Note that Viterbi alignment is data size dependent, i.e. the alignment result
        of molecules may vary depending on the total number of molecules in the dataset.

        Parameters
        ----------
        {layer}{template_path}{mask_params}{max_shifts}{rotations}{cutoff}
        {interpolation}{range_long}{angle_max}{bin_size}{upsample_factor}
        """
        t0 = timer()
        layer = assert_layer(layer, self.parent_viewer)
        landscape, _ = self._construct_landscape(
            molecules=layer.molecules,
            template_path=template_path,
            mask_params=mask_params,
            max_shifts=max_shifts,
            rotations=rotations,
            cutoff=cutoff,
            order=interpolation,
            upsample_factor=upsample_factor,
            bin_size=bin_size,
        )

        yield
        mole = landscape.run_viterbi_along_spline(
            spl=layer.source_spline,
            range_long=range_long,
            angle_max=angle_max,
        )
        t0.toc()
        return self._align_all_on_return.with_args([mole], [layer])

    @set_design(text="RMA alignment", location=Alignment)
    @dask_worker.with_progress(descs=_pdesc.align_rma_fmt)
    def align_all_rma(
        self,
        layer: MoleculesLayerType,
        template_path: Annotated[_PathOrPathsOrNone, {"bind": _template_params}],
        mask_params: Annotated[Any, {"bind": _get_mask_params}] = None,
        max_shifts: _MaxShifts = (0.8, 0.8, 0.8),
        rotations: _Rotations = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        cutoff: _CutoffFreq = 0.5,
        interpolation: Annotated[int, {"choices": INTERPOLATION_CHOICES}] = 3,
        range_long: _DistRangeLon = (4.0, 4.28),
        range_lat: _DistRangeLat = ("d.mean() - 0.1", "d.mean() + 0.1"),
        angle_max: _AngleMaxLon = 5.0,
        bin_size: BinSizeType = 1,
        temperature_time_const: Annotated[float, {"min": 0.01, "max": 10.0}] = 1.0,
        lj_const: Annotated[float, {"min": 0.0, "max": 1000.0, "step": 0.1, "label": "LJ const"}] = 0.0,
        method: Annotated[str, {"choices": METHOD_CHOICES}] = "zncc",
        upsample_factor: Annotated[int, {"min": 1, "max": 20}] = 5,
        num_trials: Annotated[int, {"min": 1, "max": 100}] = 5,
        seed: _SeedType = 0,
    ):  # fmt: skip
        """2D-constrained subtomogram alignment using Restricted Mesh Annealing.

        This alignment method considers the distance between every adjacent monomers.
        Two-dimensionally connected optimization can be approximated by the simulated
        annealing algorithm.

        Parameters
        ----------
        {layer}{template_path}{mask_params}{max_shifts}{rotations}{cutoff}
        {interpolation}{range_long}{range_lat}{angle_max}{bin_size}
        {temperature_time_const}{lj_const}{method}{upsample_factor}{num_trials}{seed}
        """
        t0 = timer()
        layer = assert_layer(layer, self.parent_viewer)
        if (spl := layer.source_spline) is None:
            spl = CylSpline._dummy_spline()
            _Logger.print(
                "No source spline found, cylindrical boundary will not be considered."
            )
        main = self._get_main()
        _Logger.print(
            f"Constructing correlation landscape on {layer.name} ({layer.molecules.count()} molecules) for RMA ..."
        )
        landscape, _ = self._construct_landscape(
            molecules=layer.molecules, template_path=template_path,
            mask_params=mask_params, max_shifts=max_shifts, rotations=rotations,
            cutoff=cutoff, order=interpolation, bin_size=bin_size,
            upsample_factor=upsample_factor, method=method,
        )  # fmt: skip
        yield
        mole, results = landscape.run_annealing_along_spline(
            spl,
            range_long=range_long,
            range_lat=range_lat,
            angle_max=angle_max,
            temperature_time_const=temperature_time_const,
            lj_nstd=None if lj_const < 1e-3 else 1 / lj_const,
            random_seeds=utils.create_random_seeds(num_trials, seed),
        )
        t0.toc()

        @thread_worker.callback
        def _on_return():
            points = main.add_molecules(
                mole,
                name=_coerce_aligned_name(layer.name, self.parent_viewer),
                source=layer.source_component,
                metadata={ANNEALING_RESULT: results[0]},
            )
            layer.visible = False
            with _Logger.set_plt():
                _annealing.plot_annealing_result(results)
            return self._undo_for_new_layer([layer.name], [points])

        return _on_return

    @set_design(text="MT-RMA alignment", location=Alignment)
    @dask_worker.with_progress(descs=_pdesc.align_rma_fmt)
    def align_all_mt_rma(
        self,
        layer: MoleculesLayerType,
        template_path: Annotated[_PathOrPathsOrNone, {"bind": _template_params}],
        mask_params: Annotated[Any, {"bind": _get_mask_params}] = None,
        max_shifts: _MaxShifts = (0.8, 0.8, 0.8),
        rotations: _Rotations = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        cutoff: _CutoffFreq = 0.5,
        interpolation: Annotated[int, {"choices": INTERPOLATION_CHOICES}] = 3,
        range_long: _DistRangeLon = (4.0, 4.28),
        range_lat: _DistRangeLat = ("d.mean() - 0.1", "d.mean() + 0.1"),
        range_angle: _AngleRange = (-1.5, 5.0),
        bin_size: BinSizeType = 1,
        temperature_time_const: Annotated[float, {"min": 0.01, "max": 10.0}] = 1.0,
        lj_const: Annotated[float, {"min": 0.0, "max": 1000.0, "step": 0.1, "label": "LJ const"}] = 0.0,
        method: Annotated[str, {"choices": METHOD_CHOICES}] = "zncc",
        upsample_factor: Annotated[int, {"min": 1, "max": 20}] = 5,
        num_trials: Annotated[int, {"min": 1, "max": 100}] = 5,
        seed: _SeedType = 0,
    ):  # fmt: skip
        """RMA with microtubule-specialized energy potential.

        Parameters
        ----------
        {layer}{template_path}{mask_params}{max_shifts}{rotations}{cutoff}
        {interpolation}{range_long}{range_lat}
        range_angle : tuple[float, float], default: (-1.5, 5.0)
            The allowed range of protofilament bending angles, in degrees.
        {bin_size}{temperature_time_const}{lj_const}{method}{upsample_factor}
        {num_trials}{seed}
        """
        t0 = timer()
        layer = assert_layer(layer, self.parent_viewer)
        if (spl := layer.source_spline) is None:
            spl = CylSpline._dummy_spline()
            _Logger.print(
                "No source spline found, cylindrical boundary will not be considered."
            )
        main = self._get_main()
        _Logger.print(
            f"Constructing correlation landscape on {layer.name} ({layer.molecules.count()} molecules) for MT-RMA ..."
        )
        landscape, _ = self._construct_landscape(
            molecules=layer.molecules, template_path=template_path,
            mask_params=mask_params, max_shifts=max_shifts, rotations=rotations,
            cutoff=cutoff, order=interpolation, bin_size=bin_size, method=method,
            upsample_factor=upsample_factor,
        )  # fmt: skip
        yield
        mole, results = landscape.run_microtubule_annealing_along_spline(
            spl,
            range_long=range_long,
            range_lat=range_lat,
            range_angle=range_angle,
            temperature_time_const=temperature_time_const,
            lj_nstd=None if lj_const < 1e-3 else 1 / lj_const,
            random_seeds=utils.create_random_seeds(num_trials, seed),
        )
        t0.toc()

        @thread_worker.callback
        def _on_return():
            points = main.add_molecules(
                mole,
                name=_coerce_aligned_name(layer.name, self.parent_viewer),
                source=layer.source_component,
                metadata={ANNEALING_RESULT: results[0]},
            )
            layer.visible = False
            with _Logger.set_plt():
                _annealing.plot_annealing_result(results)
            return self._undo_for_new_layer([layer.name], [points])

        return _on_return

    @set_design(text="RFA alignment", location=Alignment)
    @dask_worker.with_progress(descs=_pdesc.align_rfa_fmt)
    def align_all_rfa(
        self,
        layer: MoleculesLayerType,
        template_path: Annotated[_PathOrPathsOrNone, {"bind": _template_params}],
        mask_params: Annotated[Any, {"bind": _get_mask_params}] = None,
        max_shifts: _MaxShifts = (0.8, 0.8, 0.8),
        rotations: _Rotations = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        cutoff: _CutoffFreq = 0.5,
        interpolation: Annotated[int, {"choices": INTERPOLATION_CHOICES}] = 3,
        range_long: _DistRangeLon = (4.0, 4.28),
        angle_max: _AngleMaxLon = 5.0,
        bin_size: BinSizeType = 1,
        temperature_time_const: Annotated[float, {"min": 0.01, "max": 10.0}] = 1.0,
        upsample_factor: Annotated[int, {"min": 1, "max": 20}] = 5,
        num_trials: Annotated[int, {"min": 1, "max": 100}] = 5,
        seed: _SeedType = 0,
    ):
        """1D-constrained subtomogram alignment using Restricted Filament Annealing.

        This alignment method considers the distance between every adjacent monomers on
        the filament.

        Parameters
        ----------
        {layer}{template_path}{mask_params}{max_shifts}{rotations}{cutoff}
        {interpolation}{range_long}{angle_max}{bin_size}{temperature_time_const}
        {upsample_factor}{num_trials}{seed}
        """
        t0 = timer()
        layer = assert_layer(layer, self.parent_viewer)
        if layer.source_spline is None:
            raise ValueError("RMA requires a spline.")
        main = self._get_main()
        _Logger.print(
            f"Constructing correlation landscape on {layer.name} ({layer.molecules.count()} molecules) for RFA ..."
        )
        landscape, _ = self._construct_landscape(
            molecules=layer.molecules, template_path=template_path,
            mask_params=mask_params, max_shifts=max_shifts, rotations=rotations,
            cutoff=cutoff, order=interpolation, bin_size=bin_size,
            upsample_factor=upsample_factor,
        )  # fmt: skip
        yield
        mole, results = landscape.run_filamentous_annealing(
            range=range_long,
            angle_max=angle_max,
            temperature_time_const=temperature_time_const,
            random_seeds=utils.create_random_seeds(num_trials, seed),
        )
        t0.toc()

        @thread_worker.callback
        def _on_return():
            points = main.add_molecules(
                mole,
                name=_coerce_aligned_name(layer.name, self.parent_viewer),
                source=layer.source_component,
                metadata={ANNEALING_RESULT: results[0]},
            )
            layer.visible = False
            with _Logger.set_plt():
                _annealing.plot_annealing_result(results)

            return self._undo_for_new_layer([layer.name], [points])

        return _on_return

    @set_design(text="Fit spline by RFA", location=Alignment)
    @dask_worker.with_progress(descs=_pdesc.fit_spline_rfa_fmt)
    def fit_spline_rfa(
        self,
        spline: SplineType,
        template_path: Annotated[_PathOrPathsOrNone, {"bind": _template_params}],
        forward_is: PlusOrMinusType = "MinusToPlus",
        interval: PolarsExprStrOrScalar = "4.1",
        err_max: Annotated[nm, {"label": "Max fit error (nm)", "step": 0.1}] = 0.5,
        mask_params: Annotated[Any, {"bind": _get_mask_params}] = None,
        max_shifts: _MaxShifts = (2.0, 2.0, 2.0),
        rotations: _Rotations = ((0.0, 0.0), (15.0, 5.0), (0.0, 0.0)),
        cutoff: _CutoffFreq = 0.5,
        interpolation: Annotated[int, {"choices": INTERPOLATION_CHOICES}] = 3,
        range_long: _DistRangeLon = (4.0, 4.28),
        angle_max: _AngleMaxLon = 5.0,
        bin_size: BinSizeType = 1,
        temperature_time_const: Annotated[float, {"min": 0.01, "max": 100.0}] = 10.0,
        upsample_factor: Annotated[int, {"min": 1, "max": 20}] = 5,
        num_trials: Annotated[int, {"min": 1, "max": 100}] = 5,
        seed: _SeedType = 0,
    ):
        """Fit spline by RFA.

        This algorithm uses a template image to precisely determine the center line of
        filaments. By comparing the score, the orientation of the filament will also be
        determined.

        Parameters
        ----------
        {spline}{template_path}
        forward_is : "PlusToMinus" or "MinusToPlus", default "MinusToPlus"
            Which orientation is the forward direction. Set "PlusToMinus" if the
            template image is oriented from the plus end to the minus end in the y
            direction.
        interval : float or str expression, default 4.1
            Interval of the sampling points along the spline.
        {err_max}{mask_params}{max_shifts}{rotations}{cutoff}{interpolation}{range_long}
        {angle_max}{bin_size}{temperature_time_const}{upsample_factor}{num_trials}{seed}
        """
        t0 = timer()
        main = self._get_main()
        tomo = main.tomogram
        spl_old = tomo.splines[spline]
        interv_expr = widget_utils.norm_scalar_expr(interval)
        mole_fw = tomo.map_centers(
            i=spline,
            interval=spl_old.props.get_glob(interv_expr),
            rotate_molecules=False,
        )
        mole_rv = mole_fw.rotate_by_rotvec_internal([np.pi, 0, 0])  # invert

        @thread_worker.callback
        def _on_yield(results):
            with _Logger.set_plt():
                _annealing.plot_annealing_result(results)

        def _construct_landscape(mole_):
            landscape_, _ = self._construct_landscape(
                molecules=mole_, template_path=template_path, mask_params=mask_params,
                max_shifts=max_shifts, rotations=rotations, cutoff=cutoff, norm=False,
                order=interpolation, bin_size=bin_size, upsample_factor=upsample_factor,
            )  # fmt: skip
            yield
            mole, results = landscape_.run_filamentous_annealing(
                range=range_long,
                angle_max=angle_max,
                temperature_time_const=temperature_time_const,
                random_seeds=utils.create_random_seeds(num_trials, seed),
            )
            yield _on_yield.with_args(results)
            return mole, results

        mole_opt_fw, results_fw = yield from _construct_landscape(mole_fw)
        mole_opt_rv, results_rv = yield from _construct_landscape(mole_rv)

        if results_fw[0].energies[-1] < results_rv[0].energies[-1]:  # forward is better
            mole_opt = mole_opt_fw
            ori = Ori(forward_is)
        else:  # reverse is better
            mole_opt = mole_opt_rv
            ori = Ori.invert(Ori(forward_is))

        # calculate distances for logging
        _ds = np.diff(mole_opt.pos, axis=0)
        _dist: NDArray[np.float32] = np.sqrt(np.sum(_ds**2, axis=1))

        spl_new = CylSpline(
            order=spl_old.order,
            config=spl_old.config,
            extrapolate=spl_old.extrapolate,
        ).fit(mole_opt.pos, err_max=err_max)
        spl_new.props.loc = spl_old.props.loc
        spl_new.props.glob = spl_old.props.glob
        spl_new._drop_phases()
        spl_new.orientation = ori
        tomo.splines[spline] = spl_new
        t0.toc()

        @thread_worker.callback
        def _on_return():
            main._update_splines_in_images()
            _Logger.print(f"Orientation: {ori.value}")
            _Logger.print(
                f"Distance: mean = {_dist.mean():.3f} nm (ranging from "
                f"{_dist.min():.3f} to {_dist.max():.3f}) nm "
            )
            main.reset_choices()

            @undo_callback
            def _out():
                tomo.splines[spline] = spl_old
                main._update_splines_in_images()

            @_out.with_redo
            def _out():
                tomo.splines[spline] = spl_new
                main._update_splines_in_images()

            return _out

        return _on_return

    @set_design(text=capitalize, location=LandscapeMenu)
    @dask_worker.with_progress(descs=_pdesc.construct_landscape_fmt)
    def construct_landscape(
        self,
        layer: MoleculesLayerType,
        template_path: Annotated[_PathOrPathsOrNone, {"bind": _template_params}],
        mask_params: Annotated[Any, {"bind": _get_mask_params}] = None,
        max_shifts: _MaxShifts = (0.8, 0.8, 0.8),
        rotations: _Rotations = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        cutoff: _CutoffFreq = 0.5,
        interpolation: Annotated[int, {"choices": INTERPOLATION_CHOICES}] = 3,
        bin_size: BinSizeType = 1,
        upsample_factor: Annotated[int, {"min": 1, "max": 20}] = 5,
        method: Annotated[str, {"choices": METHOD_CHOICES}] = "zncc",
        norm: bool = True,
    ):
        """Construct a cross-correlation landscape for subtomogram alignment.

        Parameters
        ----------
        {layer}{template_path}{mask_params}{max_shifts}{rotations}{cutoff}
        {interpolation}{bin_size}{upsample_factor}{method}
        norm: bool, default True
            If true, each landscape will be normalized by its mean and standard
            deviation.
        """
        layer = assert_layer(layer, self.parent_viewer)
        lnd, _ = self._construct_landscape(
            molecules=layer.molecules, template_path=template_path,
            mask_params=mask_params, max_shifts=max_shifts, rotations=rotations,
            cutoff=cutoff, order=interpolation, bin_size=bin_size, norm=norm,
            upsample_factor=upsample_factor, method=method,
        )  # fmt: skip
        surf = LandscapeSurface(lnd, name=f"{LANDSCAPE_PREFIX}{layer.name}")
        surf.source_component = layer.source_component

        @thread_worker.callback
        def _on_return():
            self.parent_viewer.add_layer(surf)
            self._get_main()._reserved_layers.to_be_removed.add(surf)
            layer.visible = False

        return _on_return

    @set_design(text="Run alignment", location=LandscapeMenu)
    @dask_worker.with_progress(desc="Peak detection on landscape")
    def run_align_on_landscape(self, landscape_layer: LandscapeLayerType):
        """Find the optimal displacement for each molecule on the landscape."""
        landscape_layer = _assert_landscape_layer(landscape_layer, self.parent_viewer)
        landscape = landscape_layer.landscape
        spl = landscape_layer.source_spline
        mole_opt, _ = landscape.run_min_energy(spl)
        return self._align_on_landscape_on_return.with_args(
            mole_opt, landscape_layer.name, spl
        )

    @set_design(text="Run Viterbi alignment", location=LandscapeMenu)
    @dask_worker.with_progress(desc="Running Viterbi alignment")
    def run_viterbi_on_landscape(
        self,
        landscape_layer: LandscapeLayerType,
        range_long: _DistRangeLon = (4.0, 4.28),
        angle_max: _AngleMaxLon = 5.0,
    ):
        """Run Viterbi alignment on the landscape.

        Parameters
        ----------
        {landscape_layer}{range_long}{angle_max}
        """
        t0 = timer()
        landscape_layer = _assert_landscape_layer(landscape_layer, self.parent_viewer)
        spl = landscape_layer.source_spline
        mole = landscape_layer.landscape.run_viterbi_along_spline(
            spl=spl,
            range_long=range_long,
            angle_max=angle_max,
        )
        t0.toc()
        return self._align_on_landscape_on_return.with_args(
            mole, landscape_layer.name, spl
        )

    @set_design(text="Run annealing (RMA)", location=LandscapeMenu)
    @dask_worker.with_progress(desc="Running simulated annealing")
    def run_rma_on_landscape(
        self,
        landscape_layer: LandscapeLayerType,
        range_long: _DistRangeLon = (4.0, 4.28),
        range_lat: _DistRangeLat = ("d.mean() - 0.1", "d.mean() + 0.1"),
        angle_max: _AngleMaxLon = 5.0,
        temperature_time_const: Annotated[float, {"min": 0.01, "max": 10.0}] = 1.0,
        lj_const: Annotated[float, {"min": 0.00, "max": 1000.0, "step": 0.1, "label": "LJ const"}] = 0.0,
        num_trials: Annotated[int, {"min": 1, "max": 100}] = 5,
        seed: _SeedType = 0,
    ):  # fmt: skip
        """Run simulated annealing on the landscape, supposing a cylindric structure.

        Parameters
        ----------
        {landscape_layer}{range_long}{range_lat}{angle_max}{temperature_time_const}
        {lj_const}{num_trials}{seed}
        """
        t0 = timer()
        landscape_layer = _assert_landscape_layer(landscape_layer, self.parent_viewer)
        if (spl := landscape_layer.source_spline) is None:
            spl = CylSpline._dummy_spline()
            _Logger.print(
                "No source spline found, cylindrical boundary will not be considered."
            )

        mole, results = landscape_layer.landscape.run_annealing_along_spline(
            spl=spl,
            range_long=range_long,
            range_lat=range_lat,
            angle_max=angle_max,
            temperature_time_const=temperature_time_const,
            lj_nstd=None if lj_const < 1e-3 else 1 / lj_const,
            random_seeds=utils.create_random_seeds(num_trials, seed),
        )
        t0.toc()

        @thread_worker.callback
        def _plot_result():
            with _Logger.set_plt():
                _annealing.plot_annealing_result(results)

        yield _plot_result
        return self._align_on_landscape_on_return.with_args(
            mole,
            landscape_layer.name,
            source=spl,
            metadata={ANNEALING_RESULT: results[0]},
        )

    @set_design(text="Run annealing (RFA)", location=LandscapeMenu)
    @dask_worker.with_progress(desc="Running simulated annealing")
    def run_rfa_on_landscape(
        self,
        landscape_layer: LandscapeLayerType,
        range_long: _DistRangeLon = (4.0, 4.28),
        angle_max: _AngleMaxLon = 5.0,
        temperature_time_const: Annotated[float, {"min": 0.01, "max": 10.0}] = 1.0,
        num_trials: Annotated[int, {"min": 1, "max": 100}] = 5,
        seed: _SeedType = 0,
    ):
        """Run simulated annealing on the landscape, supposing a filamentous structure.

        Parameters
        ----------
        {landscape_layer}{range_long}{angle_max}{temperature_time_const}{num_trials}
        {seed}
        """
        t0 = timer()
        landscape_layer = _assert_landscape_layer(landscape_layer, self.parent_viewer)
        mole, results = landscape_layer.landscape.run_filamentous_annealing(
            range=range_long,
            angle_max=angle_max,
            temperature_time_const=temperature_time_const,
            random_seeds=utils.create_random_seeds(num_trials, seed),
        )
        t0.toc()

        @thread_worker.callback
        def _plot_result():
            with _Logger.set_plt():
                _annealing.plot_annealing_result(results)

        yield _plot_result
        return self._align_on_landscape_on_return.with_args(
            mole,
            landscape_layer.name,
            source=landscape_layer.source_spline,
            metadata={ANNEALING_RESULT: results[0]},
        )

    @set_design(text=capitalize, location=LandscapeMenu)
    def remove_landscape_outliers(
        self,
        landscape_layer: LandscapeLayerType,
        lower: Annotated[Optional[float], {"text": "Do not process lower outliers"}] = None,
        upper: Annotated[Optional[float], {"text": "Do not process upper outliers"}] = None,
    ):  # fmt: skip
        """Remove outliers from the landscape.

        This method will replace energy (inverse score) outliers with the thresholds.
        This method is useful for lattice with such as defects or strong artifacts.

        Parameters
        ----------
        {landscape_layer}
        lower : float, optional
            Lower limit of the energy.
        upper : float, optional
            Upper limit of the energy.
        """
        landscape_layer = _assert_landscape_layer(landscape_layer, self.parent_viewer)
        new = landscape_layer.landscape.clip_energies(lower, upper)
        surf = LandscapeSurface(new, name=f"{landscape_layer}-Clip")
        return self._add_new_landscape_layer(landscape_layer, surf)

    @set_design(text=capitalize, location=LandscapeMenu)
    def normalize_landscape(
        self,
        landscape_layer: LandscapeLayerType,
        norm_sd: bool = True,
    ):
        """Normalize the landscape.

        Parameters
        ----------
        {landscape_layer}
        norm_sd : bool, default True
            If true, each landscape will also be normalized by its standard deviation.
        """
        landscape_layer = _assert_landscape_layer(landscape_layer, self.parent_viewer)
        new = landscape_layer.landscape.normed(sd=norm_sd)
        surf = LandscapeSurface(new, name=f"{landscape_layer}-Norm")
        return self._add_new_landscape_layer(landscape_layer, surf)

    def _add_new_landscape_layer(self, old: LandscapeSurface, new: LandscapeSurface):
        new.source_component = old.source_component

        self.parent_viewer.add_layer(new)
        self._get_main()._reserved_layers.to_be_removed.add(new)
        old.visible = False

    def _get_layers_with_annealing_result(self, *_) -> list[MoleculesLayer]:
        if self.parent_viewer is None:
            return []
        return [
            (layer.name, layer)
            for layer in self.parent_viewer.layers
            if ANNEALING_RESULT in layer.metadata
        ]

    @set_design(text=capitalize, location=Alignment)
    @do_not_record
    def save_annealing_scores(
        self,
        layer: Annotated[MoleculesLayer, {"choices": _get_layers_with_annealing_result}],
        path: Path.Save[FileFilter.CSV],
    ):  # fmt: skip
        """Save RMA scores to a CSV file."""
        layer = assert_layer(layer, self.parent_viewer)
        try:
            result: AnnealingResult = layer.metadata[ANNEALING_RESULT]
        except KeyError:
            raise ValueError(
                f"Layer {layer!r} does not have annealing result."
            ) from None
        x = result.epoch_size * np.arange(result.energies.size)
        df = pl.DataFrame({"iteration": x, "score": -result.energies})
        return df.write_csv(path, include_header=False)

    @set_design(text=capitalize, location=STAnalysis)
    @dask_worker.with_progress(desc=_pdesc.fmt_layers("Calculating correlations of {!r}"))  # fmt: skip
    def calculate_correlation(
        self,
        layers: MoleculesLayersType,
        template_path: Annotated[_PathOrPathsOrNone, {"bind": _template_params}],
        mask_params: Annotated[Any, {"bind": _get_mask_params}] = None,
        interpolation: Annotated[int, {"choices": INTERPOLATION_CHOICES}] = 3,
        cutoff: _CutoffFreq = 0.5,
        bin_size: BinSizeType = 1,
        method: Annotated[str, {"choices": METHOD_CHOICES}] = "zncc",
        column_prefix: str = "score",
        use_tilt_series: bool = False,
    ):
        """Calculate correlation between template images and the subtomograms.

        This method will load every subtomograms, calculate the correlation between
        the template images and each subtomogram, and save the correlation values
        as new columns in the molecules features.

        Parameters
        ----------
        {layers}{template_path}{mask_params}{interpolation}{cutoff}{bin_size}{method}
        column_prefix : str, default "score"
            Prefix of the column names of the calculated correlations.
        """
        layers = assert_list_of_layers(layers, self.parent_viewer)
        main = self._get_main()
        combiner = widget_utils.MoleculesCombiner()

        if isinstance(template_path, (Path, str)):
            template_path = [template_path]
        mask = self.params._get_mask(mask_params)
        all_mole = combiner.concat(layer.molecules for layer in layers)

        score_kwargs = {
            "templates": [pipe.from_file(t) for t in template_path],
            "mask": mask,
            "cutoff": cutoff,
        }
        if use_tilt_series:
            out = (
                main.tomogram.tilt_series.loader.replace(
                    molecules=all_mole, order=interpolation, binsize=bin_size
                )
                .score_on_tilt(**score_kwargs, method=method)
                .mean(axis=2)
            )
        else:
            out = main.tomogram.get_subtomogram_loader(
                all_mole,
                order=interpolation,
                binsize=bin_size,
            ).score(
                **score_kwargs,
                tilt=main.tomogram.tilt_model,
                alignment_model=_get_alignment(method),
            )
        all_mole = all_mole.with_features(
            pl.Series(f"{column_prefix}_{i}", col) for i, col in enumerate(out)
        )

        @thread_worker.callback
        def _on_return():
            moles = combiner.split(all_mole, layers)
            for layer, each_mole in zip(layers, moles, strict=True):
                features = each_mole.features.select(
                    [f"{column_prefix}_{i}" for i in range(len(out))]
                )
                layer.set_molecules_with_new_features(
                    layer.molecules.with_features(features)
                )

        return _on_return

    @set_design(text="Calculate FSC", location=STAnalysis)
    @dask_worker.with_progress(desc=_pdesc.fmt_layers("Calculating FSC of {!r}"))
    def calculate_fsc(
        self,
        layers: MoleculesLayersType,
        template_path: Annotated[_PathOrNone, {"bind": _template_param}] = None,
        mask_params: Annotated[Any, {"bind": _get_mask_params}] = None,
        size: _SubVolumeSize = None,
        seed: _SeedType = 0,
        interpolation: Annotated[int, {"choices": INTERPOLATION_CHOICES}] = 1,
        n_pairs: Annotated[int, {"min": 1, "label": "number of image pairs"}] = 1,
        show_average: bool = True,
        dfreq: FSCFreq = None,
        wedge_weighting: bool = True,
    ):
        """Calculate Fourier Shell Correlation using the selected layer.

        Parameters
        ----------
        {layers}
        template_path : template input type
            Used only when soft-Otsu mask parameters are given.
        {mask_params}{size}
        seed : int, optional
            Random seed used for subtomogram sampling.
        {interpolation}
        n_pairs : int, default 1
            How many sets of image pairs will be generated to average FSC.
        show_average : bool, default True
            If true, subtomogram average will be shown after FSC calculation.
        dfreq : float, default 0.02
            Precision of frequency to calculate FSC. "0.02" means that FSC will be
            calculated at frequency 0.01, 0.03, 0.05, ..., 0.45.
        {wedge_weighting}
        """
        t0 = timer()
        layers = assert_list_of_layers(layers, self.parent_viewer)
        main = self._get_main()
        mole = _concat_molecules(layers)

        loader = main.tomogram.get_subtomogram_loader(mole, order=interpolation)
        template, mask = loader.normalize_input(
            template=self.params._norm_template_param(template_path, allow_none=True),
            mask=self.params._get_mask(params=mask_params),
        )
        fsc, (img_0, img_1), img_mask = (
            loader.reshape(
                template=template if size is None else None,
                mask=mask,
                shape=None if size is None else (main.tomogram.nm2pixel(size),) * 3,
            )
            .order_optimize()
            .fsc_with_halfmaps(
                mask,
                seed=seed,
                n_set=n_pairs,
                dfreq=dfreq,
                squeeze=False,
                wedge_weighting=wedge_weighting,
            )
        )
        img_0, img_1 = (_normalize_average(img, loader) for img in (img_0, img_1))

        def _as_imgarray(im, axes: str = "zyx") -> ip.ImgArray | None:
            if np.isscalar(im):
                return None
            return ip.asarray(im, axes=axes).set_scale(zyx=loader.scale, unit="nm")

        if show_average:
            avg = (img_0[0] + img_1[0]) / 2
            img_avg = _as_imgarray(avg)
        else:
            img_avg = None

        result = widget_utils.FscResult.from_dataframe(fsc, loader.scale)
        criteria = [0.5, 0.143]
        _name = _avg_name(layers)
        t0.toc()

        @thread_worker.callback
        def _calculate_fsc_on_return():
            _Logger.print_html(f"<b>Fourier Shell Correlation of {_name!r}</b>")
            with _Logger.set_plt():
                result.plot(criteria)
                plt.tight_layout()
                plt.show()
            for _c in criteria:
                _r = result.get_resolution(_c)
                _Logger.print_html(f"Resolution at FSC={_c:.3f} ... <b>{_r:.3f} nm</b>")

            if img_avg is not None:
                _imlayer: Image = self._show_rec(img_avg, name=f"[AVG]{_name}")
                _imlayer.metadata["fsc"] = result
                _imlayer.metadata["fsc_halfmaps"] = (
                    _as_imgarray(img_0, axes="izyx"),
                    _as_imgarray(img_1, axes="izyx"),
                )
                _imlayer.metadata["fsc_mask"] = _as_imgarray(img_mask)

        return _calculate_fsc_on_return

    @set_design(text="3D classification", location=STAnalysis)
    @dask_worker.with_progress(desc="3D Classification")
    def classify_em(
        self,
        layers: MoleculesLayersType,
        templates: Annotated[list[Path], {"filter": FileFilter.IMAGE}],
        max_num_iters: Annotated[int, {"min": 1, "max": 100, "label": "iterations"}] = 10,
        min_num_molecules_per_class: _MinNumMoleculesPerClass = None,
        mask_params: Annotated[Any, {"bind": _get_mask_params}] = None,
        inverse_temperature: Annotated[float, {"min": 1, "max": 10000}] = 80,
        cutoff: _CutoffFreq = 0.5,
        interpolation: Annotated[int, {"choices": INTERPOLATION_CHOICES}] = 3,
        bin_size: BinSizeType = 1,
        seed: _SeedType = 0,
    ):  # fmt: skip
        """Classify molecules to the user given templates using EM algorithm.

        Parameters
        ----------
        {layers}{max_num_iters}{mask_params}{cutoff}{interpolation}
        {bin_size}
        templates : list of Path
            Paths to the template images used for classification. Must be a list of
            3D images or a 4D image containing multiple 3D images.
        inverse_temperature : float, default 100
            Temperature parameter for the softmax function used in the expectation step.
            Higher value (lower temperature) makes the classification harder, while
            lower value (higher temperature) makes it "softer" (i.e., more uncertain).
        """
        t0 = timer()
        layers = assert_list_of_layers(layers, self.parent_viewer)
        mask = self.params._get_mask(params=mask_params)
        tomo = self._get_main().tomogram
        if isinstance(templates, (Path, str)):
            templates = [Path(templates)]
        template_images: list[np.ndarray] = []
        for _path in templates:
            arr = ip.imread(_path)
            ratio = arr.scale.x / (tomo.scale * bin_size)
            if abs(ratio - 1) > 0.01:
                arr = arr.zoom(ratio, order=3, mode="reflect")
            if arr.ndim == 3:
                template_images.append(arr.value)
            elif arr.ndim == 4:
                template_images.extend(list(arr.value))
            else:
                raise ValueError(
                    f"Template image {_path!r} must be a 3D or 4D image, "
                    f"but got {arr.ndim}D image."
                )

        combiner = widget_utils.MoleculesCombiner()
        all_moles = combiner.concat(layer.molecules for layer in layers)

        shape = template_images[0].shape
        loader = (
            self._get_loader(
                binsize=bin_size,
                molecules=all_moles,
                order=interpolation,
            )
            .replace(output_shape=shape)
            .order_optimize()
        )
        _Logger.print(
            f"Starting EM classification into user supplied {len(template_images)} templates."
            f"\n{loader.molecules.count()} subtomograms with size {loader.output_shape}"
        )
        if min_num_molecules_per_class is None:
            min_num_molecules_per_class = all_moles.count()
        picker = ClassfySubsetPicker(
            max_num_iters,
            min_num_molecules_per_class * len(template_images),
            np.random.default_rng(seed),
        )
        yield thread_worker.description("Extracting subtomograms")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / f"subtomograms_{id(t0)}"
            temp_loader = loader.extract_subtomograms(path)
            result = yield from _classify_em_impl(
                template_images, mask, temp_loader, max_num_iters=max_num_iters,
                inverse_temperature=inverse_temperature, cutoff=cutoff, picker=picker,
            )  # fmt: skip
        t0.toc()
        yield thread_worker.description("Classification finished")
        avgs, all_moles = _post_classify_em(result, loader, all_moles)
        moles = combiner.split(all_moles, layers)

        @thread_worker.callback
        def _on_return():
            for layer, each_mole in zip(layers, moles, strict=True):
                layer.set_molecules_with_new_features(each_mole)
            self._show_rec(avgs, name="Classification results", store=False)

        return _on_return

    @set_design(text="3D classification (template-free)", location=STAnalysis)
    @dask_worker.with_progress(desc="3D Classification (template-free)")
    def classify_em_template_free(
        self,
        layers: MoleculesLayersType,
        size: Annotated[float, {"value": 12.0, "max": 100.0, "label": "size (nm)"}] = None,
        num_classes: Annotated[int, {"min": 1, "max": 100}] = 2,
        min_num_molecules_per_class: _MinNumMoleculesPerClass = None,
        max_num_iters: Annotated[int, {"min": 1, "max": 100, "label": "iterations"}] = 10,
        mask_params: Annotated[Any, {"bind": _get_mask_params}] = None,
        inverse_temperature: Annotated[float, {"min": 1, "max": 10000}] = 80,
        cutoff: _CutoffFreq = 0.5,
        interpolation: Annotated[int, {"choices": INTERPOLATION_CHOICES}] = 3,
        bin_size: BinSizeType = 1,
        seed: _SeedType = 0,
    ):  # fmt: skip
        """Classify molecules using EM algorithm.

        Random split averages will be used as initial templates.

        Parameters
        ----------
        {layers}{size}{max_num_iters}{mask_params}{cutoff}{interpolation}{bin_size}
        num_classes : int, default 2
            The number of classes to classify subtomograms into.
        inverse_temperature : float, default 100
            Temperature parameter for the softmax function used in the expectation step.
            Higher value (lower temperature) makes the classification harder, while
            lower value (higher temperature) makes it "softer" (i.e., more uncertain).
        seed : int, optional
            Random seed.
        """
        t0 = timer()
        layers = assert_list_of_layers(layers, self.parent_viewer)
        combiner = widget_utils.MoleculesCombiner()
        mask = self.params._get_mask(params=mask_params)
        all_moles = combiner.concat(layer.molecules for layer in layers)

        shape = (size,) * 3
        loader = self._get_loader(
            binsize=bin_size, molecules=all_moles, order=interpolation, shape=shape
        ).order_optimize()
        _Logger.print(
            f"Starting EM classification into {num_classes} classes.\n"
            f"{loader.molecules.count()} subtomograms with size {loader.output_shape}"
        )
        rng = np.random.default_rng(seed)
        if min_num_molecules_per_class is None:
            min_num_molecules_per_class = all_moles.count()
        picker = ClassfySubsetPicker(
            max_num_iters,
            min_num_molecules_per_class * num_classes,
            rng,
        )
        yield thread_worker.description("Extracting subtomograms")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / f"subtomograms_{id(t0)}"
            temp_loader = loader.extract_subtomograms(path)
            yield thread_worker.description("Creating initial class templates")
            templates = temp_loader.average_split(n_split=num_classes, seed=rng)
            result = yield from _classify_em_impl(
                templates, mask, temp_loader, max_num_iters=max_num_iters,
                inverse_temperature=inverse_temperature, cutoff=cutoff, picker=picker,
            )  # fmt: skip

        t0.toc()
        yield thread_worker.description("Classification finished")
        avgs, all_moles = _post_classify_em(result, loader, all_moles)
        moles = combiner.split(all_moles, layers)

        @thread_worker.callback
        def _on_return():
            for layer, each_mole in zip(layers, moles, strict=True):
                layer.set_molecules_with_new_features(each_mole)
            self._show_rec(avgs, name="Classification results", store=False)

        return _on_return

    @set_design(text="Calculate S/N profiles", location=STAnalysis)
    @dask_worker.with_progress(desc="Preparing averaged image")
    def calculate_signal_noise_profiles(
        self,
        layer: MoleculesLayerType,
        diameter: Annotated[nm, {"min": 0.1, "max": 100.0}] = 6.0,
        max_shifts: tuple[nm, nm, nm] = (0.5, 0.5, 0.5),
        rotations: _Rotations = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        interpolation: Annotated[int, {"choices": INTERPOLATION_CHOICES}] = 3,
        bin_size: BinSizeType = 1,
        upsample_factor: Annotated[int, {"min": 1, "max": 20}] = 2,
        method: Annotated[str, {"choices": METHOD_CHOICES}] = "ncc",
        shift_to_background: Annotated[Optional[tuple[nm, nm, nm]], {"text": "Use half tomograms"}] = None,
    ):  # fmt: skip
        """Calculate the mean landscape energy of signal and noise.

        Parameters
        ----------
        {layer}
        diameter : float, default 6.0
            Diameter of the monomer.
        {max_shifts}{rotations}{interpolation}{bin_size}{upsample_factor}{method}
        shift_to_background : tuple of float, optional
            If given, the molecules will be internally shifted to get the background
            region. If not given, the background will be calculated using half1 - half2.
        """
        main = self._get_main()
        _layer = assert_layer(layer, main.parent_viewer)
        mole = _layer.molecules
        val_s, val_n = yield from self._calculate_signal_noise(
            _layer, diameter, max_shifts, rotations, cutoff=1.0,
            interpolation=interpolation, bin_size=bin_size,
            upsample_factor=upsample_factor, method=method,
            shift_to_background=shift_to_background,
        )  # fmt: skip

        @thread_worker.callback
        def _on_return():
            _layer.molecules = mole.with_features(
                pl.Series("profile_signal", val_s, dtype=pl.Float32),
                pl.Series("profile_noise", val_n, dtype=pl.Float32),
            )
            _Logger.print(f"Profile of {_layer.name!r} has been calculated.")
            with _Logger.set_plt():
                widget_utils.plot_signal_noise_profile(_layer.molecules.features)

        return _on_return

    @set_design(text="Detect defects", location=STAnalysis)
    @dask_worker.with_progress(desc="Preparing averaged image")
    def detect_defects(
        self,
        layer: MoleculesLayerType,
        diameter: Annotated[nm, {"min": 0.1, "max": 100.0}] = 5.8,
        prior_defect: Annotated[float, {"min": 0.001, "max": 0.999}] = 0.1,
        max_shifts: tuple[nm, nm, nm] = (0.5, 0.5, 0.5),
        rotations: _Rotations = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        interpolation: Annotated[int, {"choices": INTERPOLATION_CHOICES}] = 3,
        bin_size: BinSizeType = 1,
        upsample_factor: Annotated[int, {"min": 1, "max": 20}] = 2,
        method: Annotated[str, {"choices": METHOD_CHOICES}] = "ncc",
        shift_to_background: Annotated[Optional[tuple[nm, nm, nm]], {"text": "Use half tomograms"}] = None,
    ):  # fmt: skip
        """Detect lattice defect by Bayesian metrics.

        This method calculates the signal and noise distribution, and evaluate the
        probability of being a defect site for individual molecules.

        Parameters
        ----------
        {layer}
        diameter : float
            Diameter of monomer in nanometers.
        prior_defect : float
            Prior probability of a site being a defect. This value does not necessarily
            reflect the actual defect rate. Changing this value only rescales the output
            probability.
        {max_shifts}{rotations}{interpolation}{bin_size}{upsample_factor}{method}
        shift_to_background : tuple of float, optional
            Shift vector to move molecules to background. For example, use (7, 0, 0) for
            tubulin subunits.
        """
        main = self._get_main()
        _layer = assert_layer(layer, main.parent_viewer)
        mole = _layer.molecules
        val_s, val_n = yield from self._calculate_signal_noise(
            _layer, diameter, max_shifts, rotations, cutoff=1.0,
            interpolation=interpolation, bin_size=bin_size,
            upsample_factor=upsample_factor, method=method,
            shift_to_background=shift_to_background,
        )  # fmt: skip

        mean_s, std_s = val_s.mean(), val_s.std(ddof=0)
        mean_n, std_n = val_n.mean(), val_n.std(ddof=0)
        _log_mean_sd_for_detect_defect(mean_s, std_s, mean_n, std_n)

        post_prob = utils.calc_post_probability(
            val_s, 1 - prior_defect, mean_s, std_s, mean_n, std_n
        )

        prob_defect = 1 - post_prob

        @thread_worker.callback
        def _on_return():
            _layer.molecules = mole.with_features(
                pl.Series("profile_signal", val_s, dtype=pl.Float32),
                pl.Series("profile_noise", val_n, dtype=pl.Float32),
                pl.Series("prob_defect", prob_defect, dtype=pl.Float32),
            )
            if not isinstance(base_color := _layer.colormap_info, str):
                base_color = "lime"
            _layer.set_colormap("prob_defect", (0, 1), cmap={0: base_color, 1: "black"})

        return _on_return

    @set_design(text="Seam search by correlation", location=STAnalysis.SeamSearch)
    @dask_worker.with_progress(desc=_pdesc.fmt_layer("Seam search of {!r}"))
    def seam_search(
        self,
        layer: MoleculesLayerType,
        template_path: Path.Read[FileFilter.IMAGE],
        mask_params: Annotated[Any, {"bind": _get_mask_params}],
        anti_template_path: Annotated[Path.Read[FileFilter.IMAGE] | None, {"label": "anti-template path"}] = None,
        interpolation: Annotated[int, {"choices": INTERPOLATION_CHOICES}] = 3,
        npf: Annotated[Optional[int], {"text": "use global properties"}] = None,
        show_average: Annotated[str, {"label": "show averages as", "choices": [None, "Raw", "Filtered"]}] = "Filtered",
        cutoff: _CutoffFreq = 0.25,
    ):  # fmt: skip
        """Search for the best seam position.

        Try all patterns of seam positions and compare cross correlation between
        template(s) and averages. If molecule assembly has 13 protofilaments, this
        method will try 26 patterns of averages.

        Parameters
        ----------
        {layer}{template_path}{mask_params}
        anti_template_path : Path, optional
            The anti-template used for seam search. For instance, if the template is
            beta-tubulin, the anti-template is alpha-tubulin.
        {interpolation}
        npf : int, optional
            Number of protofilaments. By default the global properties stored in the
            corresponding spline will be used.
        show_average : str, default "Filtered"
            If "Raw", all the raw subtomogram averages will be shown.
            If "Filtered", all the filtered subtomogram averages will be shown.
            If None, no subtomogram averages will be shown.
        {cutoff}
        """
        t0 = timer()
        layer = assert_layer(layer, self.parent_viewer)
        loader, npf = prep_seam_search_input(
            self._get_main().tomogram,
            layer.molecules,
            npf=npf,
            order=interpolation,
        )
        template, mask = loader.normalize_input(
            template=self.params._norm_template_param(template_path),
            mask=self.params._get_mask(params=mask_params),
        )
        if anti_template_path is not None and str(anti_template_path) not in ("", "."):
            anti_template, anti_mask = loader.normalize_input(
                template=self.params._norm_template_param(anti_template_path),
                mask=self.params._get_mask(params=mask_params),
            )
            anti_template = ip.asarray(anti_template, axes="zyx")
            if mask is not None and anti_mask is not None:
                mask = np.maximum(mask, anti_mask)
        else:
            anti_template = None

        seam_searcher = CorrelationSeamSearcher(npf)
        result = seam_searcher.search(
            loader=loader,
            template=ip.asarray(template, axes="zyx"),
            anti_template=anti_template,
            mask=mask,
            cutoff=cutoff,
        )

        t0.toc()

        @thread_worker.callback
        def _seam_search_on_return():
            new_feat = result.as_series(loader.molecules.count())
            layer.features = layer.molecules.features.with_columns(new_feat)
            layer.metadata[SEAM_SEARCH_RESULT] = result
            if show_average is not None:
                if show_average.lower() == "filtered":
                    sigma = 0.25 / loader.scale
                    result.averages.gaussian_filter(sigma=sigma, update=True)
                _imlayer: Image = self._show_rec(
                    result.averages, layer.name, store=False
                )
                _imlayer.metadata[SEAM_SEARCH_RESULT] = result

            # plot all the correlation
            _Logger.print_html("<code>seam_search</code>")
            with _Logger.set_plt():
                _Logger.print(f"layer = {layer.name!r}")
                _Logger.print(f"template = {Path(template_path).as_posix()!r}")
                if anti_template_path is not None:
                    _Logger.print(
                        f"anti_template = {Path(anti_template_path).as_posix()!r}"
                    )
                widget_utils.plot_seam_search_result(result.scores, npf)

        return _seam_search_on_return

    @set_design(text="Seam search on tilt series", location=STAnalysis.SeamSearch)
    @dask_worker.with_progress(desc=_pdesc.fmt_layer("Seam search of {!r} on tilt series"))  # fmt: skip
    def seam_search_on_tilt(
        self,
        layer: MoleculesLayerType,
        template_path: Path.Read[FileFilter.IMAGE],
        mask_params: Annotated[Any, {"bind": _get_mask_params}],
        anti_template_path: Annotated[Path.Read[FileFilter.IMAGE] | None, {"label": "anti-template path"}] = None,
        npf: Annotated[Optional[int], {"text": "use global properties"}] = None,
        bin_size: BinSizeType = 1,
        cutoff: _CutoffFreq = 0.25,
        ctf: Annotated[bool, {"label": "apply CTF"}] = True,
    ):  # fmt: skip
        """Search for the best seam position using the scores in the tilt images.

        The template (and the anti-template) is projected to each tilt image at the
        position and orientation of each molecule, and compared with the tilt images
        by ZNCC. The score of each molecule is the mean over the tilts. The class means
        of the scores are compared for all the seam positions. The tomogram must be
        opened from a tilt series.

        The tilt images are not weighted by the dose when they are compared with the
        projections.

        Parameters
        ----------
        {layer}{template_path}{mask_params}
        anti_template_path : Path, optional
            The anti-template used for seam search. For instance, if the template is
            beta-tubulin, the anti-template is alpha-tubulin.
        npf : int, optional
            Number of protofilaments. By default the global properties stored in the
            corresponding spline will be used.
        {bin_size}{cutoff}
        ctf : bool, default True
            If true, the CTF is applied to the projections of the templates, with the
            defocus of each molecule in each tilt, considering its depth. The tilt
            series must have the CTF parameters.
        """
        t0 = timer()
        layer = assert_layer(layer, self.parent_viewer)
        if (src := self._get_main().tomogram.tilt_series) is None:
            raise ValueError("The tomogram is not opened from a tilt series.")
        mole = layer.molecules
        if npf is None:
            npf = mole.features[Mole.pf].unique().len()
        loader = src.get_loader(mole, binsize=bin_size)
        template, mask = loader.normalize_input(
            template=self.params._norm_template_param(template_path),
            mask=self.params._get_mask(params=mask_params),
        )
        if anti_template_path is not None and str(anti_template_path) not in ("", "."):
            anti_template, anti_mask = loader.normalize_input(
                template=self.params._norm_template_param(anti_template_path),
                mask=self.params._get_mask(params=mask_params),
            )
            # the same mask is used for both templates
            if mask is not None and anti_mask is not None:
                mask = np.maximum(mask, anti_mask)
        else:
            anti_template = None

        seam_searcher = TiltScoreSeamSearcher(npf)
        result = seam_searcher.search(
            loader=loader,
            template=template,
            anti_template=anti_template,
            mask=mask,
            cutoff=cutoff,
            ctf=ctf,
        )

        t0.toc()

        @thread_worker.callback
        def _seam_search_on_return():
            new_feat = result.as_series(mole.count())
            layer.features = layer.molecules.features.with_columns(new_feat)
            layer.metadata[SEAM_SEARCH_RESULT] = result

            with _Logger.set_plt():
                _Logger.print(f"layer = {layer.name!r}")
                _Logger.print(f"template = {Path(template_path).as_posix()!r}")
                if anti_template is not None:
                    _Logger.print(
                        f"anti_template = {Path(anti_template_path).as_posix()!r}"
                    )
                _Logger.print(f"seam position = {result.seam_pos}")
                widget_utils.plot_seam_search_result(result.scores, npf)

        return _seam_search_on_return

    @set_design(text=capitalize, location=STAnalysis.SeamSearch)
    def seam_search_by_feature(
        self,
        layer: MoleculesLayerType,
        by: Annotated[str, {"choices": _choice_getter("seam_search_by_feature")}],
    ):
        """Search for seams by a feature.

        Parameters
        ----------
        {layer}
        by : str
            Name of the feature that will be used for seam search.
        """
        ui = self._get_main()
        layer = assert_layer(layer, ui.parent_viewer)
        feat = layer.molecules.features
        if by not in feat.columns:
            raise ValueError(f"Column {by} does not exist.")
        npf = utils.roundint(layer.molecules.features[Mole.pf].max() + 1)
        seam_searcher = BooleanSeamSearcher(npf)
        result = seam_searcher.search(feat[by])
        new_feat = result.as_series(feat.shape[0])
        layer.features = layer.molecules.features.with_columns(new_feat)
        ui.reset_choices()  # choices regarding of features need update
        return undo_callback(layer.feature_setter(feat, layer.colormap_info))

    @set_design(text=capitalize, location=STAnalysis.SeamSearch)
    def seam_search_manually(
        self,
        layer: MoleculesLayerType,
        location: int = 0,
    ):
        """Search for seams manually.

        Seam location is represented by a number in the range [0, 2 * npf - 1].

        Parameters
        ----------
        {layer}
        location : int
            Seam location.
        """
        ui = self._get_main()
        layer = assert_layer(layer, ui.parent_viewer)
        feat = layer.molecules.features
        npf = utils.roundint(layer.molecules.features[Mole.pf].max() + 1)
        seam_searcher = ManualSeamSearcher(npf)
        result = seam_searcher.search(location)
        new_feat = result.as_series(feat.shape[0])
        layer.features = layer.molecules.features.with_columns(new_feat)
        ui.reset_choices()  # choices regarding of features need update
        return undo_callback(layer.feature_setter(feat, layer.colormap_info))

    @set_design(text=capitalize, location=Alignment)
    @dask_worker.with_progress(desc="Refining the tilt series")
    def refine_tilt_series(
        self,
        layers: MoleculesLayersType,
        size: _SubVolumeSize = None,
        max_shift: Annotated[nm, {"label": "max shift (nm)", "min": 0.1, "max": 50.0, "step": 0.1}] = 2.0,
        rotation: Annotated[tuple[float, float], {"label": "rotation max/step (deg)"}] = (0, 0),
        ctf: Annotated[bool, {"label": "apply CTF"}] = True,
        bin_size: BinSizeType = 1,
        update_coarse_tomogram: bool = True,
    ):  # fmt: skip
        """Refine the alignment of the tilt series using the molecules.

        The subtomograms of all the layers are averaged as the reference of all the
        molecules, so the layers should be of the same structure (such as tubulins).
        Projections of the average placed at the molecules are compared with the tilt
        images, and the shifts of each tilt image are refined.

        The tilt images are not weighted by the dose when they are compared with the
        projections.

        Parameters
        ----------
        {layers}{size}
        max_shift : nm
            Maximum shift of the tilt images in nm.
        rotation : (float, float)
            Maximum rotation and the step of the tilt images in degrees.
        ctf : bool, default True
            If true, the CTF is applied to the projections of the average, with the
            defocus of each molecule in each tilt, considering its depth. The tilt
            series must have the CTF parameters.
        {bin_size}
        update_coarse_tomogram : bool, default True
            If true, the coarse tomogram for visualization is also reconstructed from
            the refined tilt series.
        """
        t0 = timer()
        layers = assert_list_of_layers(layers, self.parent_viewer)
        main = self._get_main()
        tomo = main.tomogram
        if (src := tomo.tilt_series) is None:
            raise ValueError("The tomogram is not opened from a tilt series.")
        shape = self._get_shape_in_nm(size)
        # the average of all the molecules in the current tilt series is the reference
        mole = _concat_molecules(layers)
        loader = tomo.get_subtomogram_loader(mole, shape, binsize=bin_size)
        yield thread_worker.description(f"Creating template of {_avg_name(layers)}")
        fsc, avg = loader.fsc_with_average(wedge_weighting=True)
        avg = _normalize_average(avg, loader)
        with _Logger.set_plt():
            widget_utils.plot_projections(avg)
        _Logger.print(f"Refining the tilt series using {mole.count()} molecules ...")
        old = src.tilt_series
        loader = src.get_loader(Molecules.empty(), binsize=bin_size)
        yield thread_worker.description("Running tilt series refinement")
        new = loader.refine_tilt_series(
            [(mole, avg)],
            max_shift=max_shift,
            rotation=rotation,
            ctf=ctf,
            freq_weight=fsc,
        ).tilt_series
        if update_coarse_tomogram:
            yield thread_worker.description("Reconstructing coarse tomogram")
            new_ref = src.reconstruct_reference(new)
        else:
            new_ref = None
        t0.toc()

        old_ref = src.reference

        def _apply(tilt_series: "TiltSeries", reference: "ip.ImgArray | None"):
            removed = tomo.update_tilt_series(tilt_series)
            main.GeneralInfo._refer_tomogram(tomo)
            if new_ref is not None and reference is not None:
                src.set_reference(reference)
                main._show_coarse_tomogram(reference)
            if main.SplineControl.need_resample:
                main.sample_subtomograms()
            return removed

        @thread_worker.callback
        def _on_return():
            removed = _apply(new, new_ref)
            _log_tilt_series_shifts(old, new)
            if removed:
                _Logger.print(
                    f"Multi-scale images of bin size {removed} are removed. They are "
                    "reconstructed from the refined tilt series on demand."
                )
            # the tilt series and the coarse tomogram are restored by undo
            return (
                undo_callback(_apply)
                .with_args(old, old_ref)
                .with_redo(lambda: _apply(new, new_ref))
            )

        return _on_return

    @set_design(text=capitalize, location=Alignment)
    @thread_worker.with_progress(desc="Aligning the tilt series")
    def align_tilt_series(
        self,
        splines: SplinesType = None,
        radius_override: Annotated[Optional[nm], {"label": "radius override (nm)", "text": "Use spline radius", "options": {"min": 0.1, "max": 100.0, "step": 0.5, "value": 11.0}}] = 11.0,
        interval: Annotated[nm, {"label": "segment interval (nm)", "min": 2.0, "max": 200.0, "step": 1.0}] = 32.0,
        length: Annotated[nm, {"label": "segment length (nm)", "min": 4.0, "max": 200.0, "step": 1.0}] = 32.0,
        max_shift: Annotated[nm, {"label": "max shift (nm)", "min": 1.0, "max": 200.0, "step": 1.0}] = 20.0,
        resolution: Annotated[nm, {"label": "low-pass resolution (nm)", "min": 0.5, "max": 100.0, "step": 0.5}] = 6.0,
        position_sigma: Annotated[Optional[nm], {"label": "position sigma (nm)", "text": "do not move splines", "options": {"min": 0.1, "max": 100.0, "step": 0.5, "value": 10.0}}] = 10.0,
        offset_per: Annotated[Literal["spline", "segment"], {"widget_type": ToggleButtons}] = "segment",
        fit_tilt_axis: Annotated[Literal["global", "fixed", "per_tilt"], {"widget_type": ToggleButtons}] = "global",
        max_tilt_angle_change: Annotated[float, {"label": "max tilt angle change (deg)", "min": 0.0, "max": 10.0, "step": 0.1}] = 0.5,
        max_x_tilt_change: Annotated[float, {"label": "max X tilt change (deg)", "min": 0.0, "max": 90.0, "step": 1}] = 20,
        progressive: bool = True,
        niter: Annotated[int, {"min": 1, "max": 20, "label": "Number of iterations"}] = 3,
        ctf: Annotated[bool, {"label": "apply CTF"}] = False,
        bin_size: Annotated[int, {"min": 1, "max": 16}] = 4,
        update_splines: bool = True,
        update_coarse_tomogram: bool = True,
    ):  # fmt: skip
        """Coarsely align the tilt series of large errors using the splines.

        Segments of tubes are placed along the splines, and their projections are
        compared with the tilt images. Call `refine_tilt_series` for further refinement.

        The tilt images are not weighted by the dose when they are compared with the
        projections.

        Parameters
        ----------
        {splines}
        radius_override : nm
            Radius override for the segments (tubes). If not specified, the spline
            radius is used.
        interval : nm
            Interval between the centers of the segments along the splines.
        length : nm
            Length of each segment (tube) along the spline. The ends of the tubes are
            smoothly tapered.
        max_shift : nm
            Maximum shift of the segments in the tilt images from the predicted
            positions.
        resolution : nm
            Resolution of the low-pass filter applied to the projections and the tilt
            images. It should be coarser than the lattice spacing (~4 nm), because the
            ends of the segments correlate with the lattice.
        position_sigma : nm, optional
            Standard deviation of the prior of the 3D offsets of the splines. The
            splines picked in the tomogram of a wrong alignment are misplaced,
            especially along the z axis. If not given, the splines are not moved.
        offset_per : "spline" or "segment"
            The segments of the same spline share the 3D offset if "spline", otherwise
            each segment has its own offset.
        fit_tilt_axis : bool
            If true, the tilt axis angle common to all the tilts is also optimized.
        max_tilt_angle_change : float
            If positive, the tilt angles are also optimized within this range (deg)
            around the current ones. The mean change is fixed to zero, as it is a
            rotation of the tomogram.
        progressive : bool
            If true, the tilts are added one by one from the zero tilt, so that the
            errors accumulating over the tilts can be larger than `max_shift`.
        niter : int
            Maximum number of iterations of computing the correlation and optimizing
            the parameters.
        ctf : bool, default True
            If true, the CTF is applied to the projections of the segments, with the
            defocus of each segment in each tilt, considering its depth. The tilt
            series must have the CTF parameters.
        bin_size : int
            Bin size of the tilt images used for the alignment. It does not have to be
            a bin size of the multi-scale images.
        update_splines : bool, default True
            If true, the splines are moved to the filaments in the tomogram of the
            aligned tilt series by the change of the alignment, not by the offsets of
            the segments, so that they are not pulled by the outlier segments. Each
            point of the splines is moved to the position whose projections by the
            aligned tilt series are reconstructed at the point by the current one.
        update_coarse_tomogram : bool, default True
            If true, the coarse tomogram for visualization is also reconstructed from
            the aligned tilt series.
        """
        t0 = timer()
        main = self._get_main()
        tomo = main.tomogram
        if (src := tomo.tilt_series) is None:
            raise ValueError("The tomogram is not opened from a tilt series.")
        indices = main._norm_splines(splines)
        if len(indices) == 0:
            raise ValueError("No spline is given.")
        loader = src.get_loader(Molecules.empty(), binsize=bin_size)
        refs = list[tuple[Molecules, "NDArray[np.float32]"]]()
        for i in indices:
            spl = tomo.splines[i]
            if radius_override is None:
                if spl.radius is None:
                    raise ValueError(f"The radius of spline {i} is not measured yet.")
                radius = spl.radius
            else:
                radius = radius_override
            mole = _spline_segments(spl, interval, length)
            _tube = _image_gen.make_tube_template(spl, length, loader.scale, radius)
            refs.append((mole, _tube))
        nseg = sum(mole.count() for mole, _ in refs)
        _Logger.print(
            f"Aligning the tilt series using {nseg} segments of {len(indices)} "
            "splines ..."
        )
        yield _plot_segment_orientations.with_args(
            np.concatenate([mole.y for mole, _ in refs])
        )
        old = src.tilt_series
        result = loader.align_tilt_series(
            refs,
            max_shift=max_shift,
            cutoff=loader.scale / resolution,  # cycles per pixel
            group_by=_SEGMENT_GROUP if offset_per == "spline" else None,
            position_sigma=position_sigma,
            tilt_axis=fit_tilt_axis,
            max_tilt_angle_change=max_tilt_angle_change,
            max_x_tilt_change=max_x_tilt_change,
            progressive=progressive,
            niter=niter,
            ctf=ctf,
        )
        new = result.loader.tilt_series
        offsets = [
            moved.pos - mole.pos
            for (mole, _), moved in zip(refs, result.molecules, strict=True)
        ]
        new_splines = dict[int, CylSpline]()
        if update_splines and position_sigma is not None:
            for i in indices:
                spl_old = tomo.splines[i]
                spl_new = _move_spline(spl_old, src, new)
                _u = np.linspace(0, 1, max(int(spl_old.length() / 4), 1))
                if spl_new.curvature(_u).max() > spl_old.curvature(_u).max() * 3:
                    _Logger.print(
                        f"Warning: Curvature of spline {i} increased significantly."
                    )
                new_splines[i] = spl_new
        if update_coarse_tomogram:
            yield thread_worker.description("Reconstructing coarse tomogram")
            new_ref = src.reconstruct_reference(new)
        else:
            new_ref = None
        t0.toc()

        old_ref = src.reference
        old_splines = {i: tomo.splines[i] for i in new_splines}

        def _apply(
            tilt_series: "TiltSeries",
            reference: "ip.ImgArray | None",
            spls: dict[int, CylSpline],
        ):
            removed = tomo.update_tilt_series(tilt_series)
            main.GeneralInfo._refer_tomogram(tomo)
            if new_ref is not None and reference is not None:
                src.set_reference(reference)
                main._show_coarse_tomogram(reference)
            for i, spl in spls.items():
                tomo.splines[i] = spl
            if spls:
                main._update_splines_in_images()
            if main.SplineControl.need_resample:
                main.sample_subtomograms()
            return removed

        @thread_worker.callback
        def _on_return():
            removed = _apply(new, new_ref, new_splines)
            _log_tilt_series_alignment(old, new, offsets, result)
            if removed:
                _Logger.print(
                    f"Multi-scale images of bin size {removed} are removed. They are "
                    "reconstructed from the aligned tilt series on demand."
                )
            # the tilt series, the coarse tomogram and the splines are restored by undo
            return (
                undo_callback(_apply)
                .with_args(old, old_ref, old_splines)
                .with_redo(lambda: _apply(new, new_ref, new_splines))
            )

        return _on_return

    @set_design(text="Save last average", location=STAnalysis)
    def save_last_average(self, path: Path.Save[FileFilter.IMAGE]):
        """Save the lastly generated average image."""
        path = Path(path)
        img = self.last_average
        if img is None:
            raise ValueError(
                "No average image is available. You have to average subtomograms first."
            )
        return img.imsave(path)

    @average_all.started.connect
    @align_averaged.started.connect
    @align_all.started.connect
    @calculate_fsc.started.connect
    def _show_subtomogram_averaging(self):
        return self.show()

    @thread_worker.callback
    def _align_all_on_return(
        self, molecules: list[Molecules], old_layers: list[MoleculesLayer]
    ):
        """The return callback function for alignment methods."""
        main = self._get_main()
        new_layers = list[MoleculesLayer]()
        for mole, layer in zip(molecules, old_layers, strict=True):
            points = main.add_molecules(
                mole,
                name=_coerce_aligned_name(layer.name, self.parent_viewer),
                source=layer.source_component,
            )
            new_layers.append(points)
            layer.visible = False
            _Logger.print_html(f"{layer.name!r} &#8594; {points.name!r}")
        return self._undo_for_new_layer([l.name for l in old_layers], new_layers)

    @thread_worker.callback
    def _align_on_landscape_on_return(
        self,
        mole: Molecules,
        name: str,
        source=None,
        metadata: dict[str, Any] = {},
    ):
        main = self._get_main()
        if name.startswith(LANDSCAPE_PREFIX):
            nchars = len(LANDSCAPE_PREFIX)
            mole_name = name[nchars:].strip()
        else:
            mole_name = name
        points = main.add_molecules(
            mole,
            name=_coerce_aligned_name(mole_name, self.parent_viewer),
            source=source,
            metadata=metadata,
        )
        _Logger.print_html(f"{name!r} &#8594; {points.name!r}")
        return mole

    def _undo_for_new_layer(
        self,
        old_names: list[str],
        new_layers: list[MoleculesLayer],
    ):
        @undo_callback
        def out():
            main = self._get_main()
            main._try_removing_layers(new_layers)
            for name in old_names:
                if name not in main.parent_viewer.layers:
                    continue
                main.parent_viewer.layers[name].visible = True

        @out.with_redo
        def out():
            main = self._get_main()
            for points in new_layers:
                main.parent_viewer.add_layer(points)

        return out

    @nogui
    @do_not_record
    def get_template(
        self, template_path: str | Path, scale: float | None = None
    ) -> ip.ImgArray:
        """A non-GUI method to get the template"""
        if scale is None:
            scale = self._get_main().tomogram.scale
        img = self.params._norm_template_param(template_path).provide(scale)
        return ip.asarray(img, axes="zyx").set_scale(zyx=scale)

    @nogui
    @do_not_record
    def get_mask(
        self,
        mask_params: Any,
        scale: float | None = None,
        template_path: str | Path | None = None,
    ) -> ip.ImgArray:
        """A non-GUI method to get the mask."""
        if scale is None:
            scale = self._get_main().tomogram.scale
        if isinstance(mask_params, tuple):
            if template_path is None:
                raise ValueError("Template path is required when using soft-Otsu mask.")
            template = self.params._norm_template_param(template_path).provide(scale)
            radius, sigma = mask_params
            mask = pipe.soft_otsu(radius=radius, sigma=sigma).convert(template, scale)
        elif isinstance(mask_params, (str, Path)):
            mask = pipe.from_file(mask_params).provide(scale)
        else:
            raise TypeError(
                f"Cannot create mask image using parameter: {mask_params!r}"
            )
        return ip.asarray(mask, axes="zyx").set_scale(zyx=scale)

    @nogui
    @do_not_record
    def get_subtomograms(
        self,
        layers: str | MoleculesLayer | list[str | MoleculesLayer],
        shape: tuple[nm, nm, nm],
        bin_size: int = 1,
        order: int = 3,
    ) -> "Array":
        """A non-GUI method to get all the subtomograms as a dask array.

        Parameters
        ----------
        layers : str, MoleculesLayer or list of them
            All the layers that will be used to construct the subtomogram array.
        shape : (nm, nm, nm)
            Shape of output subtomograms.
        bin_size : int, default
            Bin size of the subtomograms.
        order : int, default 3
            Interpolation order.

        Returns
        -------
        Array
            4D Dask array.
        """
        layers = assert_list_of_layers(layers, self.parent_viewer)
        parent = self._get_main()
        tomo = parent.tomogram
        loader = tomo.get_subtomogram_loader(
            _concat_molecules(layers), shape, binsize=bin_size, order=order
        )
        return loader.construct_dask()

    def _get_simple_annealing_model(self, layer: MoleculesLayer):
        # TODO: This method should finally be moved to some utils module since
        # this analysis is independent of annealing. Currently annealing and
        # graph construction cannot be separated.
        parent = self._get_main()
        scale = parent.tomogram.scale
        return _annealing.get_annealing_model(
            layer.molecules,
            layer.source_spline,
            (0, 0, 0),
            scale,
        )

    def _construct_landscape(
        self,
        molecules: Molecules,
        template_path: Any,
        mask_params=None,
        max_shifts: tuple[nm, nm, nm] = (0.8, 0.8, 0.8),
        rotations: _Rotations = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        cutoff: float = 0.5,
        order: int = 3,
        upsample_factor: int = 5,
        bin_size: int = 1,
        method: str = "zncc",
        norm: bool = True,
    ) -> tuple[Landscape, LoaderBase]:
        parent = self._get_main()
        loader = parent.tomogram.get_subtomogram_loader(
            molecules, binsize=bin_size, order=order
        )
        model = _get_alignment(method)
        tmp_prov = self.params._norm_template_param(template_path, allow_multiple=True)
        landscape = Landscape.from_loader(
            loader=loader,
            template=tmp_prov.provide(loader.scale),
            mask=self.params._get_mask(params=mask_params),
            max_shifts=max_shifts,
            upsample_factor=upsample_factor,
            alignment_model=model.with_params(
                rotations=rotations,
                cutoff=cutoff,
                tilt=parent.tomogram.tilt_model,
            ),
        )
        return landscape.normed() if norm else landscape, loader

    def _calculate_signal_noise(
        self,
        layer: MoleculesLayer,
        diameter: nm = 6.0,
        max_shifts: tuple[nm, nm, nm] = (0.5, 0.5, 0.5),
        rotations: _Rotations = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        cutoff: _CutoffFreq = 0.5,
        interpolation: int = 3,
        bin_size: BinSizeType = 1,
        upsample_factor: int = 2,
        method: str = "ncc",
        shift_to_background: tuple[nm, nm, nm] | None = None,
    ):
        main = self._get_main()
        model = _get_alignment(method)
        mole = layer.molecules
        if shift_to_background is None and not main.tomogram.has_halves:
            raise ValueError(
                "Tomogram does not have half tomograms. "
                "Please provide shift_to_background parameter."
            )

        loader = main.tomogram.get_subtomogram_loader(
            mole, binsize=bin_size, order=interpolation
        )
        _sigma = 0.8
        shape = (main.tomogram.nm2pixel(diameter + _sigma * 3, bin_size),) * 3
        _zeros = np.zeros(shape, dtype=np.float32)
        # the scale of the loader is already that of the binned subtomograms
        mask = spherical_mask(diameter / 2, _sigma)(_zeros, loader.scale)
        fsc, (img_0, img_1), img_mask = (
            loader.reshape(shape=shape)
            .order_optimize()
            .fsc_with_halfmaps(mask, seed=0, n_set=1, dfreq=None, squeeze=True)
        )
        avg = _normalize_average((img_0 + img_1) / 2, loader)
        result = widget_utils.FscResult.from_dataframe(fsc, loader.scale)
        yield _plot_current_fsc(result, avg)

        kwargs = {
            "template": avg,
            "mask": mask,
            "max_shifts": max_shifts,
            "upsample_factor": upsample_factor,
            "alignment_model": model.with_params(
                rotations=rotations,
                cutoff=cutoff,
                tilt=main.tomogram.tilt_model,
            ),
        }
        if shift_to_background is not None:
            mole_bg = mole.translate_internal(shift_to_background)
            loader_s_n = main.tomogram.get_subtomogram_loader(
                mole.concat_with(mole_bg), binsize=bin_size, order=interpolation
            )
            # it is faster to load subtomograms at the same time
            yield thread_worker.description("Constructing signal and noise landscapes")
            landscape_s_n = Landscape.from_loader(loader_s_n, **kwargs)
            val_s_n = landscape_s_n.energies.mean(axis=(1, 2, 3))
            val_s = val_s_n[: mole.count()]
            val_n = val_s_n[mole.count() :]
        else:
            loaders = main.tomogram.get_subtomogram_and_noise_loader(
                mole, binsize=bin_size, order=interpolation
            )
            yield thread_worker.description("Constructing signal and noise landscapes")
            landscape_s, landscape_n = Landscape.diff_landscapes(*loaders, **kwargs)

            val_s = landscape_s.energies.mean(axis=(1, 2, 3))
            val_n = landscape_n.energies.mean(axis=(1, 2, 3))
        return val_s, val_n


def _coerce_aligned_name(name: str, viewer: "napari.Viewer"):
    num = 1
    if re.match(rf".*-{ALN_SUFFIX}(\d)+$", name):
        try:
            name, suf = name.rsplit(f"-{ALN_SUFFIX}", 1)
            num = int(suf) + 1
        except Exception:
            num = 1

    existing_names = {layer.name for layer in viewer.layers}
    while name + f"-{ALN_SUFFIX}{num}" in existing_names:
        num += 1
    return name + f"-{ALN_SUFFIX}{num}"


def _normalize_average(
    avg: "NDArray[np.float32]", loader: LoaderBase
) -> "NDArray[np.float32]":
    """Restore the amplitude of the average if the tilt images are weighted."""
    return AverageNormalizer.from_loader(loader)(avg, loader.scale)


def _concat_molecules(layers: MoleculesLayersType) -> Molecules:
    return Molecules.concat([l.molecules for l in layers])


def _avg_name(layers: MoleculesLayersType) -> str:
    if len(layers) == 1:
        name = layers[0].name
    else:
        name = f"{len(layers)}-layers"
    return name


def _get_slice_for_average_subset(method: str, nmole: int, number: int):
    if nmole < number:
        raise ValueError(f"There are only {nmole} subtomograms.")
    match method:
        case "steps":
            step = nmole // number
            sl = slice(0, step * number, step)
        case "first":
            sl = slice(0, number)
        case "last":
            sl = slice(-number, -1)
        case "random":
            sl_all = np.arange(nmole, dtype=np.uint32)
            np.random.shuffle(sl_all)
            sl = sl_all[:number]
        case _:  # pragma: no cover
            raise ValueError(f"method {method!r} not supported.")
    return sl


def _assert_landscape_layer(layer, viewer: napari.Viewer) -> LandscapeSurface:
    if isinstance(layer, str):
        layer = viewer.layers[layer]
    if isinstance(layer, LandscapeSurface):
        return layer
    else:
        raise TypeError(f"Layer {layer.name!r} is not a landscape layer.")


def _default_align_averaged_shifts(mole: Molecules) -> tuple[nm, nm, nm]:
    """Maximum shifts that cover the unit cell, without the shift in the radius."""
    dist = np.linalg.norm(mole.pos[1:] - mole.pos[0], axis=1)
    pf = mole.features[Mole.pf].to_numpy()
    same_pf = pf[1:] == pf[0]
    dy = np.min(dist[same_pf], initial=np.inf)  # axial
    dx = np.min(dist[~same_pf], initial=np.inf)  # lateral
    if not np.isfinite(dy):
        raise ValueError("Cannot determine the maximum shifts from the molecules.")
    if not np.isfinite(dx):
        dx = dy  # only one protofilament
    return (1.8, float(dy) * 0.6, float(dx) * 0.6)


def _radius_of_molecules(layer: MoleculesLayer) -> nm:
    """Distance between the molecules and the axis of the cylinder."""
    mole = layer.molecules
    if spl := layer.source_spline:
        if Mole.position in mole.features.columns:
            return float(cylmeasure.calc_radius(mole, spl).mean())
        if spl.radius is not None:
            return spl.radius
    raise ValueError(
        f"Cannot determine the radius of the cylinder from layer {layer.name!r}. "
        "The layer must have a source spline."
    )


def _update_offset(
    spl: "CylSpline", dr: tuple[nm, nm, nm], radius: nm, mole: Molecules
):
    """Global properties with the offsets after moving `mole` by `dr`."""
    _dz, _dy, _dx = dr
    _offset_y = _dy
    _offset_r = np.sqrt((_dz + radius) ** 2 + _dx**2) - radius
    _offset_a = np.arctan2(_dx, _dz + radius)
    if spl.orientation is Ori.PlusToMinus:
        _offset_y = -_offset_y
        _offset_a = -_offset_a
    if (_offsets := spl.offsets_of_molecules(mole)) is not None:
        # the offsets in the global properties may not be used to map the molecules
        _offset_y += _offsets[0]
        _offset_a += _offsets[1]
    elif spl.props.has_glob([H.offset_axial, H.offset_angular]):
        _offset_y += spl.props.get_glob(H.offset_axial)
        _offset_a += spl.props.get_glob(H.offset_angular)
    if spl.props.has_glob(H.offset_radial):
        _offset_r += spl.props.get_glob(H.offset_radial)
    return spl.props.glob.with_columns(
        pl.Series(H.offset_axial, [_offset_y], dtype=pl.Float32),
        pl.Series(H.offset_angular, [_offset_a], dtype=pl.Float32),
        pl.Series(H.offset_radial, [_offset_r], dtype=pl.Float32),
    )


@thread_worker.callback
def _plot_current_fsc(result: widget_utils.FscResult, avg: ip.ImgArray):
    criteria = [0.5, 0.143]
    with _Logger.set_plt():
        _, axes = plt.subplots(figsize=(8, 4), ncols=2)
        plt.sca(axes[0])
        result.plot(criteria)
        plt.sca(axes[1])
        plt.imshow(np.mean(avg, axis=0), cmap="gray")
        plt.tight_layout()
        plt.show()
    for _c in criteria:
        _r = result.get_resolution(_c)
        _Logger.print_html(f"Resolution at FSC={_c:.3f} ... <b>{_r:.3f} nm</b>")


def _store_halfmaps(layer: "Image", result: template_free.AlignmentResult):
    """Store the FSC and the averages of the half sets of gold-standard alignment.

    They are stored in the same format as `calculate_fsc`, so that they can be saved
    by `save_fsc_result`. Nothing is stored if the half sets are not aligned
    independently.
    """
    if result.half_avgs is None:
        return
    layer.metadata["fsc"] = result.fsc
    layer.metadata["fsc_halfmaps"] = tuple(
        ip.asarray(half.value[np.newaxis], axes="izyx").set_scale(
            zyx=half.scale.x, unit="nm"
        )
        for half in result.half_avgs
    )


@thread_worker.callback
def _plot_shannon_entropy_classification(shannon_entropy: "NDArray[np.floating]"):
    bins = max(min(int(np.sqrt(shannon_entropy.size)), 96), 12)
    # The entropies can be almost the same (~0 if all the molecules are classified
    # with certainty), whose range cannot be split into finite-sized bins.
    lo, hi = float(np.min(shannon_entropy)), float(np.max(shannon_entropy))
    hist_range = (lo, max(hi, lo + 1e-3))
    with _Logger.set_plt():
        plt.figure(figsize=(6, 2))
        plt.hist(
            shannon_entropy,
            bins=bins,
            range=hist_range,
            color="#B771E6",
            edgecolor="gray",
        )
        plt.title("Distribution of Shannon Entropy")
        plt.tight_layout()
        plt.show()


@thread_worker.callback
def _plot_classify_templates(templates: "list[NDArray[np.floating]]"):
    with _Logger.set_plt():
        num_classes = len(templates)
        ncols = min(num_classes, 5)
        nrows = (num_classes + ncols - 1) // ncols
        _, axes = plt.subplots(figsize=(2 * ncols, 2 * nrows), nrows=nrows, ncols=ncols)
        if len(templates) > 1:
            axes: list[plt.Axes] = axes.ravel()
        else:
            axes = [axes]
        for i, (tmpl, ax) in enumerate(zip(templates, axes, strict=False)):
            ax.imshow(np.max(tmpl, axis=0), cmap="gray")
            ax.set_title(f"Class {i}")
            ax.axis("off")
        for ax in axes[num_classes:]:
            ax.axis("off")
        plt.tight_layout()
        plt.show()


class ClassfySubsetPicker:
    def __init__(
        self,
        max_niter: int,
        min_num_molecules: int,
        rng: np.random.Generator,
    ):
        self.max_niter = max_niter
        self.min_num = min_num_molecules
        self.rng = rng
        self.last_mask = None

    def __call__(self, ith: int, num_vols: int):
        if num_vols <= self.min_num or self.max_niter < 3:
            return None  # use all subtomograms

        all_indices = np.arange(num_vols, dtype=np.uint32)
        diff = num_vols - self.min_num
        num = min(
            int(diff * np.sqrt(ith / (self.max_niter - 2))) + self.min_num, num_vols
        )
        if self.last_mask is None or (num_vols - self.last_mask.size < num):
            sl_all = all_indices
        else:
            sl_all = np.setdiff1d(all_indices, self.last_mask)
        self.rng.shuffle(sl_all)
        self.last_mask = np.sort(sl_all[:num])
        _Logger.print(
            f"Using {self.last_mask.size} / {num_vols} subtomograms for iteration {ith + 1}."
        )
        return self.last_mask


def _classify_em_impl(
    templates,
    mask,
    temp_loader: "ExtractedSubvolumeLoader",
    max_num_iters: int,
    inverse_temperature: float,
    cutoff: float,
    picker: ClassfySubsetPicker,
):
    yield _plot_classify_templates.with_args(list(templates))
    _Logger.print("Classification started.")
    yield thread_worker.description("Classification iteration 1")

    for result in temp_loader.iter_classify_em(
        list(templates),
        mask=mask,
        inverse_temperature=inverse_temperature,
        max_niter=max_num_iters,
        cutoff=cutoff,
        subset_picker=picker,
    ):
        _Logger.print(f"Iteration {result.num_iter}")

        # Calculate Shannon entropy for each molecule. Higher entropy means more
        # uncertain classification
        yield _plot_classify_templates.with_args(result.class_templates)
        shannon_entropy = -np.sum(result.probs * np.log2(result.probs + 1e-10), axis=1)
        yield _plot_shannon_entropy_classification.with_args(shannon_entropy)
        # Total number of molecules contributed to each class, but weighted by the
        # probabilities
        contrib = np.sum(result.probs, axis=0)
        contrib_sum = contrib.sum()
        _Logger.print_table(
            {
                "Class ID": list(range(len(result.class_templates))),
                "Sub-volumes (weighted)": [
                    f"{c:.1f} ({c / contrib_sum:.1%})" for c in contrib
                ],
            }
        )
        yield thread_worker.description(
            f"Classification iteration {result.num_iter + 1}"
        )

    return result


def _post_classify_em(result, loader: LoaderBase, all_moles: Molecules):
    avgs = ip.asarray(
        _normalize_average(np.stack(result.class_templates, axis=0), loader),
        axes=["cls", "z", "y", "x"],
    ).set_scale(zyx=loader.scale, unit="nm")

    order = loader.order_argsort()
    if order is None:
        order = slice(None)
    probs = result.probs[order]
    best_class_id = np.argmax(probs, axis=1)
    new_features = [pl.Series("class", best_class_id.astype(np.int32))]
    for i in range(len(result.class_templates)):
        probs_i = probs[:, i]
        new_features.append(pl.Series(f"class_{i:03}_prob", probs_i))
    all_moles_updated = all_moles.with_features(new_features)
    return avgs, all_moles_updated


def _log_tilt_series_shifts(old: "TiltSeries", new: "TiltSeries"):
    """Log the refined shifts of each tilt image."""
    shifts = new.sample_translations - old.sample_translations
    dist = np.linalg.norm(shifts, axis=1)
    _Logger.print_html(
        f"Shifts of the tilt images: mean <b>{dist.mean():.3f} nm</b>, max "
        f"<b>{dist.max():.3f} nm</b>"
    )
    with _Logger.set_plt():
        plt.figure(figsize=(6, 2.4))
        plt.plot(new.tilt_angles, shifts[:, 1], ".-", label="x")
        plt.plot(new.tilt_angles, shifts[:, 0], ".-", label="y")
        plt.xlabel("tilt angle (deg)")
        plt.ylabel("shift (nm)")
        plt.legend()
        plt.tight_layout()
        plt.show()


# feature of the segments of a spline, which share the 3D offset
_SEGMENT_GROUP = "segment-group"


def _spline_segments(spl: CylSpline, interval: nm, length: nm) -> Molecules:
    """Segments of the given length along the spline, whose y axes are the tangents.

    The segments are placed every ``interval`` within the spline, at the center.
    """
    total = spl.length()
    half = min(length, total) / 2
    dists = np.arange(half, total - half + 1e-6, interval)
    dists += (total - half - dists[-1]) / 2
    mole = spl.anchors_to_molecules(dists / total)
    group = np.zeros(mole.count(), dtype=np.int32)
    return Molecules(mole.pos, mole.rotator, features={_SEGMENT_GROUP: group})


def _move_spline(
    spl: CylSpline, src: "TiltSeriesSource", tilt_series: "TiltSeries"
) -> CylSpline:
    """Move the spline to the tomogram of the new alignment of the tilt series.

    The points along the spline (every 1 nm) are transferred by the change of the
    alignment (see `TiltSeriesSource.transfer_points`), and the spline is fitted to
    them again. The offsets of the segments are not used, so that the spline is not
    pulled by the outliers.
    """
    coords = spl.map(np.linspace(0, 1, max(int(np.ceil(spl.length())), 2)))
    new = spl.fit(src.transfer_points(coords, tilt_series), err_max=0.1)
    new.orientation = spl.orientation
    new.radius = spl.radius
    return new


@thread_worker.callback
def _plot_segment_orientations(vec: "NDArray[np.floating]"):
    """Plot the orientations (N, 3) of the segments in the (z, y, x) order.

    The orientations are shown in the equal-area cylindrical map: the in-plane angle
    from the tilt axis (y) and the z component, so that the area of each bin is
    proportional to its solid angle. ``v`` and ``-v`` are the same orientation.
    """
    vec = vec / np.linalg.norm(vec, axis=1, keepdims=True)
    vec = vec * np.where(vec[:, 1:2] < 0, -1.0, 1.0)
    phi = np.rad2deg(np.arctan2(vec[:, 2], vec[:, 1]))
    elev = np.array([-60, -30, 0, 30, 60])
    with _Logger.set_plt():
        plt.figure(figsize=(6, 2.4))
        plt.hist2d(
            phi, vec[:, 0], bins=(18, 9), range=((-90, 90), (-1, 1)), cmap="Blues"
        )
        plt.xticks([-90, -45, 0, 45, 90])
        plt.yticks(np.sin(np.deg2rad(elev)), [f"{e}" for e in elev])
        plt.xlabel("Angle from tilt axis (deg)")
        plt.ylabel("Elevation (deg)")
        plt.colorbar(label="Segments")
        plt.title("Orientations of the segments")
        plt.tight_layout()
        plt.show()


def _log_tilt_series_alignment(
    old: "TiltSeries",
    new: "TiltSeries",
    offsets: "list[NDArray[np.float32]]",
    result,
):
    """Log the aligned tilt series, the offsets of the splines and the scores."""
    rotation = float(np.mean(new.tilt_axis_angle - old.tilt_axis_angle))
    _Logger.print_html(f"Rotation of the tilt axis: <b>{rotation:.3f}&deg;</b>")
    tilt_change = new.tilt_angles - old.tilt_angles
    x_tilt_change = new.x_tilts - old.x_tilts
    if np.any(tilt_change != 0):
        _Logger.print_html(
            "Changes of the tilt angles: rms "
            f"<b>{np.sqrt(np.mean(tilt_change**2)):.3f}&deg;</b>, max "
            f"<b>{np.abs(tilt_change).max():.3f}&deg;</b>"
        )
    if np.any(x_tilt_change != 0):
        _Logger.print_html(
            "Changes of the X tilts: rms "
            f"<b>{np.sqrt(np.mean(x_tilt_change**2)):.3f}&deg;</b>, max "
            f"<b>{np.abs(x_tilt_change).max():.3f}&deg;</b>"
        )
    _log_tilt_series_shifts(old, new)
    offset_rms = np.sqrt(
        np.array([offset.mean(axis=0) for offset in offsets]) ** 2
    ).mean()
    _Logger.print(f"Offset of spline: rms = {offset_rms:.3f} nm")
    with _Logger.set_plt():
        plt.figure(figsize=(6, 2.4))
        plt.plot(new.tilt_angles, np.concatenate(result.scores).mean(axis=0), ".-")
        plt.xlabel("Tilt angle (deg)")
        plt.ylabel("Mean ZNCC")
        plt.tight_layout()
        plt.show()


def _log_mean_sd_for_detect_defect(mean_s, std_s, mean_n, std_n):
    cohens_d = abs(mean_s - mean_n) / np.sqrt((std_s**2 + std_n**2) / 2)

    _Logger.print(f"Signal = {mean_s:.3f} +/- {std_s:.3f}")
    _Logger.print(f"Noise = {mean_n:.3f} +/- {std_n:.3f}")
    _Logger.print(f"Cohen's d = {cohens_d:.3f}")


impl_preview(SubtomogramAveraging.align_all_rma, text="Preview molecule network")(
    _annealing.preview_single
)
impl_preview(SubtomogramAveraging.align_all_mt_rma, text="Preview molecule network")(
    _annealing.preview_single_mt
)
impl_preview(
    SubtomogramAveraging.run_rma_on_landscape, text="Preview molecule network"
)(_annealing.preview_landscape_function)
