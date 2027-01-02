from __future__ import annotations

from functools import wraps
from typing import TYPE_CHECKING, Callable, Iterator
from weakref import WeakSet

import impy as ip
import numpy as np
from napari.layers import Image, Layer, Points, Shapes
from numpy.typing import NDArray

from cylindra.const import (
    IS_SEGMENT,
    SELECTION_LAYER_NAME,
    SPLINE_ID,
    WORKING_LAYER_NAME,
    ImageFilter,
    Ori,
    SplineColor,
)
from cylindra.widgets._main_utils import fast_percentile

if TYPE_CHECKING:
    from cylindra._napari._layers import SplineLayer
    from cylindra.components import CylSpline, SplineSegment


class ReservedLayers:
    """A class that stores layers reserved for a cylindra session."""

    def __init__(self):
        self.set_light_background(False)
        self.image = Image(
            ip.zeros((1, 1, 1), axes="zyx"),
            colormap=self._default_cmap,
            rendering=self._default_3d_rendering,
            units=["nm"] * 3,
            projection_mode="none",
        )
        self.prof = _prof_layer()
        self.work = _work_layer()
        self.highlight = Points(
            ndim=3,
            name="Highlight",
            face_color="transparent",
            border_color="crimson",
            border_width=0.16,
            border_width_is_relative=True,
            projection_mode="rescale_spherical",
            blending="translucent_no_depth",
            units=["nm"] * 3,
        )
        self.highlight.locked = True
        self.plane = Shapes(
            ndim=3,
            name="Picker Plane",
            face_color=[1.0, 0.2, 0.2, 0.44],
            edge_color=[1.0, 0.2, 0.2, 0.84],
            units=["nm"] * 3,
        )
        self.plane.locked = True
        self.highlight.editable = False
        self.plane.editable = False
        self.to_be_removed = WeakSet[Layer]()
        self.is_lazy = False
        self.ref_inverted = False
        # (method, resolution) of the filter applied to the reference image
        self.ref_filter: tuple[ImageFilter, float] | None = None

    def update_image(self, img: ip.ImgArray, tr: float | NDArray[np.floating]):
        """Update the reserved image layer.

        `tr` is the position (nm) of the first voxel, common to all the axes or (z, y, x).
        """
        self.image.data = img
        self.image.scale = list(img.scale.values())
        self.image.name = img.name
        self.image.translate = np.broadcast_to(tr, 3)
        self.image.contrast_limits = _calc_contrast_limits(img)

    def reset_image(self, img: ip.ImgArray, tr: float | NDArray[np.floating]):
        """Reset the reserved image layer. See `update_image` for the arguments."""
        self.image = Image(
            img,
            colormap=self._default_cmap,
            rendering=self._default_3d_rendering,
            scale=list(img.scale.values()),
            name=img.name,
            translate=np.broadcast_to(tr, 3),
            contrast_limits=_calc_contrast_limits(img),
            blending="translucent_no_depth",
            units=["nm"] * img.ndim,
            projection_mode="none",
        )
        self.image.bounding_box.points = False
        self.image.bounding_box.line_color = "#a0a0a0"
        self.image.locked = True

    def set_light_background(self, is_light_background: bool):
        """Set whether to use a light background colormap."""
        if is_light_background:
            self._default_cmap = "gray_r"
            self._default_3d_rendering = "minip"
        else:
            self._default_cmap = "gray"
            self._default_3d_rendering = "mip"

    def highlight_spline(self, i: int):
        """Highlight the current spline."""
        layer = self.prof
        is_this_spl = layer.features[SPLINE_ID] == i
        is_segment = layer.features[IS_SEGMENT]
        # update face color
        layer.face_color = SplineColor.DEFAULT
        layer.face_color[is_this_spl & (~is_segment)] = SplineColor.SELECTED
        layer.face_color[is_segment] = SplineColor.SEGMENT
        # update size
        size = layer.size.astype(np.float32)
        size[is_segment] = self.prof._size_spline * 1.8
        layer.size = size
        layer.refresh()

    def add_spline(self, i: int, spl: CylSpline):
        """Add spline sample data to the layer."""
        interval = self.prof._size_spline
        length = spl.length()
        num = max(int(length / interval) + 1, 2)
        offset = interval * 1.8 / length
        spl_pos = np.linspace(0, 1, num)
        pos = np.concatenate([[-offset], spl_pos, [1 + offset]])
        fit = spl.map(pos)
        self.prof.feature_defaults[SPLINE_ID] = i
        self.prof.feature_defaults[IS_SEGMENT] = False
        self.prof.current_size = self.prof._size_spline
        self.prof.add(fit)
        sizes = self.prof.size.astype(np.float32)
        sizes[-num - 2] = sizes[-1] = 0.01
        self.prof.size = sizes
        for seg in spl.segments:
            self.add_spline_segment(i, spl, seg)
        return spl.map(spl_pos)

    def add_spline_segment(self, i: int, spl: CylSpline, segment: SplineSegment):
        interval = self.prof._size_spline / 2
        length = segment.length(spl)
        num = int(length / interval)
        fit = segment.sample(spl, num)
        self.prof.feature_defaults[SPLINE_ID] = i
        self.prof.feature_defaults[IS_SEGMENT] = True
        self.prof.current_symbol = "ring"
        self.prof.current_face_color = SplineColor.SEGMENT
        self.prof.current_size = self.prof._size_spline
        self.prof.add(fit)

    def rescale_layers(self, factor: float):
        """Update the scale of the reserved layers."""
        self.image.scale = [s * factor for s in self.image.scale]
        self.image.translate = [t * factor for t in self.image.translate]
        self.prof.data = [d * factor for d in self.prof.data]
        self.work.data = self.work.data * factor

    @property
    def image_data(self) -> ip.ImgArray:
        return self.image.data

    @property
    def scale(self) -> float:
        """Scale of the reserved image layer."""
        return self.image.scale[-1]

    @property
    def translate(self) -> NDArray[np.float64]:
        """(z, y, x) translation (nm) of the reserved image layer.

        The voxel `i` of `image_data` is at `i * scale + translate` nm in the world
        coordinates, so this value must be subtracted from the world coordinates (such
        as the positions of splines) before sampling `image_data`. The values are
        different between the axes if the image is the coarse tomogram of a tilt series.
        """
        return np.array(self.image.translate[-3:], dtype=np.float64)

    def select_spline(self, i: int, default: int):
        """Set the i-th spline the current selected spline."""
        features = self.prof.features
        spline_id = features[SPLINE_ID]
        spec = spline_id != i
        old_data = self.prof.data
        self.prof.data = old_data[spec]
        new_features = features[spec].copy()
        spline_id = new_features[SPLINE_ID].to_numpy(copy=True)
        spline_id[spline_id >= i] -= 1
        new_features[SPLINE_ID] = spline_id
        self.prof.features = new_features
        self.prof.feature_defaults[SPLINE_ID] = default
        self.prof.feature_defaults[IS_SEGMENT] = False

    def init_layers(self):
        self.prof = _prof_layer()
        self.work = _work_layer()

    def set_orientation(self, idx: int, orientation: Ori):
        """Set the orientation marker."""
        layer = self.prof
        spec = (layer.features[SPLINE_ID] == idx) & (~layer.features[IS_SEGMENT])
        symbol_arr = layer.symbol.copy()
        size_arr = layer.size.astype(np.float32)
        bc_arr = layer.border_color.copy()

        symbol_of_interest = symbol_arr[spec]
        size_of_interest = size_arr[spec]
        bc_of_interest = bc_arr[spec]

        _size_pol = layer._size_polarity_marker
        match orientation:
            case Ori.none:
                symbol_a, symbol_b = "x", "x"
                size_edge = 0.01
                bc = [0, 0, 0, 0]
            case Ori.MinusToPlus:
                symbol_a, symbol_b = "-", "+"
                size_edge = _size_pol if layer.show_polarity else 0.01
                bc = [0, 0, 0, 1]
            case Ori.PlusToMinus:
                symbol_a, symbol_b = "+", "-"
                size_edge = _size_pol if layer.show_polarity else 0.01
                bc = [0, 0, 0, 1]
            case ori:  # pragma: no cover
                raise RuntimeError(ori)

        symbol_of_interest[0], symbol_of_interest[-1] = symbol_a, symbol_b
        size_of_interest[0] = size_of_interest[-1] = size_edge
        bc_of_interest[0] = bc_of_interest[-1] = bc
        if len(symbol_of_interest) > 2:
            symbol_of_interest[1:-1] = "o"

        # update
        symbol_arr[spec] = symbol_of_interest
        size_arr[spec] = size_of_interest
        bc_arr[spec] = bc_of_interest
        layer.symbol = list(symbol_arr)
        layer.size = size_arr
        layer.border_color = bc_arr
        layer.selected_data = []
        layer.refresh()


def _prof_layer() -> SplineLayer:
    from cylindra._napari._layers import SplineLayer

    prof = SplineLayer(
        ndim=3,
        projection_mode="rescale_spherical",
        size=8.0,
        name=SELECTION_LAYER_NAME,
        features={
            SPLINE_ID: np.zeros(0, dtype=np.uint32),
            IS_SEGMENT: np.zeros(0, dtype=bool),
        },
        opacity=0.4,
        border_color=[0, 0, 0, 1],
        face_color=SplineColor.DEFAULT,
        text={"color": "yellow"},
        units=["nm"] * 3,
    )
    prof.feature_defaults[SPLINE_ID] = 0
    prof.feature_defaults[IS_SEGMENT] = False
    prof.locked = True
    return prof


def _work_layer() -> Points:
    work = Points(
        ndim=3,
        projection_mode="rescale_spherical",
        size=8,
        name=WORKING_LAYER_NAME,
        face_color="yellow",
        blending="translucent",
        units=["nm"] * 3,
    )
    work.mode = "add"
    work.bind_key("Ctrl-C")(_no_repeat(_work_layer_copy))
    work.bind_key("Ctrl-X")(_no_repeat(_work_layer_cut))
    work.bind_key("Ctrl-V")(_no_repeat(_work_layer_paste))
    work.locked = True
    return work


_CLIPBOARD_KEY = "cylindra.clipboard"


def _no_repeat(func: Callable[[Points], None]) -> Callable[[Points], Iterator[None]]:
    """Make a key binding that runs only once while the key is held.

    Since napari 0.10, key bindings are auto-repeated while the key is held, except
    for generator bindings, whose release step is pending until the key is released.
    """

    @wraps(func)
    def _wrapped(layer: Points):
        func(layer)
        yield

    return _wrapped


def _work_layer_copy(layer: Points):
    """Copy the points to the internal clipboard."""
    if sel := sorted(layer.selected_data):
        layer.metadata[_CLIPBOARD_KEY] = layer.data[sel].copy()


def _work_layer_cut(layer: Points):
    """Cut the points to the internal clipboard."""
    if sel := sorted(layer.selected_data):
        layer.metadata[_CLIPBOARD_KEY] = layer.data[sel].copy()
        layer.data = np.delete(layer.data, sel, axis=0)
        # the indices now point to other points
        layer.selected_data = set()


def _work_layer_paste(layer: Points):
    """Paste the points from the internal clipboard."""
    if _CLIPBOARD_KEY in layer.metadata:
        clip_data = layer.metadata[_CLIPBOARD_KEY]
        if not isinstance(clip_data, np.ndarray):
            return
        data_old = layer.data
        data_new = layer.data = np.vstack([data_old, clip_data])
        layer.selected_data = list(range(data_old.shape[0], data_new.shape[0]))


def _calc_contrast_limits(arr: np.ndarray) -> tuple[float, float]:
    """Calculate contrast limits for an array."""
    cmin, cmax = fast_percentile(arr, [0.1, 99.9])
    if cmin >= cmax:
        cmax = cmin + 1
    return float(cmin), float(cmax)
