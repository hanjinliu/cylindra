from typing import TYPE_CHECKING, Annotated, Any

import impy as ip
import numpy as np
from dask import array as da
from magicclass import (
    MagicTemplate,
    abstractapi,
    box,
    field,
    magicclass,
    set_design,
    vfield,
)
from magicclass.ext.pyqtgraph import QtMultiImageCanvas
from magicclass.logging import getLogger
from magicclass.types import Path
from numpy.typing import NDArray

from cylindra.const import FileFilter, Mode
from cylindra.const import PropertyNames as H
from cylindra.types import get_available_binsize
from cylindra.utils import Projections, map_coordinates_task
from cylindra.widgets.subwidgets._child_widget import ChildWidget

if TYPE_CHECKING:
    from magicgui.widgets import Slider

    from cylindra.components import CylSpline

_Logger = getLogger("cylindra")


def delayed_map_coordinates(
    input: ip.ImgArray | ip.LazyImgArray,
    coordinates: np.ndarray,
):
    """Try to map coordinates. If failed (out-of-bound), return an zero array."""
    try:
        out = map_coordinates_task(
            input, coordinates, order=1, mode=Mode.constant, cval=np.mean
        )
    except ValueError:
        out = da.zeros(coordinates.shape[1:], dtype=input.dtype)
    return out


@magicclass(
    widget_type="groupbox", name="Spline Control", error_mode="stderr", record=False
)
class SplineControl(ChildWidget):
    """Control and visualization along splines

    Attributes
    ----------
    num : int
        Splines in current tomogram.
    pos : int
        Position along the spline.
    canvas : QtMultiImageCanvas
        2-D projections of subtomogram at current position.
    """

    def __post_init__(self):
        self._projections: list[Projections] = None
        self._use_original_contrast = False
        self._bin_size: int | None = None

        self.canvas.min_height = 200
        self.canvas.max_height = 230
        self.canvas[0].lock_contrast_limits = True
        self.canvas[0].title = "XY-Projection"
        self.canvas[1].lock_contrast_limits = True
        self.canvas[1].title = "XZ-Projection"
        self.canvas[2].lock_contrast_limits = True
        self.canvas[2].title = "Rot. average"

        self.canvas.enabled = False

    def _get_splines(self, *_) -> list[int]:
        """Get list of spline objects for categorical widgets."""
        try:
            tomo = self._get_main().tomogram
        except Exception:
            return []
        if tomo is None:
            return []
        return [(f"({i}) {spl}", i) for i, spl in enumerate(tomo.splines)]

    def _get_bin_size_choices(self, gui) -> list[int | None]:
        bin_size_choices = get_available_binsize(gui)
        return [("Use the coarsest one", None)] + bin_size_choices

    @magicclass(layout="horizontal", properties={"margins": (0, 0, 0, 0)}, record=False)
    class SplineId(ChildWidget):
        num = abstractapi()
        prev_spline = abstractapi()
        next_spline = abstractapi()

    num = vfield(int, label="Spline", location=SplineId).with_choices(_get_splines)
    pos = vfield(int, widget_type="Slider", label="Position").with_options(max=0)
    canvas = box.resizable(
        field(QtMultiImageCanvas, name="Figure").with_options(nrows=1, ncols=3),
        x_enabled=False,
    )

    @set_design(max_width=24, text="<", location=SplineId)
    def prev_spline(self):
        """Previous spline."""
        if self.num is None:
            return None
        self.num = max(0, self.num - 1)

    @set_design(max_width=24, text=">", location=SplineId)
    def next_spline(self):
        """Next spline."""
        num_splines = len(self._get_main().tomogram.splines)
        if self.num is None or num_splines == 0:
            return None
        self.num = min(num_splines - 1, self.num + 1)

    @magicclass(layout="horizontal", properties={"margins": (0, 0, 0, 0)}, record=False)
    class footer(MagicTemplate):
        highlight_subvolume = vfield(False).with_options(text="Highlight subvolume")
        edit_projection_settings = abstractapi()
        auto_contrast = abstractapi()
        copy_screenshot = abstractapi()
        save_screenshot = abstractapi()
        log_screenshot = abstractapi()

    @set_design(max_width=56, text="Setting", location=footer)
    def edit_projection_settings(
        self,
        use_original_contrast: bool,
        bin_size: Annotated[int, {"choices": _get_bin_size_choices}],
    ):
        """Edit the projection settings."""
        self._use_original_contrast = use_original_contrast
        self._bin_size = bin_size
        self._num_changed()
        self.canvas[0].auto_range()
        self.canvas[1].auto_range()
        self.canvas[2].auto_range()

    @set_design(max_width=40, text="Auto", location=footer)
    def auto_contrast(self):
        """Auto-contrast by the current projection."""
        if self._projections is None:
            return None  # nothing to adjust
        proj = self._projections[self.pos]
        clim = np.min(proj.yx), np.max(proj.yx)
        for each in self.canvas:
            each.contrast_limits = clim

    @set_design(max_width=40, text="Copy", location=footer)
    def copy_screenshot(self):
        """Copy a screenshot of the projections to clipboard."""
        return self.canvas.to_clipboard()

    @set_design(max_width=40, text="Save", location=footer)
    def save_screenshot(self, path: Path.Save[FileFilter.PNG]):
        """Take a screenshot of the projections and save it."""
        from skimage.io import imsave

        img = self.canvas.render()
        return imsave(path, img)

    @set_design(max_width=40, text="Log", location=footer)
    def log_screenshot(self):
        """Take a screenshot of the projections and show in the logger."""
        import matplotlib.pyplot as plt

        img = self.canvas.render()
        with _Logger.set_plt():
            plt.imshow(img)
            plt.axis("off")
            plt.show()

    @num.connect
    @pos.connect
    @footer.highlight_subvolume.connect
    def _highlight(self):
        """Change camera focus to the position of current spline fragment."""
        parent = self._get_main()
        if parent.parent_viewer is None:
            return
        highlight = parent._reserved_layers.highlight
        if not self.footer.highlight_subvolume:
            if highlight in parent.parent_viewer.layers:
                parent.parent_viewer.layers.remove(highlight)
            return

        tomo = parent.tomogram
        if tomo.splines.count() == 0:
            return
        if highlight not in parent.parent_viewer.layers:
            parent.parent_viewer.add_layer(highlight)

        spl = tomo.splines[self.num]
        anc = spl.anchors[self.pos]
        pos = spl.map(anc)
        # vec = spl.map(anc, der=1)
        highlight.data = pos
        scale = parent._reserved_layers.scale
        highlight.size = tomo.splines[self.num].config.fit_width / scale * 2

    @property
    def need_resample(self) -> bool:
        """True if the canvas is showing the old data."""
        return self.canvas[0].image is not None

    @num.connect
    def _num_changed(self):
        num = self.num
        if num is None:
            return
        main = self._get_main()
        tomo = main.tomogram
        if num >= tomo.splines.count():
            return
        spl = tomo.splines[num]
        if spl.props.loc.height == 0:
            main.LocalProperties._init_text()
            main.LocalProperties._init_plot()
        pos_slider: Slider = self["pos"]
        if spl.props.loc.height > 0:
            pos_slider.max = max(spl.props.loc.height - 1, 0)
        elif spl.has_anchors:
            pos_slider.max = max(spl.anchors.size - 1, 0)
        else:
            self.pos = 0
            pos_slider.max = 0
        if spl.has_anchors:
            self._load_projection(spl)
            self._update_canvas(num=num)

    def _load_projection(self, spl: "CylSpline"):
        main = self._get_main()
        tomo = main.tomogram

        # update plots in pyqtgraph, if properties exist
        main.LocalProperties._plot_properties(spl)

        if tomo.is_dummy:
            return

        # calculate projection
        anc = spl.anchors
        if (npfs := spl.props.get_loc(H.npf, None)) is not None:
            npf_list = npfs
        elif (npf := spl.props.get_glob(H.npf, None)) is not None:
            npf_list = [npf] * anc.size
        else:
            npf_list = [0] * anc.size
        binsize, imgb, tr = self._get_bin_size_and_image()
        length_px = tomo.nm2pixel(spl.config.fit_depth, binsize=binsize)
        width_px = tomo.nm2pixel(spl.config.fit_width, binsize=binsize)

        mole = spl.anchors_to_molecules(anc).translate(np.broadcast_to(-tr, 3))
        loc_shape = (width_px, length_px, width_px)
        coords = mole.local_coordinates(
            shape=loc_shape,
            scale=tomo.scale * binsize,
            squeeze=False,
        )
        projections = list[Projections]()
        if tomo.is_inverted and self._use_original_contrast:
            imgb = -imgb
        for crds, npf in zip(coords, npf_list, strict=True):
            mapped = delayed_map_coordinates(imgb, crds)
            dsk = da.from_delayed(mapped, shape=loc_shape, dtype=imgb.dtype)
            projections.append(Projections(dsk, npf=npf))

        self._projections = projections

    @pos.connect
    def _update_canvas(self, pos: int | None = None, num: int | None = None):
        parent = self._get_main()
        tomo = parent.tomogram
        binsize, _, _ = self._get_bin_size_and_image()
        if num is None:
            num = self.num
        if pos is None:
            pos = self.pos

        if self._projections is None or num is None or pos is None:
            return self._clear_all_layers()
        if num >= len(tomo.splines):
            return

        spl = tomo.splines[num]
        # Set projections
        proj = self._projections[pos].compute()
        self._update_projections(proj)

        if spl.props.has_loc(H.radius):
            radii = spl.props.get_loc(H.radius)
            if len(radii) != self["pos"].max + 1:
                return None
            r0 = radii[pos]
        elif spl.props.has_glob(H.radius):
            r0 = spl.props.get_glob(H.radius)
        else:
            return None
        lz, ly, lx = proj.shape
        depths = list(spl.props.window_size.values())
        if len(depths) == 0:
            ylen = 25 / binsize / tomo.scale
        else:
            ylen = depths[0] / 2 / binsize / tomo.scale

        # innter/outer radius of the cylinder
        rrange = spl.radius_range(r0)
        rmin = rrange[0] / tomo.scale / binsize
        rmax = rrange[1] / tomo.scale / binsize

        # draw a square in YX-view
        ymin, ymax = ly / 2 - ylen - 0.5, ly / 2 + ylen + 0.5
        xmin, xmax = -rmax + lx / 2 - 1, rmax + lx / 2
        xy = [xmin, xmin, xmax, xmax, xmin], [ymin, ymax, ymax, ymin, ymin]
        self._add_curve(0, [xy])

        # draw two circles in ZX-view
        center = (lx / 2 - 0.5, lz / 2 - 0.5)
        self._add_curve(1, [_circle(_r, center=center) for _r in [rmin, rmax]])

        # update texts
        kw = {"size": 16, "color": "lime", "anchor": (0.5, 0.5)}
        if spl.orientation == "PlusToMinus":
            self.canvas[1].add_text(*center, "+", **kw)
        elif spl.orientation == "MinusToPlus":
            self.canvas[1].add_text(*center, "-", **kw)

        # update pyqtgraph of local properties
        if spl.has_anchors:
            xs = spl.anchors * spl.length()
            parent.LocalProperties._plot_spline_position(xs[pos])
        else:
            parent.LocalProperties._init_plot()

    def _move_to_nearest_anchor(self, x: float):
        """Move to the anchor nearest to the given length (nm) along the spline."""
        main = self._get_main()
        tomo = main.tomogram
        if (num := self.num) is None or num >= tomo.splines.count():
            return
        spl = tomo.splines[num]
        if not spl.has_anchors:
            return
        xs = spl.anchors * spl.length()
        pos = min(int(np.argmin(np.abs(xs - x))), self["pos"].max)
        self.pos = pos
        # snap the line to the anchor even if `pos` did not change
        main.LocalProperties._plot_spline_position(xs[pos])

    def _init_widget(self):
        self.pos = 0
        self["pos"].max = 0
        self.footer.highlight_subvolume = False

        for i in range(3):
            del self.canvas[i].image
            self.canvas[i].layers.clear()
            self.canvas[i].text_overlay.text = ""
        self._projections = None

    def _clear_all_layers(self):
        for ic in range(3):
            self.canvas[ic].layers.clear()

    def _update_projections(self, proj: Projections):
        self.canvas[0].image = proj.yx
        self.canvas[1].image = proj.zx
        if proj.zx_ave is not None:
            self.canvas[2].image = proj.zx_ave
        else:
            del self.canvas[2].image

    def _add_curve(self, i: int, data: list[tuple[Any, Any]]):
        self.canvas[i].layers.clear()
        for x, y in data:
            self.canvas[i].add_curve(x, y, color="lime", antialias=True)

    def _reset_contrast_limits(self):
        for i in range(3):
            img = self.canvas[i].image
            if img is not None:
                self.canvas[i].contrast_limits = [img.min(), img.max()]

    @num.connect
    def _highlight_spline_in_main(self, num: int):
        if num is None:
            return
        main = self._get_main()
        return main._highlight_spline()

    @num.connect
    def _update_global_properties(self, num: int):
        """Show global property values in widgets."""
        if num is None:
            return
        main = self._get_main()
        return main._update_global_properties_in_widget()

    @num.connect
    @pos.connect
    def _update_local_properties(self, _=None):
        main = self._get_main()
        return main._update_local_properties_in_widget()

    def _get_bin_size_and_image(
        self,
    ) -> tuple[float, ip.ImgArray | ip.LazyImgArray, float | NDArray[np.float64]]:
        """Bin size, the image and the position (nm) of its first voxel."""
        main = self._get_main()
        binsize = self._bin_size or main._current_binsize
        ts = main.tomogram.tilt_series
        if ts is not None and binsize == ts.reference_binsize:
            # the coarse tomogram of the tilt series is only for visualization
            layers = main._reserved_layers
            return binsize, layers.image_data, layers.translate
        try:
            imgb = main.tomogram._get_multiscale_or_original(binsize)
        except ValueError:
            binsize = main._current_binsize
            imgb = main.tomogram._get_multiscale_or_original(binsize)

        return binsize, imgb, main.tomogram.multiscale_translation(binsize)


def _circle(
    r: float, center: tuple[float, float] = (0, 0)
) -> tuple[np.ndarray, np.ndarray]:
    """Return the coordinates of a circle with radius r and center center."""
    theta = np.linspace(0, 2 * np.pi, 360)
    x = r * np.cos(theta) + center[0]
    y = r * np.sin(theta) + center[1]
    return x, y
