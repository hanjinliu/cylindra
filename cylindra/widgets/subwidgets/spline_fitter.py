from time import sleep
from typing import Annotated

import impy as ip
import numpy as np
from magicclass import (
    MagicTemplate,
    abstractapi,
    bind_key,
    do_not_record,
    field,
    magicclass,
    set_design,
)
from magicclass.ext.pyqtgraph import QtImageCanvas, mouse_event
from magicclass.undo import undo_callback
from magicclass.utils import thread_worker
from magicclass.widgets import ToggleSwitch

from cylindra.const import Mode, nm
from cylindra.const import PropertyNames as H
from cylindra.utils import (
    centroid,
    layer_line_frequency,
    layer_line_power,
    map_coordinates,
    rotated_auto_zncc,
    roundint,
)
from cylindra.widget_utils import capitalize
from cylindra.widgets.subwidgets._child_widget import ChildWidget

_FILP_X = ip.slicer.x[::-1]


@magicclass(layout="horizontal")
class SplineFitter(ChildWidget):
    """Manually fit cylinders with spline curves with longitudinal projections.

    Attributes
    ----------
    num : int
        Spline number in current tomogram.
    pos : int
        Position along the spline.
    err_max : float
        Maximum allowed error (nm) for spline fitting.
    auto_contrast : bool
        Automatically adjust contrast limits.
    layer_line : bool
        Show the power of the axial layer line instead of the projection along the
        spline. The layer line is determined from the global pitch if it is already
        measured, otherwise the strongest one in the spacing range of the spline config
        is used. The cylinder wall appears as a ring. Useful if the cylinder is nearly
        perpendicular to the tilt axis, where the projection has no information along
        the z axis.
    delay : int
        Delay time (msec) of auto centering between positions. Useful for visually
        checking the results.
    """

    def __init__(self) -> None:
        self._max_interval: nm = 50.0
        self.subtomograms: ip.ImgArray | None = None  # 2D projections
        self._subtomograms_3d: ip.ImgArray | None = None  # sampled volumes

    def __post_init__(self):
        self.shifts: list[np.ndarray] = None
        self.canvas.min_height = 160
        self._infline_v = self.canvas.add_infline(
            pos=[0, 0], degree=90, color="lime", lw=2
        )
        self._infline_h = self.canvas.add_infline(
            pos=[0, 0], degree=0, color="lime", lw=2
        )
        theta = np.linspace(0, 2 * np.pi, 100, endpoint=False)
        cos = np.cos(theta)
        sin = np.sin(theta)
        self._circ_inner = self.canvas.add_curve(
            cos, sin, color="lime", lw=2, ls="--", antialias=True
        )
        self._circ_outer = self.canvas.add_curve(
            2 * cos, 2 * sin, color="lime", lw=2, ls="--", antialias=True
        )

        @self.canvas.mouse_clicked.connect
        def _(e: mouse_event.MouseClickEvent):
            if "left" not in e.buttons():
                return
            x, z = e.pos()
            self._update_cross(x, z)

    @magicclass(record=False)
    class LeftPanel(MagicTemplate):
        canvas = abstractapi()
        fit = abstractapi()

    @magicclass(record=False)
    class RightPanel(MagicTemplate):
        """Select and fit splines."""

        num = abstractapi()
        pos = abstractapi()
        err_max = abstractapi()
        auto_contrast = abstractapi()
        layer_line = abstractapi()
        resample_volumes = abstractapi()
        auto_center = abstractapi()
        auto_center_all = abstractapi()
        delay = abstractapi()

    @bind_key("Esc")
    def _close(self):
        return self.close()

    @bind_key("Up")
    @bind_key("F")
    def _next_pos(self):
        self.pos.value = min(self.pos.value + 1, self.pos.max)
        self._focus_me()

    @bind_key("Down")
    @bind_key("B")
    def _prev_pos(self):
        self.pos.value = max(self.pos.value - 1, self.pos.min)
        self._focus_me()

    @bind_key("Right")
    def _next_num(self):
        self.num.value = min(self.num.value + 1, self.num.max)
        self._focus_me()

    @bind_key("Left")
    def _prev_num(self):
        self.num.value = max(self.num.value - 1, self.num.min)
        self._focus_me()

    canvas = field(QtImageCanvas, location=LeftPanel).with_options(lock_contrast_limits=True)  # fmt: skip
    num = field(int, label="Spline", location=RightPanel, record=False).with_options(max=0)  # fmt: skip
    pos = field(int, label="Position", location=RightPanel, record=False).with_options(max=0)  # fmt: skip
    err_max = field(0.5, label="Max error", location=RightPanel, record=False).with_options(step=0.05)  # fmt: skip
    auto_contrast = field(False, location=RightPanel, record=False)
    layer_line = field(ToggleSwitch, location=RightPanel, record=False).with_options(text="Layer-line projection")  # fmt: skip
    delay = field(100, location=RightPanel, record=False).with_options(min=0, max=2000)  # fmt: skip

    @auto_contrast.connect
    def _auto_contrast_changed(self, checked: bool):
        self.canvas.lock_contrast_limits = not checked
        if checked and (cur_img := self.canvas.image) is not None:
            self.canvas.contrast_limits = cur_img.min(), cur_img.max()

    @layer_line.connect
    def _layer_line_changed(self):
        if self._subtomograms_3d is None:
            return
        # keep the current shifts; only the displayed images are updated
        self.subtomograms = self._project(self._subtomograms_3d)
        self._position_changed()
        if (cur_img := self.canvas.image) is not None:
            self.canvas.contrast_limits = cur_img.min(), cur_img.max()

    def _project(self, subtomo: ip.ImgArray) -> ip.ImgArray:
        """Convert the sampled volumes (pzyx) into the 2D images (pzx)."""
        if self.layer_line.value:
            spl = self._get_main().tomogram.splines[self.num.value]
            spacing_range = spl.config.spacing_range.aslist()
            scale = subtomo.scale.y
            vols = np.asarray(subtomo)
            pitch = spl.props.get_glob(H.pitch, default=None)
            if pitch is None:
                freq = layer_line_frequency(vols, scale, spacing_range)
            else:
                freq = vols.shape[2] * scale / pitch
            imgs = [
                layer_line_power(vol, scale, spacing_range, freq=freq) for vol in vols
            ]
            out = ip.asarray(np.stack(imgs, axis=0), axes="pzx").set_scale(
                z=subtomo.scale.z, x=subtomo.scale.x, unit="nm"
            )
        else:
            out = subtomo.mean(axis="y")
        return out[_FILP_X]

    def _get_shifts(self, _=None):
        if self.shifts is None:
            return np.zeros((1, 2))
        i = self.num.value
        return np.round(self.shifts[i], 3)

    def _get_binsize(self) -> float:
        """Get the float bin size."""
        # NOTE: If the reference image is
        parent = self._get_main()
        return parent._reserved_layers.scale / parent.tomogram.scale

    def _get_max_interval(self, _=None) -> nm:
        return self._max_interval

    @set_design(text="Resample", location=RightPanel)
    @do_not_record
    def resample_volumes(
        self,
        interval: Annotated[nm, {"label": "Max interval (nm)"}] = 50.0,
    ):
        """Resample volumes with given interval.

        Parameters
        ----------
        interval : float
            Maximum interval (nm) between spline anchors that will be used to
            sample subtomogram projections.
        """
        self._max_interval = interval
        parent = self._get_main()
        tomo = parent.tomogram
        self.shifts = [None] * len(tomo.splines)
        self.num.max = len(tomo.splines) - 1
        self.num.min = 0
        self.num.value = 0
        self._cylinder_changed()
        if (cur_img := self.canvas.image) is not None:
            self.canvas.contrast_limits = cur_img.min(), cur_img.max()

    @bind_key("F")
    @set_design(text=capitalize, location=LeftPanel)
    def fit(
        self,
        i: Annotated[int, {"bind": num}],
        shifts: Annotated[np.ndarray, {"bind": _get_shifts}],
        err_max: Annotated[nm, {"bind": err_max}] = 0.5,
    ):
        """Fit current spline."""
        shifts = np.asarray(shifts)
        parent = self._get_main()
        _scale = parent.tomogram.scale
        old_spl = parent.tomogram.splines[i]
        parent.tomogram.splines[i] = new_spl = old_spl.shift(
            positions=old_spl.prep_anchor_positions(n=shifts.shape[0]),
            shifts=shifts * self._get_binsize() * _scale,
            err_max=err_max,
        )
        self._cylinder_changed()
        parent._update_splines_in_images()

        @undo_callback
        def out():
            parent.tomogram.splines[i] = old_spl.copy()
            if old_spl.has_anchors:
                self._cylinder_changed()
            else:
                del self.canvas.image
            self._get_main()._update_splines_in_images()

        @out.with_redo
        def out():
            parent.tomogram.splines[i] = new_spl
            self._cylinder_changed()
            self._get_main()._update_splines_in_images()

        self._focus_me()
        return out

    @set_design(text=capitalize, location=RightPanel)
    @bind_key("C")
    @do_not_record
    def auto_center(self):
        """Auto centering at the current position."""
        x, z = self._auto_center_at(self.num.value, self.pos.value)
        self._update_cross(x, z)

    @set_design(text=capitalize, location=RightPanel)
    @do_not_record
    @thread_worker
    def auto_center_all(self):
        """
        Auto center for all the positions of the current splines.

        This function is essentially identical to run `Auto center` for all the
        positions. Do not forget to click `Fit` after running this function.
        """

        @thread_worker.callback
        def _update(i, j, x, z):
            self.num.value = i
            self.pos.value = j
            self._update_cross(x, z)

        i = self.num.value
        delay = self.delay.value / 1000
        for j in range(self.pos.min, self.pos.max + 1):
            x, z = self._auto_center_at(i, j)
            yield _update.with_args(i, j, x, z)
            sleep(delay)

    def _auto_center_at(self, i: int, j: int) -> tuple[float, float]:
        spl = self._get_main().tomogram.splines[i]
        cur_projection = self.subtomograms[j]
        cur_projection = cur_projection - cur_projection.mean()
        d_ang = 180 / spl.config.npf_range.center
        degrees = np.linspace(-d_ang, d_ang, 5) + 180
        shifts = rotated_auto_zncc(cur_projection, degrees)
        lz, lx = self.subtomograms.sizesof("zx")
        z = shifts[0] + lz / 2 - 0.5
        x = shifts[1] + lx / 2 - 0.5
        return x, z

    def _update_cross(self, x: float, z: float):
        i = self.num.value
        j = self.pos.value
        tomo = self._get_main().tomogram
        if self.shifts[i] is None or i >= len(tomo.splines):
            return
        binsize = self._get_binsize()

        lz, lx = self.subtomograms.sizesof("zx")
        if not (0 <= x < lx and 0 <= z < lz):
            return
        self._infline_v.pos = [x, z]
        self._infline_h.pos = [x, z]
        spl = tomo.splines[i]
        r_max: nm = spl.config.fit_width / 2
        nbin = max(roundint(r_max / tomo.scale / binsize / 2), 8)
        prof = self.subtomograms[j].radial_profile(
            center=[z, x], nbin=nbin, r_max=r_max
        )
        _scale = self.subtomograms.scale.x
        imax = np.argmax(prof)
        imax_sub = centroid(prof, imax - 5, imax + 5)
        r_peak: nm = (imax_sub + 0.5) / nbin * r_max
        r_inner = max(r_peak - spl.config.thickness_inner, 0) / _scale
        r_outer = (r_peak + spl.config.thickness_outer) / _scale

        theta = np.linspace(0, 2 * np.pi, 100, endpoint=True)
        self._circ_inner.xdata = r_inner * np.cos(theta) + x
        self._circ_inner.ydata = r_inner * np.sin(theta) + z
        self._circ_outer.xdata = r_outer * np.cos(theta) + x
        self._circ_outer.ydata = r_outer * np.sin(theta) + z

        self.shifts[i][j, :] = z - lz / 2 + 0.5, x - lx / 2 + 0.5

    @num.connect
    def _cylinder_changed(self):
        i: int = self.num.value
        self.pos.value = 0
        parent = self._get_main()
        imgb = parent._reserved_layers.image_data
        tomo = parent.tomogram

        if i >= len(tomo.splines):
            return
        spl = tomo.splines[i]
        anc = spl.prep_anchor_positions(max_interval=self._max_interval)
        npos = anc.size
        if self.shifts is None:
            self.shifts = [None] * len(tomo.splines)

        self.shifts[i] = np.zeros((npos, 2))

        binsize = self._get_binsize()
        length_px = tomo.nm2pixel(spl.config.fit_depth, binsize=binsize)
        width_px = tomo.nm2pixel(spl.config.fit_width, binsize=binsize)

        # coordinates of the displayed (binned) image
        tr = parent._reserved_layers.translate
        mole = spl.anchors_to_molecules(positions=anc).translate([-tr, -tr, -tr])
        coords = mole.local_coordinates(
            shape=(width_px, length_px, width_px),
            scale=tomo.scale * binsize,
        )
        out = list[ip.ImgArray]()
        for crds in coords:
            out.append(
                map_coordinates(imgb, crds, order=1, mode=Mode.constant, cval=np.mean)
            )
        subtomo = ip.asarray(np.stack(out, axis=0), axes="pzyx").set_scale(
            imgb, unit="nm"
        )
        self._subtomograms_3d = subtomo
        self.subtomograms = self._project(subtomo)

        self.canvas.image = self.subtomograms[0]
        self.pos.max = npos - 1
        self.canvas.xlim = (0, self.canvas.image.shape[1])
        self.canvas.ylim = (0, self.canvas.image.shape[0])
        lz, lx = self.subtomograms.sizesof("zx")
        self._update_cross(lx / 2 - 0.5, lz / 2 - 0.5)

    @pos.connect
    def _position_changed(self):
        i = self.num.value
        j = self.pos.value
        self.canvas.image = self.subtomograms[j]
        if self.shifts is not None and self.shifts[i] is not None:
            y, x = self.shifts[i][j]
        else:
            y = x = 0
        lz, lx = self.subtomograms.shape[-2:]
        self._update_cross(x + lx / 2 - 0.5, y + lz / 2 - 0.5)

    def _focus_me(self):
        return self.native.setFocus()
