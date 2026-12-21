from typing import TYPE_CHECKING, Annotated

from magicclass import (
    FieldGroup,
    MagicTemplate,
    abstractapi,
    box,
    field,
    logging,
    magicclass,
    set_design,
    vfield,
)
from magicclass.ext.pyqtgraph import QtMultiPlotCanvas
from magicclass.types import Path
from psygnal import Signal
from qtpy.QtCore import Qt

from cylindra.const import FileFilter, Ori
from cylindra.const import PropertyNames as H
from cylindra.widget_utils import capitalize
from cylindra.widgets._widget_ext import CheckBoxes
from cylindra.widgets.subwidgets._child_widget import ChildWidget

if TYPE_CHECKING:
    import pyqtgraph as pg

    from cylindra.components import CylSpline

_Logger = logging.getLogger("cylindra")


class LabeledText(FieldGroup):
    lbl = field("", widget_type="Label")
    txt = vfield("").with_options(enabled=False)

    def __init__(self, label_text: str):
        super().__init__(labels=False)
        self.lbl.value = f"<b><small>{label_text}</small></b>"
        self.lbl.max_height = 18
        self.margins = (0, 0, 0, 0)


_PLOT_DEFAULTS = {
    H.spacing: ("spacing (nm)", "lime"),
    H.pitch: ("pitch (nm)", "green"),
    H.twist: ("twist (deg)", "gold"),
    H.skew: ("skew angle (deg)", "orange"),
    H.rise: ("rise angle (deg)", "cyan"),
    H.rise_length: ("rise length (nm)", "lightblue"),
    H.radius: ("radius (nm)", "magenta"),
    H.npf: ("PF number", "lightgray"),
    H.start: ("start", "violet"),
}


@magicclass(name="Local Properties", record=False)
class LocalPropertiesWidget(ChildWidget):
    """Local properties.

    Attributes
    ----------
    plot : QtMultiPlotCanvas
        Plot of local properties
    """

    _props_changed = Signal(list[str])
    _pos_line_moved = Signal(float)  # the current position line moved by user

    @magicclass(
        widget_type="groupbox",
        layout="horizontal",
        labels=False,
        name="lattice parameters",
    )
    class params(MagicTemplate):
        """Structural parameters at the current position"""

        spacing = LabeledText("spacing")
        twist = LabeledText("twist")
        rise = LabeledText("rise angle")
        structure = LabeledText("N_S structure")

    plot = box.resizable(
        field(QtMultiPlotCanvas).with_options(
            nrows=3, ncols=1, sharex=True, tooltip="Plot of local properties"
        ),
        x_enabled=False,
    )

    def __post_init__(self):
        # Initialize multi-plot canvas
        self.plot.min_height = 300
        self._props_to_plot = list[str]()
        self._updating_pos_line = False
        _default_props = [H.spacing, H.twist, H.rise]
        self._set_properties_to_plot(_default_props)
        self._init_text()

    def _init_text(self):
        self.params.spacing.txt = " -- nm"
        self.params.twist.txt = " -- °"
        self.params.rise.txt = " -- °"
        self.params.structure.txt = " -- "

    def _set_text(self, spl: "CylSpline", i: int):
        self.params.spacing.txt = f" {_fmt_prop_loc(spl, H.spacing, i)} nm"
        self.params.twist.txt = f" {_fmt_prop_loc(spl, H.twist, i)}°"
        self.params.rise.txt = f" {_fmt_prop_loc(spl, H.rise, i)}°"
        npf = int(spl.props.get_loc(H.npf)[i])
        start = spl.props.get_loc(H.start)[i]
        self.params.structure.txt = f" {npf}_{start}"

    def _init_plot(self):
        for _plot in self.plot:
            _plot.layers.clear()

    def _set_properties_to_plot(self, props: list[str]):
        # first insert/remove axes to match the number of properties
        nplots = len(self.plot)
        for i in range(nplots, len(props)):
            self.plot.addaxis(i + 1, 0)
        for _ in range(len(props), nplots):
            del self.plot[0]
        # update all the lines
        for prop, _plot in zip(props, self.plot, strict=True):
            info = _PLOT_DEFAULTS.get(prop, ("unknown", "lightgray"))
            _disable_auto_si_prefix(_plot)
            _plot.ylabel = info[0]
            _plot.legend.visible = False
            _plot.border = [1, 1, 1, 0.2]
        if len(self.plot) > 0:
            self.plot[-1].xlabel = "position (nm)"
        self._props_to_plot = props.copy()

    def _plot_properties(self, spl: "CylSpline"):
        if not spl.has_anchors:
            return
        x = spl.anchors * spl.length()
        if x[0] > x[-1]:
            x = x[::-1]

        self._init_plot()

        kw = {"pos": [x[0], 0], "degree": 90, "color": [1.0, 0.0, 0.0, 0.3], "lw": 2}
        for prop, _plot in zip(self._props_to_plot, self.plot, strict=True):
            if (_interv := spl.props.get_loc(prop, None)) is not None:
                color = _PLOT_DEFAULTS[prop][1]
                _plot.add_curve(x, _interv, color=color, antialias=True)
            line = _plot.add_infline(**kw)
            self._setup_pos_line(line.native)
        if len(self.plot) > 0:
            self.plot[0].xlim = (x[0] - 2, x[-1] + 2)
        self._plot_spline_position(x[0])

    def _setup_pos_line(self, line: "pg.InfiniteLine"):
        """Make the current position line draggable."""
        line.setMovable(True)
        line.setCursor(Qt.CursorShape.SizeHorCursor)
        line.setHoverPen(color=(255, 0, 0, 180), width=2)
        line.sigPositionChanged.connect(self._on_pos_line_moved)

    def _on_pos_line_moved(self, line: "pg.InfiniteLine"):
        # sigPositionChanged is used instead of sigDragged, because the right-click
        # cancellation of dragging only emits sigPositionChanged.
        if not self._updating_pos_line:
            self._pos_line_moved.emit(float(line.value()))

    def _plot_spline_position(self, x: float):
        """update current position indicator (the red vertical line)"""
        self._updating_pos_line = True
        try:
            for _plot in self.plot:
                if len(_plot.layers) > 0:
                    _plot.layers[-1].pos = [x, 0]
        finally:
            self._updating_pos_line = False
        if len(self.plot) > 0:
            first_plot = self.plot[0]
            xmin, xmax = first_plot.xlim
            if len(self.plot) and (x < xmin or xmax < x):
                dx = xmax - xmin
                first_plot.xlim = (x - dx / 2, x + dx / 2)

    @magicclass(layout="horizontal", labels=False, record=False)
    class footer(MagicTemplate):
        edit_plots = abstractapi()
        copy_screenshot = abstractapi()
        save_screenshot = abstractapi()
        log_screenshot = abstractapi()

    @set_design(text=capitalize, location=footer)
    def edit_plots(
        self,
        props: Annotated[list[str], {"widget_type": CheckBoxes, "choices": _PLOT_DEFAULTS.keys()}] = (H.spacing, H.twist, H.rise)
    ):  # fmt: skip
        """Edit which properties to plot."""
        self._set_properties_to_plot(props)
        self._props_changed.emit(props)

    @set_design(max_width=40, text="Copy", location=footer)
    def copy_screenshot(self):
        """Copy the screenshot of the plots to clipboard."""
        return self.plot.to_clipboard()

    @set_design(max_width=40, text="Save", location=footer)
    def save_screenshot(self, path: Path.Save[FileFilter.PNG]):
        """Take a screenshot of the plots."""
        from skimage.io import imsave

        img = self.plot.render()
        return imsave(path, img)

    @set_design(max_width=40, text="Log", location=footer)
    def log_screenshot(self):
        """Take a screenshot of the plots and show in the logger."""
        import matplotlib.pyplot as plt

        img = self.plot.render()
        with _Logger.set_plt():
            plt.imshow(img)
            plt.axis("off")
            plt.show()


@magicclass(widget_type="collapsible", name="Global Properties")
class GlobalPropertiesWidget(MagicTemplate):
    """Global properties."""

    def __post_init__(self):
        self._init_text()

    @magicclass(
        widget_type="groupbox",
        labels=False,
        name="lattice parameters",
        properties={"margins": (0, 0, 0, 0)},
    )
    class params(MagicTemplate):
        @magicclass(
            layout="horizontal", labels=False, properties={"margins": (0, 0, 0, 0)}
        )
        class params1(MagicTemplate):
            spacing = LabeledText("spacing")
            twist = LabeledText("twist")
            rise = LabeledText("rise angle")
            structure = LabeledText("structure")

        @magicclass(
            layout="horizontal", labels=False, properties={"margins": (0, 0, 0, 0)}
        )
        class params2(MagicTemplate):
            radius = LabeledText("radius")
            orientation_ = LabeledText("orientation")

    def _init_text(self):
        self.params.params1.spacing.txt = " -- nm"
        self.params.params1.twist.txt = " -- °"
        self.params.params1.rise.txt = " -- °"
        self.params.params1.structure.txt = " -- "
        self.params.params2.radius.txt = " -- nm"
        self.params.params2.orientation_.txt = " -- "

    def _set_text(self, spl: "CylSpline"):
        self.params.params1.spacing.txt = f" {_fmt_prop(spl, H.spacing)} nm"
        self.params.params1.twist.txt = f" {_fmt_prop(spl, H.twist)}°"
        self.params.params1.rise.txt = f" {_fmt_prop(spl, H.rise)}°"
        npf = spl.props.get_glob(H.npf, None)
        start = spl.props.get_glob(H.start, None)
        if npf is None or start is None:
            self.params.params1.structure.txt = " -- "
        else:
            self.params.params1.structure.txt = f" {npf}_{start}"
        self.params.params2.radius.txt = f" {_fmt_prop(spl, H.radius)} nm"
        if spl.orientation is Ori.none:
            self.params.params2.orientation_.txt = " -- "
        else:
            self.params.params2.orientation_.txt = spl.orientation


def _disable_auto_si_prefix(plot) -> None:
    """Disable the auto SI prefix scaling of y-axis, such as "(x1000)"."""
    axis = plot.pgitem.getAxis("left")
    # NOTE: `enableAutoSIPrefix(False)` computes the scale from the current range and
    # keeps it after disabled. It must be called only once while the label is hidden
    # (when the axis is just created), so that the scale is fixed to 1.
    if axis.autoSIPrefix:
        axis.enableAutoSIPrefix(False)


def _fmt_prop(spl: "CylSpline", name: str) -> str:
    value = spl.props.get_glob(name, None)
    if value is None:
        return " -- "
    return f"{value:.2f}"


def _fmt_prop_loc(spl: "CylSpline", name: str, i: int) -> str:
    ser = spl.props.get_loc(name, None)
    if ser is None:
        return " -- "
    value = ser[i]
    if value != value:  # check for nan
        return " -- "
    return f"{value:.2f}"
