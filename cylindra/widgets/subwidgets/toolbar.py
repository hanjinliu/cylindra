from magicclass import (
    abstractapi,
    bind_key,
    do_not_record,
    magicmenu,
    magictoolbar,
    set_design,
    vfield,
)
from magicclass.logging import getLogger
from magicgui.types import Separator

from cylindra.components.picker import AutoCorrelationPicker
from cylindra.widget_utils import change_viewer_focus
from cylindra.widgets.subwidgets._child_widget import ChildWidget

_Logger = getLogger("cylindra")


@magictoolbar(labels=False)
class CylindraToolbar(ChildWidget):
    """Frequently used operations."""

    register_path = abstractapi()

    @set_design(icon="ant-design:fast-forward-filled")
    @bind_key("F2")
    @do_not_record
    def open_runner(self):
        """Run cylindrical fitting algorithm with various settings."""
        runner = self._get_main()._runner
        runner.show(run=False)
        runner._auto_adjust_binsize()

    sep0 = Separator

    @set_design(icon="fe:target")
    @bind_key("F3")
    @do_not_record
    def pick_next(self):
        """Automatically pick cylinder center using previous two points."""
        picker = self.Adjust._get_picker()
        main = self._get_main()
        points = main._reserved_layers.work.data
        if len(points) < 2:
            raise IndexError("Auto picking needs at least two points.")
        imgb = main._reserved_layers.image_data
        scale = imgb.scale.x
        # the picker works in the coordinates of the displayed (binned) image
        tr = main._reserved_layers.translate
        next_point = picker.iter_pick(imgb, points[-1] - tr, points[-2] - tr).next()
        next_point = next_point + tr
        main._reserved_layers.work.add(next_point)
        change_viewer_focus(main.parent_viewer, next_point / scale, scale)

    @magicmenu(icon="carbon:settings-adjust", record=False)
    class Adjust(ChildWidget):
        """Adjust the spline fitting and auto picker parameters.

        Attributes
        ----------
        interval : nm
            Interval (nm) of auto picking.
        max_angle : float
            Maximum angle (degree) to search in auto picking.
        angle_step : float
            Step of angle (degree) to search in auto picking.
        max_shifts : nm
            Maximum shift (nm) to search in auto picking.
        """

        err_max = vfield(0.5).with_options(min=0.0, max=4.0, step=0.1)
        interval = vfield(80.0, widget_type="FloatSlider").with_options(min=10, max=200)  # fmt: skip
        max_angle = vfield(12.0, widget_type="FloatSlider").with_options(min=1.0, max=40.0, step=0.5)  # fmt: skip
        angle_step = vfield(1.0, widget_type="FloatSlider").with_options(min=0.5, max=5.0, step=0.1)  # fmt: skip
        max_shifts = vfield(20.0).with_options(min=1.0, max=50.0, step=0.5)

        def _get_picker(self) -> AutoCorrelationPicker:
            """Make a picker with current parameters."""
            cfg = self._get_main().default_config
            return AutoCorrelationPicker(
                interval=self.interval,
                angle_step=self.angle_step,
                max_angle=self.max_angle,
                max_shifts=self.max_shifts,
                config=cfg,
            )

    sep1 = Separator

    clear_current = abstractapi()
    clear_all = abstractapi()

    @set_design(icon="tdesign:add-circle")
    @do_not_record(recursive=False)
    def register_molecules(self):
        """Register manually added points as molecules."""
        main = self._get_main()
        main.register_molecules(main._get_spline_coordinates())

    sep2 = Separator

    @do_not_record
    @set_design(icon="gg:undo")
    def undo(self):
        """Undo last action."""
        if len(self.macro.undo_stack["undo"]) == 0:
            raise RuntimeError("Undo stack is empty.")
        expr = self.macro[-1]
        self.macro.undo()
        return _Logger.print_html(f"Undo: <code>{expr}</code>")

    @do_not_record
    @set_design(icon="gg:redo")
    def redo(self):
        """Redo last undo action."""
        if len(self.macro.undo_stack["redo"]) == 0:
            raise RuntimeError("Redo stack is empty.")
        self.macro.redo()
        expr = self.macro[-1]
        return _Logger.print_html(f"Redo: <code>{expr}</code>")
