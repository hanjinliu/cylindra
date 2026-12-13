import gc
import sys
from contextlib import suppress

import pytest


@pytest.fixture
def _free_garbage():
    """Destroy the objects of each test after all its fixtures are torn down.

    The napari viewers are released only in the teardown of `make_napari_viewer`,
    when they are already in the oldest generation, so its partial collection
    (`gc.collect(1)`) does not free them. They pile up until `make_napari_viewer`
    runs a full `gc.collect()` (every 50 viewers), and the test right after it hung
    in `processEvents` for minutes to more than an hour. This fixture must be
    requested before `make_napari_viewer` so that it is torn down after it.
    """
    yield
    from qtpy.QtCore import QEvent
    from qtpy.QtWidgets import QApplication

    gc.collect()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QApplication.processEvents()


@pytest.fixture
def ui(_free_garbage, make_napari_viewer, request: "pytest.FixtureRequest"):
    import napari

    from cylindra.core import ACTIVE_WIDGETS, _delete_instance, start
    from cylindra.widget_utils import find_dock_widget
    from cylindra.widgets.sta import StaParameters

    viewer: napari.Viewer = make_napari_viewer()
    _ui = start(viewer=viewer)
    if request.config.getoption("--show-viewer", default=None):
        viewer.show()
    yield _ui

    _ui._disconnect_layerlist_events()
    dock_widgets = [find_dock_widget(w) for w in viewer.window.dock_widgets.values()]
    for dock in dock_widgets:
        if dock:
            dock.close()
    for _w in ACTIVE_WIDGETS:
        with suppress(RuntimeError):
            _w.close()
    ACTIVE_WIDGETS.clear()
    if batch := _ui._batch:
        with suppress(RuntimeError):
            batch.constructor.close()
            batch.close()
    del _ui.tomogram._image
    _ui.close()
    _delete_instance()
    if sv := StaParameters._viewer:
        with suppress(RuntimeError):
            sv.close()
        StaParameters._viewer = None
    viewer.close()


@pytest.fixture
def run_cli(_free_garbage, make_napari_viewer, monkeypatch):
    from magicclass.utils import thread_worker
    from magicgui.application import use_app

    from cylindra.__main__ import main
    from cylindra.cli import set_testing
    from cylindra.core import ACTIVE_WIDGETS

    viewer = make_napari_viewer()
    set_testing(True)
    monkeypatch.setattr("builtins.input", lambda *_: "")

    def _run_cli(*args):
        sys.argv = [str(a) for a in args]
        main(viewer, ignore_sys_exit=True)

    with thread_worker.blocking_mode():
        yield _run_cli

    for widget in ACTIVE_WIDGETS:
        # the Qt object may be already deleted with its parent
        with suppress(RuntimeError):
            widget.close()
    ACTIVE_WIDGETS.clear()
    use_app().process_events()
