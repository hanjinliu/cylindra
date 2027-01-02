import json
import sys
import warnings
from itertools import product
from pathlib import Path
from typing import Annotated

import impy as ip
import matplotlib.pyplot as plt
import napari
import numpy as np
import polars as pl
import pytest
from acryo import Molecules, pipe
from magicclass import get_function_gui
from magicclass import testing as mcls_testing
from magicclass.utils import thread_worker
from magicgui.application import use_app
from numpy.testing import assert_allclose

from cylindra import _config, cylmeasure, view_project
from cylindra._config import AppConfig, get_config
from cylindra.const import MoleculesHeader as Mole
from cylindra.const import PropertyNames as H
from cylindra.utils import layer_line_power
from cylindra.widgets import CylindraMainWidget
from cylindra.widgets._process_template import TemplateImage
from cylindra.widgets.sta import MaskChoice, TemplateChoice
from cylindra.widgets.subwidgets.measure import (
    GLOBAL_CFT,
    GLOBAL_CFT_UP,
    LOCAL_CFT,
    LOCAL_CFT_UP,
)

from ._const import PROJECT_DIR_13PF, PROJECT_DIR_14PF, TEST_DIR
from .utils import TUBE_X0, TUBE_Z0, ExceptionGroupManager, pytest_group, tube_image

coords_13pf = [[18.97, 190.0, 28.99], [18.97, 107.8, 51.48]]
coords_14pf = [[21.97, 123.1, 32.98], [21.97, 83.3, 40.5]]
coords = {13: coords_13pf, 14: coords_14pf}


def assert_canvas(ui: CylindraMainWidget, isnone: list[bool]):
    use_app().process_events()
    for i in range(3):
        if isnone[i]:
            assert ui.SplineControl.canvas[i].image is None, f"{i}-th canvas"
        else:
            assert ui.SplineControl.canvas[i].image is not None, f"{i}-th canvas"


def assert_molecule_equal(mole0: Molecules, mole1: Molecules):
    assert_allclose(mole0.pos, mole1.pos, atol=1e-4, rtol=1e-4)
    assert_allclose(mole0.x, mole1.x, atol=1e-4, rtol=1e-4)
    assert_allclose(mole0.y, mole1.y, atol=1e-4, rtol=1e-4)
    assert_allclose(mole0.z, mole1.z, atol=1e-4, rtol=1e-4)


def assert_orientation(ui: CylindraMainWidget, ori: str):
    assert ui.splines[ui.SplineControl.num].orientation == ori
    assert ui.GlobalProperties.params.params2.orientation_.txt == ori

    spec = ui._reserved_layers.prof.features["spline-id"] == ui.SplineControl.num
    arr = ui._reserved_layers.prof.symbol[spec]
    if ori == "MinusToPlus":
        assert (arr[0], arr[-1]) == ("hbar", "cross")
    elif ori == "PlusToMinus":
        assert (arr[0], arr[-1]) == ("cross", "hbar")


def test_click_buttons(ui: CylindraMainWidget):
    mcls_testing.check_function_gui_buildable(ui)
    mcls_testing.check_function_gui_buildable(ui.sta)
    mcls_testing.check_function_gui_buildable(ui.simulator)


def test_tooltip(ui: CylindraMainWidget):
    mcls_testing.check_tooltip(ui)
    mcls_testing.check_tooltip(ui.sta)
    mcls_testing.check_tooltip(ui.simulator)


def test_start_as_napari_plugin(make_napari_viewer):
    from cylindra.core import start_as_plugin

    make_napari_viewer()
    start_as_plugin(run=False)


@pytest.mark.parametrize(
    "save_path,npf", [(PROJECT_DIR_13PF, 13), (PROJECT_DIR_14PF, 14)]
)
def test_io(ui: CylindraMainWidget, save_path: Path, npf: int):
    path = TEST_DIR / f"{npf}pf_MT.tif"
    ui.open_image(path=path, scale=1.052, tilt_range=(-60, 60), bin_size=[1])
    ui.add_multiscale(2)
    ui.set_multiscale(1)
    ui.register_path(coords=coords[npf])
    ui.register_path(coords=coords[npf][::-1])
    ui._runner.run(interval=24.0)
    ui.infer_polarity()
    ui.map_monomers(splines=[0, 1])
    assert ui._confirm_delete()
    ui.measure_local_radius(splines=[0, 1])
    ui.project_metadata["my_meta"] = 1
    ui.add_segment(0, 10, 50, value="A")

    # Save project
    old_splines = ui.tomogram.splines.copy()
    old_molecules = list(ui.mole_layers.iter_molecules())
    ui.save_project(save_path)
    ui.overwrite_project()
    ui.load_project(save_path, filter="DoG")
    assert ui.project_dir == save_path
    assert ui.project_metadata["my_meta"] == 1
    assert len(ui.macro.undo_stack["undo"]) == 0
    new_splines = ui.tomogram.splines
    new_molecules = list(ui.mole_layers.iter_molecules())
    assert old_splines[0].close_to(new_splines[0])
    assert old_splines[1].close_to(new_splines[1])
    for mol0, mol1 in zip(old_molecules, new_molecules, strict=True):
        assert_molecule_equal(mol0, mol1)
    assert ui.tomogram.tilt["range"] == (-60, 60)
    assert len(ui.splines[0].segments) == 1
    assert len(ui.splines[1].segments) == 0

    # try .tar file
    ui.save_project(save_path / "test_tar.tar")
    ui.overwrite_project()
    ui.load_project(save_path / "test_tar.tar", filter="DoG")
    assert len(ui.macro.undo_stack["undo"]) == 0
    new_splines = ui.tomogram.splines
    new_molecules = list(ui.mole_layers.iter_molecules())
    assert old_splines[0].close_to(new_splines[0])
    assert old_splines[1].close_to(new_splines[1])
    for mol0, mol1 in zip(old_molecules, new_molecules, strict=True):
        assert_molecule_equal(mol0, mol1)
    assert ui.tomogram.tilt["range"] == (-60, 60)

    # try .zip file
    ui.save_project(save_path / "test_zip.zip")
    ui.overwrite_project()
    ui.load_project(save_path / "test_zip.zip", filter="DoG")
    assert len(ui.macro.undo_stack["undo"]) == 0
    new_splines = ui.tomogram.splines
    new_molecules = list(ui.mole_layers.iter_molecules())
    assert old_splines[0].close_to(new_splines[0])
    assert old_splines[1].close_to(new_splines[1])
    for mol0, mol1 in zip(old_molecules, new_molecules, strict=True):
        assert_molecule_equal(mol0, mol1)
    assert ui.tomogram.tilt["range"] == (-60, 60)

    # operations on the local properties and projections
    ui.SplineControl.auto_contrast()
    ui.LocalProperties.edit_plots(["spacing", "twist"])
    ui.LocalProperties.edit_plots(["spacing", "twist", "rise"])

    ui.load_splines(save_path / "spline-0.json")
    ui.set_source_spline(ui.mole_layers["Mole-0"], 0)
    ui.invert_image()

    AppConfig.from_user_dir()  # test reading config again
    ui.open_image_with_reference(path, reference_path=path, bin_size=[1, 2])
    macro_str = str(ui._format_macro()[ui._macro_offset :])
    assert macro_str.startswith("ui.open_image_with_reference(")
    assert not ui._reserved_layers.ref_inverted
    ui.open_image_with_reference(
        path, reference_path=path, invert=True, invert_reference=True, bin_size=[1, 2]
    )
    assert ui._reserved_layers.ref_inverted


def test_inversion_on_opening_not_recorded(
    ui: CylindraMainWidget, monkeypatch: pytest.MonkeyPatch
):
    from contextlib import nullcontext

    # Emulate the case where the macro is not blocked while the opener is running,
    # so that any recordable method called inside it would be recorded.
    worker = type(ui).open_image_with_reference
    monkeypatch.setattr(worker, "_call_context", lambda _: nullcontext())
    path = TEST_DIR / "13pf_MT.tif"
    ui.open_image_with_reference(
        path, reference_path=path, invert=True, invert_reference=True, bin_size=[1]
    )
    assert ui.tomogram.is_inverted
    assert ui._reserved_layers.ref_inverted
    macro_lines = [str(expr) for expr in ui.macro[ui._macro_offset :]]
    assert len(macro_lines) == 1
    assert macro_lines[0].startswith("ui.open_image_with_reference(")


def test_io_with_different_data(ui: CylindraMainWidget, tmpdir):
    path = TEST_DIR / "13pf_MT.tif"
    params = [
        {"local_props": False, "global_props": False},
        {"local_props": False, "global_props": True},
        {"local_props": True, "global_props": False},
        {
            "local_props": True,
            "global_props": True,
            "map_monomers": True,
            "monomer_diameter_prior": 5.35,
        },
    ]
    exc_group = ExceptionGroupManager()
    tmpdir = Path(tmpdir)
    for param in params:
        with exc_group.merging():
            ui.open_image(path=path, scale=1.052, tilt_range=(-60, 60), bin_size=[1, 2])
            ui.register_path(coords=coords_13pf)
            ui._runner.run(splines=[0], **param)
            ui.save_project(tmpdir)
            ui.load_project(tmpdir, filter="DoG")
    exc_group.raise_exceptions()
    ui.SplineControl.footer.highlight_subvolume = True
    ui.SplineControl.pos = 1
    ui.SplineControl.footer.highlight_subvolume = False

    ui.load_project(PROJECT_DIR_14PF, filter=None, read_image=False)
    ui.mole_layers.get("Mole-0")
    assert ui.mole_layers.get("Mole-100", None) is None
    list(ui.mole_layers.iter())
    ui.mole_layers.first()
    ui.mole_layers.count()
    assert "Mole-0" in ui.mole_layers


def test_picking_splines(ui: CylindraMainWidget, tmpdir):
    from cylindra.widgets._reserved_layers import (
        _work_layer_copy,
        _work_layer_cut,
        _work_layer_paste,
    )

    path = TEST_DIR / "13pf_MT.tif"
    ui.open_image(
        path=path, scale=1.052, tilt_range=(-60, 60), bin_size=[1, 2], cache_image=True
    )
    ui._reserved_layers.work.add(coords_13pf[0])
    ui._reserved_layers.work.add(coords_13pf[1])
    ui.Toolbar.pick_next()
    ui.register_path()
    assert len(ui.tomogram.splines) == 1

    ui._reserved_layers.work.add(coords_13pf[0])
    ui._reserved_layers.work.add(coords_13pf[1])
    ui._reserved_layers.work.selected_data = [1]
    assert ui._reserved_layers.work.data.shape[0] == 2
    _work_layer_copy(ui._reserved_layers.work)
    assert ui._reserved_layers.work.data.shape[0] == 2
    _work_layer_cut(ui._reserved_layers.work)
    assert ui._reserved_layers.work.data.shape[0] == 1
    assert len(ui._reserved_layers.work.selected_data) == 0
    _work_layer_paste(ui._reserved_layers.work)
    assert ui._reserved_layers.work.data.shape[0] == 2

    mlayer = ui.add_molecules(Molecules([[0, 0, 0], [1, 2, 2], [3, 4, 5]]), name="mole")
    ui.MoleculesMenu.to_draw_layer(mlayer)
    assert ui._reserved_layers.work.data.shape[0] == 3
    ui.save_project(Path(tmpdir) / "temp.tar")
    ui.load_project(Path(tmpdir) / "temp.tar")


def test_spline_deletion(ui: CylindraMainWidget):
    path = TEST_DIR / "13pf_MT.tif"
    ui.open_image(path=path, scale=1.052, tilt_range=(-60, 60), bin_size=2)
    ui.register_path(coords=coords_13pf)
    ui.register_path(coords=coords_13pf[::-1])
    assert ui._reserved_layers.prof.features["spline-id"].values[0] == 0.0
    assert ui._reserved_layers.prof.features["spline-id"].values[-1] == 1.0
    ui.clear_current()
    assert ui._reserved_layers.prof.features["spline-id"].values[0] == 0.0
    assert ui._reserved_layers.prof.features["spline-id"].values[-1] == 0.0
    ui.register_path(coords=coords_13pf[::-1])
    assert ui._reserved_layers.prof.features["spline-id"].values[0] == 0.0
    assert ui._reserved_layers.prof.features["spline-id"].values[-1] == 1.0
    ui.delete_spline(0)
    assert ui._reserved_layers.prof.features["spline-id"].values[0] == 0.0
    assert ui._reserved_layers.prof.features["spline-id"].values[-1] == 0.0
    ui.Toolbar.undo()
    assert ui._reserved_layers.prof.features["spline-id"].values[0] == 0.0
    assert ui._reserved_layers.prof.features["spline-id"].values[-1] == 1.0
    ui.Toolbar.undo()
    assert ui._reserved_layers.prof.features["spline-id"].values[0] == 0.0
    assert ui._reserved_layers.prof.features["spline-id"].values[-1] == 0.0
    ui.Toolbar.redo()
    ui.Toolbar.redo()
    assert ui._reserved_layers.prof.features["spline-id"].values[0] == 0.0
    assert ui._reserved_layers.prof.features["spline-id"].values[-1] == 0.0


def test_serialize(ui: CylindraMainWidget):
    from magicclass.serialize import deserialize, serialize

    ui.load_project(PROJECT_DIR_13PF, filter=None)
    d = serialize(ui)
    deserialize(ui, d)


def test_workflow_with_many_input(ui: CylindraMainWidget):
    ui.load_project(PROJECT_DIR_14PF, filter=None)
    exc_group = ExceptionGroupManager()
    with exc_group.merging():
        ui._runner.run([0], max_shift=-1)  # no fit
    with exc_group.merging():
        ui._runner.run([0], n_refine=0)  # no refine
    with exc_group.merging():
        ui._runner.run([0], max_shift=-1, n_refine=0)  # no fit/refine
    with exc_group.merging():
        ui._runner.run([0], local_props=False)  # no localprops
    with exc_group.merging():
        ui._runner.run([0], global_props=False, map_monomers=False)  # no globalprops
    with exc_group.merging():
        ui._runner.run([0], infer_polarity=False)  # no polarity inference

    exc_group.raise_exceptions()


def test_runner_widgets(ui: CylindraMainWidget):
    ui.load_project(PROJECT_DIR_14PF, filter=None)
    runner = ui._runner
    polarity_params = runner.infer_polarity_params

    # toggle many widgets to check if they are working
    for enabled in [False, True]:
        runner.fit = enabled
        assert runner.params1.enabled is enabled
        runner.local_props = enabled
        assert runner.params2.enabled is enabled
        polarity_params.infer_polarity = enabled
        assert polarity_params.infer_every.enabled is enabled

    # check if the values in the widgets are passed to the method
    kwargs = get_function_gui(runner.run).asdict()
    assert kwargs["max_shift"] == 5.0
    assert kwargs["infer_polarity"] is True
    assert kwargs["infer_every"] == 9999.0
    assert kwargs["correct_mirror_image"] is False

    runner.fit = False
    polarity_params.infer_polarity = False
    polarity_params.infer_every.value = 120.0
    runner.correct_mirror_image = True
    kwargs = get_function_gui(runner.run).asdict()
    assert kwargs["max_shift"] == -1.0
    assert kwargs["infer_polarity"] is False
    assert kwargs["infer_every"] == 120.0
    assert kwargs["correct_mirror_image"] is True


def test_workflow_undo_redo(ui: CylindraMainWidget):
    path = TEST_DIR / "14pf_MT.tif"
    ui.open_image(path=path, scale=1.052, tilt_range=(-60, 60), bin_size=2)
    ui.register_path(coords=coords_14pf)
    ui._runner.run([0])
    n_undo = len(ui.macro.undo_stack["undo"])
    for _ in range(n_undo):
        ui.macro.undo()
    for _ in range(n_undo):
        ui.macro.redo()


def test_config(ui: CylindraMainWidget, tmpdir):
    ui.load_project(PROJECT_DIR_14PF, filter=None)

    ui.config_edit.config_new.refer_current_spline_config()
    ui.config_edit.config_new.npf_range.value = (13, 15)
    tmpdir = Path(tmpdir)
    with _config.patch_config_dir(tmpdir):
        ui.config_edit.config_current.save_as_config_preset(tmpdir)
        ui.config_edit.config_current.load_config_preset(tmpdir)
    ui.config_edit.config_new.apply_to_splines([0])


def test_reanalysis(ui: CylindraMainWidget):
    ui.load_project_for_reanalysis(PROJECT_DIR_14PF)
    assert len(ui.macro.undo_stack["undo"]) == 0
    assert ui.tomogram.splines[0].orientation == "none"
    assert len(ui.macro) > 1
    assert str(ui.macro[-1]).startswith("ui.register_path(")
    ui.measure_radius()
    assert ui.splines[0].radius is not None
    assert len(ui.macro.undo_stack["undo"]) > 0
    ui.reanalyze_image()
    ui.reanalyze_image_config_updated()
    assert len(ui.macro.undo_stack["undo"]) == 0
    assert ui.splines[0].radius is None
    assert len(ui.macro) > 1
    assert str(ui.macro[-1]).startswith("ui.register_path(")


def test_map_molecules(ui: CylindraMainWidget, tmpdir):
    ui.load_project(PROJECT_DIR_14PF, filter=None)
    ui._reserved_layers.prof.show_polarity = False
    assert ui._reserved_layers.prof.size[0] < 0.1
    ui._reserved_layers.prof.show_polarity = True
    assert ui._reserved_layers.prof.size[0] > 0.1
    assert ui.get_loader("Mole-0").molecules is ui.mole_layers["Mole-0"].molecules
    # projects saved by the old versions do not have the phases
    ui.splines[0].props.drop_glob(["phase_h", "phase_v"], strict=False)
    with pytest.raises(ValueError, match="Phases of the CFT peaks"):
        ui.map_along_pf(0)
    ui.map_monomers_with_extensions(0, {0: (1, 1), 1: (-1, -1)}, offsets=None)
    ui.map_along_pf(0, molecule_interval=4.0, offsets=None)
    ui.map_along_spline(0, molecule_interval=4.0)
    ui.map_monomers_arbitrary(0, monomer_diameter=6.0, rise_angle=10)
    ui.macro.undo()
    ui.macro.undo()
    ui.macro.undo()
    ui.macro.undo()
    ui.macro.redo()
    ui.macro.redo()
    ui.macro.redo()
    ui.macro.redo()
    # test expression input
    ui.map_along_pf(0, molecule_interval=pl.col("spacing") * 2, offsets=(1.0, 0.1))
    ui.map_along_spline(0, molecule_interval=pl.col("spacing") * 2)
    # this also tests coercing names
    ui.map_along_spline(0, molecule_interval=pl.col("spacing"))
    ui.clear_all()
    ui.load_project(PROJECT_DIR_14PF, filter=None)
    ui.map_along_spline(
        0, molecule_interval=4.08, rotate_molecules=False, orientation=None
    )  # test mapping without any measurement.
    ui.map_along_spline_helical_symmetry(0)

    ui.map_monomers(0, extensions=(1, 2), prop_to_use="local", offsets=None)
    ui.map_monomers(
        0,
        extensions=(-1, 2),
        prop_to_use="both",
        edge_processing="flat",
        offsets=None,
    )
    ui.SplinesMenu.Show.show_splines()
    ui.SplinesMenu.Show.show_splines_as_meshes()
    ui.SplinesMenu.Show.show_splines_as_meshes(color_by="spacing")
    ui.SplinesMenu.Show.show_splines_as_meshes(color_by="spline_curvature")

    ui.SplinesMenu.Show.make_local_cft_images(
        [0],
        save_path=tmpdir,
        image_format="TIF stack",
        upsample_factor=3,
    )
    ui.SplinesMenu.Show.make_local_cft_images(
        [0], save_path=tmpdir, image_format="Separate PNGs", upsample_factor=1
    )
    ui.correlation_heatmap_for_feature(
        "Mole-0",
        "pf-id",
        max_offset_longitudinal=2,
        max_offset_lateral=1,
        is_binary_data=False,
    )
    ui.correlation_heatmap_for_feature(
        "Mole-0",
        "pf-id",
        max_offset_longitudinal=2,
        max_offset_lateral=1,
        is_binary_data=True,
        save_path=tmpdir / "heatmap.csv",
    )
    ui.extend_longitudinally(ui.mole_layers.last(), n_extend=(2, 5))
    ui.extend_laterally(ui.mole_layers.last())


def test_napari_operations(ui: CylindraMainWidget):
    ui.load_project(PROJECT_DIR_14PF, filter=None)
    name = ui.mole_layers.last().name
    ui.parent_viewer.layers[name].name = "new-name"
    assert str(ui.macro[-1]) == f"ui.parent_viewer.layers[{name!r}].name = 'new-name'"
    assert ui.mole_layers.last().name == "new-name"
    ui.macro.undo()
    assert not str(ui.macro[-1]).endswith("'new-name'")
    assert ui.mole_layers.last().name == name

    del ui.parent_viewer.layers[-1]
    assert str(ui.macro[-1]) == f"del ui.parent_viewer.layers[{name!r}]"
    ui.macro.undo()
    assert not str(ui.macro[-1]).startswith("del ")


def test_load_macro(ui: CylindraMainWidget, tmpdir):
    ui.load_project(PROJECT_DIR_14PF, filter=None)
    fp = Path(tmpdir) / "test_macro.py"
    fp.write_text("print(0)")
    ui.OthersMenu.Macro.load_macro_file(fp)

    # open reference
    ui.open_reference_image(TEST_DIR / "14pf_MT.tif")
    img = ip.imread(TEST_DIR / "14pf_MT.tif")
    img_binary = img > img.mean()
    img_binary.astype(np.uint8).imsave(tmpdir / "label.tif")
    ui.open_label_image(tmpdir / "label.tif")


def test_spline_control(ui: CylindraMainWidget, tmpdir):
    path = TEST_DIR / "13pf_MT.tif"
    tmpdir = Path(tmpdir)
    ui.open_image(path=path, scale=1.052, tilt_range=(-60, 60), bin_size=2)
    ui.deconvolve_reference_image()
    ui.filter_reference_image()
    ui.save_reference_image(tmpdir / "ref.mrc")
    ui.z_project_reference_image(method="max")
    ui.register_path(coords=coords_13pf)
    ui.register_path(coords=coords_13pf[::-1])

    # check canvas is updated correctly
    ui.add_anchors(interval=15.0)
    ui.add_anchors(interval=15.0, how="equal")
    ui.macro.undo()
    assert_canvas(ui, [True, True, True])
    with thread_worker.blocking_mode():
        ui.sample_subtomograms()
        assert_canvas(ui, [False, False, True])
        ui.SplineControl.num = 1
        assert_canvas(ui, [False, False, True])
        ui.SplineControl.num = 0
        assert_canvas(ui, [False, False, True])
        ui.SplineControl.pos = 1
        assert_canvas(ui, [False, False, True])
        ui.SplineControl.pos = 0
        assert_canvas(ui, [False, False, True])

        ui.fit_splines_by_centroid(splines=[0])
        ui._runner.run(interval=32.6)

        # check results
        for spl in ui.tomogram.splines:
            spacing_mean = spl.props.loc[H.spacing].mean()
            spacing_glob = spl.props.get_glob(H.spacing)
            # GDP-bound microtubule has lattice spacing in this range
            assert 4.08 < spacing_glob < 4.11
            assert spacing_glob == pytest.approx(spacing_mean, abs=0.02)
            assert all(spl.props.loc[H.npf] == 13)
            assert all(spl.props.loc[H.rise] > 8.3)

        # check canvas again
        assert_canvas(ui, [False, False, False])
        ui.SplineControl.num = 1
        assert_canvas(ui, [False, False, False])
        ui.SplineControl.num = 0
        assert_canvas(ui, [False, False, False])
        ui.SplineControl.pos = 1
        assert_canvas(ui, [False, False, False])
        ui.SplineControl.pos = 0
        assert_canvas(ui, [False, False, False])

        # check orientations
        # switch spline 0 and 1 and check if orientation is correctly set
        ui.SplineControl.num = 0
        ui.set_spline_props(spline=0, orientation="PlusToMinus")
        assert_orientation(ui, "PlusToMinus")
        ui.macro.undo()
        ui.macro.redo()
        ui.SplineControl.edit_projection_settings(
            use_original_contrast=True,
            bin_size=1,
        )
        assert_orientation(ui, "PlusToMinus")
        ui.SplineControl.num = 1
        ui.set_spline_props(spline=1, orientation="MinusToPlus")
        assert_orientation(ui, "MinusToPlus")
        ui.SplineControl.num = 0
        assert_orientation(ui, "PlusToMinus")
        ui.SplineControl.num = 1
        assert_orientation(ui, "MinusToPlus")
        assert_canvas(ui, [False, False, False])

        ui.SplinesMenu.Show.show_localprops()
        ui.SplinesMenu.Show.show_globalprops()

        # Check align polarity.
        # Only spline 0 will get updated.
        ui.align_to_polarity(orientation="MinusToPlus")
        ui.SplineControl.num = 0
        ui.SplineControl.pos = 1
        assert_orientation(ui, "MinusToPlus")
        assert (
            ui.LocalProperties.params.spacing.txt
            == f" {ui.splines[ui.SplineControl.num].props.loc[H.spacing][1]:.2f} nm"
        )
        assert (
            ui.GlobalProperties.params.params1.spacing.txt
            == f" {ui.splines[ui.SplineControl.num].props.get_glob(H.spacing):.2f} nm"
        )

        ui.SplineControl.num = 1
        assert ui.SplineControl.pos == 1
        assert_orientation(ui, "MinusToPlus")
        assert (
            ui.LocalProperties.params.spacing.txt
            == f" {ui.splines[ui.SplineControl.num].props.loc[H.spacing][1]:.2f} nm"
        )
        assert (
            ui.GlobalProperties.params.params1.spacing.txt
            == f" {ui.splines[ui.SplineControl.num].props.get_glob(H.spacing):.2f} nm"
        )

        assert_canvas(ui, [False, False, False])
        ui.copy_spline(0)
        ui.update_spline_config([0], npf_range=(4, 10))

        ui.clear_all()

        assert ui.LocalProperties.params.spacing.txt == " -- nm"
        assert ui.GlobalProperties.params.params1.spacing.txt == " -- nm"

    ui.OthersMenu.cylindra_info()
    ui.OthersMenu.open_command_palette()
    ui.LocalProperties.copy_screenshot()
    ui.SplineControl.copy_screenshot()
    ui.SplineControl.save_screenshot(tmpdir / "img.png")
    ui.LocalProperties.save_screenshot(tmpdir / "img.png")
    ui.SplineControl.log_screenshot()
    ui.LocalProperties.log_screenshot()
    cfg = get_config()
    ui.OthersMenu.configure_cylindra(use_gpu=cfg.use_gpu)
    cfg.to_user_dir()

    ui.save_project(tmpdir / "test_spline_control.tar")
    ui.load_project(
        tmpdir / "test_spline_control.tar", read_image=False, read_reference=True
    )
    assert ui._reserved_layers.image_data.source == tmpdir / "ref.mrc"
    ui.register_path(coords=coords_13pf)
    ui.fit_splines(splines=[0])
    ui.set_radius(splines=[0], radius=11.0)
    ui.local_ft_analysis(splines=[0], interval=50)
    ui.global_ft_analysis(splines=[0])


def test_preview(ui: CylindraMainWidget):
    ui.load_project(PROJECT_DIR_13PF, filter=None)
    layer = ui.mole_layers["Mole-0"]
    tester = mcls_testing.FunctionGuiTester(ui.translate_molecules)
    tester.gui.layers.value = [ui.mole_layers["Mole-0"]]
    nlayer = len(ui.parent_viewer.layers)
    tester.click_preview()
    assert len(ui.parent_viewer.layers) == nlayer + 1
    tester.click_preview()
    assert len(ui.parent_viewer.layers) == nlayer

    tester = mcls_testing.FunctionGuiTester(ui.rotate_molecules)
    tester.gui.layers.value = [ui.mole_layers["Mole-0"]]
    nlayer = len(ui.parent_viewer.layers)
    tester.click_preview()
    assert len(ui.parent_viewer.layers) == nlayer + 1
    tester.click_preview()
    assert len(ui.parent_viewer.layers) == nlayer

    tester = mcls_testing.FunctionGuiTester(ui.split_molecules)
    nlayer = len(ui.parent_viewer.layers)
    tester.click_preview()
    assert len(ui.parent_viewer.layers) == nlayer
    tester.click_preview()
    assert len(ui.parent_viewer.layers) == nlayer

    tester = mcls_testing.FunctionGuiTester(ui.filter_molecules)
    nlayer = len(ui.parent_viewer.layers)
    tester.update_parameters(predicate="pl.col('nth') < 4")
    tester.click_preview()
    is_true = layer.face_color[:, 3] > 0.9
    assert np.all(layer.features["nth"][is_true] < 4)
    tester.click_preview()
    is_true = layer.face_color[:, 3] > 0.9
    assert is_true.sum() == layer.data.shape[0]

    tester = mcls_testing.FunctionGuiTester(ui.drop_molecules)
    tester.update_parameters(indices="5")
    tester.click_preview()

    tester = mcls_testing.FunctionGuiTester(ui.paint_molecules)
    nlayer = len(ui.parent_viewer.layers)
    tester.click_preview()
    assert len(ui.parent_viewer.layers) == nlayer
    tester.click_preview()
    assert len(ui.parent_viewer.layers) == nlayer

    tester = mcls_testing.FunctionGuiTester(ui.map_along_pf)
    tester.update_parameters(offsets=None)
    nlayer = len(ui.parent_viewer.layers)
    tester.click_preview()
    assert len(ui.parent_viewer.layers) == nlayer + 1
    tester.click_preview()
    assert len(ui.parent_viewer.layers) == nlayer

    tester = mcls_testing.FunctionGuiTester(ui.map_monomers_with_extensions)
    tester.update_parameters(offsets=None)
    nlayer = len(ui.parent_viewer.layers)
    tester.click_preview()
    assert len(ui.parent_viewer.layers) == nlayer + 1
    tester.click_preview()
    assert len(ui.parent_viewer.layers) == nlayer

    tester = mcls_testing.FunctionGuiTester(ui.load_project_for_reanalysis)
    tester.update_parameters(path=PROJECT_DIR_13PF)
    tester.click_preview()

    tester = mcls_testing.FunctionGuiTester(ui.split_spline)
    tester.click_preview()
    tester.update_parameters(at=30)
    tester.update_parameters(at=32)
    tester.click_preview()

    tester = mcls_testing.FunctionGuiTester(ui.load_molecules)
    tester.update_parameters(
        paths=[PROJECT_DIR_13PF / "Mole-0.csv", PROJECT_DIR_13PF / "Mole-1.csv"]
    )
    tester.click_preview()

    if sys.platform != "darwin":
        # NOTE: On macOS, the draw event of vispy causes segmentation fault.
        tester = mcls_testing.FunctionGuiTester(ui.load_project)
        tester.update_parameters(path=PROJECT_DIR_13PF)
        tester.click_preview()

    tester = mcls_testing.FunctionGuiTester(ui.clip_spline)
    tester.click_preview()
    tester.update_parameters(lengths=(3, 1))  # clip
    tester.update_parameters(lengths=(-3, -2))  # extend
    tester.click_preview()

    tester = mcls_testing.FunctionGuiTester(ui.infer_polarity)
    tester.click_preview()
    tester = mcls_testing.FunctionGuiTester(ui.convolve_feature)
    tester.click_preview()
    tester = mcls_testing.FunctionGuiTester(ui.binarize_feature)
    tester.click_preview()
    tester = mcls_testing.FunctionGuiTester(ui.sta.seam_search_manually)
    tester.click_preview()
    ui.binarize_feature(ui.mole_layers["Mole-0"], "nth", threshold=3)
    tester = mcls_testing.FunctionGuiTester(ui.label_feature_clusters)
    tester.click_preview()

    # two preview layers
    mcls_testing.FunctionGuiTester(ui.translate_molecules).click_preview()
    tester = mcls_testing.FunctionGuiTester(ui.map_along_pf)
    tester.update_parameters(offsets=(1.0, 0.1))
    tester.click_preview()


def test_slicer_radius_and_cft_up(ui: CylindraMainWidget):
    ui.load_project(PROJECT_DIR_13PF, filter=None)
    ui.ImageMenu.open_slicer()
    slicer = ui.spline_slicer
    for spl in ui.tomogram.splines:
        spl.radius = None
    with thread_worker.blocking_mode():
        slicer.refresh_widget_state()
        slicer.radius = 11.0
        # radius updated, image should show on the canvas
        for kind in ["CFT", "CFT (5x upsampling)", "R-projection", "Y-projection"]:
            slicer.show_what = kind
            slicer._update_canvas()
            assert not slicer.canvas.text_overlay.visible, kind
        slicer.show_what = "CFT (5x upsampling)"
        slicer._update_canvas()
        img_cyl = slicer._current_cylindrical_img(
            slicer.controller.spline_id, slicer.controller.pos.value, 50.0
        )
        # upsampled spectrum must not exceed the original frequency range
        assert slicer.canvas.image.shape[1] <= img_cyl.shape.a * 5


def test_sub_widgets(ui: CylindraMainWidget, tmpdir):
    ui.load_project(PROJECT_DIR_13PF, filter=None)
    ui.ImageMenu.open_slicer()
    with thread_worker.blocking_mode():
        ui.spline_slicer.refresh_widget_state()
        ui.spline_slicer.show_what = "CFT"
        ui.spline_slicer._update_canvas()
        ui.spline_slicer.show_what = "CFT (5x upsampling)"
        ui.spline_slicer._update_canvas()
        ui.spline_slicer.show_what = "R-projection"
        ui.spline_slicer._update_canvas()
        ui.spline_slicer.show_what = "Y-projection"
        ui.spline_slicer._update_canvas()
        ui.spline_slicer.show_what = "Filtered-R-projection"
        ui.spline_slicer._update_canvas()
        ui.spline_slicer.params.binsize = 2
        ui.spline_slicer._next_pos()
        ui.spline_slicer._prev_pos()
        ui.spline_slicer.measure_cft_here()
        ui.spline_slicer.measure_clockwise()
        ui.spline_slicer.measure_radius()
        ui.spline_slicer._show_overlay_text("some text")
        ui.spline_slicer.fit_spline_manually()

        ui.manual_picker.refresh_widget_state()
        ui.manual_picker._yaw_left()
        ui.manual_picker._yaw_right()
        ui.manual_picker.params.binsize = 2
        ui.manual_picker.params.binsize = 1
        ui.manual_picker.Row0.image_params.enable_lowpass = True
        ui.manual_picker.Row0.image_params.lowpass_cutoff.value = 2.2
        ui.manual_picker._pitch_up()
        ui.manual_picker._pitch_down()
        ui.manual_picker.Row0.image_params.show_in_viewer = True
        ui.manual_picker._roll_left()
        ui.manual_picker._roll_right()
        ui.manual_picker._move_forward()
        ui.manual_picker._move_backward()
        ui.manual_picker._move_focus_up()
        ui.manual_picker.Rot.focus = 100  # test out of range
        ui.manual_picker.Rot.focus = -100
        ui.manual_picker.Row0.image_params.enable_autocontrast = True
        ui.manual_picker.Rot.focus = 0
        ui.manual_picker._move_focus_down()
        # add points
        ui.manual_picker.Rot.pitch = 38
        assert ui._reserved_layers.work.data.shape[0] == 0
        ui.manual_picker._mouse_click_impl(4, 2, ())
        assert ui._reserved_layers.work.data.shape[0] == 1
        ui.manual_picker._mouse_click_impl(2, 4, ())
        assert ui._reserved_layers.work.data.shape[0] == 2
        ui.manual_picker._mouse_click_impl(4, 4, ("control",))
        assert ui._reserved_layers.work.data.shape[0] == 2
        ui.manual_picker.undo_last()
        assert ui._reserved_layers.work.data.shape[0] == 1
        ui.manual_picker.clear_all()
        assert ui._reserved_layers.work.data.shape[0] == 0
        ui.manual_picker._mouse_click_impl(3, 4, ())
        ui.manual_picker._mouse_click_impl(3, 3, ())
        ui.manual_picker._delete()
        assert ui._reserved_layers.work.data.shape[0] == 1
        ui.manual_picker.register()

        # spline clipper
        len_old = ui.splines[0].length()
        ui.SplinesMenu.open_spline_clipper()
        ui.spline_clipper.clip_length = 1
        ui.spline_clipper.clip_here()
        assert ui.splines[0].length() == pytest.approx(len_old - 1, abs=0.01)
        ui.spline_clipper.the_other_side()
        ui.spline_clipper.clip_length = 1.4
        ui.spline_clipper.clip_here()
        assert ui.splines[0].length() == pytest.approx(len_old - 2.4, abs=0.02)

        # spectra inspector
        with pytest.raises(ValueError):
            ui.local_cft_analysis(radius="local", interval=25)
        ui.local_cft_analysis(interval=25)
        ui.AnalysisMenu.open_spectra_inspector()
        ui.spectra_inspector.log_scale = True
        ui.spectra_inspector.log_scale = False
        ui.spectra_inspector.select_axial_peak()
        ui.spectra_inspector._click_at((20, 10))
        ui.spectra_inspector.select_angular_peak()
        ui.spectra_inspector._click_at((15, 25))
        ui.spectra_inspector.peak_viewer.show_what = LOCAL_CFT
        ui.spectra_inspector._click_at((5, 5))
        ui.spectra_inspector.peak_viewer.show_what = LOCAL_CFT_UP
        ui.spectra_inspector.peak_viewer.pos = 1
        ui.spectra_inspector.peak_viewer.show_what = GLOBAL_CFT
        ui.spectra_inspector.peak_viewer.show_what = GLOBAL_CFT_UP
        ui.spectra_inspector.peak_viewer.show_what = GLOBAL_CFT
        ui.spectra_inspector.SidePanel.current_bin_size.set_bin_size(1)
        ui.spectra_inspector.SidePanel.current_bin_size.set_bin_size(2)
        ui.spectra_inspector.peak_viewer.show_what = LOCAL_CFT
        ui.spectra_inspector._click_at((5, 5))
        ui.spectra_inspector.peak_viewer.show_what = LOCAL_CFT_UP
        ui.spectra_inspector.peak_viewer.pos = 1
        ui.spectra_inspector.peak_viewer.show_what = GLOBAL_CFT
        ui.spectra_inspector.parameters.export(Path(tmpdir) / "params.csv")

        # spline 3D interactor
        from cylindra.widgets.subwidgets import interactor as s3

        ui.spline_3d_interactor._init()
        ui.spline_3d_interactor.pick_mode_left = s3.DISABLED
        ui.spline_3d_interactor.pick_mode_left = s3.ADD_POINT_ON_SPLINE
        ui.spline_3d_interactor.pick_mode_left = s3.SELECT_SPLINE
        ui.spline_3d_interactor.pick_mode_right = s3.DISABLED
        ui.spline_3d_interactor.pick_mode_right = s3.SELECT_SPLINE
        ui.spline_3d_interactor.pick_mode_right = s3.ADD_POINT_ON_SPLINE
        n0 = np.array([0.25, 65.65, 21.26])
        n1 = np.array([16.9, 69.1, 20.32])
        ui.spline_3d_interactor._select_spline(n0, n1)
        ui.spline_3d_interactor._select_spline(np.zeros(3), np.array([20.0, 0.0, 0.0]))
        assert ui._reserved_layers.work.data.shape[0] == 0
        ui.spline_3d_interactor._add_point_on_spline(n0, n1)
        assert ui._reserved_layers.work.data.shape[0] == 1
        ui.spline_3d_interactor.move_backward(1)
        ui.spline_3d_interactor.move_forward(20)
        ui.spline_3d_interactor._add_point_on_spline(n0, n1)
        assert ui._reserved_layers.work.data.shape[0] == 2
        ui.spline_3d_interactor.move_backward(10)
        ui.spline_3d_interactor.add_segment()
        ui.spline_3d_interactor._add_point_on_spline(n0, n1)
        ui.spline_3d_interactor.delete_segments()
        ui.spline_3d_interactor._add_point_on_spline(n0, n1)
        ui.spline_3d_interactor.trim = 1.0
        ui.spline_3d_interactor.split_spline()
        ui.macro.undo()
        ui.spline_3d_interactor._add_point_on_spline(n0, n1)
        assert ui._reserved_layers.work.data.shape[0] == 1
        ui.spline_3d_interactor.move_backward(1)
        ui.spline_3d_interactor.move_forward(20)
        ui.spline_3d_interactor._add_point_on_spline(n0, n1)
        assert ui._reserved_layers.work.data.shape[0] == 2
        ui.spline_3d_interactor.move_backward(10)
        ui.spline_3d_interactor.clip_spline()

        ui.spline_slicer.controller.pos.value = 2.5
        ui.spline_slicer.start_or_stop_clipping()
        ui.spline_slicer.controller.pos.value = 32.3
        ui.spline_slicer.start_or_stop_clipping()


def test_align_averaged_transform(ui: CylindraMainWidget, tmpdir):
    # smooth random tomogram, so that the average is not symmetric
    from scipy import ndimage as ndi
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(0)
    img = ndi.gaussian_filter(rng.normal(size=(96, 96, 96)), 2.0).astype(np.float32)
    img_path = Path(tmpdir) / "image.mrc"
    ip.asarray(img, axes="zyx").set_scale(zyx=1.0, unit="nm").imsave(img_path)
    ui.open_image(img_path, scale=1.0, tilt_range=None, bin_size=[1], filter=None)
    rot = Rotation.from_rotvec([[0.4, -0.9, 0.7]])
    mole = Molecules(np.array([[48.0, 47.0, 49.0]]), rot)
    # spline at the axis of the cylinder on which the molecule is
    radius = 11.0
    axis_pos = mole.pos[0] - radius * mole.z[0]
    ui.register_path(
        [axis_pos + d * mole.y[0] for d in (-20.0, 0.0, 20.0)], err_max=1e-4
    )
    ui.splines[0].radius = radius
    ui.add_molecules(mole, name="mole", source=ui.splines[0])
    # molecules must be rotated around the axis of the cylinder
    angle = np.deg2rad(12)
    shift = np.array([radius * np.cos(angle) - radius, 1.0, radius * np.sin(angle)])
    rotvec = np.array([0.0, -angle, 0.0])
    mole_true = mole.translate_internal(shift).rotate_by_rotvec_internal(rotvec)
    loader = ui.tomogram.get_subtomogram_loader(mole_true, binsize=1, order=1)
    template_path = Path(tmpdir) / "template.mrc"
    ip.asarray(loader.average((25, 25, 25)), axes="zyx").set_scale(
        zyx=1.0, unit="nm"
    ).imsave(template_path)
    ui.sta.align_averaged(
        layers=["mole"],
        template_path=template_path,
        mask_params=None,
        max_shifts=(0.0, 3.0, 3.0),
        bin_size=1,
    )
    mole_aln = ui.mole_layers.last().molecules
    assert_allclose(
        mole_aln.rotator.as_matrix(), mole_true.rotator.as_matrix(), atol=0.02
    )
    # the axis of the cylinder only moves in the axial direction
    move = mole_aln.pos[0] - radius * mole_aln.z[0] - axis_pos
    assert_allclose(move, (move @ mole.y[0]) * mole.y[0], atol=1e-2)
    # tolerance for the sub-pixel peak detection
    assert_allclose(mole_aln.pos, mole_true.pos, atol=0.25)


@pytest.mark.parametrize("bin_size", [1, 2])
def test_sta(ui: CylindraMainWidget, bin_size: int, tmpdir):
    from cylindra.widgets.subwidgets import Volume

    ui.load_project(PROJECT_DIR_13PF, filter=None)
    ui.AnalysisMenu.open_sta_widget()
    ui.sta.extract_subtomograms("Mole-0", size=12.0, bin_size=bin_size)
    ui.sta.average_all("Mole-0", size=12.0, bin_size=bin_size)
    ui.sta.average_all("Mole-0", size=12.0, bin_size=bin_size)  # check coerce name
    for method in ["steps", "first", "last", "random"]:
        ui.sta.average_subset(
            "Mole-0",
            size=12.0,
            method=method,
            bin_size=bin_size,
        )
    ui.sta.average_groups("Mole-0", size=12.0, bin_size=bin_size, by=pl.col("pf-id"))
    ui.sta.average_filtered(
        "Mole-0", size=12.0, bin_size=bin_size, predicate=pl.col("pf-id") < 5
    )
    ui.sta.calculate_fsc(
        "Mole-0",
        mask_params=None,
        size=8.0,
        seed=0,
        interpolation=1,
    )

    tmpdir = Path(tmpdir)
    molepath = tmpdir / "monomers.txt"
    ui.save_molecules(layer="Mole-0", save_path=molepath)
    ui.save_spline(0, tmpdir / "spline-x.json")
    mole = ui.mole_layers["Mole-0"].molecules
    ui.load_molecules(molepath)
    mole_read = ui.mole_layers["monomers"].molecules
    assert_molecule_equal(mole, mole_read)

    ui.sta.save_last_average(tmpdir)
    path = Path(tmpdir).joinpath("fsc_result")
    vol = Volume(ui.sub_viewer)
    assert len(vol._get_fsc_layers()) > 0
    vol.save_fsc_result(ui.sub_viewer.layers[-1], path)
    vol.save_fsc_result(ui.sub_viewer.layers[-1], path, multiple_halfmaps=True)

    template_path = TEST_DIR / "beta-tubulin.mrc"
    ui.sta.params.template_path.value = template_path
    ui.sta.params.mask_choice = MaskChoice.from_file
    ui.sta.params.mask_choice = MaskChoice.blur_template
    ui.sta.params.mask_choice = MaskChoice.spherical
    ui.sta.show_template()
    ui.sta.show_template_original()
    ui.sta.show_mask()
    ui.sta.get_template(TEST_DIR / "beta-tubulin.mrc")
    ui.sta.get_mask((0.3, 0.5), template_path=TEST_DIR / "beta-tubulin.mrc")
    ui.sta.align_averaged(
        layers=["Mole-0"],
        template_path=template_path,
        bin_size=bin_size,
        cylindrical_mask=True,
    )
    assert "offset_axial" in ui.splines[0].props.glob.columns
    ui.macro.undo()
    assert "offset_axial" not in ui.splines[0].props.glob.columns
    ui.macro.redo()
    assert "offset_axial" in ui.splines[0].props.glob.columns
    # `offsets=None` uses the updated offsets
    ui.map_monomers(0, offsets=None, prefix="Remapped")
    ui.map_along_pf(0, offsets=None, prefix="PF-line")
    ui.map_monomers_with_extensions(0, {}, offsets=None, prefix="Grid")
    _pos = ui.mole_layers["Remapped-0"].molecules.pos
    _pf0 = ui.mole_layers["Remapped-0"].features[Mole.pf] == 0
    assert_allclose(ui.mole_layers["PF-line-0"].molecules.pos, _pos[_pf0], atol=1e-3)
    assert_allclose(
        np.sort(ui.mole_layers["Grid-0"].molecules.pos, axis=0),
        np.sort(_pos, axis=0),
        atol=1e-3,
    )
    for _name in ["Remapped-0", "PF-line-0", "Grid-0"]:
        del ui.mole_layers[_name]

    # the updated offsets must be of the aligned molecules
    _spl = ui.splines[0]
    _offsets = _spl.offsets_of_molecules(ui.mole_layers["Mole-0-ALN1"].molecules)
    assert _spl.props.get_glob("offset_axial") == pytest.approx(_offsets[0], abs=0.1)
    ui.sta.align_all(
        layers=["Mole-0"],
        template_path=template_path,
        mask_params=(1, 1),
        max_shifts=(1.0, 1.1, 1.0),
        rotations=((0.0, 0.0), (1.0, 1.0), (0.0, 0.0)),
        interpolation=1,
        bin_size=bin_size,
    )
    ui.macro.undo()
    ui.macro.redo()
    ui.sta.align_all_template_free(
        layers=["Mole-0-ALN1", "Mole-1"],
        mask_params={"kind": "spherical", "radius": 2.3, "sigma": 0.7},
        size=12.0,
        bin_size=bin_size,
        max_num_iters=2,
    )
    # half maps of the independently aligned half sets
    img0, img1 = ui.sta.sub_viewer.layers[-1].metadata["fsc_halfmaps"]
    assert img0.shape == img1.shape
    assert not np.allclose(img0, img1)
    # molecules of each layer are output in the original order without the temporary
    # features
    names = [("Mole-0-ALN1", "Mole-0-ALN2"), ("Mole-1", "Mole-1-ALN1")]
    for name_in, name_out in names:
        mole_in = ui.mole_layers[name_in].molecules
        mole_out = ui.mole_layers[name_out].molecules
        assert mole_out.count() == mole_in.count()
        assert mole_out.features.columns[: len(mole_in.features.columns)] == mole_in.features.columns  # fmt: skip
        assert "align-halfset-id" not in mole_out.features.columns
        for col in [Mole.nth, Mole.pf]:
            assert mole_out.features[col].to_list() == mole_in.features[col].to_list()
    ui.sta.align_all(
        layers=["Mole-0"],
        template_path=[template_path, template_path],
        mask_params=(1, 1),
        bin_size=bin_size,
        method="pcc",
    )
    ui.sta.calculate_correlation(
        layers=["Mole-0-ALN1"],
        template_path=template_path,
        column_prefix="score",
        bin_size=bin_size,
    )
    ui.sta.get_subtomograms("Mole-0", shape=(5, 5, 5), bin_size=bin_size, order=1)
    assert "score_0" in ui.mole_layers["Mole-0-ALN1"].features
    ui.sta._template_param()
    ui.sta.params.template_choice = TemplateChoice.from_files
    ui.sta.params.template_paths.value = [template_path, template_path]
    ui.sta._template_params()
    ui.sta._get_mask_params()

    ui.sta.align_averaged(
        layers=["Mole-0"],
        template_path=template_path,
        rotations=[(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)],
        bin_size=bin_size,
        method="ncc",
    )

    ui.sta.classify_em_template_free(
        layers=["Mole-0-ALN1"],
        mask_params={"kind": "spherical", "radius": 2.3, "sigma": 0.9},
        size=9.0,
        bin_size=bin_size,
        num_classes=3,
        max_num_iters=2,
    )
    ui.sta.classify_em(
        layers=["Mole-0-ALN1"],
        templates=[template_path, template_path],
        mask_params={
            "kind": "cylinder",
            "radius_min": 0.5,
            "radius_max": 2.3,
            "length": 4.5,
            "sigma": 0.9,
        },
        bin_size=bin_size,
        max_num_iters=2,
    )
    ui.sta.calculate_signal_noise_profiles(
        layer="Mole-0-ALN1", bin_size=bin_size, shift_to_background=(4.6, 2.0, 2.1)
    )
    ui.sta.detect_defects(
        layer="Mole-0-ALN1", bin_size=bin_size, shift_to_background=(4.6, 2.0, 2.1)
    )


def test_seam_search(ui: CylindraMainWidget, tmpdir):
    from cylindra.widgets.subwidgets import Volume

    ui.load_project(PROJECT_DIR_13PF, filter=None)
    ui.filter_molecules(
        ui.parent_viewer.layers["Mole-0"], predicate="pl.col('nth') < 5"
    )
    ui.sta.params.template_path.value = TEST_DIR / "beta-tubulin.mrc"
    ui.sta.params.mask_choice = MaskChoice.blur_template
    layer = ui.mole_layers.last()
    ui.sta.seam_search(
        layer=layer,
        template_path=TEST_DIR / "beta-tubulin.mrc",
        mask_params=(1, 1),
    )

    vol = Volume(ui.sub_viewer)
    assert len(vol._get_seam_searched_layers()) > 0

    path = Path(tmpdir).joinpath("seam_result.csv")
    vol.save_seam_search_result(layer, path)

    layer.molecules = layer.molecules.with_features(
        (pl.col("nth") * pl.col("pf-id") % 3 < 2).cast(pl.UInt8).alias("seam-label")
    )
    ui.sta.seam_search_by_feature(layer, by="seam-label")
    mgui = get_function_gui(ui.sta.seam_search_by_feature)
    mgui.reset_choices()
    ui.sta.seam_search_manually(layer, 3)

    image_layer_name = ui.parent_viewer.layers[0].name
    with pytest.raises(TypeError):
        ui.sta.seam_search_manually(image_layer_name, 3)


def test_clip_spline(ui: CylindraMainWidget):
    path = TEST_DIR / "13pf_MT.tif"
    ui.open_image(path=path, scale=1.052, tilt_range=(-60, 60), bin_size=2)
    ui.register_path(coords=coords_13pf)
    length_old = ui.tomogram.splines[0].length()
    ui.clip_spline(0, (10, 5))
    length_new = ui.tomogram.splines[0].length()
    assert length_old - 15 == pytest.approx(length_new, abs=1e-2)

    length_old = ui.tomogram.splines[0].length()
    ui.clip_spline(0, (3, 1))
    length_new = ui.tomogram.splines[0].length()
    assert length_old - 4 == pytest.approx(length_new, abs=1e-2)
    ui.macro.undo()
    ui.macro.redo()


def test_radius_methods(ui: CylindraMainWidget):
    ui.load_project(PROJECT_DIR_14PF, filter=None)
    mole = ui.mole_layers["Mole-0"].molecules
    shifts = np.zeros((mole.count(), 3), dtype=np.float32)
    shifts[:, 0] = np.linspace(-1, 1, mole.count())
    mole_tr = mole.translate_internal(shifts)

    ui.add_molecules(mole_tr, "Corn", source=ui.splines[0])
    layer = ui.mole_layers["Corn"]
    layer.get_status([15, 100, 50])
    layer._get_properties([15, 100, 50])
    ui.measure_radius_by_molecules([layer], interval=8, depth=12)
    radii = ui.splines[0].props.loc[H.radius]
    assert all(np.diff(radii) > 0)

    spl = ui.tomogram.splines[0]
    ui.set_radius([0], 11.2)
    assert spl.radius == pytest.approx(11.2, abs=1e-6)
    ui.set_radius([0], "10.4")
    assert spl.radius == pytest.approx(10.4, abs=1e-6)
    ui.set_radius([0], "pl.col('npf') * 0.9")
    assert spl.radius == pytest.approx(spl.props.get_glob("npf") * 0.9, abs=1e-6)

    # Expr returns a non-numeric value
    with pytest.raises(ValueError):
        ui.set_radius([0], "pl.col('npf').replace({14: None})")
    # Expr returns a negative value
    with pytest.raises(ValueError):
        ui.set_radius([0], "pl.col('npf').cast(pl.Float32) * -1")

    # test segment methods
    # first clear existing segments
    for i, spl in ui.splines.enumerate():
        if spl.segments:
            ui.delete_segments(i, list(range(len(spl.segments))))
    ui.local_cft_analysis("all", interval=8)
    spl = ui.splines[0]
    d = spl.distances()
    ui.add_segment(0, d[1] - 2, d[3] + 2, value=10)
    ui.add_segment(0, d[4] - 2, d[4] + 4, value=70)
    ui.delete_segments(0, [1, 0])
    ui.macro.undo()
    ui.macro.undo()
    ui.macro.redo()
    ui.macro.redo()
    ui.macro.undo()
    ui.segments_to_localprops(0, column_name="NAME", default=-1)
    assert "NAME" in spl.props.loc.columns
    assert (spl.props.loc["NAME"][:6] == [-1, 10, 10, 10, 70, -1]).all()
    ui.segments_to_localprops(
        0, column_name="NAME2", eval_expr="value > 8", default=False
    )
    assert "NAME2" in spl.props.loc.columns
    assert (spl.props.loc["NAME2"][:6] == [False, True, True, True, True, False]).all()
    ui.segments_to_feature("Mole-0", column_name="NAME", default=-1)
    ui.splines[0].copy()
    assert ui.splines.collect_localprops()["NAME"].dtype == pl.Int32


def test_simulator(ui: CylindraMainWidget):
    ui.ImageMenu.open_simulator()
    ui.simulator.create_empty_image(size=(50.0, 100.0, 50.0), scale=0.5)
    ui.register_path(coords=[[25.375, 83.644, 18.063], [25.375, 23.154, 28.607]])
    tester = mcls_testing.FunctionGuiTester(ui.simulator.generate_molecules)
    tester.click_preview()
    tester.click_preview()  # has to remove the preview layer
    ui.simulator.generate_molecules(
        spline=0,
        spacing=4.1,
        twist=-0.30,
        start=3,
        npf=14,
        radius=11,
        offsets=(0.0, 0.18),
    )
    layer = ui.mole_layers.last()
    ui.simulator.generate_molecules(
        spline=0,
        spacing=4,
        twist=20,
        start=1,
        npf=2,
        radius=6,
        offsets=(0.0, 0.18),
    )
    assert ui.splines[0].props.get_glob("npf") == 2
    ui.macro.undo()
    assert ui.splines[0].props.get_glob("npf") == 14
    ui.macro.redo()
    assert ui.splines[0].props.get_glob("npf") == 2
    ui.simulator._get_components()
    ui.simulator.expand(layer, by=0.1, yrange=(11, 15), arange=(0, 14), allev=True)
    ui.simulator.twist(layer, by=0.3, yrange=(11, 15), arange=(0, 14), allev=True)
    ui.simulator.dilate(layer, by=-0.5, yrange=(11, 15), arange=(0, 14), allev=True)
    ui.simulator.displace(
        layer,
        expand="pl.col('nth') * 0.01",
        twist=pl.col("nth") * 0.01,
        dilate=1.1,
    )
    fgui = get_function_gui(ui.simulator.expand)
    fgui.reset_choices()
    fgui.layer.value = ui.mole_layers.nth(1)
    assert len(ui.simulator._get_proper_molecules_layers()) == 2

    # preview
    for method in [
        ui.simulator.expand,
        ui.simulator.twist,
        ui.simulator.dilate,
        ui.simulator.displace,
    ]:
        tester = mcls_testing.FunctionGuiTester(method)
        tester.click_preview()
        tester.click_preview()

    ui.simulator.add_component(layer, TEST_DIR / "beta-tubulin.mrc")
    comp = list(ui.simulator.component_list._iter_components())[0]
    comp.remove_me()
    ui.simulator.close()


@pytest_group("simulate", maxfail=1)
def test_simulate_tomogram(ui: CylindraMainWidget, tmpdir):
    ui.simulator.create_image_with_straight_line(25, (40, 42, 42), scale=0.5)
    ui.macro.undo()
    ui.macro.redo()
    ui.simulator.generate_molecules(
        spline=0,
        spacing=4.06,
        twist=-0.31,
        start=3,
        npf=14,
        radius=11.8,
        offsets=(0.0, 0.0),
    )

    kwargs = {
        "components": [(ui.mole_layers.last().name, TEST_DIR / "beta-tubulin.mrc")],
        "tilt_range": (-60.0, 60.0),
        "n_tilt": 11,
        "interpolation": 1,  # deprecated
        "seed": 0,
    }
    tmpdir = Path(tmpdir)
    assert len(list(tmpdir.glob("*"))) == 0
    # the definition of the noise changed
    with pytest.raises(TypeError, match="noise_sd_relative"):
        ui.simulator.simulate_tomogram(**kwargs, nsr=[0.5], save_dir=tmpdir)
    ui.simulator.simulate_tomogram(
        **kwargs,
        noise_sd_relative=[7.5, 30.0],
        save_dir=tmpdir,
        ctf={
            "kv": 300,
            "spherical_aberration": 2.7,
            "defocus": -3.0,
            "correct": "none",
        },
    )
    assert len(list(tmpdir.glob("*.mrc"))) == 2
    ui.load_project(tmpdir / "simulation-project.tar", filter=None)
    ui.simulator.simulate_tomogram_and_open(
        **kwargs,
        noise_sd_relative=18.0,
        ctf={
            "kv": 300,
            "spherical_aberration": 2.7,
            "defocus": -3.0,
            "correct": "phaseflip",
        },
    )
    ui.simulator.close()


@pytest_group("simulate", maxfail=1)
@pytest.mark.parametrize(
    "as_tilt_series, correct",
    [(False, "phaseflip"), (True, "none"), (True, "phaseflip")],
)
def test_simulate_and_open(
    ui: CylindraMainWidget, as_tilt_series: bool, correct: str, tmpdir
):
    from acryo import TomogramSimulator, pipe
    from skimage.registration import phase_cross_correlation

    scale = 0.5
    template = TEST_DIR / "beta-tubulin.mrc"
    ui.simulator.create_image_with_straight_line(25, (40, 42, 41.5), scale=scale)
    ui.simulator.generate_molecules(0, 4.06, -0.05, 3, 13, 11.8, (0.0, 0.0))
    shape = tuple(ui.tomogram.shape)
    layer = ui.mole_layers.last()
    mole = layer.molecules
    # layers of the same spline, and without spline
    layer1 = ui.add_molecules(mole.subset([0]), name="same", source=ui.splines[0])
    layer2 = ui.add_molecules(mole.subset([0]), name="no-spline")
    ui.simulator.simulate_tomogram_and_open(
        components=[(each.name, template) for each in (layer, layer1, layer2)],
        noise_sd_relative=0,
        n_tilt=21,
        ctf={
            "kv": 300,
            "spherical_aberration": 2.7,
            "defocus": -3.0,
            "correct": correct,
        },
        acquisition_scheme={"dose_per_tilt": 2.0},
        as_tilt_series=as_tilt_series,
        seed=0,
    )
    tomo = ui.tomogram
    source = tomo.tilt_series
    assert tuple(tomo.shape) == shape
    assert tomo.scale == pytest.approx(scale)
    assert (source is not None) == as_tilt_series
    # shown in the same way as `open_image` or `open_tilt_series`
    assert ui._reserved_layers.ref_inverted == as_tilt_series
    if as_tilt_series:
        assert source.max_dose == 40.0
        assert len(source.loader.reconstruction_filters) == 1
        assert (source.tilt_series.ctf is None) == (correct == "phaseflip")
        assert source.reference_binsize == 3
        assert source.reference.shape == (27, 28, 27)
        assert ui._reserved_layers.image.data.shape == source.reference.shape
    assert len(ui.splines) == 1
    assert len(ui.mole_layers) == 3
    assert layer.source_spline is ui.splines[0]
    assert layer1.source_spline is ui.splines[0]
    assert layer2.source_spline is None

    # the density is bright and at the true molecules
    def _truth(scale, shape):
        simulator = TomogramSimulator(order=1, scale=scale)
        for each in (mole, layer1.molecules, layer2.molecules):
            simulator.add_molecules(each, pipe.from_file(template))
        return simulator.simulate(shape)

    truth = _truth(scale, shape)
    sl = (slice(6, 74), slice(6, 78), slice(6, 76))
    img = np.asarray(tomo.image[sl].compute())
    assert np.corrcoef(truth[sl].ravel(), img.ravel())[0, 1] > 0.5
    shift, *_ = phase_cross_correlation(truth[sl], img, upsample_factor=20)
    assert_allclose(shift, 0.0, atol=0.15)
    if as_tilt_series:
        # the coarse tomogram is only for visualization
        ref = np.asarray(source.reference)
        shift, *_ = phase_cross_correlation(
            _truth(scale * 3, ref.shape), ref, upsample_factor=20
        )
        assert np.abs(shift).max() < 1.0

    # the macro to generate the molecules is not lost
    ui.save_project(Path(tmpdir) / "project")
    script = (Path(tmpdir) / "project" / "script.py").read_text()
    assert "generate_molecules" in script
    assert "simulate_tomogram_and_open" in script

    # the files are in the cache directory, and deleted when another image is opened
    path = tomo.source
    assert path.parent == Path(_config.get_config().tomogram_cache_dir).resolve()
    assert path.suffix == (".json" if as_tilt_series else ".mrc")
    assert path.with_suffix(".mrc").exists()
    del tomo, source
    ui.simulator.create_empty_image(size=(10, 10, 10), scale=1)
    assert len(list(path.parent.glob(f"{path.stem}.*"))) == 0
    ui.simulator.close()


@pytest_group("simulate", maxfail=1)
def test_simulated_tomogram_frame(ui: CylindraMainWidget, tmpdir):
    """The simulated tomogram is in the frame of the simulation, for even sizes."""
    from acryo import TomogramSimulator, pipe
    from skimage.registration import phase_cross_correlation

    from cylindra._projection import project_molecules
    from cylindra.simulate import back_project

    scale = 0.5
    template = TEST_DIR / "beta-tubulin.mrc"
    ui.simulator.create_image_with_straight_line(25, (40, 42, 42), scale=scale)
    ui.simulator.generate_molecules(0, 4.06, -0.05, 3, 13, 11.8, (0.0, 0.0))
    shape = tuple(ui.tomogram.shape)
    assert shape == (80, 84, 84)
    layer = ui.mole_layers.last()
    simulator = TomogramSimulator(order=1, scale=scale)
    simulator.add_molecules(layer.molecules, pipe.from_file(template))
    truth = simulator.simulate(shape)
    tmpdir = Path(tmpdir)
    ui.simulator.simulate_tomogram(
        components=[(layer.name, template)],
        save_dir=tmpdir,
        noise_sd_relative=[0],
        n_tilt=11,
        bfactor=0,
        acquisition_scheme={"dose_per_tilt": 0},
    )
    img = ip.imread(tmpdir / "image-0.mrc")
    assert img.shape == shape
    sl = (slice(6, 74), slice(6, 78), slice(6, 78))
    shift, *_ = phase_cross_correlation(
        truth[sl], np.asarray(img)[sl], upsample_factor=20
    )
    # back projection around the voxel `n // 2` is shifted by half a voxel
    assert_allclose(shift, 0.0, atol=0.15)

    # all the tilt images are equally weighted
    ts = project_molecules(
        [(layer.molecules, pipe.from_file(template).provide(scale))],
        np.linspace(-60, 60, 11),
        shape,
        scale,
    )
    ans = back_project(ts, np.linspace(-60, 60, 11), scale, shape[0])
    assert_allclose(np.asarray(img), np.asarray(ans), atol=float(img.max()) * 1e-3)
    ui.simulator.close()


@pytest_group("simulate", maxfail=1)
def test_estimate_noise_from_tilt_series(ui: CylindraMainWidget, tmpdir):
    from cylindra.widgets.subwidgets.simulator import _estimate_noise

    ui.simulator.create_image_with_straight_line(
        70, (40, 80, 50), scale=0.5, yxrotation=10
    )
    ui.simulator.generate_molecules(0, 4.06, -0.05, 3, 13, 11.8, (0.0, 0.0))
    mole = ui.mole_layers.last().molecules
    template = TEST_DIR / "beta-tubulin.mrc"
    tmpdir = Path(tmpdir)
    ui.simulator.simulate_tilt_series(
        components=[(ui.mole_layers.last().name, template)],
        save_dir=tmpdir,
        noise_sd_relative=[4.0],
        tilt_range=(-60.0, 50.0),
        n_tilt=12,
        ctf={
            "kv": 300,
            "spherical_aberration": 2.7,
            "defocus": -3.0,
            "correct": "none",
        },
        bfactor=10.0,
        acquisition_scheme={"dose_per_tilt": 8.0},
        seed=0,
        light_background=True,
    )
    ui.open_tilt_series(
        tmpdir / "image-0.json", tomo_hand=-1, tomo_height=40.0, bin_size=[1]
    )
    layer = ui.add_molecules(mole, name="Mole")
    components = [(layer.name, template)]
    source = ui.tomogram.tilt_series

    def _estimate(layer_name: str, **kwargs):
        _components = ui.simulator._read_components([(layer_name, template)])
        return _estimate_noise(source, *_components, **kwargs)

    info = _estimate(layer.name)
    assert 0 < info.noise_sd_relative_error < 0.4
    assert info.noise_sd_relative == pytest.approx(4.0, abs=0.6)
    # B-factor increases with the order of the acquisition
    assert 0 < info.bfactor_error < 5
    assert 0 < info.bfactor_increment_error < 15
    assert info.bfactor == pytest.approx(10.0, abs=10.0)
    assert info.bfactor_increment > info.bfactor_increment_error * 2
    # the order in the JSON file is used
    assert_allclose(info.rank, source.tilt_series.acquisition_order / 11)
    assert info.bfactor_per_tilt.shape == (12,)
    # the noise is the same in all the tilts
    assert_allclose(np.sort(info.tilt_angles), np.linspace(-50.0, 60.0, 12), atol=1e-5)
    assert info.noise_sd_relative_per_tilt.shape == (12,)
    ratio = info.noise_sd_relative_per_tilt / info.noise_sd_relative
    assert np.nanmean(ratio) == pytest.approx(1.0, abs=0.2)
    assert info.has_ctf
    assert info.is_light_background
    # the signal decays by the B-factors
    assert info.signal_decay.shape == info.freq.shape
    assert np.all(info.signal_decay_fit <= np.exp(-info.bfactor * info.freq**2 / 4))
    weight = 1 / info.signal_decay_error**2
    diff = info.signal_decay - info.signal_decay_fit
    diff = np.sum(diff * weight) / np.sum(weight)
    assert abs(diff) < 0.1
    ui.simulator.estimate_noise_from_tilt_series(components)

    # the dose is not used
    ts = source.tilt_series
    ui.tomogram.update_tilt_series(ts.replace(cumulative_dose=None))
    assert _estimate(layer.name).bfactor_increment == info.bfactor_increment
    ui.tomogram.update_tilt_series(ts)

    with pytest.raises(ValueError, match="Resolution must be positive"):
        _estimate(layer.name, resolution_range=(0.0, 20.0))
    # molecules are not aligned to the structures
    layer = ui.add_molecules(mole.translate([0, 2, 15]), name="Mole-misaligned")
    with pytest.raises(ValueError, match="not detected"):
        _estimate(layer.name)
    # molecules are not in the images
    layer = ui.add_molecules(mole.translate([0, 1000, 0]), name="Mole-out")
    with pytest.raises(ValueError, match="No molecule is in the tilt images"):
        _estimate(layer.name)
    source.release_cache()


@pytest_group("simulate", maxfail=1)
def test_simulate_tilt_series(ui: CylindraMainWidget, tmpdir):
    from acryo import pipe

    from cylindra._projection import mean_projection_max
    from cylindra.simulate import noise_sd as get_noise_sd
    from cylindra.widgets.subwidgets.simulator import (
        _read_degrees_and_ctf,
        _read_template_2d_intensity,
    )

    ui.simulator.create_image_with_straight_line(
        25, (40, 42, 42), scale=0.5, yxrotation=10
    )
    ui.simulator.generate_molecules(0, 4.06, -0.05, 3, 13, 11.8, (0.0, 0.0))
    components = [(ui.mole_layers.last().name, TEST_DIR / "beta-tubulin.mrc")]
    kwargs = {"tilt_range": (-50.0, 60.0), "n_tilt": 11}
    tmpdir = Path(tmpdir)
    ui.simulator.simulate_tilt_series(
        components=components,
        save_dir=tmpdir / "dark",
        noise_sd_relative=[0, 2.0],
        seed=0,
        **kwargs,
    )
    ui.simulator.simulate_tilt_series(
        components=components,
        save_dir=tmpdir / "light",
        noise_sd_relative=[0, 2.0],
        ctf={
            "kv": 300,
            "spherical_aberration": 2.7,
            "defocus": -3.0,
            "correct": "none",
        },
        light_background=True,
        bfactor=20.0,
        acquisition_scheme={"dose_per_tilt": 4.0},
        **kwargs,
    )
    ui.simulator.simulate_tomogram(
        components=components,
        save_dir=tmpdir / "tomogram",
        noise_sd_relative=[0],
        ctf={"kv": 300, "spherical_aberration": 2.7, "defocus": -3.0},
        bfactor=20.0,
        acquisition_scheme={"dose_per_tilt": 4.0},
        **kwargs,
    )
    # B-factor used to be one of the CTF parameters
    with pytest.raises(TypeError, match="also given in the CTF parameters"):
        ui.simulator.simulate_tilt_series(
            components=components,
            save_dir=tmpdir / "error",
            ctf={"kv": 300, "spherical_aberration": 2.7, "bfactor": 10.0},
            bfactor=20.0,
            **kwargs,
        )
    ui.simulator.simulate_tilt_series(
        components=components,
        save_dir=tmpdir / "old",
        ctf={"kv": 300, "spherical_aberration": 2.7, "bfactor": 20.0},
        **kwargs,
    )
    info = json.loads((tmpdir / "old" / "simulation-info.json").read_text())
    assert "bfactor" not in info["ctf"]
    assert info["bfactor"] == 20.0
    img_dark = ip.imread(tmpdir / "dark" / "image-0.mrc")
    img_light = ip.imread(tmpdir / "light" / "image-0.mrc")
    assert img_dark.mean() > 0
    assert img_light.mean() < 0
    # the remaining CTF is written to the JSON file
    ts_json = json.loads((tmpdir / "light" / "image-0.json").read_text())
    assert ts_json["image_path"] == "image-0.mrc"
    assert ts_json["ctf"] is not None
    # the cumulative dose before each image
    assert sorted(ts_json["cumulative_dose"]) == [4.0 * i for i in range(11)]
    with pytest.raises(ValueError, match="Unknown keys"):
        ui.simulator.simulate_tilt_series(
            components=components,
            save_dir=tmpdir / "error",
            acquisition_scheme={"dose": 3.0},
            **kwargs,
        )

    # the noise is relative to the 2D intensity of the template per 1 A/pixel, which is
    # computed at 0.5 nm/pixel
    intensity = mean_projection_max(pipe.from_file(components[0][1]).provide(0.5)) * 5
    noise_sd = 2.0 * intensity * (0.1 / 0.5) ** 2
    noise = np.asarray(ip.imread(tmpdir / "dark" / "image-1.mrc") - img_dark)
    assert_allclose(noise.std(axis=(1, 2)), noise_sd, rtol=0.05)
    # not affected by the CTF and the B-factor
    noise = np.asarray(ip.imread(tmpdir / "light" / "image-1.mrc") - img_light)
    assert_allclose(noise.std(axis=(1, 2)), noise_sd, rtol=0.05)
    # the same electron dose at any pixel size
    assert get_noise_sd(intensity, 2.0, 0.1) == pytest.approx(2.0 * intensity)
    assert get_noise_sd(intensity, 2.0, 1.0) == pytest.approx(0.02 * intensity)

    # the information of the simulation is saved
    info = json.loads((tmpdir / "dark" / "simulation-info.json").read_text())
    assert info["scale"] == pytest.approx(0.5)
    assert info["template_2d_intensity"] == pytest.approx(intensity)
    assert info["template_2d_intensity_scale"] == pytest.approx(0.1)
    assert info["components"] == [
        {
            "layer": components[0][0],
            "template": components[0][1].as_posix(),
            "count": ui.mole_layers.last().molecules.count(),
            "template_2d_intensity": pytest.approx(intensity),
        }
    ]
    assert info["images"] == {
        "image-0.mrc": {"noise_sd_relative": 0.0},
        "image-1.mrc": {"noise_sd_relative": 2.0},
    }
    assert info["seed"] == 0
    assert info["ctf"] is None
    assert info["bfactor"] == 5.0
    assert info["acquisition_scheme"] == {"dose_per_tilt": 3.0}
    assert not info["light_background"]
    info = json.loads((tmpdir / "light" / "simulation-info.json").read_text())
    assert info["ctf"]["defocus"] == -3.0
    assert info["bfactor"] == 20.0
    assert info["acquisition_scheme"] == {"dose_per_tilt": 4.0}
    assert info["light_background"]

    # the template 2D intensity is read from the information
    path_dark = tmpdir / "dark" / "image-0.mrc"
    assert _read_template_2d_intensity(path_dark) == pytest.approx(intensity)
    ui.simulator.simulate_tomogram_from_tilt_series(path_dark)
    ui.simulator.simulate_tomogram_from_tilt_series(
        path_dark, template_2d_intensity=intensity
    )

    # the tilt angles and the remaining CTF are read from the JSON file
    degrees, ctf = _read_degrees_and_ctf(path_dark, 11)
    assert_allclose(degrees, np.linspace(-50.0, 60.0, 11))
    assert ctf is None
    path_light = tmpdir / "light" / "image-0.mrc"
    degrees, ctf = _read_degrees_and_ctf(path_light, 11)
    assert_allclose(degrees, np.linspace(-50.0, 60.0, 11))
    assert_allclose(ctf.defocus_u, -3.0)
    with pytest.raises(ValueError, match="has 12 images"):
        _read_degrees_and_ctf(path_light, 12)
    ui.simulator.simulate_tomogram_from_tilt_series(
        path_light, noise_sd_relative=0, height=40.0
    )
    assert ui.tomogram.tilt == {"kind": "y", "range": (-50.0, 60.0)}
    # the same as simulating the tomogram directly with the CTF correction
    expected = np.asarray(ip.imread(tmpdir / "tomogram" / "image-0.mrc"))
    img = np.asarray(ui.tomogram.image)
    assert_allclose(img, -expected, atol=np.abs(expected).max() * 0.005)
    # opened from the cache directory
    cached = ui.tomogram.source
    assert cached.parent == Path(_config.get_config().tomogram_cache_dir).resolve()
    ui.simulator.simulate_tomogram_from_tilt_series(
        path_light, noise_sd_relative=0, height=40.0, invert=True
    )
    assert not cached.exists()
    assert ui.tomogram.source.exists()
    assert_allclose(np.asarray(ui.tomogram.image), -img, atol=1e-6)
    for removed in [{"tilt_range": (-60.0, 60.0)}, {"ctf": None}]:
        with pytest.raises(TypeError, match="cannot be given anymore"):
            ui.simulator.simulate_tomogram_from_tilt_series(path_dark, **removed)
    (tmpdir / "dark" / "other.mrc").write_bytes(path_dark.read_bytes())
    with pytest.raises(ValueError, match="not saved by the simulation"):
        _read_template_2d_intensity(tmpdir / "dark" / "other.mrc")
    (tmpdir / "copied").mkdir()
    path_copied = tmpdir / "copied" / "image-0.mrc"
    path_copied.write_bytes(path_dark.read_bytes())
    with pytest.raises(ValueError, match="does not exist"):
        _read_template_2d_intensity(path_copied)
    info["template_2d_intensity_scale"] = 0.5  # another definition
    (tmpdir / "copied" / "simulation-info.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="defined at 0.5 nm/pixel"):
        _read_template_2d_intensity(path_copied)
    (tmpdir / "copied" / "simulation-info.json").unlink()
    with pytest.raises(ValueError, match="image-0.json does not exist"):
        _read_degrees_and_ctf(path_copied, 11)
    path_json = path_copied.with_suffix(".json")
    js = json.loads(path_dark.with_suffix(".json").read_text())
    path_json.write_text(json.dumps(js))
    # template 2D intensity is not needed without noise
    ui.simulator.simulate_tomogram_from_tilt_series(path_copied, noise_sd_relative=0)
    # tilt series that need the alignment
    js["tilt_axis_angle"] = np.full_like(js["tilt_axis_angle"], 85.0).tolist()
    path_json.write_text(json.dumps(js))
    with pytest.raises(ValueError, match="not projected around the y axis"):
        _read_degrees_and_ctf(path_copied, 11)
    with pytest.raises(ValueError, match="template_2d_intensity"):
        get_noise_sd(0.0, 1.0, 0.5)
    with pytest.raises(ValueError, match="non-negative"):
        get_noise_sd(intensity, -1.0, 0.5)

    # the default settings determined by the simulation are scanned
    dialog = ui.FileMenu.open_tilt_series_loader()
    dialog.path = tmpdir / "light" / "image-0.json"
    dialog.scan_header_or_defaults()
    assert float(dialog.scale.scale_value) == pytest.approx(0.5)
    assert dialog.tomo_hand == -1
    assert dialog.tomo_height == pytest.approx(40.0)  # 80 slices of 0.5 nm
    assert dialog.create_reference
    ui.open_tilt_series(
        tmpdir / "light" / "image-0.json",
        reference_scale=1.0,
        tomo_hand=dialog.tomo_hand,
        tomo_height=dialog.tomo_height,
        bin_size=[1],
        filter=None,
    )
    assert ui.tomogram.tilt_series is not None
    assert ui.tomogram.shape == (80, 84, 84)  # same as the simulated tomogram
    assert ui.tomogram.tilt == {"kind": "y", "range": (-50.0, 60.0)}
    ui.simulator.close()


def test_project_viewer():
    pviewer = view_project(PROJECT_DIR_14PF)
    # TODO: fails due to delayed returned callback
    # pviewer.load_this_project(path=pviewer._get_project_path())
    prev = pviewer.preview_image()
    prev.close_this()
    pviewer.close()


def test_molecules_methods(ui: CylindraMainWidget):
    ui.load_project(PROJECT_DIR_14PF, filter=None)
    layer0 = ui.mole_layers["Mole-0"]
    layer1 = ui.mole_layers["Mole-1"]
    num_mole_sum = layer0.data.shape[0] + layer1.data.shape[0]
    ui.MoleculesMenu.View.show_orientation([layer0, layer1])
    ui.concatenate_molecules([layer0, layer1])
    last_layer = ui.mole_layers.last()
    assert last_layer.data.shape[0] == num_mole_sum
    assert "Mole-concat" in ui.mole_layers.names()
    assert "Mole-0" not in ui.mole_layers.names()
    assert "Mole-1" not in ui.mole_layers.names()
    ui.macro.undo()
    assert "Mole-concat" not in ui.mole_layers.names()
    assert "Mole-0" in ui.mole_layers.names()
    assert "Mole-1" in ui.mole_layers.names()
    ui.split_molecules("Mole-0", by=Mole.pf)
    with pytest.raises(TypeError):  # not a molecules layer
        ui.split_molecules(ui.parent_viewer.layers[0].name, by=Mole.pf)
    with pytest.raises(ValueError):
        ui.split_molecules("Mole-1", by=Mole.position)

    layer0 = ui.mole_layers["Mole-0"]
    ui.interpolate_spline_properties("Mole-0", interpolation=1)
    ui.MoleculesMenu.View.render_molecules(
        layer0,
        template_path=TEST_DIR / "beta-tubulin.mrc",
    )

    color0 = layer0.face_color
    ui.paint_molecules(layer0, color_by="pf-id", limits=(0, 12))
    color1 = layer0.face_color
    assert not np.allclose(color0, color1)
    ui.macro.undo()
    assert_allclose(layer0.face_color, color0)
    ui.macro.redo()
    assert_allclose(layer0.face_color, color1)

    ui.MoleculesMenu.View.render_molecules(
        layer0,
        template_path=TEST_DIR / "beta-tubulin.mrc",
    )
    ui.rename_molecules("Mole", "XYZ", exclude="_")
    names_split = [f"Mole-0_{i}" for i in range(14)]
    assert ui.mole_layers.names() == ["XYZ-0", "XYZ-1"] + names_split
    ui.macro.undo()
    assert ui.mole_layers.names() == ["Mole-0", "Mole-1"] + names_split
    ui.macro.redo()
    assert ui.mole_layers.names() == ["XYZ-0", "XYZ-1"] + names_split
    ui.macro.undo()
    ui.delete_molecules(include="_")
    assert ui.mole_layers.names() == ["Mole-0", "Mole-1"]
    ui.macro.undo()
    assert ui.mole_layers.names() == ["Mole-0", "Mole-1"] + names_split
    ui.macro.redo()
    assert ui.mole_layers.names() == ["Mole-0", "Mole-1"]

    ui.paint_molecules("Mole-0", "nth", {0: "blue", 1: "yellow"}, (0, 10))
    ui.macro.undo()
    ui.macro.redo()
    ui.ImageMenu.show_colorbar(ui.mole_layers["Mole-0"], orientation="horizontal")
    ui.ImageMenu.show_colorbar(ui.mole_layers["Mole-0"], orientation="vertical")

    tester = mcls_testing.FunctionGuiTester(ui.rename_molecules)
    tester.update_parameters(old="Mole", new="XYZ")
    tester = mcls_testing.FunctionGuiTester(ui.delete_molecules)
    tester.update_parameters(include="-0")

    ui.register_molecules([[10, 10, 10], [10, 20, 20]])
    ui.rotate_molecule_toward_spline(ui.mole_layers.last(), orientation="MinusToPlus")
    ui.distance_from_closest_molecule(ui.mole_layers.last(), ui.mole_layers[0])

    ## transform moleules
    ui.load_project(PROJECT_DIR_14PF, filter=None)
    layer = ui.mole_layers["Mole-0"]
    ui.translate_molecules("Mole-0", [3, -5, 2.2], internal=False)
    new_layer = ui.mole_layers.last()
    assert new_layer.data.shape == layer.data.shape
    assert_allclose(
        new_layer.data - layer.data,
        np.tile([3, -5, 2.2], (layer.data.shape[0], 1)),
        rtol=1e-5,
        atol=1e-6,
    )
    ui.macro.undo()
    ui.macro.redo()

    ui.translate_molecules("Mole-0", [1, 2, 3], internal=True)
    new_layer = ui.mole_layers.last()
    assert_allclose(
        np.linalg.norm(new_layer.data - layer.data, axis=1),
        np.sqrt(14),
        rtol=1e-5,
        atol=1e-6,
    )
    ui.macro.undo()
    ui.macro.redo()

    ui.rotate_molecules("Mole-0", degrees=[("z", 10), ("x", 3)])
    ui.macro.undo()
    ui.macro.redo()

    # merge molecules
    ui.load_project(PROJECT_DIR_14PF, filter=None)
    ui.merge_molecule_info(pos="Mole-0", rotation="Mole-1", features="Mole-0")
    assert_allclose(ui.mole_layers.last().data, ui.mole_layers["Mole-0"].data)
    ui.copy_molecules_features(
        source="Mole-0",
        destinations=["Mole-1"],
        column="position-nm",
        alias="new",
    )
    assert_allclose(
        ui.mole_layers["Mole-1"].molecules.features["new"].to_numpy(),
        ui.mole_layers["Mole-0"].molecules.features["position-nm"].to_numpy(),
    )


def test_molecule_features(ui: CylindraMainWidget):
    ui.load_project(PROJECT_DIR_14PF, filter=None)
    layer = ui.mole_layers["Mole-0"]
    ui.filter_molecules("Mole-0", predicate='pl.col("position-nm") < 9.2')
    assert ui.mole_layers.last().features["position-nm"].max() < 9.2
    # make sure predicate can also be a polars.Expr
    ui.filter_molecules("Mole-0", predicate=pl.col("position-nm") < 8)
    assert ui.mole_layers.last().features["position-nm"].max() < 8
    ui.calculate_molecule_features(
        "Mole-0",
        column_name="new",
        expression='pl.col("pf-id") < 4',
    )
    assert "new" == layer.features.columns[-1]
    ui.macro.undo()
    ui.macro.redo()
    ui.mole_layers.last().point_size = 3.5
    assert ui.mole_layers.last().point_size == pytest.approx(3.5)

    # test drop molecules
    def get_index():
        return ui.mole_layers.last().molecules.features["index"].to_list()

    def get_expected(to_drop: list[int]):
        out = [i for i in range(nmole) if i not in to_drop]
        return out

    nmole = layer.molecules.count()
    ui.calculate_molecule_features(
        "Mole-1",
        column_name="index",
        expression="pl.int_range(0, pl.len())",
    )
    ui.drop_molecules("Mole-1", indices=[0, 1, 2])
    assert get_index() == get_expected([0, 1, 2])
    ui.macro.undo()
    ui.drop_molecules("Mole-1", indices=[3, slice(6, 9)])
    assert get_index() == get_expected([3, 6, 7, 8])
    ui.macro.undo()
    ui.drop_molecules("Mole-1", indices="5, 5 + npf")
    assert get_index() == get_expected([5, 5 + 14])
    ui.macro.undo()
    ui.drop_molecules("Mole-1", indices="5")
    assert get_index() == get_expected([5])
    ui.macro.undo()
    ui.drop_molecules("Mole-1", indices="")
    assert get_index() == get_expected([])


def test_auto_align(ui: CylindraMainWidget):
    path = TEST_DIR / "13pf_MT.tif"
    ui.open_image(path=path, scale=1.052, tilt_range=(-60, 60), bin_size=2)
    ui.register_path(coords=coords_13pf)
    ui.register_path(coords=coords_13pf[::-1])

    ui._runner.run(interval=32.0)
    ui.infer_polarity()
    ui.align_to_polarity(orientation="MinusToPlus")
    assert ui.tomogram.splines[0].orientation == "MinusToPlus"
    assert ui.tomogram.splines[1].orientation == "MinusToPlus"


def test_molecules_to_spline(ui: CylindraMainWidget):
    ui.load_project(PROJECT_DIR_13PF, filter=None)
    assert len(ui.tomogram.splines) == 2
    old_ori = ui.tomogram.splines[0].orientation
    layer_src = ui.mole_layers["Mole-0"]
    ui.molecules_to_spline(layers=[layer_src])
    assert len(ui.tomogram.splines) == 2
    assert ui.tomogram.splines[0].orientation == old_ori
    assert layer_src.source_component is ui.tomogram.splines[0]
    ui.translate_molecules(layer_src, [1, 1, 1], internal=True, inherit_source=True)
    layer_trans = ui.mole_layers.last()
    assert layer_trans.source_component is ui.tomogram.splines[0]
    old_spl = ui.tomogram.splines[0]
    ui.molecules_to_spline(layers=[layer_trans], update_sources=True)
    new_spl = ui.tomogram.splines[0]
    assert old_spl is not new_spl
    assert layer_trans.source_component is new_spl
    assert layer_src.source_component is new_spl
    ui.molecules_to_spline(layers=[layer_trans], update_sources=False)
    new_spl0 = ui.tomogram.splines[0]
    assert new_spl is not new_spl0
    assert layer_trans.source_component is new_spl0
    assert layer_src.source_component is new_spl
    ui.molecules_to_spline(layers=[layer_trans], inherits=["npf", "orientation"])
    new_spl1 = ui.tomogram.splines[0]
    assert ["npf", "orientation"] == sorted(new_spl1.props.glob.columns)

    ui.protofilaments_to_spline(layer=layer_trans, ids=[1, 4])
    ui.filter_molecules("Mole-0", "pl.col('pf-id') == 2")
    ui.filament_to_spline(ui.mole_layers.last())


def test_calc_lattice_structures(ui: CylindraMainWidget):
    exc_group = ExceptionGroupManager()
    for orientation, path, invert in product(
        ["PlusToMinus", "MinusToPlus"],
        [PROJECT_DIR_13PF, PROJECT_DIR_14PF],
        [True, False],
    ):
        ui.load_project(path, filter=None, read_image=False)
        spacing = ui.tomogram.splines[0].props.get_glob(H.spacing)
        skew = ui.tomogram.splines[0].props.get_glob(H.skew)
        twist = ui.tomogram.splines[0].props.get_glob(H.twist)
        rise_angle = ui.tomogram.splines[0].props.get_glob(H.rise)
        npf = ui.tomogram.splines[0].props.get_glob(H.npf)
        if invert:
            ui.invert_spline(spline=0)
        ui.mole_layers.clear()
        ui.map_monomers(splines=[0], orientation=orientation, offsets=None)
        layer = ui.mole_layers.last()
        ui.calculate_lattice_structure(
            layer, ["spacing", "skew_angle", "twist", "rise_angle"]
        )
        ay_ratio: float = np.sin(np.pi / npf) * npf / np.pi
        with exc_group.merging(f"ori={orientation}, path={path.name}, inv={invert}"):
            # individial parameters must be almost equal to the global ones
            feat = layer.molecules.features
            spacing_sm = feat[Mole.spacing][npf:-npf]
            skew_sm = feat[Mole.skew][npf:-npf] / ay_ratio
            twist_sm = feat[Mole.twist][npf:-npf]
            r = Mole.rise
            feat_rise = feat.filter(pl.col(r).is_finite() & pl.col(r).is_not_nan())[r]
            rise_sm = feat_rise * ay_ratio

            assert spacing_sm.mean() == pytest.approx(spacing, abs=1e-3)
            assert skew_sm.mean() == pytest.approx(skew, abs=1e-2)
            assert twist_sm.mean() == pytest.approx(twist, abs=1e-2)
            assert rise_sm.mean() == pytest.approx(rise_angle, abs=2e-2)

    exc_group.raise_exceptions()


PDB_TEXT = """
HEADER    SOME HEADER
TITLE     SOME PROTEIN
ATOM      1  N   ASP A   3      -1.748   0.194   0.277  1.00100.00           N
ATOM      2  CA  ASP A   3      -0.438  -0.361   0.725  1.00100.00           C
ATOM      3  C   ASP A   3      -0.186  -0.101   2.209  1.00100.00           C
ATOM      4  O   ASP A   3       0.628  -0.783   2.826  1.00100.00           O
ATOM      5  CB  ASP A   3       0.713   0.233  -0.097  1.00100.00           C
ATOM      6  CG  ASP A   3       0.421   0.261  -1.589  1.00100.00           C
ATOM      7  OD1 ASP A   3      -0.036  -0.766  -2.138  1.00100.00           O
ATOM      8  OD2 ASP A   3       0.645   1.322  -2.211  1.00100.00           O
"""


def test_calc_misc(ui: CylindraMainWidget, tmpdir):
    plt.close("all")
    ui.load_project(PROJECT_DIR_13PF, filter=None)
    ui.mole_layers.clear()
    ui.map_monomers(splines=[0], offsets=None)
    ui.load_volumes([TEST_DIR / "beta-tubulin.mrc"])
    layer = ui.mole_layers.last()
    all_props = cylmeasure.LatticeParameters.choices()
    ui.calculate_lattice_structure(layer=layer, props=all_props)
    assert layer.molecules.features[Mole.radius].std() < 0.1
    inter_pf_angle = layer.molecules.features[Mole.inter_pf_angle]
    inter_pf_angle = inter_pf_angle.filter(inter_pf_angle.is_finite())
    assert inter_pf_angle.is_between(152, 159).all()
    # check null values
    assert layer.molecules.features[Mole.spacing].is_finite().not_().sum() == 13
    assert layer.molecules.features[Mole.twist].is_finite().not_().sum() == 13
    assert layer.molecules.features[Mole.rise].is_finite().not_().sum() == 3
    assert layer.molecules.features[Mole.lateral_interval].is_finite().not_().sum() == 3

    ui.paint_molecules(layer, color_by=Mole.nth, limits=(0, 10))
    colors = ui.mole_layers.last().face_color
    ui.MoleculesMenu.View.plot_molecule_feature(layer, backend="qt")
    ui.MoleculesMenu.View.plot_molecule_feature(
        layer, backend="inline", show_title=False, show_axis=False
    )
    layer.source_component = None
    ui.MoleculesMenu.View.plot_molecule_feature(
        layer, backend="inline", show_title=False, show_axis=True
    )
    fp = Path(tmpdir) / "test-project.tar"
    ui.save_project(fp)
    ui.load_project(fp, filter=None)
    assert_allclose(ui.mole_layers.last().face_color, colors)

    fp_img = Path(tmpdir) / "test.mrc"
    fp_pdb = Path(tmpdir) / "test.pdb"
    fp_pdb.write_text(PDB_TEXT)
    ui.sta.AlignmentMenu.TemplateImage.convert_pdb_to_image(
        fp_pdb,
        fp_img,
        degrees=[("z", 90)],
        view_in_canvas=False,
    )

    fp_csv = Path(tmpdir) / "test.csv"
    df = pl.DataFrame({"z": [1, 2, 3], "y": [4, 5, 6], "x": [2, 1, 1]})
    df.write_csv(fp_csv)
    ui.sta.AlignmentMenu.TemplateImage.convert_csv_to_image(fp_csv, fp_img)
    df.with_columns(pl.Series("weight", [0.4, 0.5, 0.9])).write_csv(fp_csv)
    ui.sta.AlignmentMenu.TemplateImage.convert_csv_to_image(fp_csv, fp_img)
    tester = mcls_testing.FunctionGuiTester(
        ui.sta.AlignmentMenu.TemplateImage.simulate_cylinder
    )
    tester.click_preview()
    ui.sta.AlignmentMenu.TemplateImage.simulate_cylinder(
        TEST_DIR / "beta-tubulin.mrc",
        fp_img,
        length=8.0,
        scale=1.0,
        npf=4,
        radius=4.0,
    )


def test_simulated_cylinder_is_centered(qtbot, monkeypatch, tmpdir):
    # the main widget is not needed if the result is not plotted
    monkeypatch.setattr(TemplateImage, "_plot_template", lambda *_, **__: None)
    widget = TemplateImage()
    fp_template = Path(tmpdir) / "gaussian.mrc"
    fp_img = Path(tmpdir) / "cylinder.mrc"
    scale = 0.5
    y_profiles = []
    # odd and even template sizes; the start number should not affect the center
    for size, start in [(9, 3), (10, 3), (10, -3)]:
        template = pipe.from_gaussian((size * scale,) * 3, sigma=0.6).provide(scale)
        assert template.shape == (size,) * 3
        ip.asarray(template, axes="zyx").set_scale(zyx=scale, unit="nm").imsave(
            fp_template
        )
        # spacing is small enough to make the density uniform along the y axis
        widget.simulate_cylinder(
            fp_template,
            fp_img,
            length=6.0,
            edge_sigma=0.5,
            scale=scale,
            spacing=1.0,
            start=start,
            radius=5.0,
            view_in_canvas=False,
        )
        img = np.asarray(ip.imread(fp_img))
        centroid = [np.sum(ind * img) / np.sum(img) for ind in np.indices(img.shape)]
        assert_allclose(centroid, (np.array(img.shape) - 1) / 2, atol=0.05)

        # a sparse lattice, to check the positions of the molecules along the y axis
        widget.simulate_cylinder(
            fp_template,
            fp_img,
            length=10.0,
            edge_sigma=0.5,
            scale=scale,
            spacing=6.0,
            start=0,
            npf=4,
            radius=5.0,
            view_in_canvas=False,
        )
        profile = np.asarray(ip.imread(fp_img)).sum(axis=(0, 2))
        y_profiles.append(profile / profile.max())
    assert_allclose(y_profiles[1], y_profiles[0], atol=0.02)


def test_lattice_structure_of_curved_microtubule(ui: CylindraMainWidget):
    ui.simulator.create_empty_image(size=(60.0, 200.0, 90.0), scale=1.0)
    ui.register_path(coords=[[35.0, 27.8, 22.0], [35.0, 106, 25.3], [35.0, 179, 55.5]])

    def _get_mean(p: str):
        s = ui.mole_layers.last().molecules.features[p]
        s0 = s.filter(s.is_finite())
        return s0.mean()

    ui.simulator.generate_molecules(
        spline=0,
        spacing=4.1,
        twist=-0.25,
        start=3,
        npf=14,
        radius=11.0,
    )
    ui.calculate_lattice_structure(
        layer="Mole(Sim)-0", props=["spacing", "twist", "skew_angle", "rise_angle"]
    )
    assert _get_mean("spacing") == pytest.approx(4.1, abs=3e-3)
    assert _get_mean("twist") == pytest.approx(-0.25, abs=1e-4)


def test_tools_on_binned_reference(ui: CylindraMainWidget, tmpdir):
    # Tools that sample the displayed (binned) image must subtract its translation
    # from the world coordinates.
    path = Path(tmpdir) / "tube.tif"
    tube_image().imsave(path)
    ui.open_image(path, scale=0.5, tilt_range=(-60, 60), bin_size=[1, 2], filter=None)
    assert ui._reserved_layers.translate == pytest.approx(0.25)

    # auto picker
    ui._reserved_layers.work.add([TUBE_Z0, 20.0, TUBE_X0])
    ui._reserved_layers.work.add([TUBE_Z0, 40.0, TUBE_X0])
    ui.Toolbar.Adjust.interval = 20.0
    ui.Toolbar.pick_next()
    picked = ui._reserved_layers.work.data[-1]
    assert_allclose(picked[[0, 2]], [TUBE_Z0, TUBE_X0], atol=0.05)
    ui._reserved_layers.work.data = []

    # manual spline fitter
    ui.register_path(coords=[[TUBE_Z0, 15.0, TUBE_X0], [TUBE_Z0, 85.0, TUBE_X0]])
    ui.SplinesMenu.Fitting.fit_splines_manually()
    ui.spline_fitter.auto_center()
    assert_allclose(ui.spline_fitter.shifts[0][0], 0.0, atol=0.05)

    # manual picker
    with thread_worker.blocking_mode():
        picker = ui.manual_picker
        picker.refresh_widget_state()
        picker.controller.spline_id = 0
        picker.controller.pos.value = 35.0
        for bsize in [0, 2]:  # 0 means the displayed image
            picker.params.binsize = bsize
            img, _ = picker._calc_image_slice()
            arr = -np.asarray(img)
            arr -= arr.min()
            for prof in [arr.sum(axis=1), arr.sum(axis=0)]:
                center = np.sum(prof * np.arange(prof.size)) / prof.sum()
                assert center == pytest.approx((prof.size - 1) / 2, abs=0.05)


def test_spline_fitter(ui: CylindraMainWidget):
    ui.open_image(
        TEST_DIR / "14pf_MT.tif",
        scale=1.052,
        tilt_range=(-60.0, 60.0),
        bin_size=[1],
        filter=None,
    )
    ui.register_path(coords=[[22, 117, 35], [22, 36, 58]])
    ui.register_path(coords=[[22, 117, 35], [22, 36, 58]])
    ui.SplinesMenu.Fitting.fit_splines_manually()
    ui.spline_fitter.auto_contrast.value = False
    ui.spline_fitter._next_pos()
    ui.spline_fitter._prev_pos()
    ui.spline_fitter._next_num()
    ui.spline_fitter._prev_num()
    ui.spline_fitter.pos.value = 1
    ui.spline_fitter.auto_contrast.value = True
    ui.spline_fitter._next_pos()
    ui.spline_fitter._prev_pos()
    ui.spline_fitter.resample_volumes(30)
    ui.spline_fitter.fit(shifts=[[1.094, 0.797], [1.094, 0.797], [1.094, 0.698]], i=0)
    ui.macro.undo()
    ui.macro.redo()
    ui.spline_fitter.auto_center()
    ui.spline_fitter.auto_center_all()

    # layer-line projection
    shape_proj = ui.spline_fitter.subtomograms.shape
    shifts = ui.spline_fitter.shifts[0].copy()
    ui.spline_fitter.layer_line.value = True
    assert ui.spline_fitter.subtomograms.shape == shape_proj
    np.testing.assert_allclose(ui.spline_fitter.shifts[0], shifts)
    ui.spline_fitter._next_pos()
    ui.spline_fitter._next_num()
    ui.spline_fitter.auto_center()
    ui.spline_fitter.layer_line.value = False

    # the global pitch is used if available
    pitch = 4.25
    spl = ui.tomogram.splines[ui.spline_fitter.num.value]
    spl.props.update_glob({H.pitch: pitch})
    ui.spline_fitter.layer_line.value = True
    vol = ui.spline_fitter._subtomograms_3d[0]
    scale = vol.scale.y
    freq = vol.shape[1] * scale / pitch
    power = layer_line_power(vol, scale, (4.0, 4.5), freq=freq)
    assert_allclose(ui.spline_fitter.subtomograms[0], power[:, ::-1], rtol=1e-4)
    ui.spline_fitter.layer_line.value = False


def test_function_menu(make_napari_viewer, tmpdir):
    from cylindra.widgets.subwidgets import Volume

    viewer: napari.Viewer = make_napari_viewer()
    vol = Volume(viewer)
    img = ip.asarray(
        np.arange(1000, dtype=np.float32).reshape(10, 10, 10), axes="zyx"
    ).set_scale(zyx=0.3, unit="nm")
    im = viewer.add_image(img, name="test image")
    vol.binning(im, 2)
    vol.gaussian_filter(im)
    im_filt = viewer.layers[-1]
    vol.threshold(im)
    vol.binary_operation(im, "add", viewer.layers[-1])
    vol.lowpass_filter(im, 2.0)
    tmpdir = Path(tmpdir)
    vol.save_volume(viewer.layers[-1], tmpdir / "test_image.tif")
    vol.save_volume(viewer.layers[-1], tmpdir / "test_image.mrc")
    vol.open_volume(tmpdir / "test_image.tif")
    vol.open_volume(tmpdir / "test_image.mrc")
    vol.fit_volume(viewer.layers[-2], viewer.layers[-1], angle_max=2)
    lbl = viewer.add_labels((img < 320).astype(np.int32), name="test labels")
    vol.save_label_as_mask(lbl, tmpdir / "test_label.tif")
    vol.save_label_as_mask(lbl, tmpdir / "test_label.mrc")
    vol.plane_clip()
    vol.calculate_scale_to_fit(im, im_filt)
    tester = mcls_testing.FunctionGuiTester(vol.gaussian_filter)
    tester.click_preview()
    tester.click_preview()
    tester = mcls_testing.FunctionGuiTester(vol.threshold)
    tester.click_preview()
    tester.click_preview()


def test_viterbi_alignment(ui: CylindraMainWidget):
    ui.load_project(PROJECT_DIR_13PF, filter=None)
    layer = ui.parent_viewer.layers["Mole-0"]
    ui.filter_molecules(
        layer,
        "pl.col('nth').lt(4) & pl.col('pf-id').eq(1) | pl.col('nth').lt(5) & pl.col('pf-id').eq(4)",
    )
    layer_filt = ui.mole_layers.last()
    ui.sta.align_all_viterbi(
        layer_filt,
        template_path=TEST_DIR / "beta-tubulin.mrc",
        mask_params=(0.3, 0.8),
        max_shifts=(2.3, 2.3, 2.3),
        range_long=(4, 4.5),
    )

    ui.sta.align_all_viterbi(
        layer_filt,
        template_path=TEST_DIR / "beta-tubulin.mrc",
        mask_params=(0.3, 0.8),
        max_shifts=(1.2, 1.2, 1.2),
        rotations=((0, 0), (5, 5), (0, 0)),
        range_long=(4, 4.5),
    )
    # multi-template
    ui.sta.align_all_viterbi(
        layer_filt,
        template_path=[TEST_DIR / "beta-tubulin.mrc", TEST_DIR / "beta-tubulin.mrc"],
        mask_params=(0.3, 0.8),
        max_shifts=(2.3, 2.3, 2.3),
        range_long=(4, 4.5),
    )

    ui.sta.align_all_viterbi(
        layer_filt,
        template_path=[TEST_DIR / "beta-tubulin.mrc", TEST_DIR / "beta-tubulin.mrc"],
        mask_params=(0.3, 0.8),
        max_shifts=(1.2, 1.2, 1.2),
        rotations=((0, 0), (5, 5), (0, 0)),
        range_long=(4, 4.5),
    )

    mole = ui.mole_layers.last().molecules
    for _, sub in mole.groupby("pf-id"):
        dist = np.sqrt(np.sum((np.diff(sub.pos, axis=0)) ** 2, axis=1))
        assert np.all((4 <= dist) & (dist <= 4.5))
        assert np.all(sub.features["align-dx"].to_numpy() <= 2.3)
        assert np.all(sub.features["align-dy"].to_numpy() <= 2.3)
        assert np.all(sub.features["align-dz"].to_numpy() <= 2.3)


def test_annealing(ui: CylindraMainWidget):
    ui.load_project(PROJECT_DIR_13PF, filter=None)
    layer = ui.parent_viewer.layers["Mole-0"]
    ui.filter_molecules(
        layer, "pl.col('nth').lt(3) | (pl.col('nth').eq(3) & pl.col('pf-id').lt(2))"
    )
    layer_filt = ui.mole_layers.last()
    mole = layer_filt.molecules
    dist_lon = np.sqrt(np.sum((mole.pos[0] - mole.pos[13]) ** 2))
    dist_lat = np.sqrt(np.sum((mole.pos[0] - mole.pos[1]) ** 2))
    assert dist_lon == pytest.approx(4.09, abs=0.2)

    # click preview
    tester = mcls_testing.FunctionGuiTester(ui.sta.align_all_rma)
    tester.click_preview()
    tester.update_parameters(layer=ui.mole_layers.first())
    tester.update_parameters(layer=ui.mole_layers.last())
    tester.update_parameters(range_long=("d.mean() - 0.1", "d.mean() + 0.1"))
    tester.update_parameters(range_long=("4.05", "d.mean() + 0.1"))
    tester.update_parameters(range_long=("4.05", "4.3"))
    tester.update_parameters(range_long=("d.mean() - ", "4.3"))  # syntax error
    tester.update_parameters(range_lat=("d.mean() - 0.1", "d.mean() + 0.1"))
    tester.update_parameters(range_lat=("4.05", "d.mean() + 0.1"))
    tester.update_parameters(range_lat=("4.05", "4.3"))
    tester.update_parameters(range_lat=("d.mean() - ", "4.3"))  # syntax error
    # molecules mapped with flat edges have negative `nth`
    ui.map_monomers(0, edge_processing="flat", offsets=None)
    assert ui.mole_layers.last().molecules.features["nth"].min() < 0
    tester.update_parameters(layer=ui.mole_layers.last())
    tester.click_preview()

    # test return same results with same random seeds
    trajectories = []
    for _ in range(2):
        ui.sta.align_all_rma(
            layer_filt,
            template_path=TEST_DIR / "beta-tubulin.mrc",
            mask_params=(0.3, 0.8),
            max_shifts=(1.2, 1.2, 1.2),
            rotations=((0, 0), (5, 5), (0, 0)),
            range_long=(dist_lon - 0.1, dist_lon + 0.1),
            range_lat=(dist_lat - 0.1, dist_lat + 0.1),
            angle_max=20,
            num_trials=2,
        )
        trajectories.append(ui.mole_layers.last().metadata["annealing-result"].energies)
    assert trajectories[0] is not trajectories[1]
    assert_allclose(trajectories[0], trajectories[1])

    ui.sta.align_all_rma(
        layer_filt,
        template_path=[TEST_DIR / "beta-tubulin.mrc", TEST_DIR / "beta-tubulin.mrc"],
        mask_params=(0.3, 0.8),
        max_shifts=(1.2, 1.2, 1.2),
        rotations=((0, 0), (5, 5), (0, 0)),
        range_long=(dist_lon - 0.1, dist_lon + 0.1),
        range_lat=(dist_lat - 0.1, dist_lat + 0.1),
        angle_max=20,
        num_trials=2,
    )
    ui.sta.save_annealing_scores(
        ui.mole_layers.last(), PROJECT_DIR_13PF / "annealing.csv"
    )
    ui.macro.undo()
    ui.macro.redo()
    ui.filter_molecules(layer, "pl.col('pf-id') == 4")
    layer_filament = ui.mole_layers.last()
    ui.sta.align_all_rfa(
        layer_filament,
        template_path=[TEST_DIR / "beta-tubulin.mrc", TEST_DIR / "beta-tubulin.mrc"],
        mask_params=(0.3, 0.8),
        max_shifts=(1.2, 1.2, 1.2),
        rotations=((0, 0), (5, 5), (0, 0)),
        range_long=(dist_lon - 0.1, dist_lon + 0.1),
        angle_max=20,
        num_trials=2,
    )
    ui.splines.clear()
    ui.filament_to_spline(layer_filament)
    ui.sta.fit_spline_rfa(
        spline=0,
        template_path=TEST_DIR / "beta-tubulin.mrc",
        range_long=(dist_lon - 0.1, dist_lon + 0.1),
        angle_max=20,
    )
    # Test Lenard-Jones potential and MT-RMA
    ui.sta.align_all_mt_rma(
        layer_filt,
        template_path=TEST_DIR / "beta-tubulin.mrc",
        mask_params=(0.3, 0.8),
        max_shifts=(1.2, 1.2, 1.2),
        range_long=(dist_lon - 0.1, dist_lon + 0.1),
        range_lat=(dist_lat - 0.1, dist_lat + 0.1),
        range_angle=(-15, 20),
        num_trials=2,
        lj_const=0.5,
    )


def test_landscape_and_interaction(ui: CylindraMainWidget, tmpdir):
    from cylindra._napari import InteractionVector, LandscapeSurface

    ui.load_project(PROJECT_DIR_13PF, filter=None)
    layer = ui.parent_viewer.layers["Mole-0"]
    ui.filter_molecules(layer, "pl.col('nth') < 3")
    layer_filt = ui.mole_layers.last()
    mole = layer_filt.molecules
    dist_lon = np.sqrt(np.sum((mole.pos[0] - mole.pos[13]) ** 2))
    assert dist_lon == pytest.approx(4.09, abs=0.2)

    ui.sta.construct_landscape(
        layer_filt,
        template_path=TEST_DIR / "beta-tubulin.mrc",
        mask_params=(0.3, 0.8),
        max_shifts=(1.2, 1.2, 1.2),
        upsample_factor=2,
    )
    layer_land = ui.parent_viewer.layers[-1]
    assert isinstance(layer_land, LandscapeSurface)
    repr(layer_land.landscape)
    layer_land.level = layer_land.level * 1.01  # test setter
    layer_land.show_min = False
    layer_land.show_min = True
    layer_land.resolution = 2.1
    layer_land.wireframe.width = 1.2

    ui.sta.run_align_on_landscape(layer_land)
    ui.sta.run_viterbi_on_landscape(
        layer_land,
        range_long=("d.mean()-0.1", "d.mean() + 0.1"),
        angle_max=10,
    )
    # click preview
    tester = mcls_testing.FunctionGuiTester(ui.sta.run_rma_on_landscape)
    tester.gui  # noqa: B018
    tester.click_preview()
    ui.sta.run_rma_on_landscape(
        layer_land.name,
        range_long=("d.mean() -0.1", "d.mean()+ 0.1"),
        range_lat=("d.mean()- 0.1", "d.mean()  + 0.1"),
        angle_max=20,
        num_trials=2,
    )

    # check interactions
    # Mole-0 and Mole-1 are lattices on the same MT. Molecules are at the same positions
    # because both are mapped on the density center. Use the longitudinal neighbors
    # (~4.1 nm apart).
    ui.construct_molecule_interaction(
        "Mole-0", "Mole-1", dist_range=(1.8, 4.5), layer_name="Itr"
    )
    ui.construct_closest_molecule_interaction("Mole-0", layer_filt)
    assert ui.parent_viewer.layers[-1].data.size > 0
    ui.filter_molecule_interaction("Itr", "col('distance') > 2.2")
    layer_net = ui.parent_viewer.layers[-1]
    assert isinstance(layer_net, InteractionVector)
    assert layer_net.data.size > 0

    tmpdir = Path(tmpdir)
    ui.save_project(tmpdir / "test-project.tar", save_landscape=True)
    ui.load_project(tmpdir / "test-project.tar", filter=None)
    assert layer_land.name in ui.parent_viewer.layers
    assert layer_land is not ui.parent_viewer.layers[layer_land.name]  # new one loaded
    assert layer_net.name in ui.parent_viewer.layers
    assert layer_net is not ui.parent_viewer.layers[layer_net.name]  # new one loaded

    # check same reference
    layer_net_new = ui.parent_viewer.layers[layer_net.name]
    assert isinstance(layer_net_new, InteractionVector)
    assert layer_net_new.net.molecules_origin is ui.mole_layers["Mole-0"].molecules
    assert layer_net_new.net.molecules_target is ui.mole_layers["Mole-1"].molecules

    ui.interaction_to_molecules(layer_net_new, which="origin")
    ui.interaction_to_molecules(layer_net_new, which="target")
    ui.interaction_to_molecules(layer_net_new, which="both")

    ui.label_molecules_by_interaction("Mole-0", layer_net_new, column_name="TEST")
    assert set(ui.mole_layers["Mole-0"].features["TEST"]) == {0, 1}
    ui.label_molecules_by_interaction("Mole-1", layer_net_new, column_name="TEST")
    assert set(ui.mole_layers["Mole-1"].features["TEST"]) == {0, 1}
    with pytest.raises(ValueError):
        # layer_filt is not connected to layer_net_new
        ui.label_molecules_by_interaction(layer_filt, layer_net_new, column_name="X")

    ui.sta.remove_landscape_outliers(layer_land, upper=0.0)
    ui.sta.normalize_landscape(layer_land, norm_sd=False)

    ui.filter_molecules("Mole-0", "pl.col('pf-id') == 4")
    layer_filt = ui.mole_layers.last()
    ui.sta.construct_landscape(
        layer_filt,
        template_path=TEST_DIR / "beta-tubulin.mrc",
        mask_params=(0.3, 0.8),
        max_shifts=(1.2, 1.2, 1.2),
        upsample_factor=2,
    )
    layer_land = ui.parent_viewer.layers[-1]
    assert isinstance(layer_land, LandscapeSurface)
    ui.sta.run_rfa_on_landscape(
        layer_land,
        range_long=("d.mean()-0.1", "d.mean()+0.1"),
        angle_max=5,
    )

    # test update scale
    layer_net = ui.parent_viewer.layers["Itr"]
    assert isinstance(layer_net, InteractionVector)
    dist_old = layer_net.net.distances()
    pos_old = layer_land.landscape.molecules.pos.copy()
    factor = 1.05
    ui.update_scale(ui.tomogram.scale * factor)
    assert_allclose(layer_land.landscape.molecules.pos, pos_old * factor, rtol=1e-5)
    assert_allclose(layer_net.net.distances(), dist_old * factor, rtol=1e-5)


def test_regionprops(ui: CylindraMainWidget, tmpdir):
    ui.load_project(PROJECT_DIR_13PF, filter=None)
    for meth in ["mean", "median", "min", "max"]:
        ui.convolve_feature(
            layer=ui.parent_viewer.layers["Mole-0"],
            target="nth",
            method=meth,
            footprint=[[0, 1, 0], [1, 1, 1], [1, 1, 1]],
        )
    ui.binarize_feature(
        layer=ui.parent_viewer.layers["Mole-0"],
        target="pf-id",
        threshold=6.0,
        larger_true=True,
    )
    ui.label_feature_clusters(
        layer=ui.parent_viewer.layers["Mole-0"], target="pf-id_binarize"
    )
    ui.regionprops_features(
        layer=ui.parent_viewer.layers["Mole-0"],
        target="nth",
        label="pf-id_binarize_label",
        properties=[
            "area", "length", "width", "sum", "mean", "median",
            "max", "min", "std",
        ],
    )  # fmt: skip
    ui.regionprops_features(
        layer=ui.parent_viewer.layers["Mole-0"],
        target="nth",
        label="pf-id_binarize_label",
        properties=[
            "area", "length", "width", "sum", "mean", "median",
            "max", "min", "std",
        ],
        save_path=tmpdir / "regionprops.csv",
    )  # fmt: skip
    ui.count_neighbors("Mole-0")
    ui.distance_from_spline("Mole-0", spline=1)
    dist = ui.mole_layers[0].features["distance"][26:-26]
    assert np.all(np.abs(dist - ui.splines[0].radius) < 0.2)
    ui.distance_from_spline("Mole-0", spline=1, extrapolation=(12.0, 12.0))
    dist = ui.mole_layers[0].features["distance"]
    assert np.all(np.abs(dist - ui.splines[0].radius) < 0.2)


def test_showing_widgets(ui: CylindraMainWidget):
    ui.load_project(PROJECT_DIR_13PF, filter=None)
    ui.OthersMenu.Macro.show_macro()
    ui.OthersMenu.Macro.show_full_macro()
    ui.OthersMenu.Macro.show_native_macro()
    ui.OthersMenu.open_logger()
    loader = ui.FileMenu.open_image_loader()
    loader.path = TEST_DIR / "13pf_MT.tif"
    loader.scan_header_or_defaults()
    assert loader.scale.scale_value == pytest.approx(1.052, abs=1e-5)
    assert loader.tilt_model.yrange.value == pytest.approx((-60, 60), abs=1e-3)
    loader.preview_image().close()
    if sys.platform != "darwin":
        # NOTE: On macOS, the draw event of vispy causes segmentation fault.
        ui.FileMenu.view_project(PROJECT_DIR_13PF / "project.json")

    loader.tilt_model.value = None
    assert loader.tilt_model.value is None
    loader.tilt_model.value = {"kind": "x", "range": (-50, 60)}
    assert loader.tilt_model.value == {"kind": "x", "range": (-50, 60)}
    loader.tilt_model.value = {"kind": "y", "range": (-50, 60)}
    assert loader.tilt_model.value == {"kind": "y", "range": (-50, 60)}
    loader.tilt_model.value = {"kind": "dual", "xrange": (-50, 60), "yrange": (-50, 60)}
    assert loader.tilt_model.value == {
        "kind": "dual",
        "xrange": (-50, 60),
        "yrange": (-50, 60),
    }
    loader.tilt_model.value = (-60, 60)
    assert loader.tilt_model.value == {"kind": "y", "range": (-60, 60)}

    loader.use_reference = True


def test_image_processor(ui: CylindraMainWidget, tmpdir):
    input_path = TEST_DIR / "13pf_MT.tif"
    ui.FileMenu.open_image_processor()
    ui.image_processor.input_image = input_path
    output_path = Path(tmpdir) / "output.tif"
    ui.image_processor.convert_dtype(input_path, output_path, dtype="float32")
    ui.image_processor.invert(input_path, output_path)
    ui.image_processor.lowpass_filter(input_path, output_path)
    ui.image_processor.binning(input_path, output_path, bin_size=2)
    ui.image_processor.change_pixel_size(input_path, output_path, scale=1.102)
    ui.image_processor.flip(input_path, output_path, axes="z")
    ui.image_processor.preview(input_path)


def test_workflows_custom(ui: CylindraMainWidget, tmpdir):
    name = "Test"
    code = "import numpy as np\ndef main(ui):\n    print(ui.default_config)\n"
    with _config.patch_workflow_path(tmpdir):
        ui.workflow_edit.new()
        ui.workflow_edit.define_workflow(name, code)
        ui.workflow_edit.edit()
        ui.workflow_edit.save()
        ui.run_workflow(name)
        ui.workflow_edit.run()
        ui.OthersMenu.Workflows.import_workflow(
            Path(tmpdir) / f"{name}.py", name="imported"
        )
        ui.workflow_edit.delete(name)
        ui.OthersMenu.Workflows.copy_workflow_directory()

        # test invalid code
        with pytest.raises(Exception):  # noqa: B017
            # attribute error
            ui.workflow_edit.define_workflow(
                "Test-2", "def main(ui):\n    ui.bad_method_name()\n"
            )
        with pytest.raises(Exception):  # noqa: B017
            # not enough arguments
            ui.workflow_edit.define_workflow(
                "Test-2", "def main(ui):\n    ui.open_image()\n"
            )


def test_stash(ui: CylindraMainWidget, tmpdir):
    ui.load_project(PROJECT_DIR_13PF, filter=None)
    with _config.patch_stash_dir(tmpdir):
        ui.FileMenu.Stash.stash_project()
        name0 = _config.get_stash_list()[0]
        ui.FileMenu.Stash.load_stash_project(name0, filter=None)
        ui.FileMenu.Stash.stash_project()
        name1 = _config.get_stash_list()[0]
        ui.FileMenu.Stash.delete_stash_project(name1)
        ui.FileMenu.Stash.clear_stash_projects()
    ui.OthersMenu.configure_dask(num_workers=2)
    ui.OthersMenu.configure_dask(num_workers=None)
    ui.OthersMenu.remove_cache()


def test_plugin(ui: CylindraMainWidget, tmpdir):
    from cylindra.plugin import register_function

    ui.PluginsMenu.reload_plugins()

    @register_function
    def test_func(ui):
        pass

    @register_function(record=False)
    def test_func_no_record(ui):
        pass

    @register_function
    def test_func_with_args(ui, a: int, b: Annotated[str, {"label": "B"}]):
        pass

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)

        @register_function
        def wrong_signature(a: int):
            pass

    repr(test_func)
    test_func(ui)
    test_func_no_record(ui)
    test_func_with_args(ui, 3, b="test")
    with pytest.raises(TypeError):
        wrong_signature(3)

    assert len(ui.macro) == 3
    assert str(ui.macro[1]) == "tests.test_gui_0.test_func(ui)"
    assert str(ui.macro[2]) == "tests.test_gui_0.test_func_with_args(ui, a=3, b='test')"
    ui.save_project(Path(tmpdir) / "test-project.tar")


def test_plugin_using_thread_worker(ui: CylindraMainWidget):
    import time

    from magicclass.utils import thread_worker

    from cylindra.plugin import register_function

    ui.PluginsMenu.reload_plugins()

    @register_function
    @thread_worker
    def test_func(ui, niters: int = 4):
        for _ in range(niters):
            yield
            time.sleep(0.1)

    @register_function
    def test_func_2(ui):
        yield from test_func.arun(ui, niters=6)

    test_func(ui)
    test_func_2(ui)
    assert len(ui.macro) == 3
    assert str(ui.macro[1]) == "tests.test_gui_0.test_func(ui, niters=4)"
    assert str(ui.macro[2]) == "tests.test_gui_0.test_func_2(ui)"


def test_plugin_separator(ui: CylindraMainWidget, monkeypatch):
    from types import ModuleType

    from magicgui.types import Separator

    from cylindra.plugin import register_function
    from cylindra.plugin._find import load_plugin

    @register_function
    def func_0(ui):
        pass

    @register_function
    def func_1(ui):
        pass

    mod = ModuleType("_cylindra_test_plugin_separator")
    mod.__cylindra_methods__ = [func_0, Separator, func_1]
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    load_plugin(ui, mod.__name__, "Test Separator", raises=True)
    actions = ui.PluginsMenu["Test Separator"].native.actions()
    assert [a.isSeparator() for a in actions] == [False, True, False]


def test_split_splines(ui: CylindraMainWidget):
    ui.load_project(PROJECT_DIR_13PF, filter=None, read_image=False)
    ui.split_spline(0, at=40)
    ui.macro.undo()

    ui.add_anchors(0, interval=8.2)
    nanc = len(ui.splines[0].anchors)
    prop = np.random.default_rng(0).normal(loc=4.08, scale=0.05, size=nanc)
    ui.splines[0].props.update_loc(pl.Series(H.spacing, prop), window_size=50)
    ui.split_splines_at_changing_point(0, estimate_by=H.spacing, diff_cutoff=0.08)
    assert len(ui.splines) == 2

    prop[: nanc // 2] += 0.11
    ui.splines[0].props.update_loc(pl.Series(H.spacing, prop), window_size=50)
    ui.split_splines_at_changing_point(0, estimate_by=H.spacing, diff_cutoff=0.08)
    assert len(ui.splines) == 3


def test_labels_methods(ui: CylindraMainWidget):
    ui.load_project(PROJECT_DIR_13PF, filter=None, read_image=False)
    ui.new_labels(name="Labels-0")
    labels_layer = ui.parent_viewer.layers["Labels-0"]
    ui.splines_to_labels(splines=[0], target_layer=labels_layer)
    ui.molecules_to_labels(layers=["Mole-0"], target_layer=labels_layer, label_id=2)
    labels_layer.data["y=:N//2"] = 3
    ui.add_molecule_feature_from_labels_layer("Mole-0", labels_layer=labels_layer)
    ui.add_spline_segments_from_labels_layer(0, labels_layer=labels_layer)


def test_half_tomos(ui: CylindraMainWidget, tmpdir):
    image_path = str(TEST_DIR / "14pf_MT.tif")
    ui.open_image(image_path + ";" + image_path, scale=1.052, tilt_range=(-60, 60))
    assert ui.tomogram.image_halves is not None
    img1, img2 = ui.tomogram.image_halves
    assert img1.shape == img2.shape
    assert img1.dtype == img2.dtype
    assert ui.tomogram.image.mean().compute() == pytest.approx(
        (img1.mean() + img2.mean()).compute(), rel=1e-5
    )

    ui.save_project(tmpdir)
    ui.load_project(tmpdir / "project.json", filter=None)
    assert ui.tomogram.image_halves is not None
    img1, img2 = ui.tomogram.image_halves
    assert img1.shape == img2.shape
    assert img1.dtype == img2.dtype
    assert ui.tomogram.image.mean().compute() == pytest.approx(
        (img1.mean() + img2.mean()).compute(), rel=1e-5
    )


def test_clustering(ui: CylindraMainWidget):
    ui.load_project(PROJECT_DIR_13PF, filter=None, read_image=False)
    ui.filter_molecules("Mole-1", predicate="col('nth') != 6")
    ui.cluster_molecules("Mole-1")
    assert ui.mole_layers["Mole-1"].molecules.features["cluster_labels"].n_unique() == 1
    ui.split_clusters("Mole-1", largest_only=False)

    ui.filter_molecules("Mole-0", predicate="(col('nth') != 3) & (col('pf-id') != 0)")
    ui.split_clusters("Mole-0", largest_only=True)


def test_assign_spline_id(ui: CylindraMainWidget):
    ui.open_image(
        path=TEST_DIR / "13pf_MT.tif", scale=1.052, tilt_range=(-60, 60), bin_size=2
    )
    # two parallel splines separated by 50 nm
    ui.register_path(coords=[[18.97, 30.0, 25.0], [18.97, 180.0, 25.0]])
    ui.register_path(coords=[[18.97, 30.0, 75.0], [18.97, 180.0, 75.0]])
    ui.set_radius(radius=10.0)
    ui.map_monomers_arbitrary(monomer_diameter=4.0)
    n0 = ui.mole_layers["Mole-0"].molecules.count()
    n1 = ui.mole_layers["Mole-1"].molecules.count()
    ui.concatenate_molecules(["Mole-0", "Mole-1"])
    # move molecules 2 nm outward so that they are on the cylinder surface
    ui.translate_molecules("Mole-concat", [2.0, 0.0, 0.0], internal=True)
    layer = ui.mole_layers["Mole-concat-Shift"]
    layer_names = layer.molecules.features["molecules-layer-name"].to_list()
    assert layer_names == ["Mole-0"] * n0 + ["Mole-1"] * n1

    def _spline_ids() -> np.ndarray:
        return layer.molecules.features[Mole.spline_id].to_numpy()

    ui.assign_spline_id(layer)
    assert_allclose(_spline_ids(), [0] * n0 + [1] * n1)

    # too far from the surface
    ui.assign_spline_id(layer, dist_range=(0, 1))
    assert_allclose(_spline_ids(), -1)
    # molecules are facing outward
    ui.assign_spline_id(layer, angle_range=(90, 180))
    assert_allclose(_spline_ids(), -1)
    # both splines cover all the molecules
    ui.assign_spline_id(layer, dist_range=(10, 60))
    assert_allclose(_spline_ids(), -2)


def test_utilities(ui: CylindraMainWidget):
    ui.load_project(PROJECT_DIR_13PF, filter=None, read_image=False)
    ui.AnalysisMenu.Utilities.check_handedness_by_cft(bin_size=1)
    ui.AnalysisMenu.Utilities.open_tomogram_plane_clipper()
