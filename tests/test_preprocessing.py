import json
from pathlib import Path

import mrcfile
import numpy as np
import pytest
from acryo.projection import TiltSeries
from magicclass import testing as mcls_testing
from magicclass.utils import thread_worker

from cylindra.components import CylTomogram
from cylindra.components.tomogram import _tilt_series as _ts
from cylindra.components.tomogram._preprocessed import preprocessors_of
from cylindra.preprocessing import _threshold_yen, erase_beads, find_beads
from cylindra.widgets import CylindraMainWidget

SCALE = 1.0
HEIGHT = 60.0
SIZE = (120, 130)  # the center of the coarse tomogram is not that of the images
DIAMETER = 10.0
# asymmetric along all the axes around the center of the tomogram
BEADS = np.array([[20.0, 30.0, 45.0], [38.0, 80.0, 90.0], [25.0, 95.0, 40.0]])


def _paint_beads(path: Path, tomo_hand: int) -> np.ndarray:
    """Overwrite the tilt images with those of the beads. Returns their positions."""
    ts = _ts.read_tilt_series(path)
    shape = _ts.default_tomogram_shape(ts, HEIGHT)
    center = _ts.default_tomogram_center(shape, SCALE)
    source = _ts.TiltSeriesSource(_ts.make_loader(ts, center, tomo_hand), shape)
    pos = source.project_points(BEADS)  # (N, T, 2)
    yy, xx = np.indices(SIZE)
    images = np.random.default_rng(0).normal(
        scale=0.5, size=(ts.ntilts,) + SIZE
    )  # light background
    for t in range(ts.ntilts):
        for y, x in pos[:, t]:
            dist2 = (yy - y) ** 2 + (xx - x) ** 2
            images[t] -= 4 * np.sqrt(np.clip((DIAMETER / 2) ** 2 - dist2, 0, None))
    with mrcfile.open(path.with_suffix(".mrc"), mode="r+") as f:
        f.set_data(images.astype(np.float32))
    return pos


@pytest.fixture
def ts_path(tmp_path: Path) -> Path:
    with mrcfile.new(tmp_path / "ts.mrc") as f:
        f.set_data(np.zeros((41,) + SIZE, dtype=np.float32))
    ts = TiltSeries(
        tilt_angles=np.linspace(-60, 60, 41),
        tilt_axis_angle=3.0,
        scale=SCALE,
        image_path="ts.mrc",
    )
    (tmp_path / "ts.json").write_text(ts.dump_json())
    return tmp_path / "ts.json"


def _open(path: Path, tomo_hand: int) -> CylTomogram:
    ref = _ts.prep_reference_tomogram(
        path, None, 2.0, tomo_hand, HEIGHT, save_coarse_tomogram=False
    )
    shape = _ts.default_tomogram_shape(_ts.read_tilt_series(path), HEIGHT)
    return CylTomogram.from_tilt_series(path, ref, tomo_hand=tomo_hand, shape=shape)


def _min_around(images, pos: np.ndarray) -> float:
    """Minimum value at the beads, whose density is about -20."""
    idx = np.rint(pos).astype(int)
    return min(
        float(images[t][tuple(idx[n, t])])
        for n in range(pos.shape[0])
        for t in range(pos.shape[1])
    )


@pytest.mark.parametrize("tomo_hand", [1, -1])
def test_find_and_erase_beads(ts_path: Path, tomo_hand: int):
    pos = _paint_beads(ts_path, tomo_hand)
    tomo = _open(ts_path, tomo_hand)
    found = find_beads(tomo, DIAMETER)
    assert len(found) == len(BEADS)
    found = found[np.argsort(found[:, 1])]
    np.testing.assert_allclose(found, BEADS[np.argsort(BEADS[:, 1])], atol=1.0)

    erased = erase_beads(tomo, found, diameter=14.0)
    save_path = ts_path.with_name("erased.json")
    _ts.save_tilt_series(erased, save_path)
    # the raw images are not changed, but the beads are erased by the preprocessor
    with mrcfile.open(ts_path.with_suffix(".mrc")) as f:
        raw = np.array(f.data)
    assert _min_around(raw, pos) < -15
    read = _ts.read_tilt_series(save_path)
    (eraser,) = preprocessors_of(read)
    out = [eraser(raw[t], t, SCALE) for t in range(read.ntilts)]
    assert min(im.min() for im in out) > -4

    # also in the coarse tomogram and the images for analysis
    tomo_erased = _open(save_path, tomo_hand)
    ratio = np.ptp(tomo_erased.tilt_series.reference) / np.ptp(
        tomo.tilt_series.reference
    )
    assert ratio < 0.3
    before = tomo.tilt_series.reconstruct(2)
    after = tomo_erased.tilt_series.reconstruct(2)
    assert np.ptp(after) / np.ptp(before) < 0.5

    # the beads are also erased if the tilt series of an opened tomogram is updated, in
    # which the preprocessed images are already cached
    tomo.update_tilt_series(read)
    np.testing.assert_allclose(tomo.tilt_series.reconstruct(2), after, atol=1e-4)
    # the processes are kept when the alignment is updated
    tomo.update_tilt_series(read.replace(tilt_angles=read.tilt_angles + 1))
    assert preprocessors_of(tomo.tilt_series.tilt_series) == (eraser,)
    assert tomo.tilt_series.loader.preprocessor.real_space_processes == (eraser,)
    tomo.tilt_series.release_cache()
    tomo_erased.tilt_series.release_cache()


def test_bead_threshold_of_large_image():
    # histogram of a tomogram of 140 M voxels, in which 0.04% of them are the beads
    centers = np.linspace(-0.8, 0.9, 256)
    background = np.exp(-((centers / 0.03) ** 2) / 2)
    beads = np.exp(-(((centers - 0.45) / 0.12) ** 2) / 2)
    counts = np.rint(
        1.4e8 * background / background.sum() + 6e4 * beads / beads.sum()
    ).astype(np.int64)
    counts[[0, -1]] = 1
    assert 0.1 < _threshold_yen(counts, centers) < 0.3


def test_preprocessors_json(ts_path: Path):
    _paint_beads(ts_path, 1)
    tomo = _open(ts_path, 1)
    path = ts_path.with_name("erased.json")
    _ts.save_tilt_series(erase_beads(tomo, BEADS[:1], 14.0), path)
    # beads can be erased again
    _ts.save_tilt_series(erase_beads(_open(path, 1), BEADS[1:], 12.0), path)
    data = json.loads(path.read_text())
    assert [p["task"] for p in data["preprocessors"]] == ["erase-gold"] * 2
    assert [p["diameter_erase"] for p in data["preprocessors"]] == [14.0, 12.0]
    assert [np.shape(p["coords"]) for p in data["preprocessors"]] == [
        (41, 1, 2),
        (41, 2, 2),
    ]
    ts = _ts.read_tilt_series(path)
    half = ts.select_tilts([3, 1])
    for p, p_half in zip(preprocessors_of(ts), preprocessors_of(half), strict=True):
        np.testing.assert_array_equal(p_half.positions[0], p.positions[3])
        np.testing.assert_array_equal(p_half.positions[1], p.positions[1])

    # must not be ignored silently
    data["preprocessors"][0]["task"] = "unknown"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Unknown task"):
        _ts.read_tilt_series(path)
    data["preprocessors"][0]["task"] = "erase-gold"
    data["preprocessors"][0]["coords"].pop()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="41 tilts"):
        _ts.read_tilt_series(path)
    with pytest.raises(ValueError, match="No beads"):
        erase_beads(tomo, np.zeros((0, 3)))
    with pytest.raises(ValueError, match="not opened from a tilt series"):
        find_beads(CylTomogram.dummy())


def test_erase_beads_gui(ui: CylindraMainWidget, ts_path: Path, tmp_path: Path):
    _paint_beads(ts_path, -1)
    ui.open_tilt_series(
        ts_path, scale=SCALE, tomo_hand=-1, tomo_height=HEIGHT, bin_size=[2]
    )
    src_old = ui.tomogram.tilt_series
    ui.find_beads(diameter=DIAMETER)
    assert ui.mole_layers["Beads"].molecules.count() == len(BEADS)
    with pytest.raises(ValueError):
        ui.erase_beads(ui.mole_layers["Beads"], tmp_path / "erased.mrc")
    path = tmp_path / "erased.json"
    # needs confirmation only if anything other than the beads will be discarded
    tester = mcls_testing.FunctionGuiTester(ui.erase_beads)
    ui.register_path([[30, 30, 60], [30, 90, 60]])
    with thread_worker.blocking_mode():
        tester.call(ui.mole_layers["Beads"], path, diameter_erase=14.0)
    assert tester.confirm_count == 1
    src = ui.tomogram.tilt_series
    assert src is not src_old
    assert ui.tomogram.source == path
    assert len(ui.mole_layers) == 0
    assert src.shape == src_old.shape
    assert src.reference.shape == src_old.reference.shape
    assert src.loader.tomo_hand == -1
    assert src.binsizes == src_old.binsizes
    np.testing.assert_allclose(src.tomogram_center, src_old.tomogram_center)
    assert np.ptp(src.reference) / np.ptp(src_old.reference) < 0.3
    # only the new file is needed to reproduce the analysis
    assert str(ui.macro[-1]).startswith("ui.open_tilt_series(")
    assert "erased.json" in str(ui.macro[-1])
    assert not ui._need_save

    ui.save_project(tmp_path / "project")
    script = (tmp_path / "project" / "script.py").read_text()
    assert "ui.open_tilt_series(" in script and "ui.erase_beads(" not in script
    assert not (tmp_path / "project" / "tilt_series.json").exists()
    ui.load_project(tmp_path / "project", filter=None)
    assert len(preprocessors_of(ui.tomogram.tilt_series.tilt_series)) == 1

    # the beads are still erased after the alignment is updated and saved
    ts = ui.tomogram.tilt_series.tilt_series
    ui.tomogram.update_tilt_series(ts.replace(tilt_angles=ts.tilt_angles + 0.1))
    assert (
        np.ptp(ui.tomogram.tilt_series.reconstruct_reference())
        / np.ptp(src_old.reference)
        < 0.3
    )
    ui.save_project(tmp_path / "project")
    ui.load_project(tmp_path / "project", filter=None)
    assert (tmp_path / "project" / "tilt_series.json").exists()
    assert len(preprocessors_of(ui.tomogram.tilt_series.tilt_series)) == 1
