"""Tests for the measurement of the B-factor increment from the layer line."""

from pathlib import Path

import impy as ip
import mrcfile
import numpy as np
import polars as pl
import pytest
from acryo import pipe
from acryo.ctf import CTFModel, TiltSeriesCTF
from numpy.testing import assert_allclose

from cylindra._projection import project_molecules, tilt_bfactors
from cylindra.components import CylSpline, CylTomogram
from cylindra.const import PropertyNames as H
from cylindra.simulate import projected_tilt_series
from cylindra.widgets import CylindraMainWidget

from ._const import TEST_DIR

SCALE = 0.8
SHAPE = (50, 270, 160)
DEGREES = np.linspace(-60, 60, 25)
DEFOCUS = -3.0


def _splines() -> list[CylSpline]:
    """Two microtubules in different directions from the tilt axis."""
    center = (np.array(SHAPE) - 1) / 2 * SCALE
    out = list[CylSpline]()
    for shift, degree in [(-30, 5), (22, 25)]:
        rad = np.deg2rad(degree)
        vec = np.array([0.0, np.cos(rad), np.sin(rad)]) * 85
        middle = center + np.array([0.0, 0.0, shift])
        spl = CylSpline.line(middle - vec, middle + vec)
        spl.radius = 11.8
        spl.props.update_glob([pl.Series(H.pitch, [4.1])])
        out.append(spl)
    return out


@pytest.fixture(scope="module")
def signals() -> dict[float, np.ndarray]:
    """Noise-free tilt images of B-factor increments."""
    template = pipe.from_file(TEST_DIR / "beta-tubulin.mrc").provide(SCALE)
    components = []
    for spl in _splines():
        model = spl.copy(copy_props=False).cylinder_model(
            offsets=(0.0, 0.0), spacing=4.1, twist=0.05, start=3, npf=13, radius=11.8
        )
        components.append((model.to_molecules(spl), template))
    ctf = CTFModel.from_kv(300, 2.7, defocus=DEFOCUS, amplitude=0.07)
    out = {}
    for inc in [0.0, 80.0]:
        # tilt angles of the tilt series are inverted
        bfactors = tilt_bfactors(-DEGREES, 5.0, inc)
        image = project_molecules(components, DEGREES, SHAPE, SCALE, ctf, bfactors)
        out[inc] = image / image.std(axis=(1, 2)).max()
    return out


def _tomogram(
    image: np.ndarray, path: Path, noise: float, ctf: bool = True, seed: int = 0
) -> CylTomogram:
    rng = np.random.default_rng(seed)
    image = image + rng.normal(scale=noise, size=image.shape)
    mrcfile.write(path, image.astype(np.float32), overwrite=True)
    params = TiltSeriesCTF([DEFOCUS] * len(DEGREES), voltage=300) if ctf else None
    ts = projected_tilt_series(DEGREES, SCALE, image.shape[1:], ctf=params)
    reference = ip.zeros(tuple(s // 4 for s in SHAPE), dtype=np.float32, axes="zyx")
    reference = reference.set_scale(zyx=SCALE * 4, unit="nm")
    return CylTomogram.from_tilt_series(
        ts.replace(image_path=path, image_indices=np.arange(len(DEGREES))),
        reference,
        tomo_hand=-1,
        shape=SHAPE,
    )


@pytest.mark.parametrize("increment", [0.0, 80.0])
@pytest.mark.parametrize("ctf", [True, False])
def test_measure_bfactor_increment(
    signals: dict[float, np.ndarray], tmp_path: Path, increment: float, ctf: bool
):
    # the defocus is the same in all the images, so that the CTF is not necessary
    tomo = _tomogram(signals[increment], tmp_path / "ts.mrc", noise=2.0, ctf=ctf)
    tomo.splines.extend(_splines())
    result = tomo.measure_bfactor_increment()
    assert result.has_ctf is ctf
    assert result.significance > 8
    assert 0 < result.bfactor_increment_error < 15
    assert result.bfactor_increment == pytest.approx(increment, abs=20)
    assert_allclose(result.pitch, 4.1)
    assert result.bfactor_increment_per_spline.shape == (2,)
    assert_allclose(result.bfactor_increment_per_spline, increment, atol=35)
    # splines used together are more accurate than each of them
    assert np.all(
        result.bfactor_increment_error < result.bfactor_increment_per_spline_error
    )
    # the power decays in the order of the acquisition
    assert_allclose(np.sort(result.rank), np.linspace(0, 1, 25))
    assert result.power.shape == result.tilt_angles.shape == (25,)
    assert result.power_fit[np.argmin(result.rank)] == 1.0
    residual = (result.power - result.power_fit) / result.power_error
    assert np.sqrt(np.mean(residual**2)) < 2.0


def test_options(signals: dict[float, np.ndarray], tmp_path: Path):
    tomo = _tomogram(signals[80.0], tmp_path / "ts.mrc", noise=2.0)
    tomo.splines.extend(_splines())
    both = tomo.measure_bfactor_increment()
    first = tomo.measure_bfactor_increment(0)
    assert first.bfactor_increment_per_spline.shape == (1,)
    assert first.bfactor_increment == both.bfactor_increment_per_spline[0]
    short = tomo.measure_bfactor_increment([0, 1], segment_length=60)
    assert short.bfactor_increment == pytest.approx(80, abs=25)
    narrow = tomo.measure_bfactor_increment(margin=2, soft_edge=6)
    assert narrow.bfactor_increment != both.bfactor_increment
    assert narrow.bfactor_increment == pytest.approx(80, abs=25)

    # the layer line is at the pitch, not the spacing
    tomo.splines[1].props.update_glob(
        [pl.Series(H.pitch, [4.09]), pl.Series(H.spacing, [4.3])]
    )
    result = tomo.measure_bfactor_increment(1)
    assert_allclose(result.pitch, [4.09])
    assert result.bfactor_increment == pytest.approx(80, abs=35)


def test_part_of_spline_out_of_image(signals: dict[float, np.ndarray], tmp_path: Path):
    image = signals[80.0].copy()
    tomo = _tomogram(image, tmp_path / "ts.mrc", noise=2.0)
    spl = _splines()[0]
    vec = spl.map(1.0) - spl.map(0.0)
    longer = CylSpline.line(spl.map(0.0) - vec * 0.7, spl.map(1.0))
    longer.radius = 11.8
    longer.props.update_glob([pl.Series(H.pitch, [4.1])])
    tomo.splines.append(longer)
    result = tomo.measure_bfactor_increment()
    assert result.bfactor_increment == pytest.approx(80, abs=35)


def test_errors(signals: dict[float, np.ndarray], tmp_path: Path):
    tomo = _tomogram(signals[80.0] * 0, tmp_path / "ts.mrc", noise=1.0)
    with pytest.raises(ValueError, match="No spline"):
        tomo.measure_bfactor_increment()
    tomo.splines.extend(_splines())
    with pytest.raises(ValueError, match="not detected"):
        tomo.measure_bfactor_increment()
    # no error if the threshold is low enough
    result = tomo.measure_bfactor_increment(min_significance=0)
    assert 0 < result.significance < 8
    with pytest.raises(ValueError, match="too short"):
        tomo.measure_bfactor_increment(segment_length=20)
    with pytest.raises(ValueError, match="soft_edge"):
        tomo.measure_bfactor_increment(soft_edge=0)
    with pytest.raises(ValueError, match="margin"):
        tomo.measure_bfactor_increment(margin=-1)

    spl = tomo.splines[0].translate([0, 1000, 0])
    spl.radius = 11.8
    spl.props.update_glob([pl.Series(H.pitch, [4.1])])
    tomo.splines.append(spl)
    with pytest.raises(ValueError, match="not in the tilt images"):
        tomo.measure_bfactor_increment(2)

    # the radius and the pitch are necessary
    tomo.splines.append(tomo.splines[0].copy(copy_props=False))
    with pytest.raises(ValueError, match="radius"):
        tomo.measure_bfactor_increment(3)
    tomo.splines[3].radius = 11.8
    with pytest.raises(KeyError, match="pitch"):
        tomo.measure_bfactor_increment(3)

    # not opened from a tilt series
    img = ip.zeros((10, 10, 10), dtype=np.float32, axes="zyx")
    tomo = CylTomogram.from_image(img, scale=1.0)
    with pytest.raises(ValueError, match="tilt series"):
        tomo.measure_bfactor_increment()


def test_measure_bfactor_increment_in_gui(
    ui: CylindraMainWidget, signals: dict[float, np.ndarray], tmp_path: Path
):
    _tomogram(signals[80.0], tmp_path / "ts.mrc", noise=2.0)
    ts = projected_tilt_series(
        DEGREES, SCALE, SHAPE[1:], TiltSeriesCTF([DEFOCUS] * len(DEGREES), voltage=300)
    )
    ts = ts.replace(image_path=tmp_path / "ts.mrc", image_indices=np.arange(25))
    (tmp_path / "ts.json").write_text(ts.dump_json())
    ui.open_tilt_series(
        tmp_path / "ts.json",
        tomo_hand=-1,
        tomo_height=SHAPE[0] * SCALE,
        bin_size=[1],
        filter=None,
    )
    for spl in _splines():
        ui.register_path(spl.map(np.linspace(0, 1, 4)))
    for spl in ui.splines:
        spl.radius = 11.8
        spl.props.update_glob([pl.Series(H.pitch, [4.1])])
    ui.measure_bfactor_increment(splines=[0], update_now=False)
    ui.measure_bfactor_increment(
        splines="all", segment_length=80, min_significance=6, update_now=False
    )
    ui.measure_bfactor_increment(splines=[1], margin=4, soft_edge=10, update_now=False)
    assert str(ui.macro[-1]).startswith("ui.measure_bfactor_increment(")
    src = ui.tomogram.tilt_series
    assert src.bfactor_increment == 0.0
    ui.measure_bfactor_increment(splines=[0])
    assert src.bfactor_increment > 0.0
    ui.tomogram.tilt_series.release_cache()
