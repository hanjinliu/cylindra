"""Tests for the low-level simulation functions."""

from pathlib import Path

import impy as ip
import mrcfile
import numpy as np
import pytest
from acryo import Molecules
from numpy.testing import assert_allclose, assert_array_equal

from cylindra.components import CylTomogram
from cylindra.components.tomogram._tilt_series import read_tilt_series
from cylindra.simulate import (
    AcquisitionScheme,
    CTFInput,
    dose_symmetric_order,
    simulate_tilt_series,
)

SCALE = 0.5
SHAPE = (40, 48, 44)
DEGREES = np.linspace(-60.0, 60.0, 13)


@pytest.fixture
def template(tmp_path: Path) -> Path:
    """A spherical template, whose projections do not depend on the direction."""
    dist2 = sum(x**2 for x in np.indices((21, 21, 21)) - 10)
    path = tmp_path / "template.mrc"
    with mrcfile.new(path) as mrc:
        mrc.set_data(np.exp(-dist2 / 8).astype(np.float32))
        mrc.voxel_size = SCALE * 10
    return path


@pytest.fixture
def molecule() -> Molecules:
    """A molecule at the center of the tomogram."""
    return Molecules((np.array([SHAPE]) - 1) / 2 * SCALE)


@pytest.mark.parametrize(
    "degrees, order",
    [
        ([-6, -3, 0, 3, 6], [3, 2, 0, 1, 4]),
        ([6, 3, 0, -3, -6], [4, 1, 0, 2, 3]),
        ([-12, -9, -6, -3, 0, 3, 6, 9, 12], [7, 6, 3, 2, 0, 1, 4, 5, 8]),
        ([-5, -3, -1, 1, 3, 5], [3, 2, 0, 1, 4, 5]),
        ([-3.1, 0.2, 2.9, 6.1, 9.0, 12.1], [2, 0, 1, 3, 4, 5]),
        ([10, 20, 30], [0, 1, 2]),
        ([0], [0]),
    ],
)
def test_dose_symmetric_order(degrees, order):
    assert_array_equal(dose_symmetric_order(degrees), order)


def test_acquisition_scheme(molecule: Molecules, template: Path, tmp_path: Path):
    """The signal decays in the order of the acquisition."""
    args = [(molecule, template)], DEGREES, SHAPE, SCALE
    scheme = AcquisitionScheme.from_dict({"dose_per_tilt": 3.0})
    sim = simulate_tilt_series(*args, acquisition_scheme=scheme)
    order = dose_symmetric_order(DEGREES)
    intensity = np.asarray(sim.images).max(axis=(1, 2))
    assert_array_equal(np.argsort(-intensity), np.argsort(order))
    assert_allclose(sim.tilt_series.cumulative_dose, order * 3.0)
    # the dose is saved, so that it is used in the analysis
    path = sim.save(tmp_path / "image.mrc", sim.images)
    assert_allclose(read_tilt_series(path).cumulative_dose, order * 3.0)

    # no damage by default
    sim = simulate_tilt_series(*args)
    assert_allclose(np.asarray(sim.images).max(axis=(1, 2)), intensity[6], rtol=1e-3)
    assert sim.tilt_series.cumulative_dose is None
    assert AcquisitionScheme.from_dict(None) == AcquisitionScheme(0.0)
    with pytest.raises(ValueError, match="Unknown keys"):
        AcquisitionScheme.from_dict({"dose": 3.0})
    with pytest.raises(ValueError, match="non-negative"):
        simulate_tilt_series(*args, acquisition_scheme=AcquisitionScheme(-1.0))


def test_noise_and_save(molecule: Molecules, template: Path, tmp_path: Path):
    ctf = {"kv": 300, "spherical_aberration": 2.7, "defocus": -3.0, "correct": "none"}
    sim = simulate_tilt_series(
        [(molecule, template)], DEGREES, SHAPE, SCALE, ctf=CTFInput.from_dict(ctf)
    )
    assert sim.scale == pytest.approx(SCALE)
    assert_array_equal(sim.with_noise(0.0), sim.images)
    images = sim.with_noise(4.0, rng=0)
    assert images.dtype == np.float32
    sd = 4.0 * sim.template_2d_intensity * (0.1 / SCALE) ** 2
    assert np.std(np.asarray(images - sim.images)) == pytest.approx(sd, rel=0.05)
    assert_array_equal(images, sim.with_noise(4.0, rng=0))
    assert np.any(images != sim.with_noise(4.0, rng=1))

    path = sim.save(tmp_path / "image.mrc", images, light_background=True)
    assert path == tmp_path / "image.json"
    assert_array_equal(
        np.asarray(ip.imread(tmp_path / "image.mrc")), -np.asarray(images)
    )
    # saving the images without noise does not affect the noise added later
    sim.save(tmp_path / "noise-free.mrc", sim.with_noise(0.0))
    assert_array_equal(sim.with_noise(4.0, rng=0), images)
    reference = ip.zeros([s // 4 for s in SHAPE], dtype=np.float32, axes="zyx")
    reference.set_scale(zyx=SCALE * 4, unit="nm")
    tomo = CylTomogram.from_tilt_series(path, reference, shape=SHAPE)
    ts = tomo.tilt_series.tilt_series
    assert_allclose(ts.tilt_angles, -DEGREES)
    assert_allclose(ts.ctf.defocus_u, -3.0)
    assert_allclose(tomo.tilt_series.tomogram_center, molecule.pos[0])


def test_no_molecule(template: Path):
    with pytest.raises(ValueError, match="No molecule"):
        simulate_tilt_series([(Molecules.empty(), template)], DEGREES, SHAPE, SCALE)
