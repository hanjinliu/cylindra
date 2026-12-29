"""Tests for the low-level simulation functions."""

from pathlib import Path

import impy as ip
import mrcfile
import numpy as np
import pytest
from acryo import Molecules
from numpy.testing import assert_allclose, assert_array_equal

from cylindra._projection import tilt_ranks
from cylindra.components import CylTomogram
from cylindra.simulate import CTFInput, simulate_tilt_series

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


def test_acquisition_order(molecule: Molecules, template: Path):
    """The B-factor increases in the order used to analyze the tilt series."""
    sim = simulate_tilt_series(
        [(molecule, template)], DEGREES, SHAPE, SCALE, bfactor_increment=60.0
    )
    intensity = np.asarray(sim.images).max(axis=(1, 2))
    ranks = tilt_ranks(sim.tilt_series.tilt_angles)
    assert_array_equal(np.argsort(-intensity), np.argsort(ranks))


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
