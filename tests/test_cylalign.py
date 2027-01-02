import numpy as np
import pytest
from acryo import Molecules, SubtomogramLoader
from acryo.alignment import NCCAlignment, PCCAlignment, ZNCCAlignment
from numpy.testing import assert_allclose
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation

from cylindra.cylalign import (
    SurfaceAligner,
    SurfaceShift,
    fsc_of_halves,
)
from cylindra.widget_utils import FscResult

RADIUS = 11.0


@pytest.fixture(scope="module")
def loader():
    # smooth random image, so that there is only one solution
    rng = np.random.default_rng(0)
    img = ndi.gaussian_filter(rng.normal(size=(72, 72, 72)), 2.0).astype(np.float32)
    rot = Rotation.from_rotvec([[0.4, -0.9, 0.7]])
    return SubtomogramLoader(img, Molecules([[36.0, 35.0, 37.0]], rot), order=3)


@pytest.mark.parametrize("model", [ZNCCAlignment, NCCAlignment, PCCAlignment])
@pytest.mark.parametrize(
    "radial, axial, angle",
    [(0.0, 1.5, 12.0), (0.0, -2.0, -9.0), (1.0, 1.0, 10.0)],
)
def test_surface_aligner(loader, model, radial: float, axial: float, angle: float):
    true = SurfaceShift(RADIUS, radial, axial, np.deg2rad(angle))
    mole_true = true.transform_molecules(loader.molecules)
    template = loader.replace(molecules=mole_true).average((15, 15, 15))
    aligner = SurfaceAligner(
        template, 1.0, RADIUS, max_shifts=(0.0 if radial == 0 else 2.0, 3.0, 3.0)
    )
    avg = loader.average(aligner.average_shape)
    result = aligner.fit(avg, model)
    if radial == 0:
        assert result.radial == 0
    # phase is less accurate as the template is cut at the edges of the image
    atol = 0.5 if model is PCCAlignment else 0.25
    assert_allclose(result.radial, radial, atol=atol)
    assert_allclose(result.axial, axial, atol=atol)
    assert_allclose(RADIUS * (result.angle - true.angle), 0, atol=atol)
    # the average image must be transformed in the same way as the molecules
    img_trans = true.transform_image(avg, 1.0, template.shape)
    assert np.corrcoef(img_trans.ravel(), template.ravel())[0, 1] > 0.99


def test_surface_shift_keeps_axis():
    mole = Molecules([[10.0, 20.0, 30.0]], Rotation.from_rotvec([[0.4, -0.9, 0.7]]))
    out = SurfaceShift(RADIUS, 0.0, 1.2, 0.3).transform_molecules(mole)
    axis = mole.pos - RADIUS * mole.z
    assert_allclose(out.pos - RADIUS * out.z, axis + 1.2 * mole.y, atol=1e-4)
    assert_allclose(out.y, mole.y, atol=1e-6)


def test_fsc_weight():
    rng = np.random.default_rng(1)
    signal = ndi.gaussian_filter(rng.normal(size=(21, 25, 25)), 2.5) * 20
    halves = signal + rng.normal(size=(2, *signal.shape))
    fsc = fsc_of_halves(halves, 1.0)
    assert fsc.mean[1] > 0.8
    assert abs(fsc.mean[-1]) < 0.2
    aligner = SurfaceAligner(
        signal[3:-3, 5:-5, 5:-5].astype(np.float32), 1.0, RADIUS, (0.0, 2.0, 2.0)
    )
    avg = halves.mean(axis=0).astype(np.float32)
    zero = FscResult(fsc.freq, np.zeros_like(fsc.mean), fsc.std, 1.0)
    for _fsc in [None, fsc, zero]:
        result = aligner.fit(avg, ZNCCAlignment, fsc=_fsc)
        assert_allclose(result.shift, 0, atol=0.4)
    assert fsc_of_halves([halves[0], halves[1] * np.nan], 1.0) is None
