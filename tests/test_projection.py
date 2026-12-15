import numpy as np
import pytest
from acryo import Molecules
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.transform import Rotation

from cylindra._cylindra_ext import extract_central_slices
from cylindra._projection import project_molecules

SIGMA = 1.2  # pixel


def _gaussian(coords, centers):
    """(N, size) array of 1D Gaussians"""
    return np.exp(-((coords - centers[:, np.newaxis]) ** 2) / 2 / SIGMA**2)


def _make_atoms() -> np.ndarray:
    rng = np.random.default_rng(1)
    # anisotropic and chiral
    return rng.uniform(-1, 1, size=(20, 3)) * np.array([6.5, 5.0, 3.5])


def _make_template(atoms: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    z, y, x = (
        _gaussian(np.arange(s) - (s - 1) / 2, atoms[:, i]) for i, s in enumerate(shape)
    )
    return np.einsum("ai,aj,ak->ijk", z, y, x).astype(np.float32)


def _make_molecules(scale: float) -> Molecules:
    # some of them are on the edges or the outside of the tomogram
    pos = [
        [20, 25, 22],
        [14.3, 30.6, 10.9],
        [33.8, 2.2, 40.5],
        [-5, 48, -3],
        [20, 90, 22],
    ]
    rotvec = [[0, 0, 0], [0.3, -1.2, 0.8], [2.0, 0.1, -0.4], [0, 1.5, 1.5], [0, 0, 0]]
    return Molecules(np.array(pos) * scale, Rotation.from_rotvec(rotvec))


def _analytical_tilt_series(mole: Molecules, atoms, degrees, shape, scale):
    center = (np.array(shape) - 1) / 2
    pos = np.concatenate(
        [
            p / scale + rot.apply(atoms) - center
            for p, rot in zip(mole.pos, mole.rotator, strict=True)
        ]
    )
    out = []
    for rad in np.deg2rad(degrees):
        x = pos[:, 0] * np.sin(rad) + pos[:, 2] * np.cos(rad)
        ey = _gaussian(np.arange(shape[1]) - center[1], pos[:, 1])
        ex = _gaussian(np.arange(shape[2]) - center[2], x)
        out.append(ey.T @ ex)
    return np.stack(out) * np.sqrt(2 * np.pi) * SIGMA


@pytest.mark.parametrize("template_shape", [(24, 24, 24), (25, 25, 25), (26, 23, 20)])
@pytest.mark.parametrize("shape", [(40, 50, 46), (41, 51, 45)])
def test_project_molecules(template_shape, shape):
    scale = 0.5
    atoms = _make_atoms()
    template = _make_template(atoms, template_shape)
    mole = _make_molecules(scale)
    degrees = [-90.0, -37.0, 0.0, 60.0]
    ts = project_molecules([(mole, template)], degrees, shape, scale)
    ans = _analytical_tilt_series(mole, atoms, degrees, shape, scale)
    assert ts.shape == (4, *shape[1:])
    assert ts.dtype == np.float32
    assert_allclose(ts, ans, atol=ans.max() * 2e-3)


def test_project_molecules_components():
    shape = (40, 50, 46)
    mole = _make_molecules(0.5)
    template = _make_template(_make_atoms(), (24, 24, 24))
    ts = project_molecules([(mole, template)], [0, 30], shape, 0.5)
    # exactly reproducible
    assert_array_equal(project_molecules([(mole, template)], [0, 30], shape, 0.5), ts)
    components = [
        (mole.subset([0, 2, 4]), template),
        (mole.subset([1, 3]), template),
        (mole.subset([]), template),
    ]
    ts_sum = project_molecules(components, [0, 30], shape, 0.5)
    assert_allclose(ts_sum, ts, atol=ts.max() * 1e-5)


def test_extract_central_slices_errors():
    n = 8
    dft = np.zeros((n + 5, n + 5, n // 2 + 5), dtype=np.complex64)
    mat = np.eye(3, dtype=np.float32)[np.newaxis]
    origin = np.zeros((1, 2))
    assert extract_central_slices(dft, mat, origin).shape == (1, n, n // 2 + 1)
    # out of the DFT
    assert_array_equal(extract_central_slices(dft + 1, mat * 100, origin)[0, 1:], 0)
    with pytest.raises(ValueError):
        extract_central_slices(dft[:-1, :-1], mat, origin)
    with pytest.raises(ValueError):
        extract_central_slices(dft[:, :, :-1], mat, origin)
    with pytest.raises(ValueError):
        extract_central_slices(dft, mat[:, :2], origin)
    with pytest.raises(ValueError):
        extract_central_slices(dft, mat, np.zeros((2, 2)))
