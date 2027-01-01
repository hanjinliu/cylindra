from math import erf

import impy as ip
import numpy as np
import pytest
from acryo import Molecules
from acryo.projection import TiltSeries
from numpy.testing import assert_allclose, assert_array_equal
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from cylindra._cylindra_ext import extract_central_slices
from cylindra._projection import (
    mean_projection_max,
    project_molecules,
    projection_samples,
)
from cylindra._signal_decay import SignalDecay, damage_exponent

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


def _ctf_model(defocus: float):
    from acryo.ctf import CTFModel

    return CTFModel.from_kv(300, spherical_aberration=2.7, defocus=defocus, bfactor=1.0)


def test_project_molecules_ctf():
    """The CTF is applied to each molecule with the defocus at its depth."""
    scale = 0.5
    shape = (40, 160, 900)
    center = (np.array(shape) - 1) / 2 * scale
    pos = np.array([[0.0, 3.2, 0.0], [12.0, -4.0, 150.0], [-60.0, 0.0, -151.3]])
    mole = Molecules(pos + center, Rotation.random(3, random_state=0))
    template = _make_template(_make_atoms(), (24, 24, 24))
    degrees = np.array([-60.0, 0.0, 45.0])
    args = (degrees, shape, scale)
    ts = project_molecules([(mole, template)], *args, ctf=_ctf_model(-3.0))

    # the same as applying the CTF to the images of each molecule
    ans = np.zeros_like(ts)
    rad = np.deg2rad(degrees)
    for i in range(3):
        ts_i = project_molecules([(mole.subset([i]), template)], *args)
        # larger underfocus at larger z in the frame of the tilt images
        depths = pos[i, 0] * np.cos(rad) - pos[i, 2] * np.sin(rad)
        for t, depth in enumerate(depths):
            ans[t] += _ctf_model(-3.0 - depth / 1000).apply_ctf(ts_i[t], scale)
    atol = np.abs(ans).max() * 0.002
    assert_allclose(ts, ans, atol=atol)
    # different from applying the same CTF to the whole images
    ts0 = project_molecules([(mole, template)], *args)
    uniform = _ctf_model(-3.0).apply_ctf(ts0, scale)
    assert np.abs(uniform - ans).max() > atol * 10


def test_damage_exponent():
    # Ne = 0.245 * k**-1.665 + 2.81, where k is in 1/A
    freq = np.array([0.0, 0.25, 1.0, 1 / 0.3])
    critical = 0.245 * (freq[1:] / 10) ** -1.665 + 2.81
    out = damage_exponent(freq, 30.0)
    assert_allclose(out, [0.0, *(30.0 / 2 / critical)])
    assert_allclose(damage_exponent(freq) * 30.0, out)
    assert damage_exponent(freq.astype(np.float32), 30.0).dtype == np.float32


def test_signal_decay():
    decay = SignalDecay((60.0, 0.0, 30.0), bfactor=5.0)
    freq = np.linspace(0, 1, 11)
    expected = [
        np.exp(-5.0 * freq**2 / 4 - damage_exponent(freq, dose)) for dose in decay.doses
    ]
    for i in range(3):
        assert_allclose(decay(freq, i), expected[i])
    assert_allclose(decay.mean_square(freq), np.mean(np.square(expected), axis=0))
    assert decay.select_tilts([2, 0]) == SignalDecay((30.0, 60.0), bfactor=5.0)
    assert [decay.has_decay(i) for i in range(3)] == [True] * 3
    decay = SignalDecay(decay.doses)
    assert [decay.has_decay(i) for i in range(3)] == [True, False, True]
    assert SignalDecay((0.0,)).blur_size() == 0
    with pytest.raises(ValueError, match="non-negative"):
        SignalDecay((0.0, 1.0), bfactor=-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        SignalDecay((0.0, -1.0))


def test_signal_decay_from_tilt_series():
    ts = TiltSeries(tilt_angles=np.array([-3.0, 0.0, 3.0]), tilt_axis_angle=0.0)
    # no damage if the dose is unknown
    assert SignalDecay.from_tilt_series(ts) == SignalDecay((0.0, 0.0, 0.0))
    ts = ts.replace(cumulative_dose=np.array([6.0, 0.0, 3.0]))
    assert SignalDecay.from_tilt_series(ts, 2.0) == SignalDecay((6.0, 0.0, 3.0), 2.0)


@pytest.mark.parametrize("defocus", [None, -3.0])
def test_project_molecules_decay(defocus):
    scale = 0.5
    shape = (40, 120, 130)
    center = (np.array(shape) - 1) / 2 * scale
    pos = np.array([[0.0, 3.2, 0.0], [6.0, -4.0, 9.0]])
    mole = Molecules(pos + center, Rotation.random(2, random_state=0))
    template = _make_template(_make_atoms(), (24, 24, 24))
    degrees = np.array([-60.0, 0.0, 45.0])
    ctf = None if defocus is None else _ctf_model(defocus)
    args = ([(mole, template)], degrees, shape, scale)
    ts0 = project_molecules(*args, ctf=ctf)
    # the same as filtering the whole images
    atol = np.abs(ts0).max() * 0.002
    freq = np.hypot(
        np.fft.fftfreq(shape[1], scale)[:, np.newaxis], np.fft.rfftfreq(shape[2], scale)
    )
    for decay in [
        SignalDecay((0.0, 0.0, 0.0), bfactor=60.0),
        SignalDecay((120.0, 0.0, 40.0)),
        SignalDecay((60.0, 0.0, 20.0), bfactor=10.0),
    ]:
        ts = project_molecules(*args, ctf=ctf, decay=decay)
        for t in range(3):
            ft = np.fft.rfft2(ts0[t]) * decay(freq, t)
            assert_allclose(ts[t], np.fft.irfft2(ft, s=shape[1:]), atol=atol)
        assert np.abs(ts - ts0).max() > atol * 50
    # the B-factor is Gaussian blurring
    ts = project_molecules(*args, ctf=ctf, decay=SignalDecay((0.0,) * 3, bfactor=60.0))
    sigma = np.sqrt(60.0 / 8) / np.pi / scale
    for t in range(3):
        assert_allclose(ts[t], gaussian_filter(ts0[t], sigma), atol=atol * 5)
    no_decay = SignalDecay((0.0, 0.0, 0.0))
    assert_array_equal(project_molecules(*args, ctf=ctf, decay=no_decay), ts0)


def test_ctf_handedness():
    """The CTF is corrected with the same handedness as the simulation."""
    from cylindra.simulate import CTFInput

    scale = 0.5
    shape = (40, 160, 1500)
    center = (np.array(shape) - 1) / 2 * scale
    # projected around the centers of the patches of the CTF correction at 60 degrees
    pos = np.array([[0.0, 0.0, -480.0], [0.0, 0.0, 480.0]])
    mole = Molecules(pos + center)
    template = _make_template(_make_atoms(), (24, 24, 24))
    degrees = np.array([-60.0, 60.0])
    ctf = {"kv": 300, "spherical_aberration": 2.7, "defocus": -3.0}
    none, flip = (
        CTFInput.from_dict(ctf | {"correct": c}) for c in ("none", "phaseflip")
    )
    args = ([(mole, template)], degrees, shape, scale)

    def _to_image(ts):
        return ip.asarray(ts, axes="tyx").set_scale(yx=scale, unit="nm")

    ts = _to_image(project_molecules(*args, ctf=flip.ctf_model) + 0.5)
    assert none.recover(ts, degrees) is ts
    out = np.asarray(flip.recover(ts, degrees))
    assert out.shape == ts.shape
    assert_allclose(out.mean(axis=(1, 2)), np.asarray(ts).mean(axis=(1, 2)), rtol=1e-4)

    # ideally, the projections are filtered by the absolute value of the CTF
    ts0 = project_molecules(*args)
    ideal = np.zeros_like(ts0)
    freq = np.hypot(
        np.fft.fftfreq(160, scale)[:, np.newaxis], np.fft.rfftfreq(1500, scale)
    )
    half = np.arange(1500) >= 750
    for t, deg in enumerate(degrees):
        for x, mask in zip(pos[:, 2], (~half, half), strict=True):
            depth = -x * np.sin(np.deg2rad(deg))
            transfer = np.abs(_ctf_model(-3.0 - depth / 1000).simulate(freq))
            ft = np.fft.rfft2(ts0[t] * mask) * transfer
            ideal[t] += np.fft.irfft2(ft, s=ts0.shape[1:])

    def _error(images, degrees):
        out = np.asarray(flip.recover(images, degrees))
        return np.std(out - ideal)

    error = _error(ts, degrees)
    assert error < ideal.std() * 0.1
    # inverted tilt angles are equivalent to the opposite handedness
    assert error < _error(ts, -degrees) * 0.5
    uniform = flip.ctf_model.phase_flip(np.asarray(ts), scale)
    assert error < np.std(uniform - ideal) * 0.5


def test_projection_samples():
    n = 1000
    matrices, shifts = projection_samples(n)
    assert matrices.shape == (n, 3, 3)
    assert shifts.shape == (n, 2)
    assert_allclose(np.linalg.det(matrices), 1.0)
    assert_allclose(
        matrices.transpose(0, 2, 1) @ matrices,
        np.tile(np.eye(3), (n, 1, 1)),
        atol=1e-12,
    )
    # uniform projection directions: E[d] = 0, E[d d^T] = I / 3
    directions = matrices[:, :, 0]
    assert_allclose(directions.mean(axis=0), 0.0, atol=1e-3)
    assert_allclose(directions.T @ directions / n, np.eye(3) / 3, atol=2e-3)
    # uniform rotations: E[R] = 0
    assert_allclose(matrices.mean(axis=0), 0.0, atol=1e-2)
    # uniform shifts in a pixel
    assert np.all((-0.5 <= shifts) & (shifts < 0.5))
    assert_allclose(shifts.mean(axis=0), 0.0, atol=3e-3)
    assert_allclose(shifts.var(axis=0), 1 / 12, atol=1e-3)
    # deterministic
    matrices2, shifts2 = projection_samples(n)
    assert_array_equal(matrices2, matrices)
    assert_array_equal(shifts2, shifts)


@pytest.mark.parametrize("shape", [(25, 25, 25), (24, 24, 24)])
def test_mean_projection_max_gaussian(shape):
    template = _make_template(np.zeros((1, 3)), shape)
    # The projection is a 2D Gaussian of amplitude sqrt(2 pi) sigma. Its maximum is at
    # the pixel nearest to the center, which is off by a shift uniform in a pixel.
    amp = np.sqrt(2 * np.pi) * SIGMA
    mean_1d = np.sqrt(2 * np.pi) * SIGMA * erf(0.5 / (np.sqrt(2) * SIGMA))
    expected = amp * mean_1d**2
    assert mean_projection_max(template, nsamples=500) == pytest.approx(
        expected, rel=2e-3
    )


def test_mean_projection_max():
    template = _make_template(_make_atoms(), (24, 24, 24))
    value = mean_projection_max(template, nsamples=500)
    # unique, and close to the limit of many samples
    assert mean_projection_max(template, nsamples=500) == value
    assert mean_projection_max(template, nsamples=5000) == pytest.approx(
        value, rel=1e-2
    )
    assert mean_projection_max(template * 2, nsamples=500) == pytest.approx(value * 2)
    with pytest.raises(ValueError):
        mean_projection_max(template, nsamples=0)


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
