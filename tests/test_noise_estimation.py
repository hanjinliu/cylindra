import numpy as np
import pytest
from numpy.testing import assert_allclose

from cylindra._noise_estimation import RingStatistics, estimate_noise
from cylindra.simulate import dose_symmetric_order


@pytest.mark.parametrize(
    "bfactor, increment, recorded",
    [(10.0, 80.0, False), (20.0, 0.0, False), (10.0, 80.0, True)],
)
def test_estimate_bfactor_increment(bfactor: float, increment: float, recorded: bool):
    """The B-factor increases linearly with the order of the acquisition."""
    rng = np.random.default_rng(0)
    degrees = np.linspace(-60, 60, 41)
    if recorded:
        # unidirectional, and the 11th image is excluded
        order = np.delete(np.arange(42), 10)
        rank = order / 41
    else:
        order = None
        rank = dose_symmetric_order(degrees) / 40
    freq = np.linspace(0.05, 0.5, 30)
    npixels = np.tile(np.linspace(1000, 10000, 30), (41, 1))
    decay = np.exp(-np.outer(bfactor + increment * rank, freq**2 / 4))
    # power of the model per pixel is 1, and the amplitude is 0.5 in the noise of SD 1
    noise = rng.normal(size=npixels.shape) * np.sqrt(npixels)
    signal = 0.5 * decay
    stats = RingStatistics(
        freq=freq,
        image=npixels * (1 + signal**2) + 2 * signal * noise,
        model=npixels,
        cross=npixels * signal + noise,
        npixels=npixels,
    )
    est = estimate_noise(stats, degrees, order)
    assert_allclose(est.rank, rank)
    assert abs(est.bfactor - bfactor) < 4 * est.bfactor_error
    assert abs(est.bfactor_increment - increment) < 4 * est.bfactor_increment_error
    assert est.bfactor_error < 2 and est.bfactor_increment_error < 4
    assert est.noise_to_signal == pytest.approx(2.0, rel=0.05)
    diff = (est.bfactor_per_tilt - bfactor - increment * rank) / (
        est.bfactor_per_tilt_error
    )
    assert np.sqrt(np.mean(diff**2)) < 1.5
    expected = np.exp(
        -np.outer(est.bfactor + est.bfactor_increment * rank, freq**2) / 4
    )
    assert_allclose(est.signal_decay(freq), expected)
