from pathlib import Path
from types import SimpleNamespace

import impy as ip
import mrcfile
import numpy as np
import pytest
from acryo.ctf import TiltSeriesCTF
from acryo.projection import TiltSeries
from numpy.testing import assert_allclose
from scipy import fft as sfft

from cylindra._thon_rings import fit_thon_rings
from cylindra.components import CylTomogram
from cylindra.simulate import projected_tilt_series
from cylindra.widgets import CylindraMainWidget

SCALE = 0.3


def _ice_image(bfactor: float, amplitude: float, ctf: TiltSeriesCTF, seed: int = 0):
    """Random scatterers with the CTF and the B-factor, and white noise of SD 1."""
    rng = np.random.default_rng(seed)
    shape = (1100, 1024)
    freq_y = sfft.fftfreq(shape[0], SCALE)[:, np.newaxis]
    freq_x = sfft.rfftfreq(shape[1], SCALE)
    freq2 = freq_y**2 + freq_x**2
    angle = np.arctan2(freq_y, freq_x) - np.deg2rad(ctf.astigmatism_angle[0])
    u, v = ctf.defocus_u[0], ctf.defocus_v[0]
    defocus = ((u + v) / 2 + (u - v) / 2 * np.cos(2 * angle)) * 1000
    wl = ctf.wave_length
    phase = -np.pi * wl * defocus * freq2 + np.arcsin(ctf.amplitude_contrast)
    phase -= np.pi / 2 * ctf.spherical_aberration * 1e6 * wl**3 * freq2**2
    signal = sfft.rfft2(rng.standard_normal(shape)) * np.sin(phase)
    signal *= np.sqrt(amplitude) * np.exp(-bfactor * freq2 / 4)
    return sfft.irfft2(signal, s=shape) + rng.standard_normal(shape)


def _source(image, ctf: TiltSeriesCTF | None):
    # the second image is at 0 degree
    if ctf is not None:
        ctf = ctf.select_tilts([0, 0, 0])
    ts = TiltSeries(
        tilt_angles=np.array([-3.0, 0.0, 3.0]),
        tilt_axis_angle=0.0,
        scale=SCALE,
        ctf=ctf,
    )
    return SimpleNamespace(
        tilt_series=ts,
        scale=SCALE,
        loader=SimpleNamespace(preprocessor=None),
        tilt_image_source=lambda: [None, image, None],
    )


@pytest.mark.parametrize("bfactor", [2.0, 6.0])
def test_fit_thon_rings(bfactor: float):
    ctf = TiltSeriesCTF([-3.1], [-2.9], astigmatism_angle=30.0)
    image = _ice_image(bfactor, 1.0, ctf)
    # the given defocus is not accurate
    given = TiltSeriesCTF([-3.3], [-3.1], astigmatism_angle=30.0)
    fit = fit_thon_rings(_source(image, given))
    assert fit.tilt_angle == 0.0
    assert fit.defocus == pytest.approx(-3.0, abs=0.03)
    assert 0 < fit.bfactor_error < 1.0
    assert fit.bfactor == pytest.approx(bfactor, abs=1.2)
    assert fit.amplitude == pytest.approx(1.0, abs=0.3)
    assert fit.freq.shape == fit.contrast.shape == fit.contrast_error.shape
    assert_allclose(fit.contrast_at(fit.freq), fit.contrast, atol=0.2)


def test_fit_thon_rings_not_detected():
    ctf = TiltSeriesCTF([-3.0])
    noise = _ice_image(2.0, 0.0, ctf)
    with pytest.raises(ValueError, match="not detected"):
        fit_thon_rings(_source(noise, ctf))
    image = _ice_image(2.0, 1.0, ctf)
    fit = fit_thon_rings(_source(image, ctf))
    # the order of the range does not matter
    assert fit_thon_rings(_source(image, ctf), (1.2, 0.8)).bfactor == fit.bfactor
    with pytest.raises(ValueError, match="not detected"):
        fit_thon_rings(_source(image, ctf), (1.1, 1.2))
    with pytest.raises(ValueError, match="no CTF parameters"):
        fit_thon_rings(_source(image, None))
    with pytest.raises(ValueError, match="too few"):
        fit_thon_rings(_source(image, TiltSeriesCTF([-0.2])))
    with pytest.raises(ValueError, match="too small"):
        fit_thon_rings(_source(image[:200, :200], ctf))


def test_measure_bfactor_by_thon_rings_in_gui(ui: CylindraMainWidget, tmp_path: Path):
    degrees = np.array([-3.0, 0.0, 3.0])
    ctf = TiltSeriesCTF([-3.0] * 3)
    image = _ice_image(4.0, 1.0, ctf)
    path = tmp_path / "ts.mrc"
    mrcfile.write(path, np.stack([image] * 3).astype(np.float32))
    ts = projected_tilt_series(degrees, SCALE, image.shape, ctf=ctf)
    ts = ts.replace(image_path=path, image_indices=np.arange(3))
    path.with_suffix(".json").write_text(ts.dump_json())
    ui.open_tilt_series(
        path.with_suffix(".json"),
        tomo_hand=-1,
        tomo_height=30 * SCALE,
        bin_size=[4],
        filter=None,
    )
    fit = ui.tomogram.measure_bfactor_by_thon_rings()
    assert fit.bfactor == pytest.approx(4.0, abs=1.2)
    ui.measure_bfactor_by_thon_rings()
    assert str(ui.macro[-1]).startswith("ui.measure_bfactor_by_thon_rings(")
    ui.measure_bfactor_by_thon_rings(defocus_factor_range=(0.9, 1.1))
    # only the measurement
    assert ui.tomogram.tilt_series.bfactor_increment == 0.0
    ui.tomogram.tilt_series.release_cache()


def test_measure_bfactor_by_thon_rings_without_tilt_series():
    img = ip.zeros((10, 10, 10), dtype=np.float32, axes="zyx")
    tomo = CylTomogram.from_image(img, scale=1.0)
    with pytest.raises(ValueError, match="tilt series"):
        tomo.measure_bfactor_by_thon_rings()
