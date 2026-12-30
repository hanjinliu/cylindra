"""Measurement of the B-factor of a tilt image from the Thon rings."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy import fft as sfft

from cylindra._noise_estimation import _projection_ctf
from cylindra._projection import tilt_ranks
from cylindra.const import nm

if TYPE_CHECKING:
    from acryo.loader._tilt_refine import ProjectionCTF

    from cylindra.components.tomogram._tilt_series import TiltSeriesSource

_FREQ_RANGE = (0.4, 1.8)  # 1/nm, where the spectrum of the ice is almost flat
_HALF_WINDOW = 1.25  # half width of the windows to measure the contrast, in rings
_BINS_PER_RING = 32
_MIN_TILE_SIZE: nm = 100.0
_DEFOCUS_STEP: nm = 10.0
_MIN_SIGNIFICANCE = 8.0  # up to ~5 without rings, as the defocus is searched
_MAX_BFACTOR_ERROR = 5.0  # nm^2
_NOT_DETECTED = (
    "Thon rings were not detected in the tilt image at {:.1f} degree. Please check if "
    "the CTF parameters of the tilt series are correct and the tilt images are not "
    "CTF-corrected."
)


class ThonRingFit(NamedTuple):
    """The decay of the Thon rings of a tilt image.

    The power spectrum is `background * (1 + contrast * CTF**2)`, where the contrast is
    `amplitude * exp(-bfactor * freq**2 / 2)`.
    """

    bfactor: float  # nm^2
    bfactor_error: float
    amplitude: float
    significance: float  # amplitude divided by its error
    tilt_angle: float  # degree
    defocus: float  # refined mean defocus in um
    defocus_input: float  # input mean defocus in um
    freq: NDArray[np.float64]  # (K,) in 1/nm
    contrast: NDArray[np.float64]  # (K,)
    contrast_error: NDArray[np.float64]  # (K,)

    def contrast_at(self, freq: NDArray[np.floating]) -> NDArray[np.float64]:
        """The contrast expected from the B-factor."""
        return self.amplitude * np.exp(-self.bfactor * freq**2 / 2)


def fit_thon_rings(
    source: TiltSeriesSource,
    defocus_factor_range: tuple[float, float] = (0.8, 1.2),
) -> ThonRingFit:
    """Measure the B-factor of the first tilt image from its Thon rings.

    The first image is that of the tilt angle closest to 0 degree (see `tilt_ranks`).
    The contrast of the rings is relative to the background, so that its decay is that
    of the signal relative to the noise, as the B-factor of the simulation. The mean
    defocus is refined within `defocus_factor_range` (relative to the given defocus),
    because the rings vanish if it is not accurate.

    Raises ValueError if the tilt series has no CTF parameters, or the rings are too few
    or too weak to determine the B-factor.
    """
    ts = source.tilt_series
    if (ctf := _projection_ctf(source)) is None:
        raise ValueError(
            "The tilt series has no CTF parameters, which are needed to find the Thon "
            "rings."
        )
    tilt = int(np.argmin(tilt_ranks(ts.tilt_angles)))
    low, high = _FREQ_RANGE
    high = min(high, 0.45 / source.scale)
    defocus = float(ts.ctf.defocus_u[tilt] + ts.ctf.defocus_v[tilt]) / 2
    phase = _CTFPhase(
        linear=ts.ctf.wave_length * defocus * -1000,
        quad=ts.ctf.spherical_aberration * 1e6 * ts.ctf.wave_length**3 / 2,
        offset=math.asin(ts.ctf.amplitude_contrast) / math.pi,
    )
    if high <= low or abs(phase.linear) * (high**2 - low**2) < 4 * _HALF_WINDOW:
        raise ValueError(
            "The Thon rings are too few to determine the B-factor. The defocus is too "
            f"small ({defocus:.2f} um) or the pixel size is too large "
            f"({source.scale:.3f} nm)."
        )

    # The tiles must be much larger than the delocalization of the signals by the CTF.
    defocus_factors, size = _prep_defocus_factors_and_size(
        defocus_factor_range, phase.linear, high, source.scale
    )
    image = np.asarray(source.tilt_image_source()[tilt], dtype=np.float32)
    if size > min(image.shape):
        raise ValueError(
            f"The tilt image {image.shape} is too small to measure the Thon rings "
            f"({size} pixels are needed)."
        )
    ps = _power_spectrum(source, ctf, tilt, image, size, high).filtered(low)

    factor = ps.fit_factor(phase, defocus_factors)

    if not defocus_factors.min() < factor < defocus_factors.max():
        raise ValueError(_NOT_DETECTED.format(ts.tilt_angles[tilt]))
    freq, contrast, error = ps.ring_contrast(phase.scaled(factor))
    fit = _fit_decay(freq, contrast, error)
    if fit is None or fit[3] < _MIN_SIGNIFICANCE or fit[1] > _MAX_BFACTOR_ERROR:
        raise ValueError(_NOT_DETECTED.format(ts.tilt_angles[tilt]))
    return ThonRingFit(
        *fit,
        tilt_angle=float(ts.tilt_angles[tilt]),
        defocus=defocus * factor,
        defocus_input=defocus,
        freq=freq,
        contrast=contrast,
        contrast_error=error,
    )


def _prep_defocus_factors_and_size(
    defocus_factor_range,
    linear_coeff: float,
    high: float,
    scale: nm,
) -> tuple[NDArray[np.floating], int]:
    defocus_factor_min, defocus_factor_max = sorted(defocus_factor_range)
    _d = int((defocus_factor_max - defocus_factor_min) * 250) + 1
    defocus_factors = np.linspace(defocus_factor_min, defocus_factor_max, _d)
    size = max(20 * abs(linear_coeff) * high, _MIN_TILE_SIZE) / scale
    size = sfft.next_fast_len(math.ceil(size), real=True)
    return defocus_factors, size


class PowerSpectrum(NamedTuple):
    freq2: NDArray[np.float64]
    power: NDArray[np.float64]
    weight: NDArray[np.float64]

    def filtered(self, min_freq2: float) -> PowerSpectrum:
        sel = (self.weight > 0) & (self.freq2 > min_freq2**2)
        return PowerSpectrum(
            freq2=self.freq2[sel], power=self.power[sel], weight=self.weight[sel]
        )

    def ring_contrast(self, phase: _CTFPhase):
        return _ring_contrast(self.freq2, self.power, self.weight, phase)

    def fit_factor(
        self,
        phase: _CTFPhase,
        defocus_factors: NDArray[np.floating],
    ):
        factor, score = 1.0, -np.inf
        for _factor in defocus_factors:
            _, contrast, error = self.ring_contrast(phase.scaled(_factor))
            _score = np.sum(contrast / error)
            if _score > score * math.sqrt(contrast.size):
                factor, score = float(_factor), _score / math.sqrt(contrast.size)
        return factor


class _CTFPhase(NamedTuple):
    """Phase of the CTF divided by pi, which increases by 1 for each ring."""

    linear: float  # nm^2, coefficient of freq**2
    quad: float  # nm^4, coefficient of -freq**4
    offset: float

    def scaled(self, factor: float) -> _CTFPhase:
        return self._replace(linear=self.linear * factor)

    def __call__(self, freq2: NDArray[np.float64]) -> NDArray[np.float64]:
        phase = self.linear * freq2 - self.quad * freq2**2 + self.offset
        return phase if self.linear > 0 else -phase


def _power_spectrum(
    source: TiltSeriesSource,
    ctf: ProjectionCTF,
    tilt: int,
    image: NDArray[np.float32],
    size: int,
    max_freq: float,
) -> PowerSpectrum:
    """Squared frequency, the power and the number of pixels of the tilt image.

    The frequency is rescaled so that the rings of all the tiles overlap, considering
    the local defocus and the astigmatism.
    """
    ts, scale = source.tilt_series, source.scale
    mean = float(ts.ctf.defocus_u[tilt] + ts.ctf.defocus_v[tilt]) / 2
    astigmatism = float(ts.ctf.defocus_u[tilt] - ts.ctf.defocus_v[tilt]) / 2
    # defocus is a linear function of the position in the image
    points = np.array([[0, y, x] for y in (-100, 0, 100) for x in (-100, 0, 100)])
    points = points.astype(np.float64)
    projected = ts.project_points(points)[:, tilt]
    design = np.column_stack([projected, np.ones(len(points))])
    plane = np.linalg.lstsq(design, ctf.defocus(points)[:, tilt], rcond=None)[0]

    window = np.hanning(size + 2)[1:-1].astype(np.float32)
    window = window[:, np.newaxis] * window
    tiles = dict[int, list[NDArray[np.float32]]]()
    for y in _tile_starts(image.shape[0], size):
        for x in _tile_starts(image.shape[1], size):
            center = (np.array([y, x]) + (size - np.array(image.shape)) / 2) * scale
            defocus = float(plane @ [*center, 1.0])
            key = round((defocus - mean) * 1000 / _DEFOCUS_STEP)
            tiles.setdefault(key, []).append(image[y : y + size, x : x + size])
    # exclude tiles with contaminations
    sds = {key: np.array([np.std(t) for t in ts_]) for key, ts_ in tiles.items()}
    median = max(float(np.median(np.concatenate(list(sds.values())))), 1e-30)

    freq_y = sfft.fftfreq(size, scale)[:, np.newaxis]
    freq_x = sfft.rfftfreq(size, scale)
    freq2 = freq_y**2 + freq_x**2
    angle = np.arctan2(freq_y, freq_x) - math.radians(ts.ctf.astigmatism_angle[tilt])
    width = 1 / (ts.ctf.wave_length * abs(mean) * 1000) / _BINS_PER_RING
    nbins = math.ceil(max_freq**2 / width)
    power, npixels = np.zeros(nbins), np.zeros(nbins)
    for key, images in tiles.items():
        spectrum, count = np.zeros(freq2.shape), 0
        for tile, sd in zip(images, sds[key], strict=True):
            if abs(sd / median - 1) < 0.1:
                ft = sfft.rfft2((tile - tile.mean()) / sd * window)
                spectrum += ft.real**2 + ft.imag**2
                count += 1
        defocus = mean + key * _DEFOCUS_STEP / 1000 + astigmatism * np.cos(2 * angle)
        index = np.floor(freq2 * defocus / mean / width).astype(np.int64)
        sel = (index >= 0) & (index < nbins)
        power += np.bincount(index[sel], spectrum[sel], minlength=nbins)
        npixels += np.bincount(index[sel], minlength=nbins) * count
    centers = (np.arange(nbins) + 0.5) * width
    return PowerSpectrum(centers, power / np.maximum(npixels, 1), npixels)


def _tile_starts(length: int, size: int) -> NDArray[np.int64]:
    """Start positions of the tiles, overlapping by half or more."""
    num = math.ceil((length - size) / (size / 2)) + 1
    return np.linspace(0, length - size, num).astype(np.int64)


def _ring_contrast(
    freq2: NDArray[np.float64],
    power: NDArray[np.float64],
    weight: NDArray[np.float64],
    phase: _CTFPhase,
) -> NDArray[np.float64]:
    """(3, K) frequencies, the contrasts of the rings and their errors.

    In each window, the power is fitted to CTF**2 and a quadratic background.
    """
    rings = phase(freq2)
    out = list[tuple[float, float, float]]()
    num = int((rings[-1] - rings[0]) / _HALF_WINDOW) - 1
    for center in rings[0] + _HALF_WINDOW * np.arange(1, num + 1):
        start, stop = np.searchsorted(rings, center + np.array([-1, 1]) * _HALF_WINDOW)
        x = rings[start:stop] - center
        ctf2 = np.sin(np.pi * rings[start:stop]) ** 2
        sqrt_weight = np.sqrt(weight[start:stop])
        design = np.stack([np.ones_like(x), x, x**2, ctf2], axis=1)
        design *= sqrt_weight[:, np.newaxis]
        target = power[start:stop] * sqrt_weight
        cov = np.linalg.inv(design.T @ design)
        coef = cov @ (design.T @ target)
        variance = np.sum((target - design @ coef) ** 2) / max(x.size - 4, 1)
        error = math.sqrt(variance * cov[3, 3])
        freq = math.sqrt(np.interp(center, rings, freq2))
        out.append((freq, coef[3] / coef[0], error / coef[0]))
    return np.array(out).T


def _fit_decay(
    freq: NDArray[np.float64], contrast: NDArray[np.float64], error: NDArray[np.float64]
) -> tuple[float, float, float, float] | None:
    """Fit the contrast to `amplitude * exp(-bfactor * freq**2 / 2)`.

    Returns the B-factor, its error, the amplitude and its significance.
    """
    bfactors = np.arange(0.0, 100.0, 0.02)
    decay = np.exp(-bfactors[:, np.newaxis] * freq**2 / 2)
    information = np.sum((decay / error) ** 2, axis=1)
    amplitude = np.sum(decay * contrast / error**2, axis=1) / information
    residual = (contrast - amplitude[:, np.newaxis] * decay) / error
    chi2 = np.sum(residual**2, axis=1)
    idx = int(np.argmin(chi2))
    if amplitude[idx] <= 0 or idx == bfactors.size - 1:
        return None
    # The errors of the contrasts do not include the deviation from the exponential.
    inflation = max(chi2[idx] / (freq.size - 2), 1.0) if freq.size > 2 else 1.0
    slope = amplitude[idx] * decay[idx] * freq**2 / 2  # derivative by the B-factor
    design = np.stack([decay[idx], -slope], axis=1) / error[:, np.newaxis]
    cov = np.linalg.pinv(design.T @ design) * inflation
    significance = amplitude[idx] * math.sqrt(information[idx] / inflation)
    return (
        float(bfactors[idx]),
        math.sqrt(cov[1, 1]),
        float(amplitude[idx]),
        float(significance),
    )
