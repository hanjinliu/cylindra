"""Estimation of the noise level of a tilt series using molecules and templates."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Iterable, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy import fft as sfft
from scipy import ndimage as ndi
from scipy.optimize import minimize

from cylindra._dask import compute, delayed
from cylindra._projection import TemplateProjector, _project_one_tilt, tilt_ranks
from cylindra.const import nm

if TYPE_CHECKING:
    from acryo import Molecules
    from acryo.loader._tilt_refine import ProjectionCTF

    from cylindra.components.tomogram._tilt_series import TiltSeriesSource

_RING_WIDTH = 0.025  # 1/nm
_SOFT_EDGE: nm = 3.0  # width of the soft edge of the window around the molecules
_MAX_BFACTOR = 1000.0  # nm^2
_MAX_MEMORY = 2**31  # rough limit of the memory used to process tilts in parallel


class RingStatistics(NamedTuple):
    """Statistics of the tilt images and their models in rings of the frequency.

    The images and the models are windowed around the molecules. The sums of squares
    and products are those in real space (Parseval's theorem).
    """

    freq: NDArray[np.float64]  # (K,) centers of the rings in 1/nm
    image: NDArray[np.float64]  # (T, K) sum of squares of the images
    model: NDArray[np.float64]  # (T, K) sum of squares of the models
    cross: NDArray[np.float64]  # (T, K) sum of products of the images and the models
    npixels: NDArray[np.float64]  # (T, K) effective number of pixels of white noise


class TiltNoiseEstimate(NamedTuple):
    """The signal and noise of each tilt image, in the unit of the tilt image.

    Each tilt image is `amplitude * exp(-B * freq**2 / 4) * model` plus noise, where the
    B-factor `B` is `bfactor + bfactor_increment * rank`.
    """

    amplitude: NDArray[np.float64]  # (T,) NaN if there's no molecule in the image
    amplitude_error: NDArray[np.float64]  # (T,)
    noise_sd: NDArray[np.float64]  # (T,) SD of the equivalent white noise per pixel
    noise_to_signal: float  # average of all the tilts, see `estimate_noise`
    noise_to_signal_error: float
    rank: NDArray[np.float64]  # (T,) order of the acquisition, see `tilt_ranks`
    bfactor: float  # nm^2, of the first image
    bfactor_error: float
    bfactor_increment: float  # nm^2, from the first to the last image
    bfactor_increment_error: float
    bfactor_per_tilt: NDArray[np.float64]  # (T,) determined for each tilt, or NaN
    bfactor_per_tilt_error: NDArray[np.float64]  # (T,)

    @property
    def sign(self) -> int:
        """-1 if molecules are dark in the tilt images, 1 otherwise."""
        return -1 if np.nanmean(self.amplitude / self.noise_sd) < 0 else 1

    @property
    def noise_to_signal_per_tilt(self) -> NDArray[np.float64]:
        """(T,) noise SD / amplitude of each tilt, NaN if no signal was detected."""
        amp = self.amplitude * self.sign
        detected = amp > 2 * self.amplitude_error
        return np.where(detected, self.noise_sd / np.where(detected, amp, 1.0), np.nan)

    @property
    def significance(self) -> float:
        """Average amplitude divided by its standard error."""
        weight = 1 / self.amplitude_error**2
        return float(abs(np.nansum(self.amplitude * weight)) / np.nansum(weight) ** 0.5)

    @property
    def is_detected(self) -> bool:
        """Whether the signal of the molecules was detected."""
        return self.significance > 5


def ring_statistics(
    source: TiltSeriesSource,
    components: Iterable[tuple[Molecules, NDArray[np.float32]]],
    freq_range: tuple[float, float],
) -> RingStatistics:
    """Compare the tilt images with the projections of the molecules.

    The templates are projected to the raw tilt images by the current alignment of the
    tilt series, as `project_molecules` does in the simulation (the projections are the
    sums of the voxels). If the tilt series has the CTF parameters, the CTF at the
    defocus of each molecule is applied. Only the regions around the molecules are used.

    Parameters
    ----------
    source : TiltSeriesSource
        The tilt series and its alignment.
    components : iterable of (Molecules, 3D array)
        Molecules in the tomogram and the template images in the pixel size of the tilt
        series.
    freq_range : (float, float)
        Range of the spatial frequency in 1/nm.
    """
    ts = source.tilt_series
    scale = source.scale
    components = [(mole, temp) for mole, temp in components if mole.count() > 0]
    if len(components) == 0:
        raise ValueError("No molecule is given.")
    low, high = freq_range
    high = min(high, 0.5 / scale)
    if not 0 <= low < high:
        raise ValueError(
            f"Invalid frequency range: {low:.3g}-{high:.3g} 1/nm (Nyquist frequency is "
            f"{0.5 / scale:.3g} 1/nm)."
        )
    edges = np.linspace(low, high, max(round((high - low) / _RING_WIDTH), 1) + 1)
    ctf = _projection_ctf(source)
    particles = [_Particles.create(source, *c, ctf, high) for c in components]
    radius = max(max(temp.shape) for _, temp in components) / 2 * scale

    images = source.tilt_image_source()
    image_shape = images[0].shape
    regions = [
        _find_region(
            np.concatenate([p.positions[:, t] for p in particles]),
            image_shape,
            (radius + _SOFT_EDGE) / scale,
        )
        for t in range(ts.ntilts)
    ]

    def _run(t: int) -> NDArray[np.float64]:
        if (region := regions[t]) is None:
            return np.zeros((4, edges.size - 1))
        image = np.asarray(images[t][region], dtype=np.float32)
        start = np.array([sl.start for sl in region])
        model = np.zeros(image.shape, dtype=np.float32)
        centers = np.ones(image.shape, dtype=np.bool_)
        for p in particles:
            model += p.project(t, start, image.shape)
            idx = np.rint(p.positions[:, t] - start).astype(np.int64)
            idx = idx[np.all((idx >= 0) & (idx < image.shape), axis=1)]
            centers[tuple(idx.T)] = False
        window = _make_window(centers, radius, scale)
        return _ring_sums(image, model, window, edges, scale)

    npixels = max((math.prod(_region_shape(r)) for r in regions if r), default=0)
    if npixels == 0:
        raise ValueError("No molecule is in the tilt images.")
    memory = 4 * math.prod(image_shape) + 64 * npixels  # of each tilt, roughly
    nparallel = max(min(_MAX_MEMORY // memory, os.cpu_count() or 1), 1)
    results = list[NDArray[np.float64]]()
    for i in range(0, ts.ntilts, nparallel):
        tilts = range(i, min(i + nparallel, ts.ntilts))
        results.extend(compute(*[delayed(_run)(t) for t in tilts]))
    image, model, cross, npix = np.stack(results, axis=1)
    return RingStatistics((edges[:-1] + edges[1:]) / 2, image, model, cross, npix)


def estimate_noise(
    stats: RingStatistics, tilt_angles: NDArray[np.floating]
) -> TiltNoiseEstimate:
    """Estimate the signal amplitude, the B-factor and the noise SD of each tilt.

    The B-factor is supposed to increase linearly with the order of the acquisition
    (`tilt_ranks`). The line is fitted to all the tilts at once by the maximum
    likelihood, with the amplitude of each tilt. This is the same as fitting the line to
    the B-factors of the tilts with the weights by their errors, but also works if the
    B-factors of some tilts cannot be determined due to the weak signal. The B-factor
    of each tilt is also calculated to check the linearity. The difference between the
    templates and the actual structures also changes the B-factors, which affects the
    intercept of the line rather than the slope. Noise SD is that of the
    white noise that gives the same signal-to-noise ratio in the frequency range.

    `noise_to_signal` of the result is the noise SD for the signal of amplitude 1, which
    is supposed to be the same in all the tilts. The amplitude is that of the signal
    before the decay by the B-factor. It is the inverse of the weighted average of
    (amplitude / noise SD), whose error is Gaussian even if the signal of the tilt image
    is weak.

    Parameters
    ----------
    stats : RingStatistics
        Output of `ring_statistics`.
    tilt_angles : (T,) array
        Tilt angles in degree.
    """
    valid = stats.model.sum(axis=1) > 0
    ranks = tilt_ranks(tilt_angles)
    fit = _SignalFit(
        rank=ranks[valid],
        freq2=stats.freq**2 / 4,
        image=stats.image[valid],
        model=stats.model[valid],
        cross=stats.cross[valid],
        npixels=np.maximum(stats.npixels[valid], 1e-8),
    )

    # The noise variance is not white, and determined after subtracting the signal.
    var = np.maximum(fit.image / fit.npixels, 1e-30)
    for _ in range(3):
        line = fit.fit_line(var)
        var = fit.residual_variance(line, var)
    line = fit.fit_line(var)
    cov = np.linalg.pinv(fit.line_information(line, var))
    amp, info, _ = fit.amplitude(fit.bfactors(line), var)
    sd, ratio, ratio_error = fit.noise(line, var)
    # the errors of the B-factors are propagated to the ratio
    step = 1.0  # nm^2
    grad = [
        (fit.noise(line + d, var)[1] - fit.noise(line - d, var)[1]) / (2 * step)
        for d in np.eye(2) * step
    ]
    ratio_error = math.hypot(ratio_error, math.sqrt(max(grad @ cov @ grad, 0.0)))
    each, each_error = fit.fit_each(var)

    def _fill(values: NDArray[np.float64]) -> NDArray[np.float64]:
        out = np.full(valid.size, np.nan)
        out[valid] = values
        return out

    return TiltNoiseEstimate(
        amplitude=_fill(amp),
        amplitude_error=_fill(1 / np.sqrt(info)),
        noise_sd=_fill(sd),
        noise_to_signal=float(ratio),
        noise_to_signal_error=float(ratio_error),
        rank=ranks,
        bfactor=float(line[0]),
        bfactor_error=math.sqrt(cov[0, 0]),
        bfactor_increment=float(line[1]),
        bfactor_increment_error=math.sqrt(cov[1, 1]),
        bfactor_per_tilt=_fill(each),
        bfactor_per_tilt_error=_fill(each_error),
    )


class _SignalFit(NamedTuple):
    """Fitting of the models to the tilt images, for the given noise variances `var`.

    `line` is the B-factor of the first image and its increase to the last image.
    """

    rank: NDArray[np.float64]  # (T,)
    freq2: NDArray[np.float64]  # (K,) freq**2 / 4
    image: NDArray[np.float64]  # (T, K)
    model: NDArray[np.float64]  # (T, K)
    cross: NDArray[np.float64]  # (T, K)
    npixels: NDArray[np.float64]  # (T, K)

    def bfactors(self, line: NDArray[np.float64]) -> NDArray[np.float64]:
        return line[0] + line[1] * self.rank

    def amplitude(self, bfactors: NDArray[np.float64], var: NDArray[np.float64]):
        """Amplitude of each tilt, the inverse of its variance, and the decay."""
        decay = np.exp(-bfactors[:, np.newaxis] * self.freq2)
        info = (self.model * decay**2 / var).sum(axis=1)
        return (self.cross * decay / var).sum(axis=1) / info, info, decay

    def log_likelihood(
        self, bfactors: NDArray[np.float64], var: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """(T,) log-likelihood with the best amplitudes, relative to no signal."""
        amp, info, _ = self.amplitude(bfactors, var)
        return amp**2 * info / 2

    def residual_variance(
        self, line: NDArray[np.float64], var: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        amp, _, decay = self.amplitude(self.bfactors(line), var)
        signal = amp[:, np.newaxis] * decay
        residual = self.image - 2 * signal * self.cross + signal**2 * self.model
        return np.maximum(residual / self.npixels, 1e-30)

    def bfactor_information(
        self, bfactors: NDArray[np.float64], var: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """(T,) inverse of the variance of the B-factor of each tilt."""
        amp, info, decay = self.amplitude(bfactors, var)
        weight = self.model * decay**2 / var
        mean = (weight * self.freq2).sum(axis=1) / info
        # the amplitude is determined at the same time
        return amp**2 * ((weight * self.freq2**2).sum(axis=1) - mean**2 * info)

    def line_information(
        self, line: NDArray[np.float64], var: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """(2, 2) inverse of the covariance matrix of `line`."""
        design = np.stack([np.ones_like(self.rank), self.rank])
        return design * self.bfactor_information(self.bfactors(line), var) @ design.T

    def fit_line(self, var: NDArray[np.float64]) -> NDArray[np.float64]:
        def _cost(line: NDArray[np.float64]) -> float:
            bfactors = self.bfactors(np.asarray(line) * _MAX_BFACTOR)
            return -float(self.log_likelihood(bfactors, var).sum())

        grid = np.linspace(0, 1, 26) ** 2  # finer for small B-factors
        starts = [(b, d) for b in grid for d in grid]
        x0 = starts[int(np.argmin([_cost(x) for x in starts]))]
        result = minimize(_cost, x0, method="L-BFGS-B", bounds=[(0, 1), (0, 1)])
        best = result.x if result.fun <= _cost(x0) else np.array(x0)
        return best * _MAX_BFACTOR

    def fit_each(
        self, var: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """B-factor of each tilt and its error, NaN if it cannot be determined."""
        ntilts = self.rank.size
        grid = np.arange(-200.0, _MAX_BFACTOR, 2.0)
        values = np.stack(
            [self.log_likelihood(np.full(ntilts, b), var) for b in grid], axis=1
        )
        idx = np.argmax(values, axis=1)
        inside = (idx > 0) & (idx < grid.size - 1)
        idx = np.clip(idx, 1, grid.size - 2)
        left, center, right = (values[np.arange(ntilts), idx + i] for i in (-1, 0, 1))
        curvature = np.where(inside, 2 * center - left - right, 1.0)
        best = grid[idx] + (right - left) / (2 * curvature) * (grid[1] - grid[0])
        information = self.bfactor_information(best, var)
        # the signal must be detected, and the error must be smaller than the range
        ok = inside & (center > 4.5) & (information > 100.0**-2)
        error = 1 / np.sqrt(np.where(ok, information, 1.0))
        return np.where(ok, best, np.nan), np.where(ok, error, np.nan)

    def noise(
        self, line: NDArray[np.float64], var: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], float, float]:
        """Noise SD of each tilt, the average noise-to-signal ratio and its error."""
        amp, info, decay = self.amplitude(self.bfactors(line), var)
        # white noise of the same information
        sd = np.sqrt((self.model * decay**2).sum(axis=1) / info)
        # average of (amp / sd), where 1 / weight is its variance
        weight = info * sd**2
        weight_sum = weight.sum()
        snr = (weight * amp / sd).sum() / weight_sum
        return sd, 1 / abs(snr), 1 / math.sqrt(weight_sum) / snr**2


class _Particles(NamedTuple):
    """Molecules of a template projected to the raw tilt images."""

    projector: TemplateProjector
    points: NDArray[np.float64]  # (N, 3) in nm, in the tilt series frame
    projected: NDArray[np.float64]  # (N, T, 2) in nm from the center of the images
    positions: NDArray[np.float64]  # (N, T, 2) in pixel of the images
    matrices: NDArray[np.float64]  # (N, T, 3, 3) from the images to the template
    scale: nm
    ctf: ProjectionCTF | None

    @classmethod
    def create(
        cls,
        source: TiltSeriesSource,
        mole: Molecules,
        template: NDArray[np.float32],
        ctf: ProjectionCTF | None,
        max_freq: float,
    ) -> _Particles:
        ts = source.tilt_series
        pos, rotations = source.loader._to_tilt_series_frame(mole)
        points = pos - source.tomogram_center
        if ts.position_dependent:
            detector2tomo = ts.local_detector2tomo_at(points)
        else:
            detector2tomo = ts.local_detector2tomo[np.newaxis]
        if ctf is not None:
            # The projections are twice as large as the template. Signals delocalized by
            # the CTF must be inside them.
            delocalization = ts.ctf.wave_length * _max_underfocus(ts.ctf) * max_freq
            pad = math.ceil(delocalization / source.scale) - min(template.shape) // 2
            if pad > 0:
                template = np.pad(template, pad)
        return cls(
            projector=TemplateProjector(template),
            points=points,
            projected=ts.project_points(points),
            positions=source.project_points(mole.pos),
            matrices=rotations.transpose(0, 2, 1)[:, np.newaxis] @ detector2tomo,
            scale=source.scale,
            ctf=ctf,
        )

    def project(
        self, t: int, start: NDArray[np.integer], shape: tuple[int, int]
    ) -> NDArray[np.float32]:
        """Projection of the molecules in a region of the tilt image `t`."""

        def _transfer(sl: NDArray[np.intp]) -> NDArray[np.float32]:
            return self.ctf(
                self.points[sl],
                self.projected[sl][:, [t]],
                self.projector.size,
                self.scale,
                [t],
            )[:, 0]

        return _project_one_tilt(
            self.projector,
            self.matrices[:, t],
            self.positions[:, t] - start,
            shape,
            transfer=None if self.ctf is None else _transfer,
        )


def _projection_ctf(source: TiltSeriesSource) -> ProjectionCTF | None:
    """The CTF of the projections in the raw (not corrected) tilt images."""
    from acryo.ctf import PatchCTFCorrection
    from acryo.loader._tilt_refine import ProjectionCTF

    ts = source.tilt_series
    if ts.ctf is None:
        return None
    prep = source.loader.preprocessor
    filters = () if prep is None else prep.filters
    hands = [f.hand for f in filters if isinstance(f, PatchCTFCorrection)]
    return ProjectionCTF(ts, ts.ctf, hand=hands[0] if hands else -1)


def _max_underfocus(ctf) -> nm:
    return float(max(np.abs(ctf.defocus_u).max(), np.abs(ctf.defocus_v).max())) * 1000


def _find_region(
    positions: NDArray[np.floating], shape: tuple[int, int], margin: float
) -> tuple[slice, slice] | None:
    """Region of the image that contains the positions with the margin, if any."""
    inside = np.all((positions > -margin) & (positions < shape + np.array(margin)), 1)
    if not inside.any():
        return None
    positions = positions[inside]
    start = np.maximum(np.floor(positions.min(axis=0) - margin), 0).astype(np.int64)
    stop = np.ceil(positions.max(axis=0) + margin).astype(np.int64) + 1
    stop = np.minimum(stop, shape)
    if np.any(stop <= start):
        return None
    return tuple(slice(int(a), int(b)) for a, b in zip(start, stop, strict=True))


def _region_shape(region: tuple[slice, slice]) -> tuple[int, int]:
    return tuple(sl.stop - sl.start for sl in region)


def _make_window(
    centers: NDArray[np.bool_], radius: nm, scale: nm
) -> NDArray[np.float32]:
    """Window around the molecules, where `centers` is False.

    The window is 1 within `radius` from the centers and smoothly falls to 0. It also
    falls to 0 at the edges of the image.
    """
    if centers.all():
        return np.zeros(centers.shape, dtype=np.float32)
    dist = ndi.distance_transform_edt(centers) * scale
    window = _soft_step(1 - (dist - radius) / _SOFT_EDGE)
    for axis, size in enumerate(centers.shape):
        index = np.arange(size)
        edge = _soft_step(np.minimum(index, size - 1 - index) * scale / _SOFT_EDGE)
        window *= edge[:, np.newaxis] if axis == 0 else edge
    return window


def _soft_step(x: NDArray[np.floating]) -> NDArray[np.float32]:
    """Raised-cosine step from 0 (x <= 0) to 1 (x >= 1)."""
    return (0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0, 1))).astype(np.float32)


def _ring_sums(
    image: NDArray[np.float32],
    model: NDArray[np.float32],
    window: NDArray[np.float32],
    edges: NDArray[np.float64],
    scale: nm,
) -> NDArray[np.float64]:
    """(4, K) sums of `RingStatistics` in the order of the fields."""
    nrings = edges.size - 1
    if (total := window.sum(dtype=np.float64)) == 0:
        return np.zeros((4, nrings))
    shape = [sfft.next_fast_len(s, real=True) for s in image.shape]
    ft_image, ft_model = (
        sfft.rfft2((img - (img * window).sum(dtype=np.float64) / total) * window, shape)
        for img in (image, model)
    )
    freq_y = sfft.fftfreq(shape[0], scale)[:, np.newaxis]
    freq = np.hypot(freq_y, sfft.rfftfreq(shape[1], scale))
    ring = np.searchsorted(edges, freq.ravel(), side="right") - 1
    sel = np.flatnonzero((ring >= 0) & (ring < nrings))
    ring = ring[sel]
    # the other half of the Fourier space
    weight = np.full(freq.shape, 2.0)
    weight[:, 0] = 1.0
    if shape[1] % 2 == 0:
        weight[:, -1] = 1.0
    weight = weight.ravel()[sel] / math.prod(shape)
    ft_image, ft_model = ft_image.ravel()[sel], ft_model.ravel()[sel]
    sum_window2 = np.square(window, dtype=np.float64).sum()
    return np.stack(
        [
            np.bincount(ring, values * weight, minlength=nrings)
            for values in (
                np.abs(ft_image) ** 2,
                np.abs(ft_model) ** 2,
                (ft_image * ft_model.conj()).real,
                sum_window2,
            )
        ]
    )
