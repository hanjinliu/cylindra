"""Measurement of the increment of the B-factor from the layer line of the splines."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Iterable, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage as ndi
from scipy.optimize import minimize_scalar, nnls

from cylindra._dask import compute, delayed
from cylindra._noise_estimation import _projection_ctf
from cylindra._projection import tilt_ranks
from cylindra.const import PropertyNames as H
from cylindra.const import nm

if TYPE_CHECKING:
    from acryo.loader._tilt_refine import ProjectionCTF

    from cylindra.components.spline import CylSpline
    from cylindra.components.tomogram._tilt_series import TiltSeriesSource

_MAX_FREQ = 0.3  # 1/nm, maximum frequency perpendicular to the spline
_KNOT_INTERVAL = 0.02  # 1/nm, resolution of the profile of the layer line
_PEAK = 1  # half width of the layer line, in 1 / segment length
_SIDEBAND = (4, 10)  # range of the frequency for the background, in 1 / segment length
_MAX_SHIFT = 24  # maximum shift from the layer line, in 1 / segment length
_MIN_COS = 0.3  # splines are almost parallel to the electron beam below this value
_INCREMENT_RANGE = (-100.0, 1000.0)  # nm^2


class LayerLineFit(NamedTuple):
    """The decay of the layer line of the splines during the acquisition.

    The power of the layer line is proportional to `exp(-B * freq**2 / 2)`, where the
    B-factor `B` increases by `bfactor_increment * rank`.
    """

    bfactor_increment: float  # nm^2, from the first to the last image
    bfactor_increment_error: float
    bfactor_increment_per_spline: NDArray[np.float64]  # (S,)
    bfactor_increment_per_spline_error: NDArray[np.float64]  # (S,)
    significance: float  # power of the layer line divided by its error
    pitch: NDArray[np.float64]  # (S,) in nm, reciprocal of the layer line position
    tilt_angles: NDArray[np.float64]  # (T,) in degree
    rank: NDArray[np.float64]  # (T,) order of the acquisition, see `tilt_ranks`
    power: NDArray[np.float64]  # (T,) relative to the first image, or NaN
    power_error: NDArray[np.float64]  # (T,)
    power_fit: NDArray[np.float64]  # (T,)
    has_ctf: bool


def fit_layer_line(
    source: TiltSeriesSource,
    splines: Iterable[CylSpline],
    segment_length: nm = 100.0,
    margin: nm = 6.0,
    soft_edge: nm = 12.0,
) -> LayerLineFit:
    """Measure the increment of the B-factor from the layer line of the splines.

    The layer line is that of the pitch of the monomers (~4 nm for microtubules), which is
    at `1 / pitch` along the spline. Its power in each raw tilt image is measured by
    straightening the image along the projected spline. The profile of the layer line is
    unknown but the same in all the tilt images, so that neither templates nor molecules
    are needed.

    Parameters
    ----------
    source : TiltSeriesSource
        The tilt series and its alignment.
    splines : iterable of CylSpline
        Splines with the radius and the global property `pitch`.
    segment_length : float, default 100.0
        Splines are divided into segments of this length (nm).
    margin : float, default 6.0
        The window around the spline is flat up to the radius plus this distance (nm).
    soft_edge : float, default 12.0
        Width (nm) of the soft edge of the window outside the flat part.
    """
    splines = list(splines)
    if len(splines) == 0:
        raise ValueError("No spline is given.")
    if margin < 0 or soft_edge <= 0:
        raise ValueError(
            f"margin must be non-negative and soft_edge must be positive, got {margin} "
            f"and {soft_edge}."
        )
    ctf = _projection_ctf(source)
    filaments = [
        _Filament2D.create(source, s, ctf, segment_length, margin, soft_edge)
        for s in splines
    ]
    images = _straighten_all(source, filaments)
    rank = tilt_ranks(source.tilt_series.tilt_angles)

    pitches = list[float]()
    samples = list[_Samples]()
    for spl, fil, image in zip(splines, filaments, images, strict=True):
        pitch = spl.props.get_glob(H.pitch)
        pitches.append(float(pitch))
        samples.append(_Samples.create(fil, image, rank, 1 / pitches[-1]))

    inc, err, signals = _fit_increment(samples)
    each = [_fit_increment([s]) for s in samples]
    # power of each tilt image relative to the fitting result at the rank 0
    cross, info, info_freq2 = np.zeros((3, rank.size))
    for s, signal in zip(samples, signals, strict=True):
        weight = signal / s.sd(signal * np.exp(-inc * s.decay)) ** 2
        cross += np.bincount(s.tilt, weight * s.power, rank.size)
        info += np.bincount(s.tilt, weight * signal, rank.size)
        info_freq2 += np.bincount(s.tilt, weight * signal * s.freq2, rank.size)
    ok = info > 0
    power, power_error, power_fit = np.full((3, rank.size), np.nan)
    power[ok] = cross[ok] / info[ok]
    power_error[ok] = 1 / np.sqrt(info[ok])
    power_fit[ok] = np.exp(-inc * rank[ok] * info_freq2[ok] / info[ok] / 2)
    significance = np.sum(power_fit[ok] * cross[ok])
    significance /= math.sqrt(max(np.sum(power_fit[ok] ** 2 * info[ok]), 1e-30))
    return LayerLineFit(
        bfactor_increment=inc,
        bfactor_increment_error=err,
        bfactor_increment_per_spline=np.array([e[0] for e in each]),
        bfactor_increment_per_spline_error=np.array([e[1] for e in each]),
        significance=float(significance),
        pitch=np.array(pitches),
        tilt_angles=np.asarray(source.tilt_series.tilt_angles, dtype=np.float64),
        rank=rank,
        power=power,
        power_error=power_error,
        power_fit=power_fit,
        has_ctf=ctf is not None,
    )


class _Filament2D(NamedTuple):
    """Geometry of a spline projected to the tilt images.

    The straightened 2D images are sampled by the distance along the spline in 3D, so
    that the layer line is always at the reciprocal of the pitch.
    """

    centers: NDArray[np.float64]  # (T, N, 2) in pixel, positions along the spline
    normals: NDArray[np.float64]  # (T, N, 2) unit vectors perpendicular to the spline
    window: NDArray[np.float64]  # (W,) window perpendicular to the spline
    freq_x: NDArray[np.float64]  # (V,) in 1/nm, frequencies perpendicular to the spline
    segments: list[slice]  # (G,) segments along the spline
    cos: NDArray[np.float64]  # (T, G) of the angles between the spline and the images
    ctf_phase: NDArray[np.float64] | None  # (T, G) nm^2, coefficient of freq**2
    ctf_quad: float  # nm^4, coefficient of -freq**4
    ctf_offset: float
    scale: nm

    @classmethod
    def create(
        cls,
        source: TiltSeriesSource,
        spl: CylSpline,
        ctf: ProjectionCTF | None,
        segment_length: nm,
        margin: nm,
        soft_edge: nm,
    ) -> _Filament2D:
        if spl.radius is None:
            raise ValueError("Radius of the spline is not measured yet.")
        ts, scale = source.tilt_series, source.scale
        length = spl.length()
        points = spl.map(np.arange(0, length, scale) / length)
        centers = np.moveaxis(source.project_points(points), 0, 1)
        tangents = np.gradient(centers, axis=1)
        cos = np.maximum(np.linalg.norm(tangents, axis=-1), 1e-6)
        normals = np.stack([-tangents[..., 1], tangents[..., 0]], axis=-1)

        half = spl.radius + margin + soft_edge
        x = np.arange(-math.ceil(half / scale), math.ceil(half / scale) + 1) * scale
        edge = np.clip((half - np.abs(x)) / soft_edge, 0, 1)
        width = x.size * scale

        size = min(math.ceil(segment_length / scale), len(points))
        num = math.ceil((len(points) - size) / (size / 2)) + 1
        starts = np.linspace(0, len(points) - size, num).astype(np.int64)
        segments = [slice(int(s), int(s) + size) for s in starts]
        phase, quad, offset = None, 0.0, 0.0
        if ctf is not None:
            middle = source._to_tilt_series_frame(points[starts + size // 2])
            defocus = ctf.defocus(middle).T * 1000  # (T, G)
            phase = -np.pi * ts.ctf.wave_length * defocus
            quad = np.pi / 2 * ts.ctf.spherical_aberration * 1e6 * ts.ctf.wave_length**3
            offset = math.asin(ts.ctf.amplitude_contrast)
        return cls(
            centers=centers,
            normals=normals / cos[..., np.newaxis],
            window=0.5 - 0.5 * np.cos(np.pi * edge),
            freq_x=np.arange(math.ceil(_MAX_FREQ * width)) / width,
            segments=segments,
            cos=np.stack([cos[:, sl].mean(axis=1) for sl in segments], axis=1),
            ctf_phase=phase,
            ctf_quad=quad,
            ctf_offset=offset,
            scale=scale,
        )

    @property
    def segment_length(self) -> nm:
        return (self.segments[0].stop - self.segments[0].start) * self.scale

    def ctf_squared(self, freq2: NDArray[np.float64]) -> NDArray[np.float64]:
        """CTF**2 at the squared frequencies (T, G, V)."""
        if self.ctf_phase is None:
            return np.ones_like(freq2)
        phase = self.ctf_phase[..., np.newaxis] * freq2 - self.ctf_quad * freq2**2
        return np.sin(phase + self.ctf_offset) ** 2

    def straighten(
        self, image: NDArray[np.float32], tilt: int
    ) -> tuple[NDArray[np.complex64], NDArray[np.bool_]]:
        """Straighten a tilt image and transform it perpendicularly to the spline.

        Returns the Fourier coefficients (N, 2V) at `freq_x` and `-freq_x`, and whether
        the segments (G,) are in the image.
        """
        offsets = np.arange(self.window.size) - self.window.size // 2
        pos = self.centers[tilt][:, np.newaxis]
        pos = pos + self.normals[tilt][:, np.newaxis] * offsets[:, np.newaxis]
        in_image = np.all((pos >= 0) & (pos <= np.array(image.shape) - 1), axis=(1, 2))
        inside = np.array([in_image[sl].all() for sl in self.segments])
        inside &= self.cos[tilt] > _MIN_COS
        if not inside.any():
            return np.zeros((len(pos), self.freq_x.size * 2), np.complex64), inside
        margin = 8  # for the spline filter
        start = np.floor(pos.min(axis=(0, 1))).astype(np.int64) - margin
        stop = np.ceil(pos.max(axis=(0, 1))).astype(np.int64) + margin + 1
        start, stop = np.maximum(start, 0), np.minimum(stop, image.shape)
        region = image[start[0] : stop[0], start[1] : stop[1]]
        coords = np.moveaxis(pos - start, -1, 0)
        out = ndi.map_coordinates(region, coords, np.float32, order=3, mode="nearest")
        freq_x = np.concatenate([self.freq_x, -self.freq_x])
        wave = np.exp(-2j * np.pi * self.scale * offsets[:, np.newaxis] * freq_x)
        wave = (wave * self.window[:, np.newaxis]).astype(np.complex64)
        return (out - out[in_image].mean()) @ wave, inside

    def spectrum(
        self, images: NDArray[np.complex64], freq: float
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        """Power of the straightened images (T, N, 2V) around the frequency `freq`.

        Returns the powers (T, G, M, V) and the shifts (M,) from `freq` in the unit of
        the reciprocal of the segment length. The powers of the both sides of the spline
        are averaged.
        """
        length = self.segment_length
        # The equator (at 0 1/nm) has a strong signal.
        max_shift = min(0.65 * freq, 0.45 / self.scale - freq) * length
        max_shift = min(math.floor(max_shift), _MAX_SHIFT)
        if max_shift < _SIDEBAND[0] + 2 * _PEAK:
            raise ValueError(
                f"The layer line of {1 / freq:.2f} nm cannot be measured, because the "
                f"spline or the segment ({length:.1f} nm) is too short, or the pixel "
                f"size ({self.scale:.3g} nm) is too large."
            )
        shifts = np.arange(-max_shift, max_shift + 1)
        size = self.segments[0].stop - self.segments[0].start
        y = np.arange(size) * self.scale
        wave = np.exp(-2j * np.pi * (freq + shifts[:, np.newaxis] / length) * y)
        wave = (wave * np.hanning(size + 2)[1:-1]).astype(np.complex64)
        powers = np.stack([np.abs(wave @ images[:, sl]) ** 2 for sl in self.segments], axis=1)  # fmt: skip
        positive, negative = np.split(powers.astype(np.float64), 2, axis=-1)
        return (positive + negative) / 2, shifts


class _StraightenedImages(NamedTuple):
    images: NDArray[np.complex64]  # (T, N, 2V)
    inside: NDArray[np.bool_]  # (T, G)


class _Samples(NamedTuple):
    """Powers of the layer line of a spline, averaged over the segments.

    The model is `(design @ profile) * exp(-increment * decay)`.
    """

    power: NDArray[np.float64]  # (K,) after subtraction of the background
    background: NDArray[np.float64]  # (K,)
    relative_sd: NDArray[np.float64]  # (K,) S.D. of the power / total power
    design: NDArray[np.float64]  # (K, P)
    decay: NDArray[np.float64]  # (K,) rank * freq**2 / 2
    freq2: NDArray[np.float64]  # (K,)
    tilt: NDArray[np.int64]  # (K,)
    ncorrelated: float  # number of the correlated neighbors

    @classmethod
    def create(
        cls,
        filament: _Filament2D,
        images: _StraightenedImages,
        rank: NDArray[np.float64],
        freq: float,
    ) -> _Samples:
        spectrum, shifts = filament.spectrum(images.images, freq)
        if not images.inside.any():
            raise ValueError("The spline is not in the tilt images.")
        is_sideband = np.isin(np.abs(shifts), np.arange(_SIDEBAND[0], _SIDEBAND[1] + 1))
        level = np.maximum(spectrum[:, :, is_sideband].mean(axis=(2, 3)), 1e-30)
        ok = images.inside.any(axis=1)
        noise = np.ones(rank.size)
        for t in np.flatnonzero(ok):
            noise[t] = np.median(level[t, images.inside[t]])
        # Segments with stronger noise than the others, such as those overlapping with
        # gold particles, are less weighted.
        weight = np.minimum(noise[:, np.newaxis] / level, 1.0) ** 2 * images.inside
        weight /= np.maximum(weight.sum(axis=1, keepdims=True), 1e-30)

        # the noise is supposed to be the same in all the tilt images
        spectrum = np.einsum("tg,tgmv->tmv", weight, spectrum)
        spectrum /= noise[:, np.newaxis, np.newaxis]
        background = spectrum[:, is_sideband].mean(axis=1)
        background = ndi.gaussian_filter1d(background, 1.5, axis=1, mode="nearest")

        def _peak(center: int) -> NDArray[np.float64]:
            i = center + shifts.size // 2
            return spectrum[:, i - _PEAK : i + _PEAK + 1].mean(axis=1) - background

        # The S.D. is determined from where there is no layer line. It is larger if the
        # number of the segments is smaller.
        neff_inv = np.sum(weight**2, axis=1)
        limit = shifts[-1] - _PEAK
        nulls = [_peak(s) for s in range(-limit, limit + 1) if abs(s) >= _SIDEBAND[0] + _PEAK]  # fmt: skip
        variance = (np.stack(nulls)[:, ok] / background[ok]) ** 2
        variance = np.mean(variance / neff_inv[ok, np.newaxis], axis=(0, 1))
        relative_sd = np.sqrt(neff_inv[:, np.newaxis] * variance)

        # frequency perpendicular to the filament in 3D
        tan2 = 1 / np.clip(filament.cos, _MIN_COS, 1.0) ** 2 - 1
        radial2 = filament.freq_x**2 + (tan2 * freq**2)[..., np.newaxis]  # (T, G, V)
        radial = np.sqrt(radial2)
        # By sampling along the filament in 3D, the power of the signal is 1/cos**2 times
        # larger than that in the image, while that of the noise is 1/cos times larger.
        scale = filament.ctf_squared(radial2 + freq**2)
        scale *= np.sqrt(tan2 + 1)[..., np.newaxis]
        knots = np.arange(0, _MAX_FREQ + _KNOT_INTERVAL, _KNOT_INTERVAL)
        basis = np.abs(radial[..., np.newaxis] - knots) / _KNOT_INTERVAL
        basis = np.maximum(1 - basis, 0) * scale[..., np.newaxis]
        design = np.einsum("tg,tgvp->tvp", weight, basis)
        radial = np.einsum("tg,tgv->tv", weight, radial)

        freq2 = radial**2 + freq**2
        sel = (radial < _MAX_FREQ) & (freq2 < (0.45 / filament.scale) ** 2)
        sel &= ok[:, np.newaxis]
        design = design[sel]
        freq2 = freq2[sel]
        tilt = np.broadcast_to(np.arange(rank.size)[:, np.newaxis], sel.shape)[sel]
        w2 = filament.window**2
        return cls(
            power=_peak(0)[sel],
            background=background[sel],
            relative_sd=relative_sd[sel],
            design=design[:, design.sum(axis=0) > 1e-3],
            decay=rank[tilt] * freq2 / 2,
            freq2=freq2,
            tilt=tilt,
            ncorrelated=float(w2.size * np.sum(w2**2) / np.sum(w2) ** 2),
        )

    def sd(self, signal: NDArray[np.float64]) -> NDArray[np.float64]:
        """S.D. of the power if the expected power of the layer line is `signal`."""
        return self.relative_sd * (self.background + signal)

    def fit_profile(
        self, increment: float, sd: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], float]:
        """Fit the profile for the increment.

        Returns the power of the layer line without the decay, and chi-squared.
        """
        design = self.design * np.exp(-increment * self.decay)[:, np.newaxis]
        profile, norm = nnls(design / sd[:, np.newaxis], self.power / sd)
        return self.design @ profile, float(norm**2)


def _fit_increment(
    samples: list[_Samples],
) -> tuple[float, float, list[NDArray[np.float64]]]:
    """Fit the increment, which is common to all the splines.

    The profiles of the layer line are linear for a given increment, so that only the
    increment has to be searched. The power is not fitted in the log scale because it
    can be negative after subtraction of the background.

    Returns the increment, its error and the powers of the layer line without the decay.
    """

    def _chi2(increment: float) -> float:
        return sum(
            s.fit_profile(increment, sd)[1] for s, sd in zip(samples, sds, strict=True)
        )

    sds = [s.sd(np.zeros_like(s.power)) for s in samples]
    for _ in range(3):
        # The S.D. depends on the signal, so it is updated by the fitting result.
        result = minimize_scalar(_chi2, bounds=_INCREMENT_RANGE, method="bounded")
        increment = float(result.x)
        signals = [
            s.fit_profile(increment, sd)[0] for s, sd in zip(samples, sds, strict=True)
        ]
        sds = [
            s.sd(signal * np.exp(-increment * s.decay))
            for s, signal in zip(samples, signals, strict=True)
        ]

    # error from the curvature of chi-squared
    delta = 20.0
    chi2 = _chi2(increment)
    diff = _chi2(increment + delta) + _chi2(increment - delta) - 2 * chi2
    dof = sum(s.power.size - s.design.shape[1] for s in samples) - 1
    ncorr = np.mean([s.ncorrelated for s in samples])
    error = delta * math.sqrt(2 / max(diff, 1e-6) * ncorr * max(chi2 / dof, 1.0))
    return increment, error, signals


def _straighten_all(
    source: TiltSeriesSource, filaments: list[_Filament2D]
) -> list[_StraightenedImages]:
    """Straighten all the tilt images along the filaments."""
    images = source.tilt_image_source()

    def _run(tilt: int):
        image = images[tilt]
        return [fil.straighten(image, tilt) for fil in filaments]

    results = compute(*[delayed(_run)(t) for t in range(len(images))])
    out = list[_StraightenedImages]()
    for each in zip(*results, strict=True):
        straightened, inside = zip(*each, strict=True)
        out.append(_StraightenedImages(np.stack(straightened), np.stack(inside)))
    return out
