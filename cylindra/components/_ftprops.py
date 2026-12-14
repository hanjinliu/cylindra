from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, NamedTuple

import impy as ip
import numpy as np
import polars as pl
from numpy.typing import NDArray

from cylindra._dask import Delayed, delayed
from cylindra.components._cylinder_params import CylinderParameters
from cylindra.components._peak import FTPeakInfo, PeakDetector
from cylindra.components.spline import SplineConfig
from cylindra.const import Mode, nm
from cylindra.const import PropertyNames as H
from cylindra.cyltransform import get_polar_image, get_polar_image_task
from cylindra.utils import ceilint, floorint, map_coordinates_task, roundint


class LatticeParams(NamedTuple):
    """Lattice parameters."""

    npf: int
    start: int
    spacing: nm
    skew: float
    twist: float
    pitch: nm
    moire_period: nm
    rise_angle: float
    rise_length: nm

    @classmethod
    def from_cylinder_params(cls, cparams: CylinderParameters) -> LatticeParams:
        """Construct lattice parameters from a CylinderParameters object."""
        return cls(
            rise_angle=cparams.rise_angle,
            rise_length=cparams.rise_length,
            pitch=cparams.pitch,
            spacing=cparams.spacing,
            skew=cparams.skew,
            twist=cparams.twist,
            npf=cparams.npf,
            start=cparams.start,
            moire_period=cparams.moire_period,
        )

    def to_polars(self) -> pl.DataFrame:
        """Convert named tuple into a polars DataFrame."""
        return pl.DataFrame([self], schema=self.polars_schema())

    @staticmethod
    def polars_schema() -> list[tuple[str, type[pl.DataType]]]:
        """Return the schema of the polars DataFrame."""
        return [
            (H.npf, pl.UInt8),
            (H.start, pl.Int8),
            (H.spacing, pl.Float32),
            (H.skew, pl.Float32),
            (H.twist, pl.Float32),
            (H.pitch, pl.Float32),
            (H.moire_period, pl.Float32),
            (H.rise, pl.Float32),
            (H.rise_length, pl.Float32),
        ]


def mean_lattice_params(
    df: pl.DataFrame,
    radius: nm,
    rise_sign: Literal[1, -1] = -1,
) -> LatticeParams:
    """Calculate the mean of the local lattice parameters.

    Lattice parameters are mutually dependent and some of them are not linear to the
    others (moire period even diverges and flips its sign around skew = 0), so they
    cannot be averaged independently. Only spacing and twist are averaged, npf and
    start are represented by their modes, and the other parameters are recalculated
    from them.

    Parameters
    ----------
    df : pl.DataFrame
        Local properties with columns of spacing, twist, npf and start.
    radius : nm
        Radius of the cylindric coordinate used for the lattice analysis. Spacing and
        twist do not depend on it, while skew, pitch, moire period and rise do.
    rise_sign : 1 or -1, default -1
        Sign of the rise angle.
    """
    required = [H.spacing, H.twist, H.npf, H.start]
    if missing := [c for c in required if c not in df.columns]:
        raise ValueError(f"Local properties {missing} are not measured yet.")
    cparams = CylinderParameters.solve(
        spacing=df[H.spacing].mean(),
        twist=df[H.twist].mean(),
        npf=df[H.npf].mode().first(),
        start=df[H.start].mode().first(),
        radius=radius,
        rise_sign=rise_sign,
    )
    return LatticeParams.from_cylinder_params(cparams)


class RadialFTProfiles(NamedTuple):
    """Fourier coefficients of the h and v peaks at each radius of a cylindrical image."""

    radius: NDArray[np.float32]
    h_amp: NDArray[np.float32]
    h_phase: NDArray[np.float32]
    v_amp: NDArray[np.float32]
    v_phase: NDArray[np.float32]


def radial_coefficients(
    polar: ip.ImgArray,
    yfreq: float,
    afreq: int,
) -> NDArray[np.complex128]:
    """Fourier coefficients of a polar image at the given frequency for each radius.

    Parameters
    ----------
    polar : ImgArray
        Polar image with axes "rya".
    yfreq : float
        Frequency along y in the unit of the frequency index (can be fractional).
    afreq : int
        Frequency along the angle in the unit of the frequency index.
    """
    arr = np.asarray(polar, dtype=np.float64)
    # mean of each radius is subtracted because the DC component leaks at a
    # fractional frequency.
    arr = arr - arr.mean(axis=(1, 2), keepdims=True)
    ny, na = arr.shape[1:]
    ey = np.exp(-2j * np.pi * yfreq * np.arange(ny) / ny)
    ea = np.exp(-2j * np.pi * afreq * np.arange(na) / na)
    return np.einsum("rya,y,a->r", arr, ey, ea)


def radial_y_profiles(
    polar: ip.ImgArray,
    yfreq: float,
    afreq: int,
) -> NDArray[np.complex128]:
    """Contribution of each (r, y) to the Fourier coefficient at the given frequency.

    Summing the result along y gives `radial_coefficients`.
    """
    arr = np.asarray(polar, dtype=np.float64)
    arr = arr - arr.mean(axis=(1, 2), keepdims=True)
    ny, na = arr.shape[1:]
    ey = np.exp(-2j * np.pi * yfreq * np.arange(ny) / ny)
    ea = np.exp(-2j * np.pi * afreq * np.arange(na) / na)
    return np.einsum("rya,a->ry", arr, ea) * ey[np.newaxis]


def radial_grid(rmin: nm, rmax: nm, scale: nm) -> NDArray[np.float64]:
    """Radii (nm) of the samples of a polar image of the given radius range."""
    rmin_px, rmax_px = rmin / scale, rmax / scale
    n_radius = roundint(rmax_px - rmin_px)  # same as `polar_coords_2d`
    return (np.arange(n_radius) + (rmin_px + rmax_px - n_radius + 1) / 2) * scale


class RadialTemplates(NamedTuple):
    """Complex radial profiles of the h and v peaks used as matched filters."""

    h: NDArray[np.complex128] | None
    v: NDArray[np.complex128] | None

    def resample(
        self, radii_old: NDArray[np.float64], radii_new: NDArray[np.float64]
    ) -> RadialTemplates:
        """Linearly interpolate the templates to new radii (zero outside)."""
        return RadialTemplates(
            h=_interp_complex(radii_new, radii_old, self.h),
            v=_interp_complex(radii_new, radii_old, self.v),
        )


def _interp_complex(
    x: NDArray[np.float64],
    xp: NDArray[np.float64],
    fp: NDArray[np.complex128] | None,
):
    if fp is None:
        return None
    if np.array_equal(x, xp):
        return fp
    return np.interp(x, xp, fp.real, left=0, right=0) + 1j * np.interp(
        x, xp, fp.imag, left=0, right=0
    )


def _normalize(w: NDArray[np.complex128]) -> NDArray[np.complex128]:
    norm = np.sqrt(np.sum(np.abs(w) ** 2))
    if norm == 0:
        return w
    return w / norm


class LatticeParamsCartesian(NamedTuple):
    """Lattice parameters measured in Cartesian coordinates."""

    pitch: nm

    def to_polars(self) -> pl.DataFrame:
        """Convert named tuple into a polars DataFrame."""
        return pl.DataFrame([self], schema=self.polars_schema())

    @staticmethod
    def polars_schema() -> list[tuple[str, type[pl.DataType]]]:
        """Return the schema of the polars DataFrame."""
        return [(H.pitch, pl.Float32)]


class LatticeAnalyzer:
    def __init__(self, config: SplineConfig):
        self._cfg = config

    @property
    def config(self) -> SplineConfig:
        return self._cfg

    def estimate_lattice_params(
        self,
        img: ip.ImgArray | ip.LazyImgArray,
        coords: NDArray[np.float32],
        radius: nm,
        nsamples: int = 8,
    ) -> LatticeParams:
        """Estimate lattice parameters from a Cartesian input."""
        pol = get_polar_image(img, coords, radius)
        return self.estimate_lattice_params_polar(pol, radius, nsamples)

    def estimate_lattice_params_task(
        self,
        img: ip.ImgArray | ip.LazyImgArray,
        coords: NDArray[np.float32],
        radius: nm,
        nsamples: int = 8,
        npf_prior_mean_sd: tuple[float, float] | None = None,
        radial_templates: RadialTemplates | None = None,
    ) -> Delayed[LatticeParams]:
        task = get_polar_image_task(img, coords, radius)
        return self.estimate_lattice_params_polar_delayed(
            task,
            radius,
            nsamples,
            npf_prior_mean_sd=npf_prior_mean_sd,
            radial_templates=radial_templates,
        )

    def estimate_lattice_params_task_cartesian(
        self,
        img: ip.ImgArray | ip.LazyImgArray,
        coords: NDArray[np.float32],
        width: nm,
        nsamples: int = 1,
        mask: NDArray[np.floating] | None = None,
    ) -> Delayed[LatticeParamsCartesian]:
        task = map_coordinates_task(
            img, coords, order=3, mode=Mode.constant, cval=np.mean
        )
        if mask is not None:
            task = task * mask
        return self.estimate_lattice_params_cartesian_task(task, width, nsamples)

    def estimate_lattice_params_polar(
        self,
        img: ip.ImgArray,
        radius: nm,
        nsamples: int = 8,
        npf_prior_mean_sd: tuple[float, float] | None = None,
        radial_templates: RadialTemplates | None = None,
    ) -> LatticeParams:
        """Estimate lattice parameters from a cylindric input.

        If `radial_templates` is given, the peaks are detected by the coherent sum of
        the Fourier coefficients along the radius (see `PeakDetector`).
        """
        img = img - float(img.mean())  # normalize.
        if radial_templates is None:
            radial_templates = RadialTemplates(None, None)
        peak_det = PeakDetector(img, nsamples=nsamples)
        peakh = self.get_peak_h(
            peak_det,
            img,
            radius,
            npf_prior_mean_sd=npf_prior_mean_sd,
            radial_weight=radial_templates.h,
        )
        peakv = self.get_peak_v(
            peak_det, img, peakh.a, radial_weight=radial_templates.v
        )

        cparams = self.get_params(img, peakh, peakv, radius)
        return LatticeParams.from_cylinder_params(cparams)

    def estimate_r_profiles_polar(
        self,
        img: ip.ImgArray,
        radius: nm,
        nsamples: int = 8,
        npf_prior_mean_sd: tuple[float, float] | None = None,
    ) -> RadialFTProfiles:
        """Radial profiles of the h and v peaks of a cylindric input.

        The peaks are detected in the same way as `estimate_lattice_params_polar`.
        `radius` must be the center of the radial range of the image.
        """
        img = img - float(img.mean())
        peak_det = PeakDetector(img, nsamples=nsamples)
        peakh = self.get_peak_h(
            peak_det, img, radius, npf_prior_mean_sd=npf_prior_mean_sd
        )
        peakv = self.get_peak_v(peak_det, img, peakh.a)
        nr = img.shape.r
        h = radial_coefficients(img, peakh.y, roundint(peakh.a))
        v = radial_coefficients(img, peakv.y, roundint(peakv.a))

        return RadialFTProfiles(
            radius=radius + (np.arange(nr) - (nr - 1) / 2) * img.scale.r,
            h_amp=np.abs(h),
            h_phase=np.angle(h),
            v_amp=np.abs(v),
            v_phase=np.angle(v),
        )

    estimate_r_profiles_polar_delayed = delayed(estimate_r_profiles_polar)

    def estimate_r_profiles_task(
        self,
        img: ip.ImgArray | ip.LazyImgArray,
        coords: NDArray[np.floating],
        radius: nm,
        nsamples: int = 8,
        npf_prior_mean_sd: tuple[float, float] | None = None,
    ) -> Delayed[RadialFTProfiles]:
        task = get_polar_image_task(img, coords, radius)
        return self.estimate_r_profiles_polar_delayed(
            task,
            radius,
            nsamples,
            npf_prior_mean_sd=npf_prior_mean_sd,
        )

    def get_peak_detector(self, img: ip.ImgArray, nsamples: int = 8) -> PeakDetector:
        img = img - float(img.mean())  # normalize.
        return PeakDetector(img, nsamples=nsamples)

    estimate_lattice_params_polar_delayed = delayed(estimate_lattice_params_polar)

    def estimate_lattice_params_cartesian(
        self,
        img: ip.ImgArray,
        width: nm,
        nsamples: int = 1,
    ) -> LatticeParamsCartesian:
        img = img - float(img.mean())  # normalize.
        x_center = (img.shape.x - 1) / 2
        radius = width / img.scale.x / 2
        x0 = int(x_center - radius)
        x1 = ceilint(x_center + radius + 1)
        img_in = img[:, :, x0:x1].mean(axis=2, keepdims=True)
        img_in.axes = "rya"
        img_in.set_scale(r=img.scale.z, y=img.scale.y, a=1.0)
        peak_det = PeakDetector(img_in, nsamples=nsamples)
        peakv = peak_det.get_peak(**self._params_v_cartesian(img_in))
        return LatticeParamsCartesian(img.scale.y / peakv.yfreq)

    estimate_lattice_params_cartesian_task = delayed(estimate_lattice_params_cartesian)

    # y-axis
    # ^           + <- peakv
    # |
    # |  +      +      + <- peakh
    # |
    # |       +
    # +--------------------> a-axis

    # Transformation around `peakh``.
    # This analysis measures skew angle and protofilament number.

    def get_peak_h(
        self,
        peak_det: PeakDetector,
        img: ip.ImgArray,
        radius: nm,
        npf_prior_mean_sd: tuple[float, float] | None = None,
        radial_weight: NDArray[np.complexfloating] | None = None,
    ):
        return peak_det.get_peak(
            **self._params_h(img, radius),
            a_prior_mean_sd=npf_prior_mean_sd,
            radial_weight=radial_weight,
        )

    def get_peak_v(
        self,
        peak_det: PeakDetector,
        img: ip.ImgArray,
        npf: float,
        radial_weight: NDArray[np.complexfloating] | None = None,
    ):
        return peak_det.get_peak(
            **self._params_v(img, npf), radial_weight=radial_weight
        )

    def estimate_radial_templates(
        self,
        img: ip.ImgArray,
        radius: nm,
        exclude: Iterable[tuple[nm, nm]],
        nsamples: int = 8,
        npf_prior_mean_sd: tuple[float, float] | None = None,
    ) -> list[RadialTemplates | None]:
        """Radial profiles of the h and v peaks of a straightened cylindric image.

        The peaks are detected in the whole image, and the radial profiles are
        calculated without the given ranges of y (leave-one-out), so that the noise of
        a local image is not included in its own template.

        Parameters
        ----------
        img : ImgArray
            Straightened cylindric image (axes "rya").
        radius : nm
            Radius used for the peak detection.
        exclude : iterable of (nm, nm)
            Ranges of y (in nm from the start of the image) to be excluded. A template
            is returned for each range. None is returned if the rest of the image is
            shorter than the excluded range.
        """
        img = img - float(img.mean())
        peak_det = PeakDetector(img, nsamples=nsamples)
        peakh = self.get_peak_h(
            peak_det, img, radius, npf_prior_mean_sd=npf_prior_mean_sd
        )
        peakv = self.get_peak_v(peak_det, img, peakh.a)
        prof_h = radial_y_profiles(img, peakh.y, roundint(peakh.a))
        prof_v = radial_y_profiles(img, peakv.y, roundint(peakv.a))
        y = np.arange(img.shape.y) * img.scale.y
        out = list[RadialTemplates | None]()
        for y0, y1 in exclude:
            keep = (y < y0) | (y1 < y)
            if np.sum(keep) * img.scale.y < y1 - y0:
                out.append(None)
                continue
            out.append(
                RadialTemplates(
                    h=_normalize(prof_h[:, keep].sum(axis=1)),
                    v=_normalize(prof_v[:, keep].sum(axis=1)),
                )
            )
        return out

    def get_ps_h(self, peak_det: PeakDetector, img: ip.ImgArray, radius: nm):
        return peak_det.get_local_power_spectrum(**self._params_h(img, radius))

    def get_ps_v(self, peak_det: PeakDetector, img: ip.ImgArray, npf: float):
        return peak_det.get_local_power_spectrum(**self._params_v(img, npf))

    def _params_h(self, img: ip.ImgArray, radius: nm):
        spacing_arr = self._cfg.spacing_range.asarray()[np.newaxis]
        y_factor = np.abs(radius / spacing_arr / img.shape.a * img.shape.y)
        tan_twist_min, tan_twist_max = (
            math.tan(math.radians(s)) for s in self._cfg.twist_range.aslist()
        )
        npf_min_max = self._cfg.npf_range.asarray()
        return {
            "range_y": (
                np.min(tan_twist_min * y_factor * npf_min_max),
                np.max(tan_twist_max * y_factor * npf_min_max),
            ),
            "range_a": self.get_arange(img),
            "up_y": max(int(21600 / img.shape.y), 1),
            "up_a": 20,
        }

    def _params_v(self, img: ip.ImgArray, npf: float):
        tan_rise_min, tan_rise_max = (
            math.tan(math.radians(s)) for s in self._cfg.rise_range.aslist()
        )
        ya_scale_ratio = img.scale.y / img.scale.a
        _y_min = img.shape.y * img.scale.y / self._cfg.spacing_range.max
        _y_max = img.shape.y * img.scale.y / self._cfg.spacing_range.min
        _a_min = _y_max * tan_rise_min * img.shape.a / img.shape.y / ya_scale_ratio
        _a_max = _y_min * tan_rise_max * img.shape.a / img.shape.y / ya_scale_ratio
        _a_min, _a_max = sorted(
            [_a_min * self._cfg.rise_sign, _a_max * self._cfg.rise_sign]
        )
        return {
            "range_y": (_y_min, _y_max),
            "range_a": (
                floorint(max(-npf / 2, _a_min)),
                ceilint(min(npf / 2, _a_max)) + 1,
            ),
            "up_y": max(int(6000 / img.shape.y), 1),
            "up_a": 20,
        }

    def _params_v_cartesian(self, img: ip.ImgArray):
        _y_min = img.shape.y * img.scale.y / self._cfg.spacing_range.max
        _y_max = img.shape.y * img.scale.y / self._cfg.spacing_range.min
        # image is projected along x-axis before peak detection, so a-axis range is [0, 1]
        return {
            "range_y": (_y_min, _y_max),
            "range_a": (0, 1),
            "up_y": max(int(6000 / img.shape.y), 1),
            "up_a": 1,
        }

    def get_params(
        self,
        img: ip.ImgArray,
        peakh: FTPeakInfo,
        peakv: FTPeakInfo,
        radius: nm,
    ) -> CylinderParameters:
        npf_f = peakh.a
        npf = roundint(npf_f)
        start_f = peakv.a
        start = roundint(start_f)

        pitch = _safe_div(img.scale.y, peakv.yfreq)
        moire_period = _safe_div(img.scale.y, peakh.yfreq)

        # NOTE: Values dependent on peak{x}.afreq are not stable against radius change.
        # peak{x}.afreq * radius is stable. r-dependent ones are marked as "f(r)" here.
        return CylinderParameters(
            radius=radius,
            pitch=pitch,
            moire_period=moire_period,
            npf=npf,
            start_raw=start,
            rise_sign=self._cfg.rise_sign,
        )

    def params_to_peaks(
        self,
        img: ip.ImgArray,
        params: CylinderParameters,
    ) -> tuple[FTPeakInfo, FTPeakInfo]:
        # `img` is only used for scale and shape.
        ya_scale_ratio = img.scale.y / img.scale.a
        tan_skew = math.tan(math.radians(params.skew))
        peakv = FTPeakInfo(
            y=img.scale.y / params.pitch * img.shape.y,
            a=params.start * params.rise_sign,
            shape=img.shape,
        )
        peakh = FTPeakInfo(
            y=tan_skew * ya_scale_ratio * params.npf / img.shape.a * img.shape.y,
            a=params.npf,
            shape=img.shape,
        )
        return peakh, peakv

    def get_yrange(self, img: ip.ImgArray) -> tuple[int, int]:
        """Get the range of y-axis in the polar image."""
        ylength_nm = img.shape.y * img.scale.y
        return (
            ceilint(ylength_nm / self._cfg.spacing_range.max) - 1,
            ceilint(ylength_nm / self._cfg.spacing_range.min),
        )

    def get_arange(self, img: ip.ImgArray) -> tuple[int, int]:
        """Get the range of a-axis in the polar image."""
        return self._cfg.npf_range.min, self._cfg.npf_range.max + 1

    def mask_spectra(self, polar: ip.ImgArray) -> ip.ImgArray:
        """Mask the spectra of the polar image."""
        polar_ft = polar.fft(shift=False, dims="rya")
        mask = ip.zeros(polar.shape, dtype=np.bool_, axes="rya")
        mask[ip.slicer.y[slice(*self.get_yrange(polar))]] = True
        mask[ip.slicer.a[slice(*self.get_arange(polar))]] = True
        polar_ft[~mask] = 0.0
        return polar_ft.ifft(shift=False, dims="rya")


@dataclass
class ClockwiseResult:
    clockwise: bool
    power_spectrum: ip.ImgArray


def is_clockwise(
    cfg: SplineConfig,
    polar: ip.ImgArray,
    mask_freq: bool = True,
    npf: int | None = None,
) -> ClockwiseResult:
    """Check if the polar image has clockwise slew.

    This function is used for determining the polarity of the cylinder.
    """
    if mask_freq:
        polar = LatticeAnalyzer(cfg).mask_spectra(polar)
    img_flat = polar.mean(axis="y")

    if npf is None:
        # if the global properties are already calculated, use it
        # otherwise, calculate the number of PFs from the power spectrum
        ft = img_flat.fft(shift=False, dims="ra")
        pw = ft.real**2 + ft.imag**2
        img_pw = np.mean(pw, axis=0)
        npf = np.argmax(img_pw[cfg.npf_range.asslice()]) + cfg.npf_range.min

    pw_peak_2d = img_flat.local_power_spectra(
        key=ip.slicer.a[npf - 1 : npf + 2],
        upsample_factor=20,
        dims="ra",
    )
    pw_peak = pw_peak_2d.mean(axis="a")
    r_argmax = np.argmax(pw_peak)
    out = r_argmax - (pw_peak.size + 1) // 2 <= 0

    return ClockwiseResult(
        clockwise=out,
        power_spectrum=pw_peak_2d,
    )


def _safe_div(a, b):
    if b == 0:
        return -float("inf") if a < 0 else float("inf")
    return a / b
