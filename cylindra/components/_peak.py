from __future__ import annotations

from typing import NamedTuple

import impy as ip
import numpy as np
from numpy.typing import NDArray
from scipy import ndimage as ndi

from cylindra.utils import ceilint, floorint


def int_translate(img: ip.ImgArray, shift: int, axis: str = "a") -> ip.ImgArray:
    """Translate the image by integer pixels in the given axis."""
    if shift == 0:
        return img
    sl = ip.slicer(axis)
    img0 = img[sl[shift:]]
    img1 = img[sl[:shift]]
    return np.concatenate([img0, img1], axis=-1)


class PeakDetector:
    """A power spectrum peak detector for a given image.

    With upsampling, the time-shift law is broken. This is problematic for cylindrical
    coordinate system. By using nsamples larger than 1, we can average out the bias.
    """

    def __init__(self, img: ip.ImgArray, nsamples: int = 8):
        self._img = img
        self._nsamples = nsamples

    def dft(
        self,
        key,
        upsample_factor: int,
        radial_weight: NDArray[np.complexfloating] | None = None,
    ) -> ip.ImgArray:
        """Run discrete Fourier transform on the image with averaging over samples."""
        if radial_weight is not None:
            return self._dft_weighted(key, upsample_factor, radial_weight)
        power_spectra = []
        sample_slope = self._img.shape.a / self._nsamples
        for i in range(self._nsamples):
            img = int_translate(self._img, int(sample_slope * i))
            pw = img.local_power_spectra(
                key=key,
                upsample_factor=upsample_factor,
                dims="rya",
            ).mean(axis="r")
            power_spectra.append(pw)
        return np.stack(power_spectra, axis=0).mean(axis=0)

    def _dft_weighted(
        self,
        key,
        upsample_factor: list[int],
        radial_weight: NDArray[np.complexfloating],
    ) -> ip.ImgArray:
        weight_conj = np.asarray(radial_weight, dtype=np.complex128).conj()
        if weight_conj.shape != (self._img.shape.r,):
            raise ValueError(
                f"Shape of radial weight {weight_conj.shape} does not match the number "
                f"of radial samples {self._img.shape.r}."
            )
        power_spectra = []
        sample_slope = self._img.shape.a / self._nsamples
        for i in range(self._nsamples):
            img = int_translate(self._img, int(sample_slope * i))
            coefs = img.local_dft(
                key=key,
                upsample_factor=upsample_factor[1:],
                dims="ya",
            )
            coh = np.tensordot(weight_conj, np.asarray(coefs), axes=(0, 0))
            power_spectra.append(coh.real**2 + coh.imag**2)
        out = np.stack(power_spectra, axis=0).mean(axis=0)
        return ip.asarray(out.astype(np.float32), axes="ya")

    def get_peak(
        self,
        range_y: tuple[float, float],
        range_a: tuple[float, float],
        up_y: int = 1,
        up_a: int = 1,
        *,
        a_prior_mean_sd: tuple[float, float] | None = None,
        radial_weight: NDArray[np.complexfloating] | None = None,
    ):
        """Get the peak in the power spectrum of the image in subpixel precision.

        This method runs a local power spectrum for the given area and returns the
        peak info.

        Parameters
        ----------
        range_y : (float, float)
            Range of power spectrum analysis in y-direction.
        range_a : (float, float)
            Range of power spectrum analysis in a-direction.
        up_y : int, default 1
            Upsampling factor in y-direction.
        up_a : int, default 1
            Upsampling factor in a-direction.
        a_prior_mean_sd : (float, float), optional
            Gaussian prior of the peak position in a-direction.
        radial_weight : complex array, optional
            Expected radial profile of the peak. If given, the Fourier coefficients
            are summed coherently along the radius with this weight.

        Returns
        -------
        PeakInfo
            The peak info object.
        """
        ps, y0, a0 = self._local_ps_and_offset(
            range_y, range_a, up_y, up_a, radial_weight=radial_weight
        )
        if a_prior_mean_sd is not None:
            # apply prior
            mean, sd = a_prior_mean_sd
            _x = (np.arange(ps.shape[1]) + a0) / up_a
            factor = np.exp(-0.5 * ((_x - mean) / sd) ** 2)
            ps *= factor[np.newaxis]
        ymax, amax = np.unravel_index(np.argmax(ps), ps.shape)
        (ymaxsub, amaxsub), value = find_peak(ps, index=(ymax, amax), nrepeat=1)
        return FTPeakInfo(
            ymaxsub + y0,
            amaxsub + a0,
            (self._img.shape.y, self._img.shape.a),
            (up_y, up_a),
        )

    def get_local_power_spectrum(
        self,
        range_y: tuple[float, float],
        range_a: tuple[float, float],
        up_y: int = 1,
        up_a: int = 1,
        *,
        radial_weight: NDArray[np.complexfloating] | None = None,
    ) -> ip.ImgArray:
        """Get the up-sampled local power spectruc of this peak."""
        return self._local_ps_and_offset(
            range_y, range_a, up_y, up_a, radial_weight=radial_weight
        )[0]

    def _local_ps_and_offset(
        self,
        range_y: tuple[float, float],
        range_a: tuple[float, float],
        up_y: int = 1,
        up_a: int = 1,
        *,
        radial_weight: NDArray[np.complexfloating] | None = None,
    ) -> tuple[ip.ImgArray, float, float]:
        y0i, y1i, y_pad0, y_pad1 = _get_boundary(range_y, up_y)
        a0i, a1i, a_pad0, a_pad1 = _get_boundary(range_a, up_a)
        ps0 = self.dft(
            key=ip.slicer.y[y0i:y1i].a[a0i:a1i],
            upsample_factor=[1, up_y, up_a],
            radial_weight=radial_weight,
        )
        ylen, alen = ps0.shape.y, ps0.shape.a
        ps = ps0[y_pad0 : ylen - y_pad1, a_pad0 : alen - a_pad1]
        return ps, y0i * up_y + y_pad0, a0i * up_a + a_pad0


def _get_boundary(rng: tuple[float, float], up_y: int):
    # 0   y0i  y0      y1  y_pad1
    # |-----|--|--------|--|----->
    y0, y1 = rng
    y0i, y1i = floorint(y0), ceilint(y1)
    y1i = max(y1i, y0i + 1)
    # these should be >0
    y_pad0 = ceilint((y0 - y0i) * up_y)
    y_pad1 = floorint((y1i - y1) * up_y)
    return y0i, y1i, y_pad0, y_pad1


class FTPeakInfo:
    """Peak info object that will be returned by PeakDetector.get_peak"""

    def __init__(
        self,
        y: float,
        a: float,
        shape: tuple[int, int],
        upsampling: tuple[int, int] = (1, 1),
    ):
        self._y_abs = y
        self._a_abs = a
        self._shape = shape
        self._upsampling = upsampling

    @property
    def y(self) -> float:
        """The y peak position in subpixel unit."""
        return self._y_abs / self._upsampling[0]

    @property
    def a(self) -> float:
        """The a peak position in subpixel unit."""
        return self._a_abs / self._upsampling[1]

    @property
    def yfreq(self) -> float:
        """The y peak frequency."""
        size = self._shape[0] * self._upsampling[0]
        return get_fftfreq(self._y_abs, size)

    @property
    def afreq(self) -> float:
        """The a peak frequency."""
        size = self._shape[1] * self._upsampling[1]
        return get_fftfreq(self._a_abs, size)

    def shift_to_center(self) -> FTPeakInfo:
        """Shift the peak to the center of the image."""
        fcenter0 = (self._shape[0] * self._upsampling[0] - 1) // 2 + 1
        y1 = self._y_abs + fcenter0
        if y1 >= self._shape[0] * self._upsampling[0]:
            y1 -= self._shape[0] * self._upsampling[0]
        return FTPeakInfo(
            shift_to_center(self._y_abs, self._shape[0] * self._upsampling[0]),
            shift_to_center(self._a_abs, self._shape[1] * self._upsampling[1]),
            self._shape,
            self._upsampling,
        )


def get_fftfreq(f: float, size: int) -> float:
    """Equivalent to np.fft.fftfreq(size)[f] but allow f to be float."""
    fcenter = (size - 1) // 2 + 1
    if f < fcenter:
        return f / size
    else:
        return (f - fcenter - size // 2) / size


def shift_to_center(idx: int, size: int):
    fcenter = size // 2
    pos = idx + fcenter
    if pos >= size:
        pos -= size
    return pos


class NDPeak(NamedTuple):
    """A peak in a nD array."""

    pos: tuple[float, ...]
    value: float


def find_peak(
    arr: NDArray[np.float32],
    index: NDArray[np.float32] | None = None,
    nrepeat: int = 3,
    n: int = 11,
    dx: float = 0.45,
) -> NDPeak:
    """Iteratively sample sub-meshes to find the peak of 3D array."""
    if index is None:
        index = np.unravel_index(np.argmax(arr), arr.shape)
    argmax = index
    if nrepeat > 0:
        value = 0.0
        arr_filt = ndi.spline_filter(arr, output=np.float32, mode="reflect")
        for _ in range(nrepeat):
            argmax, value = _find_peak_once(arr_filt, argmax, arr.shape, dx=dx, n=n)
            dx /= n
    else:
        value = arr[tuple(argmax)]
    return NDPeak(tuple(argmax), value)


def _find_peak_once(
    arr: NDArray[np.float32],
    index: NDArray[np.float32],
    shape: tuple[int, ...],
    dx: float = 1.0,
    n: int = 11,
):
    # width of the mesh subpixels is 2 * dx / n
    mesh = np.stack(
        np.meshgrid(
            *[np.linspace(-dx + x, dx + x, n, dtype=np.float32) for x in index],
            indexing="ij",
        ),
        axis=0,
    )

    mapped = ndi.map_coordinates(
        arr,
        mesh,
        order=3,
        mode="reflect",
        prefilter=False,
    )
    argmax = np.unravel_index(np.argmax(mapped), mapped.shape)
    value = mapped[argmax]
    center = (np.array(mapped.shape) - 1) / 2
    argmax_centered = np.array(argmax, dtype=np.float32) - center
    peak = argmax_centered * 2 * dx / (n - 1) + index
    peak = np.minimum(peak, np.array(shape) - 1)
    peak = np.maximum(peak, 0.0)
    return peak, value


def find_centroid_peak(
    prof: NDArray[np.float32],
    inner: float,
    outer: float,
    upsample: int = 32,
) -> float:
    """Find the peak of a 1D profile at subpixel precision by windowed centroid.

    Starting from the maximum, the centroid of the profile in the window
    ``[c - inner, c + outer]`` around the current estimate ``c`` is computed
    repeatedly until it converges. The minimum in the window is subtracted
    before taking the centroid.

    The profile is interpolated by cubic spline and integrated over the window,
    so that the window edges move continuously with ``c``. A window made of whole
    samples makes the result depend on where the peak falls on the sampling grid
    (up to ~0.1 px when the window is only a few samples wide).

    Parameters
    ----------
    prof : (N,) array
        The 1D profile.
    inner, outer : float
        Width of the window below and above the peak, in samples.
    upsample : int, default 32
        Number of integration points per sample.

    Returns
    -------
    float
        The peak position in samples.
    """
    prof = np.asarray(prof, dtype=np.float64)
    if not np.all(np.isfinite(prof)):
        raise ValueError("Profile contains non-finite values.")
    nmax = prof.size - 1
    coef = ndi.spline_filter1d(prof, order=3, mode="mirror")
    c = float(np.argmax(prof))
    for count in range(1, 101):
        xmin, xmax = max(c - inner, 0.0), min(c + outer, nmax)
        x = np.linspace(xmin, xmax, ceilint((xmax - xmin) * upsample) + 1)
        y = ndi.map_coordinates(coef, [x], order=3, mode="mirror", prefilter=False)
        y -= y.min()
        y[0] /= 2  # trapezoidal rule
        y[-1] /= 2
        c_new = float(np.sum(x * y) / np.sum(y))
        if not np.isfinite(c_new):
            raise ValueError(f"Centroid encountered NaN in the {count}-th trial.")
        if abs(c_new - c) < 1e-4:
            break
        c = c_new
    return c_new
