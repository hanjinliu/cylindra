from __future__ import annotations

from typing import NamedTuple

import impy as ip
import numpy as np
from impy.arrays.imgarray import wave_num
from impy.axes import Axes
from impy.utils.slicer import solve_slicer
from numpy.typing import NDArray
from scipy import ndimage as ndi

from cylindra.utils import ceilint, floorint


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
        upsample_factor: list[int],
        radial_weight: NDArray[np.complexfloating] | None = None,
    ) -> ip.ImgArray:
        """Power spectrum of the "ya" plane averaged over samples and radii.

        `key` is the region in the Fourier space before upsampling. The samples are the
        images rotated in the a-direction. The powers are summed along the radius, or
        the coefficients are summed with `radial_weight` if given.
        """
        img = np.asarray(self._img, dtype=np.float32)  # (r, y, a)
        nr, ny, na = img.shape
        sl_y, sl_a = solve_slicer(key, Axes("rya"), img.shape)[1:]
        ky = wave_num(sl_y, ny, upsample_factor[1]).ravel()
        ka = wave_num(sl_a, na, upsample_factor[2]).ravel()

        # DFT along y does not depend on the rotation.
        exp_y = _dft_kernel(ky, ny)
        img_t = np.ascontiguousarray(img.transpose(0, 2, 1))  # (r, a, y)
        ft_y = np.empty((nr, na, ky.size), dtype=np.complex64)
        ft_y.real = img_t @ exp_y.real
        ft_y.imag = img_t @ exp_y.imag
        ft_y = ft_y.transpose(0, 2, 1)
        if radial_weight is not None:
            weight = np.asarray(radial_weight, dtype=np.complex64)
            if weight.shape != (nr,):
                raise ValueError(
                    f"Shape of radial weight {weight.shape} does not match the number "
                    f"of radial samples {nr}."
                )
            ft_y = np.tensordot(weight.conj(), ft_y, axes=(0, 0))[np.newaxis]

        # Rotation by `s` pixels moves the pixels before `s` to the end of the image. In
        # the Fourier space (except for the phase, which does not affect the power), it
        # is the multiplication of `exp(-2 * pi * i * ka)` to the DFT of these pixels.
        # Therefore, all the samples are calculated from the DFT of the blocks between
        # the rotations. This factor is not 1 because `ka` is not integer if upsampled.
        exp_a = _dft_kernel(ka, na)
        wrap = np.exp(-2j * np.pi * np.mod(ka, 1.0)).astype(np.complex64) - 1
        starts = [int(na / self._nsamples * i) for i in range(self._nsamples)]
        blocks = [
            np.ascontiguousarray(ft_y[..., start:stop]) @ exp_a[start:stop]
            for start, stop in zip(starts, starts[1:] + [na], strict=True)
        ]
        ft_all = np.sum(blocks, axis=0)
        ft_moved = np.zeros_like(ft_all)
        power = np.zeros(ft_all.shape, dtype=np.float32)
        # This array is large. Reallocating it in the loop is slow, especially when this
        # method is called in many threads.
        ft = np.empty_like(ft_all)
        real, imag = ft.real, ft.imag  # views
        for block in blocks:
            np.multiply(wrap, ft_moved, out=ft)
            ft += ft_all
            # calculate the power in place
            np.square(real, out=real)
            np.square(imag, out=imag)
            real += imag
            power += real
            ft_moved += block
        out = ip.asarray(power.sum(axis=0) / self._nsamples, axes="ya")
        return out.set_scale(y=self._img.scale.y, a=self._img.scale.a)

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


def _dft_kernel(freq: NDArray[np.floating], size: int) -> NDArray[np.complex64]:
    """The (size, freq.size) matrix of DFT at the frequencies in pixel."""
    # phases are wrapped to [0, 1) to minimize the floating error
    phase = np.mod(np.arange(size)[:, np.newaxis] * freq / size, 1.0)
    return np.exp(-2j * np.pi * phase).astype(np.complex64)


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
