"""Projection of molecules in Fourier space, for the simulation of tilt series."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Callable, Iterable

import numpy as np
from numpy.typing import NDArray
from scipy import fft as sfft

from cylindra._cylindra_ext import extract_central_slices
from cylindra._dask import compute, delayed
from cylindra.const import nm

if TYPE_CHECKING:
    from acryo import Molecules
    from acryo.ctf import CTFModel

# Number of the extra samples on each side of the DFT, needed by the cubic kernel
_MARGIN = 2

# The CTF is calculated at every 5 nm of the depth. The error of the phase is less than
# 0.02 rad at 1 nm resolution (300 kV).
_DEPTH_STEP = 5.0
# Signals finer than 0.5 nm are ignored to determine the size of the delocalization.
_MAX_DELOCALIZED_FREQ = 2.0

# The golden ratio, for the Fibonacci lattice on the sphere
_GOLDEN = (1.0 + math.sqrt(5.0)) / 2
# The real root of g**4 = g + 1, for the R3 sequence (M. Roberts)
_R3_BASE = 1.2207440846057594753616853


class TemplateProjector:
    """Projection of a template by extracting the central slices of its 3D DFT.

    The DFT of the template is interpolated with the cubic B-spline kernel (Fourier
    slice theorem). The template is padded to twice the size, and divided by the
    Fourier transform of the kernel in advance.

    Parameters
    ----------
    template : 3D array
        Template image of any shape, which is rotated around its center
        ``(shape - 1) / 2``.
    margin : float, default 0.0
        Distance in pixels that the signals of the template are delocalized by the
        `transfer` argument of `project`. The size of the projections is increased if
        needed.
    """

    def __init__(self, template: NDArray[np.float32], margin: float = 0.0):
        template = np.asarray(template, dtype=np.float32)
        size = max(template.shape)
        half = max(size, math.ceil(size / 2 + margin))
        half = sfft.next_fast_len(half, real=True)
        self._size = n = half * 2
        shape = np.array(template.shape)
        start = half - shape // 2
        padded = np.zeros((n, n, n), dtype=np.float32)
        padded[tuple(map(slice, start, start + shape))] = template
        kernel_ft = (np.sinc((np.arange(n) - half) / n) ** 4).astype(np.float32)
        padded /= kernel_ft[:, np.newaxis, np.newaxis]
        padded /= kernel_ft[:, np.newaxis]
        padded /= kernel_ft
        # center of the template from the origin of the DFT
        self._center = start + (shape - 1) / 2 - half
        self._dft = _extend_rfft(sfft.rfftn(sfft.ifftshift(padded), workers=-1))

    @property
    def size(self) -> int:
        """Size of the projections, which is large enough for any rotation."""
        return self._size

    def project(
        self,
        matrices: NDArray[np.floating],
        shifts: NDArray[np.floating],
        transfer: NDArray[np.floating] | None = None,
    ) -> NDArray[np.float32]:
        """Project the template along the z axis.

        Parameters
        ----------
        matrices : (M, 3, 3) array
            Rotation matrices that map the zyx coordinates of the projections to those
            of the template.
        shifts : (M, 2) array
            Positions of the template center from the center ``size // 2`` of the
            projections, in pixel.
        transfer : ([M, ]size, size // 2 + 1) array, optional
            Filters multiplied to the `rfft2` of the projections, such as the CTF.

        Returns
        -------
        (M, size, size) array
            Projections, that is, the sums of the voxels along the z axis.
        """
        n = self._size
        origins = n // 2 + shifts - (self._center @ matrices)[:, 1:]
        slices = extract_central_slices(
            self._dft,
            np.ascontiguousarray(matrices, dtype=np.float32),
            np.ascontiguousarray(origins, dtype=np.float64),
        )
        if transfer is not None:
            slices *= transfer
        return sfft.irfft2(slices, s=(n, n), overwrite_x=True)


def project_molecules(
    components: Iterable[tuple[Molecules, NDArray[np.float32]]],
    degrees: Iterable[float],
    shape: tuple[int, int, int],
    scale: nm,
    ctf: CTFModel | None = None,
    bfactors: NDArray[np.floating] | None = None,
) -> NDArray[np.float32]:
    """Project molecules to the tilt images around the y axis.

    This function is in the same frame as `acryo.TomogramSimulator.simulate_tilt_series`
    (the voxel `i` of the tomogram is at `i * scale`, and the center of the tomogram is
    projected to the center of the images), but is faster and more accurate, as the
    templates are projected in Fourier space.

    Parameters
    ----------
    components : iterable of (Molecules, 3D array)
        Molecules and the template images in the pixel size of `scale`.
    degrees : iterable of float
        Tilt angles in degree.
    shape : (int, int, int)
        Shape of the tomogram. Molecules outside the tomogram are also projected.
    scale : nm
        Pixel size of the templates and the tilt series.
    ctf : CTFModel, optional
        If given, the CTF is applied to the projection of each molecule with the
        defocus at its depth. The defocus of `ctf` is that of the center of the
        tomogram. See `_DepthCTF` for the direction of the depth.
    bfactors : (N,) array, optional
        B-factor of each tilt image in nm^2. The projections are multiplied by
        `exp(-bfactor * freq**2 / 4)` in Fourier space, whether `ctf` is given or not.

    Returns
    -------
    (N, Y, X) array
        Simulated tilt series.
    """
    tilts = _tilt_matrices(degrees)
    if bfactors is None:
        bfactors = np.zeros(len(tilts))
    center = (np.array(shape) - 1) / 2
    out = np.zeros((len(tilts), *shape[1:]), dtype=np.float32)
    for mole, template in components:
        if mole.count() == 0:
            continue
        coords = (mole.pos / scale - center) @ tilts  # (N, M, 3), frame of the images
        inv_rotations = mole.rotator.inv().as_matrix()
        margin = _blur_size(np.max(bfactors)) / scale
        if ctf is None:
            projector = TemplateProjector(template, margin=margin)
            transfers = [None] * len(tilts)
        else:
            depth_ctf = _DepthCTF(ctf, coords[:, :, 0] * scale)
            margin += depth_ctf.delocalization(scale) / scale
            projector = TemplateProjector(template, margin=margin)
            transfers = depth_ctf.transfers(projector.size, scale)
        freq = _rfft_freq(projector.size, scale)
        transfers = [
            _with_envelope(transfer, bfactor, freq)
            for transfer, bfactor in zip(transfers, bfactors, strict=True)
        ]
        tasks = [
            delayed(_project_one_tilt)(
                projector,
                inv_rotations @ tilt,
                yx + center[1:],
                shape[1:],
                transfer=transfer,
                out=image,
            )
            for tilt, yx, transfer, image in zip(
                tilts, coords[:, :, 1:], transfers, out, strict=True
            )
        ]
        compute(*tasks)
    return out


def tilt_ranks(degrees: NDArray[np.floating]) -> NDArray[np.float64]:
    """Order of the acquisition of the tilt images, from 0 (first) to 1 (last).

    The tilt series is supposed to be taken by the dose-symmetric scheme. It starts from
    the tilt angle closest to 0 degree and proceeds to the higher angles on both sides,
    switching the side every two images. For example, the tilt angles
    `[-6, -3, 0, 3, 6]` are the `[3, 2, 0, 1, 4]`-th images, so that the output is
    `[0.75, 0.5, 0, 0.25, 1]`. After one side is finished, the other side is taken
    continuously.
    """
    degrees = np.asarray(degrees, dtype=np.float64)
    order = np.argsort(degrees, kind="stable")
    # position from the first image, in the ascending order of the tilt angles
    pos = np.arange(order.size) - np.argmin(np.abs(degrees[order]).round(4))
    # positive side is the 1, 4, 5, 8, 9, ... and negative side is 2, 3, 6, 7, ...-th
    nth = np.abs(pos)
    keys = 2 * nth - np.where(pos > 0, nth % 2, (nth + 1) % 2)
    keys[pos == 0] = 0
    ranks = np.empty(order.size, dtype=np.float64)
    ranks[order[np.argsort(keys)]] = np.arange(order.size)
    return ranks / max(order.size - 1, 1)


def tilt_bfactors(
    degrees: NDArray[np.floating], bfactor: float, bfactor_increment: float
) -> NDArray[np.float64]:
    """B-factor of each tilt image, which increases linearly with `tilt_ranks`."""
    if min(bfactor, bfactor + bfactor_increment) < 0:
        raise ValueError(
            "B-factor must be non-negative in all the tilt images, got "
            f"bfactor={bfactor} and bfactor_increment={bfactor_increment}."
        )
    return bfactor + bfactor_increment * tilt_ranks(degrees)


def _envelope(bfactor: float, freq: NDArray[np.floating]) -> NDArray[np.float32]:
    return np.exp(-bfactor * freq**2 / 4).astype(np.float32)


def _blur_size(bfactor: float) -> nm:
    """Distance at which signals are blurred by the B-factor (4 sigma)."""
    return 4 * math.sqrt(bfactor / 8) / math.pi


def _rfft_freq(size: int, scale: nm) -> NDArray[np.float32]:
    """Frequencies (1/nm) of the `rfft2` of the images of (size, size)."""
    freq_y = sfft.fftfreq(size, scale)[:, np.newaxis]
    return np.hypot(freq_y, sfft.rfftfreq(size, scale)).astype(np.float32)


def _with_envelope(
    transfer: Callable[[NDArray[np.intp]], NDArray[np.floating]] | None,
    bfactor: float,
    freq: NDArray[np.floating],
) -> Callable[[NDArray[np.intp]], NDArray[np.floating]] | None:
    """Multiply the decay by the B-factor to the `transfer` of `_project_one_tilt`."""
    if bfactor == 0:
        return transfer
    envelope = _envelope(bfactor, freq)
    if transfer is None:
        return lambda _: envelope
    return lambda sl: transfer(sl) * envelope


def mean_projection_max(template: NDArray[np.float32], nsamples: int = 2000) -> float:
    """Mean of the maximum values of the projections of a template.

    The template is projected in `nsamples` directions, each with an in-plane rotation
    and a subpixel shift of its center, and the maximum value of each projection is
    averaged. The directions, rotations and shifts are distributed almost uniformly and
    deterministically (see `projection_samples`), so the value is unique for the
    template. It is an intensity of the template that does not depend on how the
    molecules are arranged. The projections are the sums of the voxels along the
    projection direction, so the value depends on the pixel size of the template.

    Parameters
    ----------
    template : 3D array
        Template image, which is rotated around its center ``(shape - 1) / 2``.
    nsamples : int, default 2000
        Number of the projections. The value is within a few 0.1 % of the limit of
        infinite samples for 1000 or more samples.

    Returns
    -------
    float
        Mean of the maximum values of the projections.
    """
    if nsamples < 1:
        raise ValueError(f"nsamples must be positive, got {nsamples}.")
    projector = TemplateProjector(template)
    matrices, shifts = projection_samples(nsamples)
    batch = max(2**22 // projector.size**2, 1)  # about 16 MB of projections
    maxima = list[NDArray[np.float32]]()
    for start in range(0, nsamples, batch):
        sl = slice(start, start + batch)
        images = projector.project(matrices[sl], shifts[sl])
        maxima.append(images.reshape(images.shape[0], -1).max(axis=1))
    return float(np.concatenate(maxima).mean(dtype=np.float64))


def projection_samples(n: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Projection directions, in-plane rotations and subpixel shifts for sampling.

    The projection directions are the Fibonacci lattice on the sphere, which is
    distributed almost uniformly for any `n`. The in-plane rotation angles around the
    directions and the subpixel shifts are the R3 sequence (the Kronecker sequence of
    the generalized golden ratio of M. Roberts), which is distributed almost uniformly
    in [0, 1)^3 in any range of the indices. All of them are deterministic.

    Parameters
    ----------
    n : int
        Number of the samples.

    Returns
    -------
    (n, 3, 3) array and (n, 2) array
        Rotation matrices that map the zyx coordinates of the projections to those of
        the template (as `TemplateProjector.project`), whose first column is the
        projection direction, and the shifts in [-0.5, 0.5) pixel.
    """
    i = np.arange(n, dtype=np.float64) + 0.5
    # Fibonacci lattice on the sphere (zyx)
    z = 1.0 - 2.0 * i / n
    rho = np.sqrt(1.0 - z**2)
    phi = 2 * np.pi * i / _GOLDEN
    directions = np.stack([z, rho * np.sin(phi), rho * np.cos(phi)], axis=1)
    # R3 sequence for the in-plane rotations and the shifts
    steps = _R3_BASE ** -np.arange(1, 4)
    seq = (0.5 + i[:, np.newaxis] * steps) % 1.0
    psi = 2 * np.pi * seq[:, 0]
    # orthonormal basis (directions, u, w) with determinant 1
    ref = np.zeros((n, 3))
    near_z = np.abs(z) > 0.9
    ref[~near_z, 0] = 1.0
    ref[near_z, 1] = 1.0
    u = np.cross(directions, ref)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    w = np.cross(directions, u)
    cos, sin = np.cos(psi)[:, np.newaxis], np.sin(psi)[:, np.newaxis]
    matrices = np.stack([directions, cos * u + sin * w, cos * w - sin * u], axis=2)
    return matrices, seq[:, 1:] - 0.5


def _project_one_tilt(
    projector: TemplateProjector,
    matrices: NDArray[np.floating],
    yx: NDArray[np.floating],
    shape: tuple[int, int],
    transfer: Callable[[NDArray[np.intp]], NDArray[np.floating]] | None = None,
    out: NDArray[np.float32] | None = None,
) -> NDArray[np.float32]:
    """Sum of the projections of molecules at `yx` (pixel) in a tilt image.

    `transfer` returns the filters of the projections (see `TemplateProjector.project`)
    of the molecules of the given indices. If `out` is given, the projections are added
    to it in place.
    """
    n = projector.size
    ny, nx = shape
    if out is None:
        out = np.zeros((ny, nx), dtype=np.float32)
    nearest = np.rint(yx).astype(np.int64)
    starts = nearest - n // 2
    visible = np.flatnonzero(np.all((starts < (ny, nx)) & (starts > -n), axis=1))
    batch = max(2**18 // n**2, 1)  # small enough for the CPU cache
    for i in range(0, visible.size, batch):
        sl = visible[i : i + batch]
        images = projector.project(
            matrices[sl],
            yx[sl] - nearest[sl],
            transfer=None if transfer is None else transfer(sl),
        )
        for image, (y, x) in zip(images, starts[sl].tolist(), strict=True):
            y0, x0 = max(y, 0), max(x, 0)
            out[y0 : y + n, x0 : x + n] += image[y0 - y : ny - y, x0 - x : nx - x]
    return out


class _DepthCTF:
    """CTF of the projections of molecules at their depths.

    The depth is the z coordinate from the center of the tomogram in the frame of the
    tilt images (nm). The underfocus of a molecule is larger than that of the center by
    the depth. This is the standard geometry of `acryo.ctf.PatchCTFCorrection`
    (`hand=-1`) if the simulated tilt series is opened with `tomo_hand=-1`.

    Parameters
    ----------
    ctf : CTFModel
        CTF at the center of the tomogram.
    depths : (N, M) array
        Depths of the molecules in each tilt image.
    """

    def __init__(self, ctf: CTFModel, depths: NDArray[np.floating]):
        indices = np.rint(depths / _DEPTH_STEP).astype(np.intp)
        start = indices.min()
        steps = np.arange(start, indices.max() + 1)
        self._ctf = ctf
        self._indices = indices - start
        self._defocus = ctf.defocus - steps * _DEPTH_STEP / 1000  # um

    def delocalization(self, scale: nm) -> nm:
        """The maximum distance of the delocalization of signals by the defocus."""
        wave_length = self._ctf.wave_length / 10  # A -> nm
        max_freq = min(0.5 / scale, _MAX_DELOCALIZED_FREQ)
        return float(wave_length * np.abs(self._defocus).max() * 1000 * max_freq)

    def transfers(
        self, size: int, scale: nm
    ) -> list[Callable[[NDArray[np.intp]], NDArray[np.float32]]]:
        """The `transfer` arguments of `_project_one_tilt` for each tilt image."""
        freq = _rfft_freq(size, scale)
        table = np.empty((self._defocus.size, *freq.shape), dtype=np.float32)
        for i, defocus in enumerate(self._defocus.tolist()):
            table[i] = replace(self._ctf, defocus=defocus).simulate(freq)

        def _make(indices: NDArray[np.intp]):
            return lambda sl: table[indices[sl]]

        return [_make(indices) for indices in self._indices]


def _tilt_matrices(degrees: Iterable[float]) -> NDArray[np.float64]:
    """Matrices that map the zyx coordinates of the tilt images to the tomogram."""
    rad = np.deg2rad(np.fromiter(degrees, dtype=np.float64))
    out = np.zeros((rad.size, 3, 3))
    out[:, 0, 0] = out[:, 2, 2] = np.cos(rad)
    out[:, 0, 2] = np.sin(rad)
    out[:, 2, 0] = -np.sin(rad)
    out[:, 1, 1] = 1.0
    return out


def _extend_rfft(dft: NDArray[np.complex64]) -> NDArray[np.complex64]:
    """Shift the rfft of a cubic image and add the margins for interpolation.

    The output has the frequencies from `-n / 2 - margin` to `n / 2 + margin` along the
    z and y axis, and from `-margin` to `n / 2 + margin` along the x axis.
    """
    n = dft.shape[0]
    freq_zy = np.arange(-n // 2 - _MARGIN, n // 2 + _MARGIN + 1)
    freq_x = np.arange(-_MARGIN, n // 2 + _MARGIN + 1)
    out = np.empty((freq_zy.size, freq_zy.size, freq_x.size), dtype=np.complex64)
    is_conj = (freq_x < 0) | (freq_x > n // 2)
    izy = freq_zy % n
    out[:, :, ~is_conj] = dft[np.ix_(izy, izy, freq_x[~is_conj])]
    izy = -freq_zy % n
    out[:, :, is_conj] = dft[np.ix_(izy, izy, -freq_x[is_conj] % n)].conj()
    return out
