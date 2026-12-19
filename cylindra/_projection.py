"""Projection of molecules in Fourier space, for the simulation of tilt series."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable, Iterable

import numpy as np
from numpy.typing import NDArray
from scipy import fft as sfft

from cylindra._cylindra_ext import extract_central_slices
from cylindra._dask import compute, delayed
from cylindra.const import nm

if TYPE_CHECKING:
    from acryo import Molecules

# Number of the extra samples on each side of the DFT, needed by the cubic kernel
_MARGIN = 2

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
    """

    def __init__(self, template: NDArray[np.float32]):
        template = np.asarray(template, dtype=np.float32)
        half = sfft.next_fast_len(max(template.shape), real=True)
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
        transfer : (M, size, size // 2 + 1) array, optional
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

    Returns
    -------
    (N, Y, X) array
        Simulated tilt series.
    """
    tilts = _tilt_matrices(degrees)
    center = (np.array(shape) - 1) / 2
    out = np.zeros((len(tilts), *shape[1:]), dtype=np.float32)
    for mole, template in components:
        if mole.count() == 0:
            continue
        projector = TemplateProjector(template)
        pos = mole.pos / scale - center
        inv_rotations = mole.rotator.inv().as_matrix()
        tasks = [
            delayed(_project_one_tilt)(
                projector,
                inv_rotations @ tilt,
                (pos @ tilt)[:, 1:] + center[1:],
                shape[1:],
            )
            for tilt in tilts
        ]
        out += np.stack(compute(*tasks))
    return out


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
) -> NDArray[np.float32]:
    """Sum of the projections of molecules at `yx` (pixel) in a tilt image.

    `transfer` returns the filters of the projections (see `TemplateProjector.project`)
    of the molecules of the given indices.
    """
    n = projector.size
    ny, nx = shape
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
