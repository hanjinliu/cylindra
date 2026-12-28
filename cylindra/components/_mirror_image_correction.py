from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Self

import impy as ip
import numpy as np
from acryo.ctf import CTFModel
from acryo.molecules import axes_to_rotator
from acryo.projection import CentralSliceInsertion
from numpy.typing import NDArray
from scipy import fft as sfft
from scipy import ndimage as ndi

from cylindra._dask import compute, delayed
from cylindra._projection import tilt_bfactors
from cylindra.const import nm
from cylindra.utils import ceilint, roundint

if TYPE_CHECKING:
    from acryo.ctf import TiltSeriesCTF
    from acryo.projection import TiltImageFilter

    from cylindra.components.spline import CylSpline
    from cylindra.components.tomogram._tilt_series import TiltSeriesSource

# The contamination close to 1 (the cylinder is perpendicular to the tilt axis) is very
# sensitive to the direction of the cylinder, and the noise is amplified by the
# correction. The correction is limited to this value.
_MAX_CONTAMINATION = 0.5

# Voxel size and width (standard deviation) of the protofilament in the calculation of
# the contamination, relative to the lateral spacing of protofilaments.
_VOXEL_RATIO = 1 / 3
_SIGMA_RATIO = 0.3


def correct_mirror_image(
    polar: NDArray[np.float32],
    npf: int | NDArray[np.integer],
    contamination: complex | NDArray[np.complexfloating],
) -> NDArray[np.float32]:
    """Correct mirror image contamination in polar data.

    The k_a plane in the Fourier space c(r, y) has contamination from its mirror image.
    This can be interpreted as follows: when a MT is almost perpendicular to the tilt
    axis, the ZX cross section is strongly blurred in the z direction, so the upper
    surface of MT is extended to the lower half. This causes periodic error in the
    lattice parameter estimation.

    With the contamination eps, observation c_obs(r, y) can be modeled as
    c_obs(r, y) = c(r, y) + eps c*(r, y)
    hence c(r, y) = (c_obs(r, y) - eps c_obs*(r, y)) / (1 - |eps|^2)

    Parameters
    ----------
    polar : (R, Y, A) array
        Polar image. Its metadata is kept if it is an `ip.ImgArray`.
    npf : int or (M,) array of int
        Number of protofilaments. Only this angular frequency is corrected. If an array
        is given, all of them are corrected at once. They must be unique and below the
        Nyquist frequency, so that the corrections are independent of each other.
    contamination : complex or array of complex
        The contamination eps, which can be different for each y. The shape is () or
        (Y,) if `npf` is an integer, and (M,) or (Y, M) if `npf` is an array. See
        `contamination_for_vector`.
    """
    arr = np.asarray(polar)
    na = arr.shape[2]
    eps = np.asarray(contamination, dtype=np.complex64)
    if np.ndim(npf) == 0:
        eps = eps[..., np.newaxis]
    phase = 2 * np.pi * np.arange(na)[:, np.newaxis] * np.atleast_1d(npf) / na
    cos, sin = np.cos(phase).astype(np.float32), np.sin(phase).astype(np.float32)
    arr = arr - arr.mean(axis=(1, 2), keepdims=True)
    c = (arr @ cos - 1j * (arr @ sin)) / na  # (R, Y, M)
    dc = (c - eps * c.conj()) / (1 - np.abs(eps) ** 2) - c
    # real part of 2 * dc * exp(i * phase)
    diff = dc.real @ (2 * cos.T)
    diff -= dc.imag @ (2 * sin.T)
    return polar + diff.astype(np.float32, copy=False)


def contamination_for_vector(
    vec: NDArray[np.floating],
    ctf: TiltSeriesCTF | None,
    reconstruction: ChunkReconstruction,
    *,
    center: NDArray[np.floating],
    npfs: Sequence[int],
    radius: nm,
    radius_range: tuple[nm, nm],
    depth: nm,
    bfactors: NDArray[np.floating] | None = None,
) -> NDArray[np.complex128]:
    """Contamination of the mirror image for a cylinder of the given orientation.

    A single straight protofilament is projected analytically to the tilt images, and
    reconstructed in the same way as the tomogram. A cylinder of any number of
    protofilaments is the sum of this blurred image placed on the circle, so the
    contamination of all the `npfs` can be calculated at once. It is the ratio of the
    angular frequencies `-npf` and `npf` of the reconstructed cylinder.

    The blur is not exactly the same for all the protofilaments, because it depends on
    the z position in the chunks of the tomogram. Therefore, it is calculated for the
    protofilaments at the top and the bottom of the cylinder, and interpolated.

    The contamination depends on how the tomogram is reconstructed, because it is
    determined by the edges of the missing wedge in the Fourier space: at the angular
    frequency of `2 * npf`, the phase rotates quickly even by a few degrees.

    Parameters
    ----------
    vec : (3,) array
        The (z, y, x) orientation of the cylinder axis.
    ctf : TiltSeriesCTF, optional
        The CTF of the tilt images, which are supposed to be phase-flipped.
    reconstruction : ChunkReconstruction
        How the tomogram is reconstructed from the tilt images.
    center : (3,) array
        Center of the polar image in the (z, y, x) voxel indices of the tomogram.
    npfs : sequence of int
        Numbers of protofilaments to be calculated.
    radius : nm
        Radius of the cylinder.
    radius_range : (nm, nm)
        Radial range of the polar image.
    depth : nm
        Length of the polar image.
    bfactors : (T,) array, optional
        B-factors (nm^2) of the signal in the tilt images. Only the difference between
        the images is important.

    Returns
    -------
    (N,) array of complex
        The contamination for each of `npfs`.
    """
    vec = np.asarray(vec, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    npfs = np.asarray(npfs, dtype=np.int32)
    # same coordinate system as `CylSpline.local_cylindrical`. The columns are the
    # directions of 90 degree, the cylinder axis and 0 degree.
    frame = axes_to_rotator(None, vec[np.newaxis]).as_matrix()[0]
    spacing = 2 * np.pi * radius / npfs.max()  # lateral spacing of protofilaments
    # Large voxels can be used, as the protofilaments are the finest structure.
    voxel, insertion = reconstruction.get_insertion(spacing * _VOXEL_RATIO)
    size = insertion.slice_shape[0]
    profiles = _project_protofilament(
        frame, reconstruction, ctf, bfactors, _SIGMA_RATIO * spacing, size, voxel
    )

    # Image of the protofilament of angle b at each (r, a) of the polar image
    r = _linspace(*radius_range, voxel)
    nang = 6 * npfs.max()
    ang = np.arange(nang) / nang * 2 * np.pi
    circle = np.stack([np.sin(ang), np.cos(ang)], axis=-1)
    dist = r[:, np.newaxis, np.newaxis, np.newaxis] * circle[:, np.newaxis]
    dist = dist - radius * circle  # (R, A, B, 2)
    points = _prep_sample_points(radius + radius_range[1], depth, voxel)
    images = np.zeros(dist.shape[:-1])
    for sign in [1, -1]:
        offset = np.array([sign * radius, 0.0, 0.0])
        blur = _reconstruct_protofilament(
            profiles, reconstruction, insertion, frame, center, offset, points
        )
        coords = np.moveaxis(dist / voxel + blur.shape[0] // 2, -1, 0)
        images += (1 + sign * np.sin(ang)) / 2 * _interpolate(blur, coords)

    # The cylinder is exp(i * npf * b). For a real image c * exp(i * npf * a) + c.c.,
    # the observation is c * c_true + conj(c * c_mirror).
    coef = np.fft.fft(np.fft.ifft(images, axis=2), axis=1)
    c_true = coef[:, npfs, npfs]
    c_mirror = coef[:, -npfs, npfs]
    power = np.sum(np.abs(c_true) ** 2, axis=0)
    return np.sum(c_mirror.conj() * c_true, axis=0) / power


def _prep_sample_points(max_distance: nm, depth: nm, voxel: nm) -> NDArray[np.floating]:
    """Grid points (nm) around a protofilament, in the (Z, Y, X, 3) shape.

    The second axis is parallel to the protofilament. The image does not change rapidly
    in this direction.
    """
    # margins for the spline interpolation
    half = ceilint(max_distance / voxel) + 3
    x = np.arange(-half, half + 1) * voxel
    y = _linspace(-depth / 2, depth / 2, 5.0)
    return np.stack(np.meshgrid(x, y, x, indexing="ij"), axis=-1)


def _reconstruct_protofilament(
    profiles: _ProtofilamentProjections,
    reconstruction: ChunkReconstruction,
    insertion: CentralSliceInsertion,
    frame: NDArray[np.float64],
    center: NDArray[np.float64],
    offset: NDArray[np.float64],
    points: NDArray[np.floating],
) -> NDArray[np.float32]:
    """Cross section of the protofilament at `offset` (nm) from the cylinder axis.

    The protofilament is at the center of the returned image.
    """
    scale = reconstruction.scale
    chunk_size = reconstruction.chunk_size
    binning = profiles.scale / scale
    output_size = min(2 * (ceilint(chunk_size / 2 / binning) + 4) + 1, profiles.size)
    # The corners of the grid are not needed
    inside = np.hypot(points[..., 0], points[..., 2]) <= points[..., 0].max()
    center = center + frame @ offset / scale
    voxels = points[inside] @ frame.T / scale + center

    # Every chunk of the tomogram is reconstructed separately
    chunk_ids = np.floor((voxels + 0.5) / chunk_size).astype(np.int32)
    first_id = chunk_ids.min(axis=0)
    grid_shape = tuple(chunk_ids.max(axis=0) - first_id + 1)
    labels = np.ravel_multi_index((chunk_ids - first_id).T, grid_shape)
    values = np.zeros(voxels.shape[0], dtype=np.float32)
    for label in np.unique(labels):
        mask = labels == label
        chunk_id = first_id + np.unravel_index(label, grid_shape)
        chunk_center = chunk_id * chunk_size + chunk_size // 2
        images = profiles.to_images((center - chunk_center) * scale)
        slices = sfft.rfft2(sfft.ifftshift(images, axes=(-2, -1)))
        chunk = insertion.reconstruct(slices, output_shape=output_size)
        coords = ((voxels[mask] - chunk_center) / binning + output_size // 2).T
        values[mask] = _interpolate(chunk, coords)
    out = np.zeros(points.shape[:-1], dtype=np.float32)
    out[inside] = values
    return out.mean(axis=1)


@dataclass(eq=False)
class ChunkReconstruction:
    """How a tomogram is reconstructed from the tilt images (see `TiltSeriesSource`).

    Parameters
    ----------
    rotations : (T, 3, 3) array
        Matrices that map the (z, y, x) coordinates of each tilt image to those of the
        tomogram.
    scale : nm
        Voxel size of the tomogram.
    chunk_size : int
        Size of the chunks, which are reconstructed separately.
    padded_size : int
        Size of the Fourier transform used for the reconstruction of each chunk.
    filters : sequence of TiltImageFilter
        Fourier filters multiplied to the tilt images.
    """

    rotations: NDArray[np.float64]
    scale: nm
    chunk_size: int
    padded_size: int
    filters: Sequence[TiltImageFilter] = ()
    _insertions: dict[int, CentralSliceInsertion] = field(
        default_factory=dict, init=False, repr=False
    )
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    @classmethod
    def from_source(cls, source: TiltSeriesSource, binsize: int) -> Self:
        """From the tilt series and the bin size of the tomogram.

        Local alignments of the tilt images are ignored.
        """
        loader = source.loader
        rotations = loader.tilt_series.detector2tomo.copy()
        # the tomogram may be mirrored along the z axis
        rotations[:, 0] *= loader.tomo_hand
        return cls(
            rotations,
            source.scale * binsize,
            source.chunk_size,
            # same as `acryo.projection.DirectFourierReconstructor`
            sfft.next_fast_len(
                math.ceil(loader.padding * source.reconstruction_size), real=True
            ),
            loader.reconstruction_filters,
        )

    def get_insertion(self, max_voxel: nm) -> tuple[nm, CentralSliceInsertion]:
        """Voxel size and the insertion of the tilt images into the Fourier transform.

        The frequencies of the Fourier transform are the same as those of the original
        voxels, except that the high frequencies are cropped. Therefore, the result is
        the same at low resolution, but the calculation is much faster.
        """
        width = self.padded_size * self.scale
        size = sfft.next_fast_len(ceilint(width / max_voxel), real=True)
        size = min(size, self.padded_size)
        with self._lock:
            if (insertion := self._insertions.get(size)) is None:
                insertion = CentralSliceInsertion(self.rotations, size, size)
                self._insertions[size] = insertion
        return width / size, insertion


@dataclass(frozen=True, eq=False)
class MirrorImageCorrector:
    """Corrects the mirror image in the polar images along a spline.

    The angular frequencies of all the possible numbers of protofilaments are corrected,
    so the number does not have to be determined beforehand.

    Parameters
    ----------
    reconstruction : ChunkReconstruction
        How the tomogram is reconstructed from the tilt images.
    ctf : TiltSeriesCTF, optional
        The CTF of the tilt images.
    bfactors : (T,) array
        B-factors (nm^2) of the signal in the tilt images.
    vecs, centers : (N, 3) array
        Orientations and centers (voxel) of the cylinder in each segment. The polar
        image is divided evenly into N segments along the y axis.
    npfs : (M,) array of int
        Possible numbers of protofilaments.
    radius : nm
        Radius of the cylinder.
    radius_range : (nm, nm)
        Radial range of the polar image.
    depth : nm
        Length of each segment.
    """

    reconstruction: ChunkReconstruction
    ctf: TiltSeriesCTF | None
    bfactors: NDArray[np.float64]
    vecs: NDArray[np.floating]
    centers: NDArray[np.floating]
    npfs: NDArray[np.int32]
    radius: nm
    radius_range: tuple[nm, nm]
    depth: nm

    def __call__(self, polar: ip.ImgArray) -> ip.ImgArray:
        """Return the corrected image."""
        eps = self.contaminations()
        eps = eps / np.maximum(np.abs(eps) / _MAX_CONTAMINATION, 1.0)
        _, ny, na = polar.shape
        segments = np.arange(ny) * eps.shape[0] // ny
        ok = 2 * self.npfs < na  # below the Nyquist frequency
        return correct_mirror_image(polar, self.npfs[ok], eps[segments][:, ok])

    def contaminations(self) -> NDArray[np.complex128]:
        """Contamination of the mirror image in each segment, in the (N, M) shape."""
        tasks = [
            delayed(contamination_for_vector)(
                vec,
                self.ctf,
                self.reconstruction,
                center=center,
                npfs=self.npfs,
                radius=self.radius,
                radius_range=self.radius_range,
                depth=self.depth,
                bfactors=self.bfactors,
            )
            for vec, center in zip(self.vecs, self.centers, strict=True)
        ]
        return np.stack(compute(*tasks), axis=0)


class MirrorImageModel:
    """Creates the correctors of the mirror image in a tomogram.

    Parameters
    ----------
    source : TiltSeriesSource
        The tilt series of the tomogram. If the tilt images are weighted, the weighted
        source must be given.
    binsize : int
        Bin size of the tomogram.
    bfactor_increment : float
        Difference of the B-factor (nm^2) of the signal between the first and the last
        tilt image.
    """

    def __init__(
        self, source: TiltSeriesSource, binsize: int = 1, bfactor_increment: float = 0.0
    ):
        tilt_series = source.tilt_series
        self._reconstruction = ChunkReconstruction.from_source(source, binsize)
        self._ctf = tilt_series.ctf
        self._bfactors = tilt_bfactors(tilt_series.tilt_angles, 0.0, bfactor_increment)

    def local(
        self,
        spl: CylSpline,
        position: float,
        radius: nm,
        radius_range: tuple[nm, nm],
        depth: nm,
    ) -> MirrorImageCorrector:
        """For the polar image of `spl.local_cylindrical`.

        `spl` must already be translated for the binned image.
        """
        return self._at(spl, np.array([position]), radius, radius_range, depth)

    def straightened(
        self,
        spl: CylSpline,
        radius: nm,
        radius_range: tuple[nm, nm],
        segment_length: nm = 50.0,
    ) -> MirrorImageCorrector:
        """For the polar image straightened along the whole spline.

        `spl` must already be translated for the binned image.
        """
        length = spl.length()
        nsegments = ceilint(length / segment_length)
        depth = length / nsegments
        positions = spl.y_to_position((np.arange(nsegments) + 0.5) * depth)
        return self._at(spl, positions, radius, radius_range, depth)

    def _at(
        self,
        spl: CylSpline,
        positions: NDArray[np.floating],
        radius: nm,
        radius_range: tuple[nm, nm],
        depth: nm,
    ) -> MirrorImageCorrector:
        npf_range = spl.config.npf_range
        return MirrorImageCorrector(
            self._reconstruction,
            self._ctf,
            self._bfactors,
            spl.map(positions, der=1),
            spl.map(positions) / self._reconstruction.scale,
            np.arange(npf_range.min, npf_range.max + 1, dtype=np.int32),
            radius,
            radius_range,
            depth,
        )


@dataclass(frozen=True, eq=False)
class _ProtofilamentProjections:
    """Projections of an infinitely long and straight protofilament.

    The projection does not change along the projected axis of the protofilament, so
    only the profiles perpendicular to it are calculated.
    """

    rotations: NDArray[np.float64]  # (T, 3, 3), tilt images -> tomogram
    directions: NDArray[np.float64]  # (T, 2), yx directions of the profiles
    profiles: NDArray[np.float32]  # (T, N), centered at `N // 2`
    step: nm  # sampling interval of the profiles
    size: int
    scale: nm

    def to_images(self, offset: NDArray[np.float64]) -> NDArray[np.float32]:
        """Images with the protofilament at the offset (nm) from `size // 2`."""
        x = (np.arange(self.size) - self.size // 2) * self.scale
        origins = np.einsum("j,tjk->tk", offset, self.rotations[:, :, 1:])
        dist_yx = (x - origins[..., np.newaxis]) * self.directions[..., np.newaxis]
        ntilts, nsamples = self.profiles.shape
        # (T, 2, Y or X) in the unit of the samples
        pos_yx = (dist_yx / self.step).astype(np.float32)
        coords = np.empty((2, ntilts, self.size, self.size), dtype=np.float32)
        coords[0] = np.arange(ntilts)[:, np.newaxis, np.newaxis]
        np.add(pos_yx[:, 0, :, np.newaxis], pos_yx[:, 1, np.newaxis], out=coords[1])
        coords[1] += nsamples // 2
        # a single call is much faster than `np.interp` for each image in threads
        return ndi.map_coordinates(self.profiles, coords, order=1)


def _project_protofilament(
    frame: NDArray[np.float64],
    reconstruction: ChunkReconstruction,
    ctf: TiltSeriesCTF | None,
    bfactors: NDArray[np.floating] | None,
    sigma: nm,
    size: int,
    scale: nm,
) -> _ProtofilamentProjections:
    """Project a protofilament, whose cross section is a Gaussian of `sigma`."""
    rotations = reconstruction.rotations
    if bfactors is None:
        bfactors = np.zeros(len(rotations))
    # The profiles are sampled finely enough for the linear interpolation, in the range
    # that covers the diagonal of the images.
    nsamples, step = 16 * size, scale / 4
    freq = sfft.rfftfreq(nsamples, step)
    amp = np.exp(-2 * (np.pi * sigma * freq) ** 2)
    directions = np.empty((len(rotations), 2))
    spectra = np.empty((len(rotations), freq.size))
    for t, rotation in enumerate(rotations):
        axis = frame[:, 1] @ rotation[:, 1:]  # projected axis of the protofilament
        length = max(np.linalg.norm(axis), 1e-6)
        ey, ex = directions[t] = np.array([-axis[1], axis[0]]) / length
        # The protofilament is thicker in the direction of the beam by 1 / length. This
        # is limited, as the protofilaments are not infinitely long in fact.
        spectrum = amp * np.exp(-bfactors[t] * freq**2 / 4) / max(length, 0.1)
        if ctf is not None:
            spectrum *= np.abs(_ctf_model(ctf, t).simulate(freq))
        for filt in reconstruction.filters:
            spectrum *= filt(freq * ey, freq * ex, t)
        spectra[t] = spectrum
    profiles = sfft.irfft(spectra, n=nsamples, axis=1)
    return _ProtofilamentProjections(
        rotations=rotations,
        directions=directions,
        profiles=sfft.fftshift(profiles, axes=1).astype(np.float32),
        step=step,
        size=size,
        scale=scale,
    )


def _ctf_model(ctf: TiltSeriesCTF, index: int) -> CTFModel:
    """CTF of a tilt image without astigmatism."""
    return CTFModel.from_kv(
        ctf.voltage,
        ctf.spherical_aberration,
        defocus=(ctf.defocus_u[index] + ctf.defocus_v[index]) / 2,
        amplitude=ctf.amplitude_contrast,
    )


def _linspace(start: nm, stop: nm, step: nm) -> NDArray[np.float64]:
    """Centers of the bins that divide the range evenly."""
    num = max(roundint((stop - start) / step), 1)
    return start + (np.arange(num) + 0.5) * (stop - start) / num


def _interpolate(
    img: NDArray[np.float32], coords: NDArray[np.floating]
) -> NDArray[np.float32]:
    return ndi.map_coordinates(img, coords, order=3, mode="nearest")
