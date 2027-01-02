"""Alignment of the average image to a template along the surface of the cylinder."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import impy as ip
import numpy as np
from acryo import Molecules
from numpy.typing import NDArray
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation

from cylindra.const import nm
from cylindra.template_free import fsc_weighted
from cylindra.widget_utils import FscResult

if TYPE_CHECKING:
    from acryo.alignment import BaseAlignmentModel

# width (nm) of the background added around the template before the Fourier transform
_PAD_WIDTH = 2.5


@dataclass(frozen=True)
class SurfaceShift:
    """Displacement of the molecules on a cylinder of the given radius.

    As the molecules rotate around the axis of the cylinder, rotation and translation in
    the coordinates of the molecules are not independent.
    """

    radius: nm
    """Radius of the molecules before the displacement."""
    radial: nm
    """Shift in the radial direction."""
    axial: nm
    """Shift in the axial direction."""
    angle: float
    """Rotation angle around the axis of the cylinder (radian)."""
    score: float = 0.0
    """Score of the alignment."""

    @property
    def shift(self) -> NDArray[np.float64]:
        """ZYX shift (nm) in the coordinates of the molecules."""
        r = self.radius + self.radial
        return np.array(
            [
                r * np.cos(self.angle) - self.radius,
                self.axial,
                r * np.sin(self.angle),
            ]
        )

    @property
    def rotator(self) -> Rotation:
        """Rotation in the coordinates of the molecules."""
        return Rotation.from_rotvec([0.0, -self.angle, 0.0])

    def transform_molecules(self, mole: Molecules) -> Molecules:
        """Displace the molecules."""
        return mole.spatial_transform(self.shift, self.rotator)

    def transform_image(
        self, img: NDArray[np.float32], scale: nm, shape: tuple[int, int, int]
    ) -> NDArray[np.float32]:
        """The average image after the displacement, resampled in the given shape."""
        # rotation matrix of the internal coordinates in the ZYX order
        cos, sin = np.cos(self.angle), np.sin(self.angle)
        mat = np.array([[cos, 0.0, -sin], [0.0, 1.0, 0.0], [sin, 0.0, cos]])
        center_in = (np.array(img.shape) - 1) / 2 + self.shift / scale
        center_out = (np.array(shape) - 1) / 2
        return ndi.affine_transform(
            img,
            mat,
            offset=center_in - mat @ center_out,
            output_shape=shape,
            order=3,
            mode="constant",
            cval=float(np.mean(img)),
        )


@dataclass(frozen=True)
class SurfaceAligner:
    """Align the average image to the template by the shift in the polar coordinates.

    The center of the images is the position of the molecule, whose z-axis is the radial
    direction (outward) and y-axis is the axis of the cylinder. In the (r, y, θ)
    coordinates around the axis of the cylinder, rotation and translation along the
    surface are both just a shift, so that the template does not have to be rotated.

    Parameters
    ----------
    template : 3D array
        Template image.
    scale : nm
        Pixel size of the template and the average image.
    radius : nm
        Distance between the axis of the cylinder and the molecules.
    max_shifts : (nm, nm, nm)
        Maximum shifts in the (radial, axial, lateral) directions. The lateral shift is
        the length of the arc.
    """

    template: NDArray[np.float32]
    scale: nm
    radius: nm
    max_shifts: tuple[nm, nm, nm]

    def __post_init__(self):
        if not self.radius > 0:
            raise ValueError(f"Radius must be positive, got {self.radius}.")

    @property
    def _steps(self) -> tuple[nm, nm, float]:
        """Sampling intervals in the (r, y, θ) coordinates."""
        return self.scale, self.scale, self.scale / self.radius

    @property
    def _max_shifts_px(self) -> tuple[float, float, float]:
        # the lateral shift of a pixel is also `scale` at the radius of the molecules
        return tuple(float(s / self.scale) for s in self.max_shifts)

    @cached_property
    def _axes(self) -> list[NDArray[np.float64]]:
        """Coordinates of the (r, y, θ) axes, in which the template can be shifted."""
        half_z, half_y, half_x = ((s - 1) / 2 * self.scale for s in self.template.shape)
        # Angle at which the surface of the cylinder gets out of the template image
        angle = np.pi
        if half_x < self.radius:
            angle = np.arcsin(half_x / self.radius)
        if half_z < 2 * self.radius:
            angle = min(angle, np.arccos(1 - half_z / self.radius))
        axes = list[NDArray[np.float64]]()
        for half, shift, step in zip(
            (half_z, half_y, angle), self._max_shifts_px, self._steps, strict=True
        ):
            num = int(half / step) + int(np.ceil(shift))
            axes.append(np.arange(-num, num + 1) * step)
        axes[0] = axes[0] + self.radius
        axes[0] = axes[0][axes[0] >= 0]
        return axes

    def _cartesian(self, angle: float = 0.0) -> NDArray[np.float64]:
        """ZYX coordinates (nm) from the molecule, of the points in the polar image."""
        r, y, a = np.meshgrid(*self._axes, indexing="ij")
        a = a + angle
        return np.stack([r * np.cos(a) - self.radius, y, r * np.sin(a)], axis=0)

    @cached_property
    def average_shape(self) -> tuple[int, int, int]:
        """Shape of the average image needed for the alignment.

        The image is larger than the template, because the region that overlaps with the
        shifted template is needed.
        """
        half = (np.array(self.template.shape) - 1) / 2 * self.scale
        zyx = self._cartesian()
        in_template = np.all(np.abs(zyx) <= half.reshape(-1, 1, 1, 1), axis=0)
        max_r, max_y, max_x = self.max_shifts
        max_angle = max_x / self.radius
        size = half
        for angle in (-max_angle, 0.0, max_angle):
            pos = self._cartesian(angle)[:, in_template]
            size = np.maximum(size, np.abs(pos).max(axis=1))
        size = size + np.array([max_r, max_y, max_r])
        return tuple(int(np.ceil(s / self.scale)) * 2 + 1 for s in size)

    def to_polar(self, img: NDArray[np.float32], cval: float) -> NDArray[np.float32]:
        """Resample a ZYX image in the (r, y, θ) coordinates."""
        center = (np.array(img.shape) - 1) / 2
        coords = self._cartesian() / self.scale + center.reshape(-1, 1, 1, 1)
        return ndi.map_coordinates(
            np.asarray(img, dtype=np.float32), coords, order=3, mode="constant", cval=cval
        )  # fmt: skip

    def fit(
        self,
        avg: NDArray[np.float32],
        model: type[BaseAlignmentModel],
        fsc: FscResult | None = None,
    ) -> SurfaceShift:
        """Fit the average image to the template.

        Parameters
        ----------
        avg : 3D array
            The average image, which should be as large as `average_shape`.
        model : type of alignment model
            Alignment model that determines the score.
        fsc : FscResult, optional
            FSC of the average image. If given, the template is weighted by it.
        """
        # The template is zero outside the image, so that the edges of the image do not
        # contribute to the score even if the density is not isolated in the template.
        template = self.template - np.mean(self.template)
        if fsc is not None and np.any(fsc.mean[1:] > 0):
            pad = int(np.ceil(_PAD_WIDTH / self.scale))
            template = fsc_weighted(np.pad(template, pad), fsc)
        result = model(self.to_polar(template, 0.0), tilt=None).align(
            self.to_polar(avg, float(np.mean(avg))),
            max_shifts=self._max_shifts_px,
        )
        radial, axial, angle = np.asarray(result.shift, dtype=np.float64) * self._steps
        return SurfaceShift(
            radius=self.radius,
            radial=float(radial),
            axial=float(axial),
            angle=float(angle),
            score=float(result.score),
        )


def fsc_of_halves(
    halves: Sequence[NDArray[np.float32]],
    scale: nm,
    mask: NDArray[np.float32] | float = 1.0,
) -> FscResult | None:
    """FSC between the averages of the half sets. None if it cannot be calculated."""
    img0, img1 = halves
    if not (np.all(np.isfinite(img0)) and np.all(np.isfinite(img1))):
        return None  # one of the sets is empty
    mean = (np.mean(img0) + np.mean(img1)) / 2
    freq, fsc = ip.fsc(
        ip.asarray((img0 - mean) * mask, axes="zyx"),
        ip.asarray((img1 - mean) * mask, axes="zyx"),
        dfreq=1.5 / min(img0.shape),
    )
    return FscResult(freq, fsc, np.zeros_like(fsc), scale)
