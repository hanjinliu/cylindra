from __future__ import annotations

from typing import TYPE_CHECKING, Any

from acryo import SubtomogramLoader
from acryo.loader import LoaderBase

from cylindra.const import nm

if TYPE_CHECKING:
    from typing import Self

    from acryo import Molecules
    from acryo.backend import Backend
    from acryo.tilt import TiltSeriesModel
    from dask import array as da


class BinnedSubtomogramLoader(LoaderBase):
    """A subtomogram loader of a binned image, with molecules of the tomogram.

    The voxel `i` of a binned image is at `i * scale + translation` nm of the tomogram.
    The molecules are always in the coordinates of the tomogram, and translated only
    when the subtomograms are loaded. Therefore, unlike giving translated molecules to
    `SubtomogramLoader`, the output molecules of the alignment are also in the
    coordinates of the tomogram.

    Parameters
    ----------
    loader : SubtomogramLoader
        Loader of the binned image with the molecules of the tomogram.
    translation : float
        Position of the first voxel of the binned image in the tomogram in nm (see
        `Tomogram.multiscale_translation`).
    """

    def __init__(self, loader: SubtomogramLoader, translation: nm):
        super().__init__(
            order=loader.order, scale=loader.scale, output_shape=loader.output_shape
        )
        self._loader = loader
        self._translation = translation

    @property
    def molecules(self) -> Molecules:
        """The molecules in the coordinates of the tomogram."""
        return self._loader.molecules

    @property
    def image(self):
        """The binned image."""
        return self._loader.image

    @property
    def tilt_model(self) -> TiltSeriesModel:
        """The tilt model of the tomogram."""
        return self._loader.tilt_model

    @property
    def translation(self) -> nm:
        """Position of the first voxel of the binned image in the tomogram in nm."""
        return self._translation

    def _image_loader(self) -> SubtomogramLoader:
        """The loader with the molecules in the coordinates of the binned image."""
        return self._loader.replace(
            molecules=self.molecules.translate([-self._translation] * 3)
        )

    def construct_loading_tasks(
        self,
        output_shape: int | tuple[int, ...] | None = None,
        backend: Backend | None = None,
    ):
        return self._image_loader().construct_loading_tasks(output_shape, backend)

    def construct_dask(
        self,
        output_shape: int | tuple[int, ...] | None = None,
        backend: Backend | None = None,
    ) -> da.Array:
        return self._image_loader().construct_dask(output_shape, backend)

    def _construct_untransformed(self, output_shape: tuple[int, int, int]):
        return self._image_loader()._construct_untransformed(output_shape)

    def _default_align_kwargs(self) -> dict[str, Any]:
        return self._loader._default_align_kwargs()

    def replace(
        self,
        molecules: Molecules | None = None,
        output_shape=None,
        order: int | None = None,
        scale: float | None = None,
    ) -> Self:
        loader = self._loader.replace(
            molecules=molecules, output_shape=output_shape, order=order, scale=scale
        )
        return type(self)(loader, self._translation)

    def order_optimize(self) -> Self:
        return type(self)(self._loader.order_optimize(), self._translation)

    def binning(self, binsize: int = 2, *, compute: bool = True) -> Self:
        # `SubtomogramLoader.binning` translates the molecules
        loader = self._loader.binning(binsize, compute=compute)
        return type(self)(
            loader.replace(molecules=self.molecules),
            self._translation + (binsize - 1) / 2 * self.scale,
        )
