from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Literal, NamedTuple, Self, overload

import impy as ip
import numpy as np
from acryo import Molecules, SubtomogramLoader
from acryo.loader import LoaderBase
from acryo.tilt import NoWedge, TiltSeriesModel, single_axis
from acryo.tilt.core import SingleAxisX, SingleAxisY, UnionAxes
from numpy.typing import NDArray

from cylindra._config import get_config
from cylindra._io import lazy_imread
from cylindra._thon_rings import ThonRingFit, fit_thon_rings
from cylindra.components.tomogram._binned_loader import BinnedSubtomogramLoader
from cylindra.const import nm
from cylindra.utils import parse_tilt_model

if TYPE_CHECKING:
    from acryo.projection import TiltSeries
    from dask import array as da

    from cylindra.components.tomogram._tilt_series import TiltSeriesSource

_ImageType = ip.ImgArray | ip.LazyImgArray


class Tomogram:
    """Lazy-loading/multi-scale tomogram object.

    It is always connected to a 3D image but processed lazily. Thus you can create
    a lot of Tomogram objects without MemoryError. Subtomograms are temporarily
    loaded into memory via cache map. Once memory usage exceed certain amount, the
    subtomogram cache will automatically deleted from the old ones.
    """

    def __init__(self):
        self._metadata: dict[str, Any] = {}
        self._image: _ImageType | None = None
        self._image_halves: tuple[_ImageType, _ImageType] | None = None
        self._multiscaled = list[tuple[int, ip.ImgArray]]()
        self._tilt_model: TiltSeriesModel = single_axis(None)
        self._scale = 1.0
        self._tilt_series: TiltSeriesSource | None = None

    def __hash__(self) -> int:
        """Use unsafe hash."""
        return id(self)

    def __repr__(self) -> str:
        return str(self)

    def __str__(self) -> str:
        shape = str(self._image.shape) if self._image is not None else "unknown"
        scale = f"{self.scale:.4f}" if self._image is not None else "unknown"
        if source := self.metadata.get("source", None):
            source = Path(source).as_posix()
        return (
            f"{self.__class__.__name__}(shape={shape}, scale={scale}, source={source})"
        )

    @property
    def scale(self) -> nm:
        """Scale (nm/pixel) of the tomogram."""
        return self._scale

    @property
    def origin(self) -> OriginTuple:
        """Origin of the tomogram in nm."""
        if self._image is None:
            return OriginTuple(z=0.0, y=0.0, x=0.0)
        return OriginTuple(*self._image.metadata.get("origin_nm", [0, 0, 0]))

    def update_scale(self, new_scale: nm) -> None:
        if self._tilt_series is not None:
            raise ValueError(
                "Scale of a tomogram from a tilt series is determined by the tilt series."
            )
        self._scale = new_scale
        self._image.set_scale(xyz=new_scale)
        for _b, _img in self._multiscaled:
            _img.set_scale(xyz=new_scale * _b)

    @property
    def metadata(self) -> dict[str, Any]:
        """Metadata relevant to the tomogram."""
        return self._metadata

    @metadata.setter
    def metadata(self, v: dict[str, Any]):
        if not isinstance(v, dict):
            raise TypeError(f"Cannot set type {type(v)} as a metadata.")
        self._metadata = v

    @property
    def source(self) -> Path:
        """Path to the source file."""
        source = self.metadata.get("source", None)
        if source is None:
            raise ValueError("Source file is unknown.")
        return Path(source)

    def _orig_or_read_path(self) -> str | None:
        # such as a file in a tar or zip project, which is read from a temporary file
        if path := self.metadata.get("display_source", None):
            return str(path)
        if self._image_halves is not None:
            img1, img2 = self._image_halves
            return img1.source.as_posix() + ";" + img2.source.as_posix()
        if path := self.metadata.get("orig_path", None):
            return Path(path).as_posix()
        if path := self.metadata.get("source", None):
            return Path(path).as_posix()
        return None

    @property
    def tilt_model(self):
        """Tilt model of the tomogram."""
        return self._tilt_model

    @property
    def tilt(self) -> dict[str, Any]:
        """Tilt model as a dictionary."""
        if isinstance(self._tilt_model, SingleAxisX):
            return {"kind": "x", "range": self._tilt_model.tilt_range}
        elif isinstance(self._tilt_model, SingleAxisY):
            return {"kind": "y", "range": self._tilt_model.tilt_range}
        elif isinstance(self._tilt_model, NoWedge):
            return {"kind": "none"}
        elif isinstance(self._tilt_model, UnionAxes):
            return {
                "kind": "dual",
                "xrange": self._tilt_model._wedges[1].tilt_range,
                "yrange": self._tilt_model._wedges[0].tilt_range,
            }
        else:
            raise ValueError("Tilt model is not correctly set.")

    @property
    def is_inverted(self) -> bool:
        """True if this image is inverted"""
        return self.metadata.get("is_inverted", False)

    @property
    def tilt_series(self) -> TiltSeriesSource | None:
        """The tilt series of this tomogram, if it is opened from a tilt series."""
        return self._tilt_series

    def update_tilt_series(self, tilt_series: TiltSeries) -> list[int]:
        """Update the tilt series of this tomogram, such as its refined alignment.

        The multi-scale images reconstructed from the old tilt series are removed, so
        the images of these bin sizes are reconstructed from the new tilt series on
        demand. The reference tomogram for visualization is not updated.

        Returns
        -------
        list of int
            Bin sizes of the removed multi-scale images.
        """
        if self._tilt_series is None:
            raise ValueError("The tomogram is not opened from a tilt series.")
        self._tilt_series.set_tilt_series(tilt_series)
        return self._clear_multiscaled()

    def set_bfactor_increment(self, bfactor_increment: float) -> list[int]:
        """Weight the tilt images by the expected decay of the signal.

        The weights are used in all the methods that use the images or the subtomograms
        reconstructed from the tilt series. The multi-scale images are removed as in
        `update_tilt_series`.

        Parameters
        ----------
        bfactor_increment : float
            Increment of the B-factor (nm^2) from the first to the last tilt image. Tilt
            images are not weighted if 0.

        Returns
        -------
        list of int
            Bin sizes of the removed multi-scale images.
        """
        if self._tilt_series is None:
            if bfactor_increment == 0:
                return []
            raise ValueError(
                "Tilt images can be weighted by the B-factor only if the tomogram is "
                "opened from a tilt series."
            )
        if self._tilt_series.bfactor_increment == bfactor_increment:
            return []
        self._tilt_series.set_bfactor_increment(bfactor_increment)
        return self._clear_multiscaled()

    def measure_bfactor_by_thon_rings(
        self, defocus_factor_range: tuple[float, float] = (0.8, 1.2)
    ) -> ThonRingFit:
        """Measure the B-factor of the first tilt image from its Thon rings.

        The first image is the one closest to 0 degree. The B-factor is determined from
        the decay of the contrast of the Thon rings. Splines and molecules are not
        needed. This is the B-factor at the beginning of the acquisition, not the
        increment used in `set_bfactor_increment`.

        This method is only available if the tomogram is opened from a tilt series with
        the CTF parameters.

        Parameters
        ----------
        defocus_factor_range : (float, float), default (0.8, 1.2)
            Range of the defocus to search, relative to that of the CTF parameters.
        """
        if self._tilt_series is None:
            raise ValueError(
                "The B-factor can be measured only if the tomogram is opened from a "
                "tilt series."
            )
        return fit_thon_rings(self._tilt_series, defocus_factor_range)

    def _clear_multiscaled(self) -> list[int]:
        """Remove the multi-scale images and return their bin sizes."""
        removed = [b for b, _ in self._multiscaled]
        self._multiscaled.clear()
        return removed

    @classmethod
    def dummy(
        cls,
        *,
        scale: float = 1.0,
        tilt: tuple[float, float] | None = None,
        binsize: int | Iterable[int] = (),
        source: str | None = None,
        shape: tuple[int, int, int] = (24, 24, 24),
        name: str | None = None,
    ) -> Self:
        """Create a dummy tomogram."""
        dummy = ip.zeros(shape, name=name, dtype=np.float32, axes="zyx")
        dummy.source = source
        tomo = cls.from_image(
            dummy,
            scale=scale,
            tilt=tilt,
            binsize=binsize,
        )
        tomo.metadata = {"is_dummy": True}
        return tomo

    @property
    def is_dummy(self) -> bool:
        """True if this tomogram object does not have a real image."""
        return self.metadata.get("is_dummy", False)

    @classmethod
    def from_image(
        cls,
        img: _ImageType,
        *,
        scale: float | None = None,
        tilt: TiltSeriesModel | dict[str, Any] | None = None,
        binsize: int | Iterable[int] = (),
        compute: bool = True,
    ):
        """Construct a Tomogram object from a image array.

        Parameters
        ----------
        img : array-like
            Input image.
        scale : float, optional
            Pixel size in nm. If not given, will try to read from image header.
        tilt : tuple of float, optional
            Tilt model.
        binsize : int or iterable of int, optional
            Binsize to generate multiscale images. If not given, will not generate.
        compute : bool, default True
            Whether to compute the binned images.

        Returns
        -------
        Tomogram
            Tomogram object with the image that has just been read and multi-scales.
        """
        self = cls()
        if type(img) is np.ndarray:
            img = ip.asarray(img, axes="zyx")

        if scale is not None:
            img.set_scale(xyz=scale)
        else:
            if (
                abs(img.scale.z - img.scale.x) > 1e-3
                or abs(img.scale.z - img.scale.y) > 1e-3
            ):
                raise ValueError(f"Uneven scale: {img.scale}.")

        self._set_image(img)
        if source := img.source:
            self._metadata["source"] = source.resolve()
        self._metadata["scale"] = scale
        self._tilt_model = parse_tilt_model(tilt)

        if isinstance(binsize, int):
            binsize = [binsize]
        for b in sorted(binsize):
            self.add_multiscale(b, compute=compute)
        return self

    @classmethod
    def from_image_halves(
        cls,
        img1: _ImageType,
        img2: _ImageType,
        *,
        scale: float | None = None,
        tilt: TiltSeriesModel | dict[str, Any] | None = None,
        binsize: int | Iterable[int] = (),
        compute: bool = True,
    ):
        if type(img1) is not type(img2):
            raise TypeError(
                f"Image halves must be of the same type, got {type(img1)} and {type(img2)}."
            )
        img_comb = img1 + img2
        img_comb.source = None
        self = cls.from_image(
            img_comb,
            scale=scale,
            tilt=tilt,
            binsize=binsize,
            compute=compute,
        )
        self._image_halves = (img1, img2)
        return self

    @classmethod
    def imread(
        cls,
        path: str | Path,
        *,
        scale: float | None = None,
        tilt: tuple[float, float] | None = None,
        binsize: int | Iterable[int] = (),
        eager: bool = False,
        compute: bool = True,
        image_halves: tuple[str | Path, str | Path] | None = None,
    ) -> Self:
        """Read a image as a dask array.

        Parameters
        ----------
        path : path-like
            Path to the image file.
        scale : float, optional
            Pixel size in nm. If not given, will try to read from image header.
        tilt : tuple of float, optional
            Tilt model.
        binsize : int or iterable of int, optional
            Binsize to generate multiscale images. If not given, will not generate.
        eager : bool, default False
            Whether to read the image lazily. If True, the entire image will be read
            into the memory.

        Returns
        -------
        Tomogram
            Tomogram object with the image that has just been read and multi-scales.
        """
        chunks = get_config().dask_chunk
        img = lazy_imread(path, chunks=chunks)
        orig_scale = float(img.scale.x)
        if eager:
            img = img.compute()
        self = cls.from_image(
            _norm_dtype(img),
            scale=scale,
            tilt=tilt,
            binsize=binsize,
            compute=compute,
        )
        self.metadata["orig_scale"] = orig_scale
        if image_halves is not None:
            self._image_halves = _read_halves(*image_halves, chunks=chunks)
        return self

    @classmethod
    def imread_halves(
        cls,
        path1: str | Path,
        path2: str | Path,
        *,
        scale: float | None = None,
        tilt: tuple[float, float] | None = None,
        binsize: int | Iterable[int] = (),
        eager: bool = False,
        compute: bool = True,
    ) -> Self:
        chunks = get_config().dask_chunk
        img1, img2 = _read_halves(path1, path2, chunks=chunks)
        orig_scale = float(img1.scale.x)
        if eager:
            img1 = img1.compute()
            img2 = img2.compute()
        self = cls.from_image_halves(
            img1,
            img2,
            scale=scale,
            tilt=tilt,
            binsize=binsize,
            compute=compute,
        )
        self.metadata["orig_scale"] = orig_scale
        return self

    @classmethod
    def from_multiscale(
        cls,
        images: list[tuple[int, ip.ImgArray | ip.LazyImgArray]],
        *,
        scale: float | None = None,
        tilt: tuple[float, float] | None = None,
        compute_coarsest: bool = True,
    ):
        """Construct a Tomogram object from a list of multi-scale images.

        Parameters
        ----------
        images : list[tuple[int, ip.ImgArray | ip.LazyImgArray]]
            List of multi-scale images with their corresponding bin sizes.
        scale : float, optional
            Scale of the bin-1 image.
        tilt : tuple[float, float], optional
            Tilt angles of the image.
        compute_coarsest : bool, default True
            Whether to compute the coarsest image immediately.

        Returns
        -------
        Self
            Tomogram object constructed from the multi-scale images.
        """
        if len(images) == 1:
            # no multiscales available; the coarsest one is the original image itself
            _, img = images[0]
            self = cls.from_image(
                _compute_if_needed(img, compute_coarsest),
                scale=scale,
                binsize=[1],
                tilt=tilt,
            )
        else:
            _, img = images[0]
            self = cls.from_image(img, scale=scale, tilt=tilt)
            binsize_max, img_max = images[-1]
            self._multiscaled = [
                *images[1:-1],
                (binsize_max, _compute_if_needed(img_max, compute_coarsest)),
            ]
        return self

    @classmethod
    def from_tilt_series(
        cls,
        tilt_series: str | Path | TiltSeries,
        reference: ip.ImgArray,
        scale: float | None = None,
        *,
        reference_binsize: float | None = None,
        tomo_hand: Literal[-1, 1] = -1,
        binsize: int | Iterable[int] = (1,),
        shape: tuple[int, int, int] | None = None,
        tomogram_center: tuple[nm, nm, nm] | None = None,
        ctf: bool = True,
        bfactor_increment: float = 0.0,
    ) -> Self:
        """Construct a Tomogram object from a tilt series and its coarse tomogram.

        The bin-1 tomogram is never reconstructed as a whole. Subtomograms are
        reconstructed directly from the tilt series using `acryo.BackProjectionLoader`,
        and the image regions needed for analysis (such as spline fitting and lattice
        analysis) are reconstructed chunk by chunk on demand. The reference tomogram is
        available as `tilt_series.reference` for visualization, but it is never used
        for analysis.

        The reference tomogram must be reconstructed from the tilt series as in
        `BackProjectionLoader.reconstruct_tomogram`, that is, its voxel `i` is at
        `(i - shape // 2) * scale` in the tomogram space of the tilt series. By default,
        the bin-1 tomogram covers the tilt images in the (y, x) plane, its height is
        that of the reference tomogram, and the origin of the tomogram space is at its
        center (see `shape` and `tomogram_center`). The images reconstructed from the
        tilt series are always dark-background (bright density).
        The tilt images are preprocessed for each bin size when it is first needed, and
        cached until `tilt_series.release_cache()` is called.

        Parameters
        ----------
        tilt_series : path-like or TiltSeries
            Path to the tilt series json file, or the tilt series object.
        reference : ImgArray
            The coarse (binned) tomogram reconstructed from the tilt series.
        scale : float, optional
            Pixel size of the tilt images in nm, which is the scale of the tomogram. If
            not given, the pixel size of the tilt series file is used. Required for
            IMOD tilt series.
        reference_binsize : float, optional
            Bin size of the reference tomogram relative to the tilt images, which can be
            non-integer. Inferred from the pixel sizes by default.
        tomo_hand : Literal[-1, 1], default -1
            Handedness of the tomogram.
        binsize : int or iterable of int, default (1,)
            Bin sizes available for analysis.
        shape : (int, int, int), optional
            Shape of the bin-1 tomogram. By default, its (y, x) size is that of the tilt
            images (swapped if the tilt axis is close to the x axis of the images), and
            its z size is the height of the reference tomogram (rounded).
        tomogram_center : (float, float, float), optional
            Position of the origin of the tomogram space of the tilt series in nm. By
            default, it is the center of the bin-1 tomogram, `(shape - 1) / 2 * scale`,
            so that a tilt series simulated by cylindra (which projects the center of
            the simulated tomogram to the origin) is opened in the simulated frame.
        ctf : bool, default True
            Whether to perform CTF correction. If false, the CTF parameters of the tilt
            series (file or object) are ignored.
        bfactor_increment : float, default 0.0
            Increment of the B-factor (nm^2) from the first to the last tilt image, used
            to weight the tilt images (see `set_bfactor_increment`).

        Returns
        -------
        Tomogram
            Tomogram object backed by the tilt series.
        """
        from acryo.projection import TiltSeries

        from cylindra.components.tomogram import _tilt_series as _ts

        ts_path = None
        if isinstance(tilt_series, TiltSeries):
            ts = tilt_series
        else:
            ts_path = Path(tilt_series).resolve()
            ts = _ts.read_tilt_series(ts_path, scale, ctf=ctf)
        if ts.scale is None:
            raise ValueError("Pixel size of the tilt series is not set.")
        scale = ts.scale

        img_ref = reference
        # the source may be relative to the current directory
        ref_path = Path(img_ref.source).resolve() if img_ref.source else None
        if isinstance(img_ref, ip.LazyImgArray):
            img_ref = img_ref.compute()
        if img_ref.ndim != 3:
            raise ValueError(f"Reference tomogram must be 3-D, got {img_ref.ndim}-D.")
        if reference_binsize is None:
            reference_binsize = _ts.infer_reference_binsize(img_ref.scale.x, scale)
        else:
            reference_binsize = _ts.normalize_binsize(reference_binsize)
        img_ref = img_ref.astype(np.float32)  # copy, as scale will be updated
        img_ref.set_scale(zyx=scale * reference_binsize, unit="nm")
        if shape is None:
            height = img_ref.shape[0] * reference_binsize * scale
            try:
                shape = _ts.default_tomogram_shape(ts, height)
            except (OSError, ValueError):
                # the size of the tilt images is unknown, such as missing images
                shape = _ts.reference_tomogram_shape(img_ref.shape, reference_binsize)
        if tomogram_center is None:
            tomogram_center = _ts.default_tomogram_center(shape, scale)
        loader = _ts.make_loader(ts, tomogram_center, tomo_hand)
        if isinstance(binsize, int):
            binsize = [binsize]
        source = _ts.TiltSeriesSource(
            loader,
            shape,
            reference=img_ref,
            reference_binsize=reference_binsize,
            binsizes=binsize,
            name=ts_path.stem if ts_path is not None else img_ref.name,
            ctf=ctf,
            bfactor_increment=bfactor_increment,
        )

        self = cls()
        self._tilt_series = source
        self._set_image(source.image(1))
        self._tilt_model = loader.tilt_model
        self._metadata.update(source=ts_path, scale=scale, reference=ref_path)
        return self

    def with_halves(
        self, method: Literal["odd_even", "checkerboard"] = "odd_even"
    ) -> Self:
        """Split the tilt series into halves to use half tomograms **in-place**.

        Only for a tomogram opened from a tilt series. Same as the tomogram opened from
        the image halves, methods that use half tomograms (such as `detect_defects`)
        are available, but the half tomograms are not images. Their subtomograms are
        reconstructed from the halves of the tilt series, which share the preprocessed
        tilt images with the whole tilt series.

        Parameters
        ----------
        method : {"odd_even", "checkerboard"}, default "odd_even"
            Method to split the tilt series. "odd_even" assigns the tilts to the halves
            alternately in the order of the tilt angles. "checkerboard" (splitting the
            pixels of each tilt image) is not supported yet.
        """
        if self._tilt_series is None:
            raise ValueError(
                "Half tomograms can be created only for a tomogram opened from a tilt "
                "series."
            )
        self._tilt_series.set_halves(method)
        return self

    @property
    def has_halves(self) -> bool:
        """True if half tomograms are available (image halves or tilt series halves)."""
        if self._image_halves is not None:
            return True
        return (
            self._tilt_series is not None
            and self._tilt_series.halves_method is not None
        )

    def with_cache_info(self, orig_path: Path, cached: bool = False) -> Self:
        """Set cache path."""
        orig_path = Path(orig_path)
        self.metadata["orig_path"] = orig_path
        self.metadata["cache_image"] = cached
        self._image.name = orig_path.name
        for _, img in self._multiscaled:
            img.name = orig_path.name
        return self

    @property
    def shape(self) -> tuple[int, int, int]:
        """Shape of the 3D tomogram image."""
        if self._image is None:
            raise ValueError("Image is not set.")
        return self._image.shape

    @property
    def image(self) -> _ImageType:
        """Tomogram image data."""
        if self._image is None:
            raise ValueError("Image is not set.")
        return self._image

    @property
    def image_halves(self) -> tuple[_ImageType, _ImageType] | None:
        """Tomogram image halves data.

        This is None for a tomogram opened from a tilt series, even if it has halves
        (see `with_halves` and `has_halves`).
        """
        return self._image_halves

    @property
    def multiscaled(self) -> list[tuple[int, ip.ImgArray]]:
        """Get all multi-scale factor and the corresponding multiscaled images."""
        return self._multiscaled

    def _set_image(self, img: ip.LazyImgArray | np.ndarray) -> None:
        if isinstance(img, ip.LazyImgArray):
            _img = _norm_dtype(img)
        elif isinstance(img, np.ndarray):
            if img.ndim != 3:
                raise ValueError("Can only set 3-D image.")
            _img = ip.lazy.asarray(
                img, dtype=np.float32, axes="zyx", chunks=get_config().dask_chunk
            )
            if isinstance(img, ip.ImgArray):
                _img.set_scale(img)
        else:  # pragma: no cover
            raise TypeError(f"Cannot set type {type(img)} as an image.")
        if (
            abs(_img.scale.z - _img.scale.x) > 1e-4
            or abs(_img.scale.z - _img.scale.y) > 1e-4
        ):
            raise ValueError("Uneven scale.")
        self._scale = _img.scale.x
        self._image = _img

    @overload
    def nm2pixel(self, value: nm, binsize: float = 1) -> int: ...

    @overload
    def nm2pixel(
        self, value: Iterable[nm] | NDArray[np.number], binsize: float = 1
    ) -> NDArray[np.intp]: ...

    def nm2pixel(self, value, binsize: float = 1):
        """Convert nm float value into pixel value. Useful for conversion from
        coordinate to pixel position.

        Returns
        -------
        np.ndarray or int
            Pixel position.
        """
        pix = np.round(np.asarray(value) / self.scale / binsize).astype(np.int16)
        if np.isscalar(value):
            pix = int(pix)
        return pix

    def add_multiscale(self, binsize: int, compute: bool = True) -> ip.ImgArray:
        """Add new multiscaled image of given binsize."""
        # iterate from the larger bin size
        for _b, _img in reversed(self._multiscaled):
            if binsize == _b:
                warnings.warn(
                    f"Binsize {binsize} already exists in multiscale images. "
                    "Skip binning process.",
                    UserWarning,
                    stacklevel=2,
                )
                return _img
            if binsize % _b == 0:
                imgb = _img.binning(binsize // _b, check_edges=False)
                break
        else:
            if self._tilt_series is not None:
                # binning the bin-1 image means reconstructing the whole tomogram
                imgb = self._tilt_series.reconstruct(binsize)
            else:
                imgb = self.image.binning(binsize, check_edges=False)
                if isinstance(imgb, ip.LazyImgArray) and compute:
                    imgb = imgb.compute()
        self._multiscaled.append((binsize, imgb))
        self._multiscaled.sort(key=lambda x: x[0])
        return imgb

    def get_multiscale(self, binsize: int, add: bool = False) -> ip.ImgArray:
        """Get multiscaled image of given binsize."""
        for _b, _img in self._multiscaled:
            if _b == binsize:
                return _img
        if add:
            return self.add_multiscale(binsize)
        raise ValueError(f"Multiscale = {binsize} not found.")

    def get_multiscale_or_original(self, binsize: int) -> ip.ImgArray | ip.LazyImgArray:
        """Get multiscaled image of given binsize but use original one if needed.

        If the tomogram is opened from a tilt series, a lazy image reconstructed from
        the tilt series is returned for bin sizes without multi-scale images.
        """
        for _b, _img in self._multiscaled:
            if _b == binsize:
                return _img
        if self._tilt_series is not None:
            return self._tilt_series.image(binsize)
        if binsize == 1:
            return self.image
        raise ValueError(f"Multiscale = {binsize} not found.")

    # backward compatibility
    _get_multiscale_or_original = get_multiscale_or_original

    def multiscale_translation(self, binsize: float) -> nm:
        """Get lateral translation of binned image in nm."""
        return (binsize - 1) / 2 * self.scale

    def available_binsizes(self) -> list[int]:
        """List of bin sizes available for analysis."""
        binsizes = {b for b, _ in self._multiscaled}
        binsizes.add(1)
        if self._tilt_series is not None:
            binsizes.update(self._tilt_series.binsizes)
        return sorted(binsizes)

    def invert(self, cache: bool = False) -> Self:
        """Invert tomogram intensities **in-place**."""
        if self._tilt_series is not None:
            raise ValueError(
                "Tomogram from a tilt series is always dark-background and cannot be "
                "inverted. If the reference tomogram is light-background, invert only "
                "the reference image."
            )
        img_inv = -self.image
        if cache:
            img_inv.release()
        self._set_image(img_inv)
        self.metadata["is_inverted"] = True
        for i, (_b, _img) in enumerate(self._multiscaled):
            self._multiscaled[i] = (_b, -_img)
        if self._image_halves is not None:
            img1, img2 = self._image_halves
            self._image_halves = (-img1, -img2)
        return self

    def get_subtomogram_loader(
        self,
        mole: Molecules,
        output_shape: tuple[nm, nm, nm] | None = None,
        binsize: int = 1,
        order: int = 1,
    ) -> LoaderBase:
        """Create a subtomogram loader from molecules.

        The molecules of the loader, including those after alignment, are always in the
        coordinates of the tomogram for any bin size.

        If the tomogram is opened from a tilt series, subtomograms of bin sizes without
        multi-scale images are reconstructed from the tilt series.
        """
        if self._tilt_series is not None and all(
            _b != binsize for _b, _ in self._multiscaled
        ):
            if output_shape is not None:
                _shape = self.nm2pixel(output_shape, binsize=binsize)
                output_shape = tuple(int(s) for s in _shape)
            return self._tilt_series.get_loader(
                mole, binsize=binsize, output_shape=output_shape, order=order
            )
        if binsize == 1:
            try:
                img = self.get_multiscale(1)
            except ValueError:
                img = self.image
        else:
            img = self.get_multiscale(binsize)

        kwargs = {
            "order": order,
            "scale": self.scale * binsize,
            "tilt_model": self.tilt_model,
        }
        if output_shape is not None:
            kwargs["output_shape"] = tuple(self.nm2pixel(output_shape, binsize=binsize))
        return self._image_loader(img.value, mole, binsize, **kwargs)

    def get_subtomogram_and_noise_loader(
        self,
        mole: Molecules,
        output_shape: tuple[nm, nm, nm] | None = None,
        binsize: int = 1,
        order: int = 1,
    ) -> tuple[LoaderBase, LoaderBase]:
        """Create loaders of the sum and the difference of the half tomograms.

        The sum has the signal and the noise, and the difference has only the noise of
        the same level. If the tomogram is opened from a tilt series split into halves
        (see `with_halves`), the subtomograms of the halves are reconstructed from the
        halves of the tilt series.
        """
        if (ts := self._tilt_series) is not None and ts.halves_method is not None:
            if output_shape is not None:
                _shape = self.nm2pixel(output_shape, binsize=binsize)
                output_shape = tuple(int(s) for s in _shape)
            return ts.get_signal_noise_loaders(
                mole, binsize=binsize, output_shape=output_shape, order=order
            )
        if self._image_halves is None:
            raise ValueError("The tomogram does not have half tomograms.")
        img1, img2 = self._image_halves
        if binsize > 1:
            img1 = img1.binning(binsize, check_edges=False)
            img2 = img2.binning(binsize, check_edges=False)

        kwargs = {
            "order": order,
            "scale": self.scale * binsize,
        }
        if output_shape is not None:
            kwargs["output_shape"] = tuple(self.nm2pixel(output_shape, binsize=binsize))
        return (
            self._image_loader(img1.value + img2.value, mole, binsize, **kwargs),
            self._image_loader(img1.value - img2.value, mole, binsize, **kwargs),
        )

    def _image_loader(
        self,
        img: NDArray[np.float32] | da.Array,
        mole: Molecules,
        binsize: int,
        **kwargs,
    ) -> LoaderBase:
        """Loader of the image of the bin size, with molecules of the tomogram."""
        loader = SubtomogramLoader(img, mole, **kwargs)
        if binsize == 1:
            return loader
        return BinnedSubtomogramLoader(loader, self.multiscale_translation(binsize))


def _norm_dtype(img: ip.LazyImgArray):
    if img.dtype not in (np.float32, np.int8, np.int16):
        img = img.as_float()
    return img


def _read_halves(path1, path2, chunks):
    img1 = lazy_imread(path1, chunks=chunks)
    img2 = lazy_imread(path2, chunks=chunks)
    return _norm_dtype(img1), _norm_dtype(img2)


def _compute_if_needed(
    img: ip.ImgArray | ip.LazyImgArray, compute: bool
) -> ip.ImgArray:
    if compute and isinstance(img, ip.LazyImgArray):
        return img.compute()
    return img


class OriginTuple(NamedTuple):
    """Origin of the tomogram in nm."""

    z: nm
    y: nm
    x: nm
