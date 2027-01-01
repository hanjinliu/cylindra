"""Low-level tomogram simulation functions."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import impy as ip
import numpy as np
from acryo import pipe
from acryo.ctf import CTFModel, TiltSeriesCTF
from acryo.projection import (
    TiltImagePreprocessor,
    TiltSeries,
    reconstruct_tomogram,
)
from numpy.typing import NDArray

from cylindra._dask import compute, delayed
from cylindra._projection import mean_projection_max, project_molecules
from cylindra._signal_decay import SignalDecay
from cylindra.const import nm

if TYPE_CHECKING:
    from acryo import Molecules

# The pixel size (nm) at which the template 2D intensity is defined. The noise SD is
# scaled by (TEMPLATE_2D_INTENSITY_SCALE / pixel size)**2 so that the same relative
# noise SD gives the same electron dose at any pixel size.
TEMPLATE_2D_INTENSITY_SCALE = 0.1  # 1 A/pixel
# The pixel size (nm) at which the template 2D intensity is actually computed. The
# value is converted to TEMPLATE_2D_INTENSITY_SCALE assuming that it is inversely
# proportional to the pixel size, because the noise level is calibrated anyway.
_TEMPLATE_2D_INTENSITY_COMPUTE_SCALE = 0.5


def simulate_tilt_series(
    components: Iterable[tuple[Molecules, str | Path]],
    degrees: Iterable[float],
    shape: tuple[int, int, int],
    scale: nm,
    ctf: CTFInput | None = None,
    bfactor: float = 0.0,
    acquisition_scheme: AcquisitionScheme | None = None,
) -> SimulatedTiltSeries:
    """Simulate a tilt series without noise.

    Parameters
    ----------
    components : iterable of (Molecules, path)
        Molecules and the path to the template image. Templates are rescaled to `scale`.
    degrees : iterable of float
        Tilt angles in degree, around the y axis.
    shape : (int, int, int)
        Shape of the tomogram. The voxel `i` of the tomogram is at `i * scale`.
    scale : nm
        Pixel size of the tilt series and the tomogram.
    ctf : CTFInput, optional
        CTF applied to the projection of each molecule. The defocus is that of the
        center of the tomogram.
    bfactor : float, default 0.0
        B-factor (nm^2) common to all the images of the tilt series.
    acquisition_scheme : AcquisitionScheme, optional
        How the tilt series is acquired. The signal decays by the cumulative dose (see
        `SignalDecay`), which is also set to the output `TiltSeries`. The radiation
        damage is not simulated by default.

    Returns
    -------
    SimulatedTiltSeries
        The tilt series, to which noise can be added.

    Examples
    --------
    >>> sim = simulate_tilt_series(
    ...     [(molecules, template_path)],
    ...     degrees, shape, scale, ctf=ctf, bfactor=5,
    ...     acquisition_scheme=AcquisitionScheme(dose_per_tilt=3.0),
    ... )
    >>> images = sim.with_noise(5.0, rng=0)
    >>> json_path = sim.save("image.mrc", images, light_background=True)
    """
    ctf = ctf or CTFInput()
    scheme = acquisition_scheme or AcquisitionScheme()
    degrees = np.asarray(degrees, dtype=np.float64)
    _components = list[tuple["Molecules", NDArray[np.float32]]]()
    intensities = list[float]()
    for mole, path in components:
        _components.append((mole, pipe.from_file(path).provide(scale)))
        intensities.append(template_2d_intensity(path))
    intensity = mean_template_2d_intensity(
        intensities, [mole.count() for mole, _ in _components]
    )
    tilt_series = projected_tilt_series(
        degrees, scale, shape[1:], ctf=ctf.remaining_ctf(degrees.size)
    )
    tilt_series = scheme.set_dose(tilt_series, degrees)
    images = project_molecules(
        _components,
        degrees,
        shape,
        scale,
        ctf=ctf.ctf_model,
        decay=SignalDecay.from_tilt_series(tilt_series, bfactor),
    )
    images = ip.asarray(images, axes=["degree", "y", "x"], name="Simulated")
    return SimulatedTiltSeries(
        images=images.set_scale(y=scale, x=scale),
        degrees=degrees,
        ctf=ctf,
        tilt_series=tilt_series,
        template_2d_intensity=intensity,
        template_2d_intensities=tuple(intensities),
    )


@dataclass(frozen=True)
class SimulatedTiltSeries:
    """A simulated tilt series without noise (see `simulate_tilt_series`)."""

    images: ip.ImgArray
    """Tilt images without noise nor the CTF correction."""
    degrees: NDArray[np.float64]
    """Tilt angles (deg) used for the projection."""
    ctf: CTFInput
    """CTF of the simulation."""
    tilt_series: TiltSeries
    """The tilt series that describes the images of `with_noise`."""
    template_2d_intensity: float
    """The unit of the noise, the average of the 2D intensities of the templates."""
    template_2d_intensities: tuple[float, ...]
    """2D intensity of the template of each component."""

    @property
    def scale(self) -> nm:
        """Pixel size of the tilt images."""
        return self.images.scale.x

    def with_noise(
        self, noise_sd_relative: float, rng: np.random.Generator | int | None = None
    ) -> ip.ImgArray:
        """Tilt images with noise, whose CTF is corrected if `ctf.corrected`.

        Parameters
        ----------
        noise_sd_relative : float
            Standard deviation of the noise relative to the 2D intensity of the
            templates per 1 A/pixel (see `noise_sd`).
        rng : random generator or int, optional
            Random generator or the seed of the noise.
        """
        sd = noise_sd(self.template_2d_intensity, noise_sd_relative, self.scale)
        return self.ctf.recover(add_noise(self.images, sd, rng), self.degrees)

    def save(
        self, path: str | Path, images: ip.ImgArray, light_background: bool = False
    ) -> Path:
        """Save the images and the JSON file of the tilt series.

        Parameters
        ----------
        path : path-like
            Path to the image. The JSON file is saved with the same name.
        images : ip.ImgArray
            Output of `with_noise`.
        light_background : bool, default False
            If true, the intensity is inverted, as is expected by `open_tilt_series`.

        Returns
        -------
        Path
            Path to the JSON file, which can be opened with `tomo_hand=-1`.
        """
        path = Path(path)
        # `images` may be `self.images`, whose axes must not be updated
        out = np.asarray(images)
        out = ip.asarray(-out if light_background else out, axes="zyx")
        out.set_scale(zyx=self.scale, unit="nm").imsave(path)
        json_path = path.with_suffix(".json")
        # relative to the JSON file
        ts = self.tilt_series.replace(image_path=Path(path.name))
        json_path.write_text(ts.dump_json())
        return json_path


class CTFInput(NamedTuple):
    """CTF of the simulation. The CTF is not simulated by default."""

    ctf_model: CTFModel | None = None
    kv: float | None = None
    corrected: bool = False

    @classmethod
    def from_dict(cls, ctf: dict | None) -> CTFInput:
        """Create from a dictionary.

        The dictionary has the arguments of `CTFModel.from_kv`, "kv",
        "spherical_aberration" (mm), "defocus" (um) and "amplitude". If "correct" is
        "phaseflip" (default), the CTF is corrected after adding the noise. If "none",
        the CTF is left in the images.
        """
        if ctf is None:
            return cls()
        ctf = ctf.copy()
        correction_method = ctf.pop("correct", "phaseflip")
        if correction_method not in ("none", "phaseflip"):
            raise ValueError(f"Unknown CTF correction method: {correction_method}")
        return cls(
            ctf_model=CTFModel.from_kv(**ctf),
            kv=float(ctf["kv"]),
            corrected=correction_method == "phaseflip",
        )

    def with_bfactor(self, bfactor: float) -> CTFModel | None:
        """CTF model with the B-factor, for plotting."""
        if self.ctf_model is None:
            return None
        return replace(self.ctf_model, bfactor=bfactor)

    def tilt_series_ctf(self, ntilts: int) -> TiltSeriesCTF:
        """CTF parameters of the tilt images, at the center of the tomogram."""
        return TiltSeriesCTF(
            defocus_u=np.full(ntilts, self.ctf_model.defocus, dtype=np.float64),
            voltage=self.kv,
            spherical_aberration=self.ctf_model.spherical_aberration,
            amplitude_contrast=self.ctf_model.amplitude,
        )

    def remaining_ctf(self, ntilts: int) -> TiltSeriesCTF | None:
        """CTF parameters of the CTF left in the simulated tilt images, if any."""
        if self.ctf_model is None or self.corrected:
            return None
        return self.tilt_series_ctf(ntilts)

    def recover(self, img: ip.ImgArray, degrees: NDArray[np.floating]) -> ip.ImgArray:
        """Correct the CTF of the projections of `project_molecules`, if needed."""
        if self.ctf_model is None or not self.corrected:
            return img
        return flip_phase(img, degrees, self.tilt_series_ctf(len(degrees)))


class AcquisitionScheme(NamedTuple):
    """How the tilt series is acquired in the simulation."""

    dose_per_tilt: float = 0.0  # e/A^2

    @classmethod
    def from_dict(cls, scheme: dict | None) -> AcquisitionScheme:
        """Create from a dictionary.

        "dose_per_tilt" is the electron dose (e/A^2) of each tilt image. The signal does
        not decay if it is 0 or not given.
        """
        scheme = dict(scheme or {})
        if unknown := set(scheme) - set(cls._fields):
            raise ValueError(
                f"Unknown keys in the acquisition scheme: {sorted(unknown)}. Available "
                f"keys are {list(cls._fields)}."
            )
        return cls(**{k: float(v) for k, v in scheme.items()})

    def set_dose(
        self, tilt_series: TiltSeries, degrees: NDArray[np.floating]
    ) -> TiltSeries:
        """Set the acquisition order of the images of `degrees` and the dose."""
        if not (np.isfinite(self.dose_per_tilt) and self.dose_per_tilt >= 0):
            raise ValueError(
                f"dose_per_tilt must be non-negative, got {self.dose_per_tilt}."
            )
        order = dose_symmetric_order(degrees)
        tilt_series = tilt_series.replace(acquisition_order=order)
        if self.dose_per_tilt == 0:
            return tilt_series
        return tilt_series.with_dose_per_tilt(self.dose_per_tilt)


def dose_symmetric_order(degrees: NDArray[np.floating]) -> NDArray[np.intp]:
    """0-based acquisition order of the tilt images in the dose-symmetric scheme.

    The acquisition starts from the tilt angle closest to 0 degree and proceeds to the
    higher angles on both sides, switching the side every two images. For example, the
    tilt angles `[-6, -3, 0, 3, 6]` are the `[3, 2, 0, 1, 4]`-th images. After one side
    is finished, the other side is taken continuously.
    """
    degrees = np.asarray(degrees, dtype=np.float64)
    order = np.argsort(degrees, kind="stable")
    # position from the first image, in the ascending order of the tilt angles
    pos = np.arange(order.size) - np.argmin(np.abs(degrees[order]).round(4))
    # positive side is the 1, 4, 5, 8, 9, ... and negative side is 2, 3, 6, 7, ...-th
    nth = np.abs(pos)
    keys = 2 * nth - np.where(pos > 0, nth % 2, (nth + 1) % 2)
    keys[pos == 0] = 0
    out = np.empty(order.size, dtype=np.intp)
    out[order[np.argsort(keys)]] = np.arange(order.size)
    return out


def template_2d_intensity(path: str | Path) -> float:
    """The 2D intensity of a template.

    The mean of the maximum values of the projections of the template (see
    `mean_projection_max`) per `TEMPLATE_2D_INTENSITY_SCALE` nm/pixel. It is computed
    at `_TEMPLATE_2D_INTENSITY_COMPUTE_SCALE` nm/pixel and converted assuming that it
    is inversely proportional to the pixel size, because the computation at 0.1
    nm/pixel takes a few seconds even for a template of 10 nm.
    """
    template = pipe.from_file(path).provide(_TEMPLATE_2D_INTENSITY_COMPUTE_SCALE)
    factor = _TEMPLATE_2D_INTENSITY_COMPUTE_SCALE / TEMPLATE_2D_INTENSITY_SCALE
    return mean_projection_max(template) * factor


def mean_template_2d_intensity(
    intensities: Sequence[float], counts: Sequence[int]
) -> float:
    """The template 2D intensity of the simulation, the unit of the noise.

    The 2D intensities of the templates weighted by the number of the molecules.
    """
    counts = np.array(counts, dtype=np.float64)
    if counts.sum() == 0:
        raise ValueError("No molecule to simulate.")
    return float(np.dot(counts, intensities) / counts.sum())


def noise_sd(
    template_2d_intensity: float, noise_sd_relative: float, scale: nm
) -> float:
    """Absolute standard deviation of the noise of the images of pixel size `scale`.

    A projection is the sum of the voxel values along the beam, so the signal per pixel
    is proportional to `1 / scale`. For the same electron dose, the SD of the white
    noise per pixel is proportional to `1 / scale**2`.
    """
    if noise_sd_relative < 0:
        raise ValueError(
            f"noise_sd_relative must be non-negative, got {noise_sd_relative}."
        )
    if noise_sd_relative > 0 and not template_2d_intensity > 0:
        raise ValueError(
            "template_2d_intensity must be positive to add noise, got "
            f"{template_2d_intensity}."
        )
    factor = (TEMPLATE_2D_INTENSITY_SCALE / scale) ** 2
    return template_2d_intensity * noise_sd_relative * factor


def add_noise(
    images: ip.ImgArray, sd: float, rng: np.random.Generator | int | None = None
) -> ip.ImgArray:
    """Add Gaussian noise of standard deviation `sd` to the images."""
    if sd < 1e-6:
        return images
    # `rng.normal` generates the noise of the whole tilt series in float64
    noise = np.random.default_rng(rng).standard_normal(images.shape, dtype=np.float32)
    noise *= sd
    noise += np.asarray(images)
    return ip.asarray(noise, like=images)


def projected_tilt_series(
    degrees: NDArray[np.floating],
    scale: nm,
    image_shape: tuple[int, int],
    ctf: TiltSeriesCTF | None = None,
) -> TiltSeries:
    """The tilt series of the projections of `project_molecules`.

    The tilt series reproduces the simulated tomogram if opened with `tomo_hand=-1`.
    """
    # The tomogram is mirrored along the z axis if `tomo_hand=-1`, which inverts the
    # tilt angles. The simulator projects the center of the tomogram to the pixel
    # `(n - 1) / 2` of the tilt images, while the tilt series projects it to `n // 2`.
    # With the translation, the origin of the tilt series is the center of the
    # simulated tomogram, which is the default origin of `open_tilt_series`.
    center_shift = np.array([(n - 1) / 2 - n // 2 for n in image_shape]) * scale
    return TiltSeries(
        tilt_angles=-np.asarray(degrees, dtype=np.float64),
        tilt_axis_angle=0.0,
        sample_translations=np.tile(center_shift, (len(degrees), 1)),
        scale=scale,
        ctf=ctf,
    )


def flip_phase(
    tilt_images: ip.ImgArray, degrees: NDArray[np.floating], ctf: TiltSeriesCTF
) -> ip.ImgArray:
    """Correct the CTF of the projections of `project_molecules` by phase flipping.

    The phase is flipped with the defocus at each position of the tilt images, in the
    same way as `open_tilt_series`.
    """
    scale = tilt_images.scale.x
    images = np.asarray(tilt_images)
    ts = projected_tilt_series(degrees, scale, images.shape[1:], ctf=ctf)
    # only corrects the CTF (high=1.0 keeps the corners of the Fourier space)
    preprocessor = TiltImagePreprocessor(
        high=1.0,
        subtract_background=False,
        normalize=False,
        filters=(ts.ctf_correction(),),
    )
    out = compute(*[delayed(preprocessor)(im, i, scale) for i, im in enumerate(images)])
    # the preprocessor subtracts the mean
    out = np.stack(out) + images.mean(axis=(1, 2), keepdims=True)
    return ip.asarray(out, like=tilt_images)


def back_project(
    tilt_images: ip.ImgArray,
    degrees: NDArray[np.floating],
    scale: nm,
    height: int,
) -> ip.ImgArray:
    """Reconstruct the tomogram from the projections of the simulator.

    The tilt images must be projected around the y axis as in `project_molecules`.
    The tomogram is reconstructed by direct Fourier inversion
    (`acryo.projection.reconstruct_tomogram`), and its voxel `i` is at `i * scale` in
    the simulated tomogram for any shape.
    """
    images = np.array(tilt_images, dtype=np.float32)  # copy
    images -= images.mean(axis=(1, 2), keepdims=True)
    shape = (height, *images.shape[1:])
    tilt_series = projected_tilt_series(degrees, scale, images.shape[1:])
    # The tilt series is of the tomogram mirrored along the z axis (`tomo_hand=-1`),
    # and its origin is the center `(n - 1) / 2` of the simulated tomogram, while the
    # voxel `i` of `reconstruct_tomogram` is at `i - n // 2` from the origin.
    offset = np.array(shape) // 2 - (np.array(shape) - 1) / 2
    to_tomo = np.diag([-1.0, 1.0, 1.0, 1.0])
    to_tomo[:3, 3] = -offset * scale
    tilt_series = tilt_series.replace(levelled2tomo=to_tomo @ tilt_series.levelled2tomo)
    tomogram = reconstruct_tomogram(tilt_series, images, shape, dtype=np.float32)
    return ip.asarray(tomogram, axes="zyx").set_scale(zyx=scale, unit="nm")
