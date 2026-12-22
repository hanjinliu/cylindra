from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Literal, Self

import impy as ip
import numpy as np
import polars as pl
from acryo import Molecules
from numpy.typing import ArrayLike, NDArray

from cylindra._dask import Delayed, compute
from cylindra._layer_line import LayerLineFit, fit_layer_line
from cylindra.components._ftprops import (
    ClockwiseResult,
    LatticeAnalyzer,
    LatticeParams,
    LatticeParamsCartesian,
    RadialFTProfiles,
    RadialTemplates,
    get_polar_image,
    is_clockwise,
    mean_lattice_params,
    radial_grid,
)
from cylindra.components._mirror_image_correction import (
    MirrorImageCorrector,
    MirrorImageModel,
)
from cylindra.components._peak import find_centroid_peak
from cylindra.components.spline import CylSpline
from cylindra.components.tomogram import _misc, _straighten
from cylindra.components.tomogram._spline_list import SplineList
from cylindra.components.tomogram._tomo_base import Tomogram
from cylindra.const import ExtrapolationMode, Mode, Ori, nm
from cylindra.const import MoleculesHeader as Mole
from cylindra.const import PropertyNames as H
from cylindra.utils import (
    ceilint,
    centroid_2d,
    crop_tomograms,
    rotated_auto_zncc,
    roundint,
    roundint_odd,
    set_gpu,
)

if TYPE_CHECKING:
    from cylindra.components.cylindric import CylinderModel
    from cylindra.components.spline import SplineConfig

LOGGER = logging.getLogger("cylindra")


class CylTomogram(Tomogram):
    """Tomogram with cylindrical splines."""

    def __init__(self):
        super().__init__()
        self._splines = SplineList()

    @property
    def splines(self) -> SplineList:
        """List of splines."""
        return self._splines

    def add_spline(
        self,
        coords: ArrayLike,
        *,
        order: int = 3,
        err_max: nm = 0.5,
        extrapolate: ExtrapolationMode | str = ExtrapolationMode.linear,
        config: SplineConfig | dict[str, Any] = {},
    ) -> None:
        """Add spline path to tomogram.

        Parameters
        ----------
        coords : array-like
            (N, 3) array of coordinates. A spline curve that fit it well is added.
        order : int, optional
            Order of spline curve.
        extrapolate : str, optional
            Extrapolation mode of the spline.
        config : SplineConfig or dict, optional
            Configuration for spline fitting.
        """
        _coords = np.asarray(coords)
        ncoords = _coords.shape[0]
        spl = CylSpline(
            order=order,
            config=config,
            extrapolate=extrapolate,
        ).fit(_coords, err_max=err_max)
        interval: nm = 30.0
        length = spl.length()

        n = int(length / interval) + 1
        fit = spl.map(np.linspace(0, 1, n))
        if ncoords <= spl.order and ncoords < fit.shape[0]:
            return self.add_spline(
                fit,
                order=order,
                err_max=err_max,
                extrapolate=extrapolate,
                config=config,
            )

        self.splines.append(spl)
        return None

    @_misc.batch_process
    def make_anchors(
        self,
        i: int = None,
        *,
        interval: nm | None = None,
        n: int | None = None,
        max_interval: nm | None = None,
    ):
        """Make anchors on spline object(s).

        Parameters
        ----------
        interval : nm, optional
            Anchor intervals.
        n : int, optional
            Number of anchors
        max_interval : nm, optional
            Maximum interval between anchors.

        """
        self.splines[i].make_anchors(interval=interval, n=n, max_interval=max_interval)
        return None

    def align_to_polarity(self, orientation: Ori | str = Ori.MinusToPlus) -> Self:
        """Align all the splines in the direction parallel to the given polarity.

        Parameters
        ----------
        orientation : Ori or str, default Ori.MinusToPlus
            To which direction splines will be aligned.

        Returns
        -------
        Tomogram object
            Same object with updated splines.
        """
        orientation = Ori(orientation)
        if orientation is Ori.none:
            raise ValueError("Must be PlusToMinus or MinusToPlus.")
        for i, spl in enumerate(self.splines):
            if spl.orientation is Ori.none:
                raise ValueError(f"Spline-{i} has no orientation.")
            if spl.orientation != orientation:
                try:
                    self.splines[i] = spl.invert()
                except Exception as e:
                    raise type(e)(f"Cannot invert spline-{i}: {e}")
        return self

    @_misc.batch_process
    def fit(
        self,
        i: int = None,
        *,
        max_interval: nm = 30.0,
        degree_precision: float = 0.5,
        binsize: int = 1,
        err_max: nm = 1.0,
        edge_sigma: nm = 2.0,
        max_shift: nm = 5.0,
        n_rotations: int = 5,
    ) -> _misc.FitResult:
        """Roughly fit splines to cylindrical structures.

        Subtomograms will be sampled at every `max_interval` nm. In dense mode,
        Subtomograms will be masked relative to XY-plane, using sigmoid function.
        Sharpness of the sigmoid function is determined by `dense_mode_sigma`
        (`dense_mode_sigma=0` corresponds to a step function).

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID that you want to fit.
        max_interval : nm, default 30.0
            Maximum interval of sampling points in nm unit.
        degree_precision : float, default 0.5
            Precision of xy-tilt degree in angular correlation.
        binsize : int, default 1
            Multiscale bin size used for fitting.
        edge_sigma : nm, default 2.0
            Sharpness of mask at the edges. If not None, fitting will be executed after regions
            outside the cylinder are masked. Soft mask is important for precision because sharp
            changes in intensity cause strong correlation at the edges.
        max_shift: nm, default 5.0
            Maximum shift from the true center of the cylinder. This parameter is used in phase
            cross correlation.
        n_rotations : int, default 5
            Number of rotations to be tested during finding the cylinder center.

        Returns
        -------
        FitResult
            Result of fitting.
        """
        LOGGER.info(f"Running: {self.__class__.__name__}.fit, i={i}")
        spl = self.splines[i]
        anc = spl.prep_anchor_positions(max_interval=max_interval)
        subtomograms, center_px, interval, scale = self._prep_fit_spline(
            spl, anc, binsize
        )

        with set_gpu():
            subtomograms = _misc.soft_mask_edges(
                subtomograms, spl, anc, scale, edge_sigma
            )
            ds = spl.map(anc, der=1)
            yx_tilt = np.rad2deg(np.arctan2(-ds[:, 2], ds[:, 1]))
            degree_max = 14.0
            nrots = roundint(degree_max / degree_precision) + 1

            # Angular correlation
            out = _misc.dask_angle_corr(subtomograms, yx_tilt, nrots=nrots)
            refined_tilt_deg = np.array(out)
            refined_tilt_rad = np.deg2rad(refined_tilt_deg)

            # If subtomograms are sampled at short intervals, angles should be smoothened to
            # avoid overfitting.
            size = 2 * roundint(48.0 / interval) + 1
            if size > 1:
                # Mirror-mode padding is "a b c d | c b a".
                refined_tilt_rad = _misc.angle_uniform_filter(
                    refined_tilt_rad, size=size, mode=Mode.mirror
                )
                refined_tilt_deg = np.rad2deg(refined_tilt_rad)

            # Rotate subtomograms in YX plane
            for _j, img in enumerate(subtomograms):
                img: ip.ImgArray
                angle = refined_tilt_deg[_j]
                img.rotate(-angle, cval=0, update=True)

            if edge_sigma is not None:
                # Regions outside the mask don't need to be considered.
                xc = int(subtomograms.shape.x / 2)
                w = int(spl.config.fit_width / scale / 2)
                subtomograms = subtomograms[ip.slicer.x[xc - w : xc + w + 1]]

            # zx-shift correction by self-ZNCC
            subtomo_proj = subtomograms.mean(axis="y")
            max_shift_px = max_shift / scale * 2
            pf_ang = 360 / spl.config.npf_range.center
            degrees = np.linspace(-pf_ang / 2, pf_ang / 2, n_rotations) + 180
            shifts = _misc.multi_rotated_auto_zncc(subtomo_proj, degrees, max_shift_px)

        # Update spline coordinates.
        # The shifts are measured from the centers of the subtomograms, which are the
        # (integer) pixel positions used for cropping, so they must be the origin here.
        coords_px = center_px.astype(np.float32)
        coords_px_new = _misc.shift_coords(coords_px, shifts, refined_tilt_rad)
        coords = coords_px_new * scale + self.multiscale_translation(binsize)

        # Update spline parameters
        self.splines[i] = spl.fit(coords, err_max=err_max)
        result = _misc.FitResult(shifts * scale)
        LOGGER.info(f" >> Shift RMSD = {result.rmsd:.3f} nm")
        return result

    @_misc.batch_process
    def fit_centroid(
        self,
        i: int = None,
        *,
        max_interval: nm = 30.0,
        binsize: int = 1,
        err_max: nm = 1.0,
        max_shift: nm = 5.0,
    ) -> _misc.FitResult:
        LOGGER.info(f"Running: {self.__class__.__name__}.fit_centroid, i={i}")
        spl = self.splines[i]
        anc = spl.prep_anchor_positions(max_interval=max_interval)
        scale = self.scale * binsize

        # sample subtomograms
        loader = _misc.prep_loader_for_refine(self, spl, anc, binsize)
        subtomograms = ip.asarray(loader.asnumpy(), axes="pzyx").mean(axis="y")[
            ip.slicer.x[::-1]
        ]
        num, lz, lx = subtomograms.shape
        dpx = ceilint(max_shift / scale)
        sl_z = slice(max((lz - 1) // 2 - dpx, 0), min(lz // 2 + dpx + 1, lz))
        sl_x = slice(max((lx - 1) // 2 - dpx, 0), min(lx // 2 + dpx + 1, lx))
        centers = np.stack(
            [centroid_2d(patch, sl_z, sl_x) for patch in subtomograms], axis=0
        )
        shifts = centers - np.column_stack(
            [
                np.full(num, (sl_z.start + sl_z.stop - 1) / 2),
                np.full(num, (sl_x.start + sl_x.stop - 1) / 2),
            ]
        )
        self.splines[i] = spl.shift(anc, shifts=shifts * scale, err_max=err_max)
        result = _misc.FitResult(shifts * scale)
        LOGGER.info(f" >> Shift RMSD = {result.rmsd:.3f} nm")
        return result

    @_misc.batch_process
    def refine(
        self,
        i: int = None,
        *,
        max_interval: nm = 30.0,
        binsize: int = 1,
        err_max: nm = 1.0,
        corr_allowed: float = 0.9,
        max_shift: nm = 2.0,
        n_rotations: int = 3,
        npf_prior_mean_sd: tuple[float, float] | None = None,
    ) -> _misc.FitResult:
        """Spline refinement using global lattice structural parameters.

        Refine spline using the result of previous fit and the global structural
        parameters. During refinement, Y-projection of XZ cross section of cylinder is
        rotated with the twist angles, thus is much more precise than the coarse
        fitting.

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID that you want to fit.
        max_interval : nm, default 24.0
            Maximum interval of sampling points in nm unit.
        binsize : int, default 1
            Multiscale bin size used for refining.
        corr_allowed : float, defaul is 0.9
            How many images will be used to make template for alignment. If 0.9, then top
            90% will be used.
        max_shift: nm, default 2.0
            Maximum shift from the true center of the cylinder. This parameter is used in
            phase cross correlation.
        n_rotations : int, default 3
            Number of rotations to be tested during finding the cylinder center.
        npf_prior_mean_sd: tuple[float, float], optional
            Prior mean and standard deviation for the number of protofilaments (npf).

        Returns
        -------
        FitResult
            Result of fitting.
        """
        LOGGER.info(f"Running: {self.__class__.__name__}.refine, i={i}")
        spl = self.splines[i]
        _required = [H.spacing, H.twist, H.npf]
        if not spl.props.has_glob(_required):
            if (radius := spl.radius) is None:
                radius = self.measure_radius(
                    i=i,
                    binsize=binsize,
                    positions="auto",
                    update=False,
                )
            with spl.props.temp_glob(radius=radius):
                gprops = self.global_cft_params(
                    i=i, binsize=binsize, nsamples=1, update=False,
                    npf_prior_mean_sd=npf_prior_mean_sd,
                )  # fmt: skip
        else:
            LOGGER.info(" >> Using existing global properties.")
            gprops = spl.props.glob.select(_required)
        gdict = {k: float(gprops[k][0]) for k in _required}
        ancs = spl.prep_anchor_positions(max_interval=max_interval)

        # Calculate Fourier parameters by cylindrical transformation along spline.
        # Skew angles are divided by the angle of single protofilament and the residual
        # angles are used, considering missing wedge effect.
        space = gdict[H.spacing]
        twist = gdict[H.twist]
        npf = roundint(gdict[H.npf])

        LOGGER.info(f" >> Parameters: spacing = {space:.2f} nm, twist = {twist:.3f} deg, PF = {npf}")  # fmt: skip

        # complement twisting
        pf_ang = 360 / npf
        twists = _misc.get_twists(spl.length(), ancs.size, space, twist, npf)
        scale = self.scale * binsize
        loader = _misc.prep_loader_for_refine(self, spl, ancs, binsize, twists)
        subtomograms = ip.asarray(loader.asnumpy(), axes="pzyx", dtype=np.float32)
        subtomograms[:] -= subtomograms.mean()  # normalize
        subtomograms.set_scale(zyx=scale)

        degrees = np.linspace(-pf_ang / 2, pf_ang / 2, n_rotations) + 180
        max_shift_px = max_shift / scale
        _flip_x = ip.slicer.x[::-1]
        with set_gpu():
            inputs = subtomograms.mean(axis="y")[_flip_x]

            # Align twist-corrected images
            shifts_loc = _misc.multi_rotated_auto_zncc(inputs, degrees, max_shift_px)
            tasks = [
                _misc.delayed_translate(inputs[_j], shifts_loc[_j])
                for _j in range(ancs.size)
            ]
            imgs_aligned = _filter_by_corr(
                np.stack(compute(*tasks), axis="p"),
                corr_allowed,
            )

            # Make 2D template using coarse aligned images.
            imgcory = imgs_aligned.mean(axis="p")
            shift = rotated_auto_zncc(
                imgcory, degrees=degrees, max_shifts=max_shift_px * 2
            )
            template = imgcory.affine(translation=shift, mode=Mode.constant, cval=0.0)

            # Align twist-corrected images to the template. The images are reversed
            # in x, while the missing wedge and the rotation by twisting are defined
            # in the frame of the subtomograms. Therefore, the template is masked in
            # that frame and the shifts are rotated by the reversed angles.
            quat = loader.molecules.quaternion()
            tasks = [
                _misc.delayed_zncc_maximum(
                    inputs[_j],
                    _misc.mask_missing_wedge(
                        template[_flip_x], self.tilt_model, quat[_j]
                    )[_flip_x],
                    max_shift_px,
                    -twists[_j],
                )
                for _j in range(ancs.size)
            ]
            shifts = np.stack(compute(*tasks), axis=0)

        # Update spline parameters
        self.splines[i] = spl.shift(ancs, shifts=shifts * scale, err_max=err_max)
        result = _misc.FitResult(shifts * scale)
        LOGGER.info(f" >> Shift RMSD = {result.rmsd:.3f} nm")
        return result

    @_misc.batch_process
    def measure_radius(
        self,
        i: int = None,
        *,
        binsize: int = 1,
        positions: NDArray[np.float32] | Literal["auto", "anchor"] = "auto",
        min_radius: nm = 1.0,
        max_radius: nm = 100.0,
        update: bool = True,
    ) -> nm:
        """Measure radius using radial profile from the center.

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID that you want to measure.
        binsize : int, default 1
            Multiscale bin size used for radius calculation.
        positions : array-like or "auto" or "anchor", default "auto"
            Sampling positions (between 0 and 1) to calculate radius. If "anchor"
            is given, anchors of the spline will be used. If "auto" is given,
            three positions along the spline will be used.
        min_radius : nm, default 1.0
            Minimum radius of the cylinder.
        max_radius : nm, default 100.0
            Maximum radius of the cylinder.
        update : bool, default True
            If True, global radius property will be updated.

        Returns
        -------
        float (nm)
            Cylinder radius.
        """
        LOGGER.info(f"Running: {self.__class__.__name__}.measure_radius, i={i}")
        spl = self.splines[i]

        if isinstance(positions, str) and positions == "auto":
            nanchor = 3
            pos = 1 / nanchor * np.arange(nanchor) + 0.5 / nanchor
        elif isinstance(positions, str) and positions == "anchor":
            pos = spl.anchors
        else:
            pos = np.asarray(positions, dtype=np.float32)

        input_img = self._get_multiscale_or_original(binsize)

        depth = spl.config.fit_depth
        _scale = input_img.scale.x
        min_radius_px = min_radius / _scale
        max_radius = min(max_radius, spl.config.fit_width / 2)
        max_radius_px = max_radius / _scale
        spl_trans = spl.translate([-self.multiscale_translation(binsize)] * 3)
        tasks = [
            _misc.get_radial_prof(
                input_img, spl_trans, anc, (min_radius, max_radius), depth
            )
            for anc in pos
        ]
        # get the mean profile for all the positions.
        profs: list[NDArray[np.float32]] = compute(*tasks)
        prof = np.stack(profs, axis=0).mean(axis=0)

        imax_sub = find_centroid_peak(prof, *_misc.get_thickness(spl, _scale))
        offset_px = _misc.get_radius_offset(min_radius_px, max_radius_px)
        radius = (imax_sub + offset_px) * _scale
        if update:
            spl.props.update_glob(
                [pl.Series(H.radius, [radius], dtype=pl.Float32)],
                bin_size=binsize,
            )
        LOGGER.info(f" >> Radius = {radius:.3f} nm")
        return radius

    @_misc.batch_process
    def local_radii(
        self,
        *,
        i: int = None,
        depth: nm = 50.0,
        binsize: int = 1,
        min_radius: nm = 1.0,
        max_radius: nm = 100.0,
        update: bool = True,
        update_glob: bool = True,
    ) -> pl.Series:
        """Measure the local radii along the splines.

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID that you want to analyze.
        depth : nm, default 50.0
            Longitudinal length of subtomograms for calculation.
        binsize : int, default 1
            Multiscale binsize to be used.
        min_radius : nm, default 1.0
            Minimum radius of the cylinder.
        max_radius : nm, default 100.0
            Maximum radius of the cylinder.
        update : bool, default True
            If True, spline properties will be updated.
        update_glob : bool, default True
            If True, global properties will be updated using the mean of the local
            radii.

        Returns
        -------
        pl.Series
            Radii along the spline.
        """
        LOGGER.info(f"Running: {self.__class__.__name__}.local_radii, i={i}")
        spl = self.splines[i]

        input_img = self._get_multiscale_or_original(binsize)

        depth = spl.config.fit_depth
        _scale = input_img.scale.x
        thickness = _misc.get_thickness(spl, _scale)
        min_radius_px = min_radius / _scale
        max_radius = min(max_radius, spl.config.fit_width / 2)
        max_radius_px = max_radius / _scale
        offset_px = _misc.get_radius_offset(min_radius_px, max_radius_px)
        spl_trans = spl.translate([-self.multiscale_translation(binsize)] * 3)
        tasks = []
        for anc in spl_trans.anchors:
            task = _misc.get_radial_prof(
                input_img, spl_trans, anc, (min_radius, max_radius), depth
            )
            tasks.append(task)
        profs: list[NDArray[np.float32]] = compute(*tasks)
        radii = list[float]()
        for prof in profs:
            imax_sub = find_centroid_peak(prof, *thickness)
            radii.append((imax_sub + offset_px) * _scale)

        out = pl.Series(H.radius, radii, dtype=pl.Float32)
        if update:
            spl.props.update_loc([out], depth, bin_size=binsize)
        if update_glob:
            spl.props.update_glob([pl.Series(H.radius, [out.mean()])], bin_size=binsize)
        return out

    @_misc.batch_process
    def local_cft_params(
        self,
        *,
        i: int = None,
        depth: nm = 50.0,
        binsize: int = 1,
        radius: nm | Literal["local", "global"] = "global",
        nsamples: int = 8,
        update: bool = True,
        update_glob: bool = False,
        npf_prior_mean_sd: tuple[float, float] | None = None,
        radial_templates: Literal["global"] | RadialTemplates | None = None,
        bfactor_increment: float = 0.0,
        correct_mirror_image: bool = False,
    ) -> pl.DataFrame:
        """Calculate local lattice parameters from cylindrical Fourier space.

        To determine the peaks upsampled discrete Fourier transformation is used
        for every subtomogram.

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID that you want to analyze.
        depth : nm, default 50.0
            Length of subtomogram for calculation of local parameters.
        binsize : int, default 1
            Multiscale bin size used for calculation.
        radius : str, default "global"
            If "local", use the local radius for the analysis. If "global", use the
            global radius. If a float, use the given radius.
        nsamples : int, default 8
            Number of cylindrical coordinate samplings for Fourier transformation. Multiple
            samplings are needed because up-sampled discrete Fourier transformation does not
            return exactly the same power spectra with shifted inputs, unlike FFT. Larger
            ``nsamples`` reduces the error but is slower.
        update : bool, default True
            If True, spline properties will be updated.
        update_glob : bool, default False
            If True, global properties will be updated using the mean of the local
            properties (see `mean_lattice_params`).
        npf_prior_mean_sd: tuple[float, float], optional
            Prior mean and standard deviation for the number of protofilaments (npf).
        radial_templates : "global", RadialTemplates or None, default None
            Radial templates (array of complex numbers) for coherent projection along
            the radial direction in the two peaks.
            * "global": make leave-one-out templates from the whole spline.
            * RadialTemplates object: use the given radial templates for all anchors.
            * None: do not use any radial templates.
        bfactor_increment : float, default 0.0
            Increment of the B-factor (nm^2) from the first to the last tilt image. If
            positive, the tilt images are multiplied by the expected decay of the signal
            before the reconstruction (see `TiltSeriesSource.bfactor_weighted`). Only
            available if the tomogram is opened from a tilt series.
        correct_mirror_image : bool, default False
            If True, correct the contamination of the mirror image caused by the missing
            wedge, which makes a periodic error in the twist if the spline is almost
            perpendicular to the tilt axis (see `contamination_for_vector`). The signal
            in the tilt images is supposed to decay by `bfactor_increment`. Only
            available if the tomogram is opened from a tilt series.

        Returns
        -------
        polars.DataFrame
            Local properties.
        """
        LOGGER.info(f"Running: {self.__class__.__name__}.local_cft_params, i={i}")
        spl = self.splines[i]
        radii = _misc.prepare_radii(spl, radius)
        input_img = self._get_image_for_cft(binsize, bfactor_increment)
        mirror_model = None
        if correct_mirror_image:
            mirror_model = self._get_mirror_image_model(binsize, bfactor_increment)
        _scale = input_img.scale.x
        tasks: list[Delayed[LatticeParams]] = []
        rc_list: list[nm] = []
        spl_trans = spl.translate([-self.multiscale_translation(binsize)] * 3)
        analyzer = LatticeAnalyzer(spl.config)
        r_ranges = [spl.radius_range(r0) for r0 in radii]
        if isinstance(radial_templates, RadialTemplates):
            templates = _place_radial_templates(
                [radial_templates] * len(radii), radii, r_ranges, _scale
            )
        elif radial_templates == "global":
            templates = _prep_radial_templates(
                spl_trans,
                radii,
                r_ranges,
                depth,
                input_img,
                nsamples=nsamples,
                npf_prior_mean_sd=npf_prior_mean_sd,
                mirror_model=mirror_model,
            )
        elif radial_templates is None:
            templates = [None] * len(r_ranges)
        else:
            raise ValueError(
                f"Invalid value for radial_templates: {radial_templates!r}. "
                "Expected 'global', a RadialTemplates object or None."
            )
        for anc, r0, (rmin, rmax), tmpl in zip(
            spl_trans.anchors, radii, r_ranges, templates, strict=True
        ):
            rc = (rmin + rmax) / 2
            coords = spl_trans.local_cylindrical((rmin, rmax), depth, anc, scale=_scale)
            mirror = None
            if mirror_model is not None:
                mirror = mirror_model.local(spl_trans, anc, r0, (rmin, rmax), depth)
            tasks.append(
                analyzer.estimate_lattice_params_task(
                    input_img,
                    coords,
                    rc,
                    nsamples=nsamples,
                    npf_prior_mean_sd=npf_prior_mean_sd,
                    radial_templates=tmpl,
                    mirror_image=mirror,
                )
            )
            rc_list.append(rc)

        lprops = pl.DataFrame(compute(*tasks), schema=LatticeParams.polars_schema())

        # add angle from tilt axis (>=1.4.0)
        lprops = _with_spline_angle(self, lprops, spl_trans)

        if update:
            spl.props.update_loc(lprops, depth, bin_size=binsize)
        if update_glob:
            lattice = mean_lattice_params(
                lprops, np.mean(rc_list), spl.config.rise_sign
            )
            spl._drop_phases_if_changed(npf=lattice.npf, start=lattice.start)
            spl.props.update_glob(lattice.to_polars(), bin_size=binsize)
        return lprops

    @_misc.batch_process
    def local_radial_ft_profiles(
        self,
        *,
        i: int = None,
        depth: nm = 50.0,
        binsize: int = 1,
        radius: nm | Literal["local", "global"] = "global",
        nsamples: int = 8,
        npf_prior_mean_sd: tuple[float, float] | None = None,
    ) -> list[RadialFTProfiles]:
        """Calculate the radial Fourier transform profiles of the lattice peaks.

        For each subtomogram, the h peak (protofilament number, axial frequency ~0)
        and the v peak (start number, axial frequency 1/pitch) are detected in the
        same way as `local_cft_params`. The Fourier coefficients of the polar image at
        each peak are calculated for each radius. Radii of the profiles are relative to
        the radius used for each anchor.

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID that you want to analyze.
        depth : nm, default 50.0
            Length of subtomogram for calculation of local parameters.
        binsize : int, default 1
            Multiscale bin size used for calculation.
        radius : str, default "global"
            If "local", use the local radius for the analysis. If "global", use the
            global radius. If a float, use the given radius.
        nsamples : int, default 8
            Number of cylindrical coordinate samplings for the peak detection (see
            `local_cft_params`).
        npf_prior_mean_sd: tuple[float, float], optional
            Prior mean and standard deviation for the number of protofilaments (npf).

        Returns
        -------
        list[RadialFTProfiles]
            Local properties.
        """
        LOGGER.info(
            f"Running: {self.__class__.__name__}.local_radial_ft_profiles, i={i}"
        )
        spl = self.splines[i]
        radii = _misc.prepare_radii(spl, radius)
        input_img = self._get_multiscale_or_original(binsize)
        _scale = input_img.scale.x
        tasks: list[Delayed[RadialFTProfiles]] = []
        spl_trans = spl.translate([-self.multiscale_translation(binsize)] * 3)
        _analyze_fn = LatticeAnalyzer(spl.config).estimate_r_profiles_task
        for anc, r0 in zip(spl_trans.anchors, radii, strict=True):
            rmin, rmax = spl.radius_range(r0)
            rc = (rmin + rmax) / 2
            coords = spl_trans.local_cylindrical((rmin, rmax), depth, anc, scale=_scale)
            tasks.append(
                _analyze_fn(
                    input_img,
                    coords,
                    rc,
                    nsamples=nsamples,
                    npf_prior_mean_sd=npf_prior_mean_sd,
                    r0=r0,
                )
            )

        return compute(*tasks)

    @_misc.batch_process
    def global_radial_ft_profiles(
        self,
        *,
        i: int = None,
        binsize: int = 1,
        nsamples: int = 8,
        npf_prior_mean_sd: tuple[float, float] | None = None,
    ) -> RadialFTProfiles:
        """Calculate global radial Fourier transform profiles.

        Radii of the profiles are relative to the global radius of the spline.
        """
        LOGGER.info(
            f"Running: {self.__class__.__name__}.global_radial_ft_profiles, i={i}"
        )
        spl = self.splines[i]
        rmin, rmax = spl.radius_range()
        rc = (rmin + rmax) / 2
        img_st = self.straighten_cylindric(i, radii=(rmin, rmax), binsize=binsize)
        return LatticeAnalyzer(spl.config).estimate_r_profiles_polar(
            img_st,
            rc,
            nsamples=nsamples,
            npf_prior_mean_sd=npf_prior_mean_sd,
            r0=spl.radius,
        )

    @_misc.batch_process
    def local_ft_params(
        self,
        *,
        i: int = None,
        depth: nm = 50.0,
        binsize: int = 1,
        radius: nm | Literal["local", "global"] = "global",
        nsamples: int = 1,
        update: bool = True,
        update_glob: bool = False,
        mask_cylinder: bool = True,
    ) -> pl.DataFrame:
        """Calculate local lattice parameters from the Cartesian Fourier space."""
        LOGGER.info(f"Running: {self.__class__.__name__}.local_ft_params, i={i}")
        spl = self.splines[i]
        radii = _misc.prepare_radii(spl, radius)
        input_img = self._get_multiscale_or_original(binsize)
        _scale = input_img.scale.x
        tasks: list[Delayed[LatticeParamsCartesian]] = []
        spl_trans = spl.translate([-self.multiscale_translation(binsize)] * 3)
        _analyze_fn = LatticeAnalyzer(spl.config).estimate_lattice_params_task_cartesian
        _factory = CylindricalMaskFactory()
        for anc, r0 in zip(spl_trans.anchors, radii, strict=True):
            rmin, rmax = spl.radius_range(r0)
            width = rmax * 2
            coords = spl_trans.local_cartesian((width, width), depth, anc, scale=_scale)
            if mask_cylinder:
                _factory.set_shape(coords.shape[1:])
                mask = _factory.create_mask(rmin / _scale, rmax / _scale)
            else:
                mask = None
            tasks.append(
                _analyze_fn(input_img, coords, width, nsamples=nsamples, mask=mask)
            )

        lprops = pl.DataFrame(
            compute(*tasks),
            schema=LatticeParamsCartesian.polars_schema(),
        )
        if update:
            spl.props.update_loc(lprops, depth, bin_size=binsize)
        if update_glob:
            gprops = lprops.select(pl.col(H.pitch).mean())
            spl.props.update_glob(gprops, bin_size=binsize)

        return lprops

    def iter_local_image(
        self,
        i: int,
        depth: nm = 50.0,
        anchors: ArrayLike | None = None,
        binsize: int = 1,
    ) -> Iterable[ip.ImgArray]:
        spl = self.splines[i]
        if spl.radius is None:
            raise ValueError("Radius has not been determined yet.")

        input_img = self._get_multiscale_or_original(binsize)
        _scale = input_img.scale.x
        rmin, rmax = spl.radius_range()
        rc = (rmin + rmax) / 2
        if anchors is None:
            anchors = spl.anchors
        spl_trans = spl.translate([-self.multiscale_translation(binsize)] * 3)
        for anc in anchors:
            coords = spl_trans.local_cylindrical((rmin, rmax), depth, anc, scale=_scale)
            polar = get_polar_image(input_img, coords, rc)
            polar[:] -= np.mean(polar)
            yield polar

    @_misc.batch_process
    def local_cft(
        self,
        *,
        i: int = None,
        depth: nm = 50.0,
        anchors: ArrayLike | None = None,
        binsize: int = 1,
    ) -> ip.ImgArray:
        """Calculate non-upsampled local cylindric Fourier transormation along spline.

        This function does not up-sample.

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID that you want to analyze.
        depth : nm, default 50.0
            Length of subtomogram for calculation of local parameters.
        anchors : array-like, optional
            Anchor positions (between 0 and 1) to calculate local Fourier
            transformation.
        binsize : int, default 1
            Multiscale bin size used for calculation.

        Returns
        -------
        ip.ImgArray
            FT images stacked along "p" axis.
        """
        out = list[ip.ImgArray]()
        with set_gpu():
            for polar in self.iter_local_image(i, depth, anchors, binsize):
                out.append(polar.fft(dims="rya"))
        return np.stack(out, axis="p")

    @_misc.batch_process
    def local_cps(
        self,
        *,
        i: int = None,
        depth: nm = 50.0,
        anchors: ArrayLike | None = None,
        binsize: int = 1,
    ) -> ip.ImgArray:
        """Calculate non-upsampled local cylindric power spectra along spline.

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID that you want to analyze.
        depth : nm, default 50.0
            Length of subtomogram for calculation of local parameters.
        anchors : array-like, optional
            Anchor positions (between 0 and 1) to calculate local Fourier
            transformation.
        binsize : int, default 1
            Multiscale bin size used for calculation.

        Returns
        -------
        ip.ImgArray
            FT images stacked along "p" axis.
        """
        cft = self.local_cft(i=i, depth=depth, anchors=anchors, binsize=binsize)
        return cft.real**2 + cft.imag**2

    @_misc.batch_process
    def local_image_with_peaks(
        self,
        *,
        i: int = None,
        depth: nm | None = None,
        anchors: ArrayLike | None = None,
        binsize: int | None = None,
    ) -> list[_misc.ImageWithPeak]:
        """Recalculate local images and peaks.

        This method reuses the existing spline properties to get the peaks. To measure
        local lattice parameters, use `local_cft_params` method beforehand.
        """
        spl = self.splines[i]
        if depth is None:
            depth = spl.props.window_size[H.twist]
        if binsize is None:
            binsize = spl.props.binsize_loc[H.twist]
        df_loc = spl.props.loc
        out = list[_misc.ImageWithPeak]()
        for j, polar_img in enumerate(
            self.iter_local_image(i, depth, anchors=anchors, binsize=binsize)
        ):
            try:
                cparams = spl.cylinder_params(
                    spacing=_misc.get_component(df_loc, H.spacing, j),
                    pitch=_misc.get_component(df_loc, H.pitch, j),
                    twist=_misc.get_component(df_loc, H.twist, j),
                    skew=_misc.get_component(df_loc, H.skew, j),
                    rise_angle=_misc.get_component(df_loc, H.rise, j),
                    start=_misc.get_component(df_loc, H.start, j),
                    npf=_misc.get_component(df_loc, H.npf, j),
                )
            except ValueError:
                out.append(_misc.ImageWithPeak(polar_img, []))
            else:
                analyzer = LatticeAnalyzer(spl.config)
                peakv, peakh = analyzer.params_to_peaks(polar_img[0], cparams)
                peakv = peakv.shift_to_center()
                peakh = peakh.shift_to_center()
                out.append(_misc.ImageWithPeak(polar_img, [peakv, peakh]))
        return out

    @_misc.batch_process
    def global_cps(
        self,
        *,
        i: int = None,
        binsize: int = 1,
    ) -> ip.ImgArray:
        """Calculate global cylindrical power spectra.

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID that you want to analyze.
        binsize : int, default 1
            Multiscale bin size used for calculation.

        Returns
        -------
        ip.ImgArray
            Complex image.
        """
        cft = self.global_cft(i=i, binsize=binsize)
        return cft.real**2 + cft.imag**2

    @_misc.batch_process
    def global_image_with_peaks(
        self,
        *,
        i: int = None,
        binsize: int | None = None,
    ) -> _misc.ImageWithPeak:
        """Recalculate global image and peaks.

        This method reuses the existing spline properties to get the peaks. To measure
        global lattice parameters, use `global_cft_params` method beforehand.
        """
        spl = self.splines[i]
        if binsize is None:
            binsize = spl.props.binsize_glob[H.twist]
        img_st = self.straighten_cylindric(i, binsize=binsize)
        img_st -= np.mean(img_st)
        try:
            cparams = spl.cylinder_params(
                spacing=spl.props.get_glob(H.spacing, default=None),
                pitch=spl.props.get_glob(H.pitch, default=None),
                twist=spl.props.get_glob(H.twist, default=None),
                skew=spl.props.get_glob(H.skew, default=None),
                rise_angle=spl.props.get_glob(H.rise, default=None),
                start=spl.props.get_glob(H.start, default=None),
                npf=spl.props.get_glob(H.npf, default=None),
            )
        except ValueError:
            return _misc.ImageWithPeak(img_st, [])
        else:
            analyzer = LatticeAnalyzer(spl.config)
            peakv, peakh = analyzer.params_to_peaks(img_st[0], cparams)
            peakv = peakv.shift_to_center()
            peakh = peakh.shift_to_center()
            return _misc.ImageWithPeak(img_st, [peakv, peakh])

    @_misc.batch_process
    def global_cft_params(
        self,
        *,
        i: int = None,
        binsize: int = 1,
        nsamples: int = 8,
        update: bool = True,
        npf_prior_mean_sd: tuple[float, float] | None = None,
        bfactor_increment: float = 0.0,
        correct_mirror_image: bool = False,
    ) -> pl.DataFrame:
        """Calculate global lattice parameters.

        This function transforms tomogram using cylindrical coordinate system along
        spline. This function calls ``straighten`` beforehand, so that Fourier space is
        distorted if the cylindrical structure is curved.

        The phases of the two peaks at the center of the spline are also calculated.
        They represent the position of the lattice, and are used to map monomers on the
        density (see `map_monomers`).

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID that you want to analyze.
        binsize : int, default 1
            Multiscale bin size used for calculation.
        nsamples : int, default 8
            Number of cylindrical coordinate samplings for Fourier transformation.
            Multiple samplings are needed because up-sampled discrete Fourier
            transformation does not return exactly the same power spectra with shifted
            inputs, unlike FFT. Larger `nsamples` reduces the error but is slower.
        update : bool, default True
            If True, spline properties will be updated.
        npf_prior_mean_sd: tuple[float, float], optional
            Prior mean and standard deviation for the number of protofilaments (npf).
        bfactor_increment : float, default 0.0
            Increment of the B-factor (nm^2) from the first to the last tilt image. If
            positive, the tilt images are multiplied by the expected decay of the signal
            before the reconstruction (see `TiltSeriesSource.bfactor_weighted`). Only
            available if the tomogram is opened from a tilt series.
        correct_mirror_image : bool, default False
            If True, correct the contamination of the mirror image caused by the missing
            wedge, which makes a periodic error in the twist if the spline is almost
            perpendicular to the tilt axis (see `contamination_for_vector`). The signal
            in the tilt images is supposed to decay by `bfactor_increment`. Only
            available if the tomogram is opened from a tilt series.

        Returns
        -------
        pl.DataFrame
            Global properties.
        """
        LOGGER.info(f"Running: {self.__class__.__name__}.global_cft_params, i={i}")
        spl = self.splines[i]
        rmin, rmax = spl.radius_range()
        img_st = self._straighten_cylindric(
            self._get_image_for_cft(binsize, bfactor_increment),
            spl,
            radii=(rmin, rmax),
            binsize=binsize,
        )
        rc = (rmin + rmax) / 2
        mirror: MirrorImageCorrector | None = None
        if correct_mirror_image:
            mirror = self._get_mirror_image_model(
                binsize, bfactor_increment
            ).straightened(
                spl.translate([-self.multiscale_translation(binsize)] * 3),
                spl.radius,
                (rmin, rmax),
            )
        analyzer = LatticeAnalyzer(spl.config)
        lparams, phases = analyzer.estimate_lattice_params_and_phases_polar(
            img_st,
            rc,
            spl.length(),
            nsamples=nsamples,
            npf_prior_mean_sd=npf_prior_mean_sd,
            mirror_image=mirror,
        )
        out = pl.concat([lparams.to_polars(), phases.to_polars()], how="horizontal")
        if update:
            spl.props.update_glob(spl.props.glob.with_columns(out), bin_size=binsize)
        return out

    @_misc.batch_process
    def global_ft_params(
        self,
        *,
        i: int = None,
        binsize: int = 1,
        nsamples: int = 1,
        update: bool = True,
        mask_cylinder: bool = True,
    ) -> pl.DataFrame:
        LOGGER.info(f"Running: {self.__class__.__name__}.global_ft_params, i={i}")
        spl = self.splines[i]
        rmin, rmax = spl.radius_range()
        width = rmax * 2
        img_st = self.straighten(i, size=(width, width), binsize=binsize)
        if mask_cylinder:
            _factory = CylindricalMaskFactory()
            _scale = img_st.scale.x  # scale of the binned image
            _factory.set_shape(img_st.shape)
            mask = _factory.create_mask(rmin / _scale, rmax / _scale)
            img_st *= mask

        analyzer = LatticeAnalyzer(spl.config)
        lparams = analyzer.estimate_lattice_params_cartesian(
            img_st, width, nsamples=nsamples
        )
        out = lparams.to_polars()
        if update:
            spl.props.update_glob(spl.props.glob.with_columns(out), bin_size=binsize)
        return out

    def measure_bfactor_increment(
        self,
        i: int | Iterable[int] | None = None,
        *,
        segment_length: nm = 100.0,
        margin: nm = 6.0,
        soft_edge: nm = 12.0,
        min_significance: float = 8.0,
    ) -> LayerLineFit:
        """Measure how much the B-factor increases during the tilt series acquisition.

        The power of the longitudinal layer line of the pitch (~4 nm for microtubules)
        is measured in each raw tilt image along the splines. The increment of the
        B-factor is determined from its decay. The result can be used for the
        `bfactor_increment` argument of the other methods.

        This method is only available if the tomogram is opened from a tilt series. For
        each spline, its radius and the `pitch` parameter must be measured in advance.

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID(s) used for the measurement. Use all the splines by default.
        segment_length : float, default 100.0
            Splines are divided into segments of this length (nm). Shorter segments are
            less sensitive to the error of the splines, but the layer line is weaker.
        margin : float, default 6.0
            The window around the spline is flat up to the radius plus this distance
            (nm).
        soft_edge : float, default 12.0
            Width (nm) of the soft edge of the window outside the flat part.
        min_significance : float, default 8.0
            Minimum power of the layer line divided by its error. An error is raised if
            the significance is lower than this value.
        """
        if self._tilt_series is None:
            raise ValueError(
                "The increment of the B-factor can be measured only if the tomogram is "
                "opened from a tilt series."
            )
        LOGGER.info(
            f"Running: {self.__class__.__name__}.measure_bfactor_increment, i={i}"
        )
        if i is None:
            indices = list(range(len(self.splines)))
        elif isinstance(i, Iterable):
            indices = list(i)
        else:
            indices = [i]
        splines = list[CylSpline]()
        for idx in indices:
            spl = self.splines[idx]
            if spl.radius is None:
                raise ValueError("Spline radius must be given.")
            splines.append(spl)
        result = fit_layer_line(
            self._tilt_series,
            splines,
            segment_length=segment_length,
            margin=margin,
            soft_edge=soft_edge,
        )
        if result.significance < min_significance:
            raise ValueError(
                "The layer line of the splines was not detected in the tilt images "
                f"(significance = {result.significance:.1f} < {min_significance:.1f}). "
                "Please check if the splines are fitted well, the pitch is correct "
                "and the CTF parameters of the tilt series are correct."
            )
        LOGGER.info(
            f" >> B-factor increment = {result.bfactor_increment:.1f} ± "
            f"{result.bfactor_increment_error:.1f} nm^2"
        )
        return result

    @_misc.batch_process
    def global_cft(self, i: int = None, binsize: int = 1) -> ip.ImgArray:
        """Calculate global cylindrical fast Fourier tranformation.

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID that you want to analyze.
        binsize : int, default 1
            Multiscale bin size used for calculation.

        Returns
        -------
        ip.ImgArray
            Complex image.
        """
        img_st = self.straighten_cylindric(i, binsize=binsize)
        img_st -= np.mean(img_st)
        return img_st.fft(dims="rya")

    def _calc_clockwise_result(
        self,
        i: int = None,
        *,
        binsize: int = 1,
        depth: nm = 40,
        mask_freq: bool = True,
        sample_every: nm = 9999,
        bfactor_increment: float = 0.0,
    ) -> ClockwiseResult:
        current_scale = self.scale * binsize

        imgb = self._get_image_for_cft(binsize, bfactor_increment)

        spl = self.splines[i]
        cfg = spl.config
        r_range = spl.radius_range()

        num_points = ceilint(spl.length() / sample_every)
        points = np.arange(1, num_points + 1) / (num_points + 1)

        spl_trans = spl.translate([-self.multiscale_translation(binsize)] * 3)
        polar_imgs: list[ip.ImgArray] = []
        for point in points:
            coords = spl_trans.local_cylindrical(
                r_range, depth, point, scale=current_scale
            )
            polar = get_polar_image(imgb, coords, spl_trans.radius, order=1)
            polar_imgs.append(polar)
        LOGGER.info(f" >> Using {num_points} segments ({depth:.1f} nm).")
        clkwise = is_clockwise(
            cfg,
            sum(polar_imgs) / len(polar_imgs),
            mask_freq=mask_freq,
            npf=spl_trans.props.get_glob(H.npf, None),
        )
        return clkwise

    @_misc.batch_process
    def infer_polarity(
        self,
        i: int = None,
        *,
        binsize: int = 1,
        depth: nm = 40,
        mask_freq: bool = True,
        sample_every: nm = 9999,
        bfactor_increment: float = 0.0,
        update: bool = True,
    ) -> Ori:
        """Infer spline polarities using polar 2D image.

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID that you want to analyze.
        binsize : int, default 1
            Multiscale bin size used for calculation.
        mask_freq : bool, default True
            If True, mask the frequency outside the lattice peaks during polarity
            inference.
        sample_every : float (nm), default 9999
            Sample every this length along the spline to get polar images. Sample points
            will be equally spaced along the spline from the center.
        depth : nm, default 40.0
            Depth of images used to infer polarities.
        bfactor_increment : float, default 0.0
            Increment of the B-factor (nm^2) from the first to the last tilt image. If
            positive, the tilt images are multiplied by the expected decay of the signal
            before the reconstruction (see `TiltSeriesSource.bfactor_weighted`). Only
            available if the tomogram is opened from a tilt series.
        update : bool, default True
            If True, update the spline orientation after inference.

        Returns
        -------
        Ori
            Orientation of corresponding splines.
        """
        LOGGER.info(f"Running: {self.__class__.__name__}.infer_polarity, i={i}")
        spl = self.splines[i]
        cfg = spl.config
        ori_clockwise = Ori(cfg.clockwise)
        ori_counterclockwise = Ori.invert(ori_clockwise, allow_none=False)
        clkwise = self._calc_clockwise_result(
            i,
            binsize=binsize,
            depth=depth,
            mask_freq=mask_freq,
            sample_every=sample_every,
            bfactor_increment=bfactor_increment,
        )
        pw_peak = clkwise.power_spectrum.mean(axis="a")
        r_argmax = np.argmax(pw_peak)
        _val = pw_peak[r_argmax]
        pw_non_peak = np.delete(pw_peak, r_argmax)
        _ave, _std = np.mean(pw_non_peak), np.std(pw_non_peak, ddof=1)
        LOGGER.info(f" >> clockwise = {clkwise.clockwise} (peak intensity={_val:.2g} compared to {_ave:.2g} ± {_std:.2g})")  # fmt: skip

        ori = ori_clockwise if clkwise.clockwise else ori_counterclockwise
        if update:
            spl.orientation = ori
        return ori

    @_misc.batch_process
    def check_handedness(
        self,
        *,
        i: int = None,
        binsize: int = 1,
        nsamples: int = 8,
    ) -> bool:
        """Check if tomogram handedness is correct.

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID that you want to analyze.
        binsize : int, default 1
            Multiscale bin size used for calculation.
        nsamples : int, default 8
            Number of cylindrical coordinate samplings for Fourier transformation.
            Multiple samplings are needed because up-sampled discrete Fourier
            transformation does not return exactly the same power spectra with shifted
            inputs, unlike FFT. Larger `nsamples` reduces the error but is slower.
        """
        spl = self.splines[i]
        rmin, rmax = spl.radius_range()
        img_st = self.straighten_cylindric(i, radii=(rmin, rmax), binsize=binsize)
        config = spl.config
        config_inv = config.updated(rise_sign=-config.rise_sign)
        power = _peak_power(config, img_st, nsamples)
        power_inv = _peak_power(config_inv, img_st, nsamples)
        return power > power_inv

    @_misc.batch_process
    def straighten(
        self,
        i: int = None,
        *,
        size: nm | tuple[nm, nm] = None,
        range_: tuple[float, float] = (0.0, 1.0),
        chunk_length: nm | None = None,
        binsize: int = 1,
    ) -> ip.ImgArray:
        """Straightening by building curved coordinate system around splines.

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID that you want to straighten.
        size : float (nm), optional
            Vertical/horizontal box size.
        range_ : tuple[float, float], default (0.0, 1.0)
            Range of spline domain.
        chunk_length : nm, optional
            If spline is longer than this, it will be first split into chunks,
            straightened respectively and all the straightened images are concatenated
            afterward, to avoid loading entire image into memory.
        binsize : int, default 1
            Multiscale bin size used for calculation.

        Returns
        -------
        ip.ImgArray
            Straightened image. If Cartesian coordinate system is used, it will have "zyx".
        """
        spl = self.splines[i]
        input_img = self._get_multiscale_or_original(binsize)
        chunk_length = _misc.normalize_chunk_length(input_img, chunk_length)
        spl_trans = spl.translate([-self.multiscale_translation(binsize)] * 3)
        return _straighten.straighten(input_img, spl_trans, range_, size, chunk_length)

    @_misc.batch_process
    def straighten_cylindric(
        self,
        i: int = None,
        *,
        radii: tuple[nm, nm] | None = None,
        range_: tuple[float, float] = (0.0, 1.0),
        chunk_length: nm | None = None,
        binsize: int = 1,
    ) -> ip.ImgArray:
        """Straightening by building curved coordinate system around splines.

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID that you want to straighten.
        radii : tuple of float (nm), optional
            Lower/upper limit of radius.
        range_ : tuple[float, float], default (0.0, 1.0)
            Range of spline domain.
        chunk_length : nm, optional
            If spline is longer than this, it will be first split into chunks,
            straightened respectively and all the straightened images are concatenated
            afterward, to avoid loading entire image into memory.
        binsize : int, default 1
            Multiscale bin size used for calculation.

        Returns
        -------
        ip.ImgArray
            Straightened image. If Cartesian coordinate system is used, it will have "zyx".
        """
        return self._straighten_cylindric(
            self._get_multiscale_or_original(binsize),
            self.splines[i],
            radii=radii,
            range_=range_,
            chunk_length=chunk_length,
            binsize=binsize,
        )

    def _straighten_cylindric(
        self,
        input_img: ip.ImgArray | ip.LazyImgArray,
        spl: CylSpline,
        radii: tuple[nm, nm] | None = None,
        range_: tuple[float, float] = (0.0, 1.0),
        chunk_length: nm | None = None,
        binsize: int = 1,
    ) -> ip.ImgArray:
        """Straighten the image of the given bin size along the spline."""
        chunk_length = _misc.normalize_chunk_length(input_img, chunk_length)
        spl_trans = spl.translate([-self.multiscale_translation(binsize)] * 3)
        return _straighten.straighten_cylindric(
            input_img, spl_trans, range_, radii, chunk_length
        )

    def _get_image_for_cft(
        self, binsize: int, bfactor_increment: float
    ) -> ip.ImgArray | ip.LazyImgArray:
        """The tomogram image, reconstructed from the weighted tilt images if needed."""
        if bfactor_increment == 0:
            return self._get_multiscale_or_original(binsize)
        if self._tilt_series is None:
            raise ValueError(
                "Tilt images can be weighted by the B-factor only if the tomogram is "
                "opened from a tilt series. Set `bfactor_increment=0`."
            )
        return self._tilt_series.bfactor_weighted(bfactor_increment).image(binsize)

    def _get_mirror_image_model(
        self, binsize: int, bfactor_increment: float
    ) -> MirrorImageModel:
        """The model of the mirror image in the image of `_get_image_for_cft`."""
        if self._tilt_series is None:
            raise ValueError(
                "The mirror image can be corrected only if the tomogram is opened from "
                "a tilt series. Set `correct_mirror_image=False`."
            )
        return MirrorImageModel(
            self._tilt_series.bfactor_weighted(bfactor_increment),
            binsize=binsize,
            bfactor_increment=bfactor_increment,
        )

    @_misc.batch_process
    def map_centers(
        self,
        i: int = None,
        *,
        interval: nm = 1.0,
        orientation: Ori | str | None = None,
        rotate_molecules: bool = True,
    ) -> Molecules:
        """Mapping molecules along the center of a cylinder.

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID that mapping will be calculated.
        interval : float (nm), optional
            Interval of molecules.
        rotate_molecules : bool, default True
            If True, twist the molecule orientations according to the spline twist.

        Returns
        -------
        Molecules
            Molecules object with mapped coordinates and angles.
        """
        spl = self.splines[i]
        u = spl.prep_anchor_positions(interval=interval)
        if rotate_molecules:
            spacing = spl.props.get_glob(H.spacing)
            twist = spl.props.get_glob(H.twist)
            degrees = spl.distances(u) / spacing * twist
            deg_round = np.round(degrees, 2)
            if len(degrees) < 11:
                degrees_for_log = str(deg_round)
            else:
                degrees_for_log = (
                    str(deg_round[:5])[:-1] + " ... " + str(deg_round[-5:])[1:]
                )
            LOGGER.info(f"Rotation in degree = {degrees_for_log}")
            rotation = np.deg2rad(degrees)
        else:
            rotation = None
        mole = spl.anchors_to_molecules(u, rotation=rotation)
        mole = mole.with_features(
            pl.arange(0, pl.len(), dtype=pl.Int32).alias(Mole.nth),
            pl.lit(0, dtype=pl.Int32).alias(Mole.pf),
            pl.arange(0, pl.len()).cast(dtype=pl.Float32).alias(Mole.position)
            * interval,
        )
        if spl._need_rotation(orientation):
            mole = mole.rotate_by_rotvec_internal([np.pi, 0, 0])
        return mole

    @_misc.batch_process
    def map_centers_helical_symmetry(
        self,
        i: int = None,
        *,
        orientation: Ori | str | None = None,
        clip_extension: bool = True,
        sort: bool = True,
    ) -> Molecules:
        """Mapping molecules along the center considering helical symmetry.

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID that mapping will be calculated.
        orientation : Ori or str, optional
            Orientation of the y-axis of each molecule.

        Returns
        -------
        Molecules
            Molecules object with mapped coordinates and angles.
        """
        spl = self.splines[i]
        mole = self.map_monomers(i=i, offsets=None, orientation=orientation)
        if clip_extension:
            length = spl.length()
            mole = mole.filter(pl.col(Mole.position).is_between(0, length))
        if sort:
            mole = mole.sort(Mole.position)
        radius = spl.cylinder_params().radius
        return mole.translate_internal([-radius, 0, 0])

    def get_cylinder_model(
        self,
        i: int,
        offsets: tuple[float, float] = (0.0, 0.0),
        use_local: bool = False,
        **kwargs,
    ) -> CylinderModel:  # fmt: skip
        """Return the cylinder model at the given spline ID.

        Parameters
        ----------
        i : int
            Spline ID from which model will be created.
        offsets : tuple of float, optional
            Offset of the model. See `map_monomers` for details.

        Returns
        -------
        CylinderModel
            The cylinder model.
        """
        spl = self.splines[i]
        if not use_local:
            return spl.cylinder_model(offsets=offsets, **kwargs)
        df_loc = spl.props.loc
        local_kwargs: dict[str, Any] = {}
        if H.radius in df_loc.columns:
            local_kwargs[H.radius] = df_loc[H.radius].mean()
        # explicitly given parameters (such as radius) have priority
        radius = (local_kwargs | kwargs).get(H.radius, spl.radius)
        rmin, rmax = spl.radius_range(radius)
        lattice = mean_lattice_params(df_loc, (rmin + rmax) / 2, spl.config.rise_sign)
        local_kwargs.update(lattice.to_polars().row(0, named=True))
        model = spl.cylinder_model(offsets=offsets, **(local_kwargs | kwargs))
        try:
            model_glob = spl.cylinder_model(offsets=offsets, **kwargs)
        except ValueError:  # global properties are not available
            return model
        # Offsets are usually determined for the global lattice. Because the mean local
        # spacing and twist are slightly different from the global ones, the phase of
        # the lattice must be matched at the center of the spline, not at the origin.
        return _match_lattice_phase(model, model_glob, spl.length() / 2)

    @_misc.batch_process
    def map_monomers(
        self,
        i: int = None,
        *,
        offsets: tuple[nm, float] | Literal["by_phase"] | None = "by_phase",
        orientation: Ori | str | None = None,
        extensions: tuple[int, int] = (0, 0),
        prop_to_use: Literal["local", "global", "both"] = "global",
        edge_processing: Literal["none", "flat"] = "none",
        **kwargs,
    ) -> Molecules:
        """Map monomers in a regular cylinder shape.

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID that mapping will be calculated.
        offsets : (float, float) or "by_phase", default "by_phase"
            The offset (nm, radian) of origin of oblique coordinate system to map
            monomers. If "by_phase", use the phases of the peaks measured by
            `global_cft_params` to map monomers on the center of the density. This is
            only implemented for `prop_to_use="global"`. If None, the offsets are zero.
        orientation : Ori or str, optional
            Orientation of the y-axis of each molecule.
        extensions : tuple of int, default (0, 0)
            Number of extra monomers to be added before and after the cylinder.
        prop_to_use : str, default 'global'
            Which property to use for determining cylinder parameters.

        Returns
        -------
        Molecules
            Object that represents monomer positions and angles.
        """
        if prop_to_use not in ("local", "global", "both"):
            raise ValueError("`prop_to_use` must be 'local', 'global' or 'both'")
        spl = self.splines[i]
        use_local = prop_to_use == "local"
        locate_local = prop_to_use in ("local", "both")
        if isinstance(offsets, str) and prop_to_use != "global":
            raise NotImplementedError(
                f"{offsets=} is not implemented for {prop_to_use=}. Set "
                "`offsets` to None or a tuple of (nm, radian)."
            )
        offsets = _norm_offsets(spl, offsets, **kwargs)
        cylinder_model = self.get_cylinder_model(
            i, offsets=offsets, use_local=use_local, **kwargs
        )
        mole = spl.map_monomers_by_cylinder_model(
            cylinder_model,
            extensions=extensions,
            local_displace=locate_local,
            edge_processing=edge_processing,
        )
        if spl._need_rotation(orientation):
            mole = mole.rotate_by_rotvec_internal([np.pi, 0, 0])
        return mole

    @_misc.batch_process
    def map_on_grid(
        self,
        i: int = None,
        coords: NDArray[np.int32] = (),
        *,
        offsets: tuple[nm, float] | Literal["by_phase"] | None = "by_phase",
        orientation: Ori | str | None = None,
        **kwargs,
    ) -> Molecules:
        """Map monomers in a regular cylinder shape.

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID that mapping will be calculated.
        coords : ndarray
            Integer coordinates on the cylinder surface.
        offsets : (float, float) or "by_phase", default "by_phase"
            The offset (nm, radian) of origin of oblique coordinate system. See
            `map_monomers` for details.
        orientation : Ori or str, optional
            Orientation of the y-axis of each molecule.

        Returns
        -------
        Molecules
            Object that represents monomer positions and angles.
        """
        spl = self.splines[i]
        offsets = _norm_offsets(spl, offsets, **kwargs)
        model = self.get_cylinder_model(i, offsets=offsets, **kwargs)
        coords = np.asarray(coords, dtype=np.int32)
        mole = model.locate_molecules(spl, coords)
        if spl._need_rotation(orientation):
            mole = mole.rotate_by_rotvec_internal([np.pi, 0, 0])
        return mole

    @_misc.batch_process
    def map_pf_line(
        self,
        i: int = None,
        *,
        interval: nm = 1.0,
        offsets: tuple[nm, float] | Literal["by_phase"] | None = "by_phase",
        orientation: Ori | str | None = None,
        **kwargs,
    ) -> Molecules:
        """Mapping molecules along the first protofilament.

        If `interval` is the same as the spacing, the result is identical to the first
        protofilament (`pf-id` is 0) of `map_monomers` with the same `offsets`.

        This method is useful when you want to visualize seam or protofilament, or
        assign molecules for subtomogram averaging of seam binding protein or doublet
        microtubule.

        Parameters
        ----------
        i : int or iterable of int, optional
            Spline ID that mapping will be calculated.
        interval : float, default 1.0
            Interval of molecules in nm.
        offsets : (float, float) or "by_phase", default "by_phase"
            The offset (nm, radian) of origin of oblique coordinate system. See
            `map_monomers` for details.
        orientation : Ori or str, optional
            Orientation of the y-axis of each molecule.

        Returns
        -------
        Molecules
            Object that represents protofilament positions and angles.
        """
        spl = self.splines[i]
        offsets = _norm_offsets(spl, offsets, **kwargs)
        model = self.get_cylinder_model(i, offsets=offsets, **kwargs)
        # NOTE: spacing recalculated for the given radius is slightly different from the
        # global property, which is what users refer to for the interval.
        spacing = kwargs.get(H.spacing, spl.props.get_glob(H.spacing, None))
        if spacing is None:
            spacing = spl.cylinder_params(**kwargs).spacing
        step = interval / spacing
        # the last molecule should not exceed that of `map_monomers`
        ny = int((model.shape[0] - 1) / step + 1e-3) + 1
        nth = np.arange(ny) * step  # can be fractional
        coords = np.stack([nth, np.zeros(ny)], axis=1)
        mole = spl.cylindrical_to_molecules(model._get_mesh(coords))
        if spl._need_rotation(orientation):
            mole = mole.rotate_by_rotvec_internal([np.pi, 0, 0])
        return mole

    def _prep_fit_spline(self, spl: CylSpline, anc: NDArray[np.float32], binsize: int):
        """Crop subtomograms for spline fitting.

        Returns the subtomograms, their centers in pixels of the binned image, the
        interval of the anchors and the scale of the binned image.
        """
        npoints = anc.size
        interval = spl.length() / (npoints - 1)
        depth_px = self.nm2pixel(spl.config.fit_depth, binsize=binsize)
        width_px = self.nm2pixel(spl.config.fit_width, binsize=binsize)

        # If subtomogram region is rotated by 45 degree, its XY-width will be
        # (length + width) / sqrt(2)
        centers = spl.map(anc) - self.multiscale_translation(binsize)
        center_px = self.nm2pixel(centers, binsize=binsize)
        # Sizes must be odd so that the subtomogram centers are exactly at the
        # (integer) anchor positions. Even sizes shift each center by +/-0.5 pixel.
        size_px = (roundint_odd(width_px),) + (
            roundint_odd((width_px + depth_px) / 1.414),
        ) * 2
        input_img = self._get_multiscale_or_original(binsize)

        subtomograms = crop_tomograms(input_img, center_px, size_px)
        subtomograms[:] -= subtomograms.mean()
        scale = self.scale * binsize
        return subtomograms, center_px, interval, scale


def _filter_by_corr(imgs_aligned: ip.ImgArray, corr_allowed: float) -> ip.ImgArray:
    if corr_allowed >= 1:
        return imgs_aligned
    _flip_zx = ip.slicer.z[::-1].x[::-1]
    corrs = np.asarray(ip.zncc(imgs_aligned, imgs_aligned[_flip_zx]))
    threshold = np.quantile(corrs, 1 - corr_allowed)
    indices: np.ndarray = np.where(corrs >= threshold)[0]
    imgs_aligned = imgs_aligned[indices.tolist()]
    LOGGER.info(f" >> Correlation: {np.mean(corrs):.3f} ± {np.std(corrs):.3f}")
    return imgs_aligned


def _norm_offsets(
    spl: CylSpline,
    offsets: tuple[nm, float] | Literal["by_phase"] | None,
    **kwargs,
) -> tuple[nm, float] | None:
    """Calculate the offsets if they should be determined from the phases."""
    if isinstance(offsets, str):
        if offsets != "by_phase":
            raise ValueError(
                f"`offsets` must be a tuple, 'by_phase' or None, got {offsets!r}."
            )
        return spl.offsets_from_phases(**kwargs)
    return offsets


def _match_lattice_phase(
    model: CylinderModel, ref: CylinderModel, y: nm
) -> CylinderModel:
    """Update offsets of `model` so that its lattice phase matches `ref` at `y`."""
    # lattice index at y (see CylinderModel._get_mesh)
    ly_ref = ref.intervals[0]
    k = (y - ref.offsets[0]) / ly_ref + ref.tilts[1] * ref.shape[1] / 2
    ly = model.intervals[0]
    offset_y = y - (k - model.tilts[1] * model.shape[1] / 2) * ly
    twist_ref = ref.tilts[0] * ref.intervals[1]
    twist = model.tilts[0] * model.intervals[1]
    offset_a = ref.offsets[1] + (twist_ref - twist) * k
    return model.replace(offsets=(offset_y, offset_a))


def _peak_power(cfg: SplineConfig, img_st: ip.ImgArray, nsamples: int) -> float:
    analyzer = LatticeAnalyzer(cfg)
    npf = cfg.npf_range.center
    peak_det = analyzer.get_peak_detector(img_st, nsamples=nsamples)
    ps = analyzer.get_ps_v(peak_det, img_st, npf)
    return ps.max()


def _prep_radial_templates(
    spl: CylSpline,
    radii: list[nm],
    r_ranges: list[tuple[nm, nm]],
    depth: nm,
    input_img: ip.ImgArray | ip.LazyImgArray,
    nsamples: int = 8,
    npf_prior_mean_sd: tuple[float, float] | None = None,
    mirror_model: MirrorImageModel | None = None,
) -> list[RadialTemplates | None]:
    """Leave-one-out radial templates of the h and v peaks for each anchor.

    `spl` must already be translated for the multi-scale image. The templates are made
    relative to the mean of `radii` and placed at the radius of each anchor.
    """
    _scale = input_img.scale.x
    rmin_all = min(r[0] for r in r_ranges)
    rmax_all = max(r[1] for r in r_ranges)
    r_ref = float(np.mean(radii))
    if spl.radius is None:
        spl = spl.copy()
        spl.radius = r_ref
    # The radial samples of an anchor may be up to half a pixel outside the samples of
    # the whole range. One more sample on each side is added so that the templates
    # cover all of them. The peaks are still detected in the original range.
    margin = 1 if rmin_all > _scale else 0
    img_st = _straighten.straighten_cylindric(
        input_img,
        spl,
        (0.0, 1.0),
        (rmin_all - margin * _scale, rmax_all + margin * _scale),
    )
    dist = spl.distances()
    exclude = [(d - depth / 2, d + depth / 2) for d in dist]
    mirror = None
    if mirror_model is not None:
        mirror = mirror_model.straightened(spl, r_ref, (rmin_all, rmax_all))
    templates = LatticeAnalyzer(spl.config).estimate_radial_templates(
        img_st,
        (rmin_all + rmax_all) / 2,
        exclude,
        nsamples=nsamples,
        npf_prior_mean_sd=npf_prior_mean_sd,
        r0=r_ref,
        margin=margin,
        mirror_image=mirror,
    )
    return _place_radial_templates(templates, radii, r_ranges, _scale)


def _place_radial_templates(
    templates: list[RadialTemplates | None],
    radii: list[nm],
    r_ranges: list[tuple[nm, nm]],
    scale: nm,
) -> list[RadialTemplates | None]:
    """Resample the templates at the radial samples of each anchor."""
    out = list[RadialTemplates | None]()
    for tmpl, r0, (rmin, rmax) in zip(templates, radii, r_ranges, strict=True):
        if tmpl is None:
            out.append(None)
            continue
        placed = tmpl.resample(radial_grid(rmin, rmax, scale) - r0)
        for w in [placed.h, placed.v]:
            if w is not None and not np.any(w):
                raise ValueError(
                    f"Radial template (dr = {tmpl.dr[0]:.2f} to {tmpl.dr[-1]:.2f} nm) "
                    f"does not overlap the radial range ({rmin:.2f}, {rmax:.2f}) nm "
                    f"of the anchor with radius {r0:.2f} nm."
                )
        out.append(placed)
    return out


def _with_spline_angle(
    tomo: Tomogram,
    lprops: pl.DataFrame,
    spl_trans: CylSpline,
):
    vec = spl_trans.map(der=1)
    vec_normed = vec / np.linalg.norm(vec, axis=1, keepdims=True)
    yaxis = np.array([0, 1, 0], dtype=np.float32)
    degs = np.rad2deg(np.arccos(np.clip(np.sum(vec_normed * yaxis, axis=1), -1.0, 1.0)))
    lprops = lprops.with_columns(pl.Series(H.spline_tilt_angle, degs))
    return lprops


class CylindricalMaskFactory:
    def __init__(self):
        self._shape = (0, 0, 0)
        # key = (rmin, rmax) * 1000 (pixels)
        self._cache: dict[tuple[int, int], NDArray[np.float32]] = {}

    def set_shape(self, shape: tuple[int, int, int]):
        if self._shape != shape:
            self._shape = shape
            self._cache.clear()

    def create_mask(self, rmin: float, rmax: float) -> NDArray[np.float32]:
        key = (roundint(rmin * 1000), roundint(rmax * 1000))
        if key not in self._cache:
            mask = np.zeros(self._shape, dtype=np.float32)
            zz, _, xx = np.indices(self._shape, dtype=np.float32)
            dist = np.sqrt(
                (zz - (self._shape[0] - 1) / 2) ** 2
                + (xx - (self._shape[2] - 1) / 2) ** 2
            )
            _rmin_sl = (rmin - 1 <= dist) & (dist < rmin)
            mask[_rmin_sl] = (dist - rmin + 1)[_rmin_sl]
            _rmax_sl = (rmax < dist) & (dist <= rmax + 1)
            mask[_rmax_sl] = (rmax + 1 - dist)[_rmax_sl]
            mask[(rmin <= dist) & (dist <= rmax)] = 1.0
            self._cache[key] = mask
        return self._cache[key]
