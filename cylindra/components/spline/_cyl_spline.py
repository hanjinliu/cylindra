from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import polars as pl

from cylindra.components._cylinder_params import CylinderParameters
from cylindra.components.cylindric import CylinderModel
from cylindra.components.spline._spline_base import Spline
from cylindra.const import MoleculesHeader as Mole
from cylindra.const import Ori, nm
from cylindra.const import PropertyNames as H
from cylindra.utils import roundint, with_columns

if TYPE_CHECKING:
    from acryo import Molecules


class CylSpline(Spline):
    """A spline object with cylindrical structure."""

    @property
    def radius(self) -> nm | None:
        """Average radius of the cylinder."""
        return self.props.get_glob(H.radius, None)

    @radius.setter
    def radius(self, value: nm | None):
        if value is None:
            if H.radius in self.props.glob.columns:
                self.props.drop_glob(H.radius)
            return None
        value = float(value)
        if value <= 0:
            raise ValueError("Radius must be positive.")
        elif value != value:
            raise ValueError("Radius got NaN value.")
        self.props.update_glob([pl.Series(H.radius, [value], dtype=pl.Float32)])
        return None

    def radius_range(self, rc: nm | None = None) -> tuple[nm, nm]:
        """Return the range of the radius used for the cylindric coordinate."""
        if rc is None:
            if self.radius is None:
                raise ValueError("Radius is not set.")
            rc = self.radius
        cfg = self.config
        return (max(rc - cfg.thickness_inner, 0.0), rc + cfg.thickness_outer)

    @property
    def orientation(self) -> Ori:
        """Orientation of the spline."""
        return Ori(str(self.props.get_glob(H.orientation, "none")))

    @orientation.setter
    def orientation(self, value: Ori | str | None):
        if value is None:
            value = Ori.none
        else:
            value = Ori(value)
        self.props.update_glob([pl.Series(H.orientation, [str(value)])])
        return None

    def invert(self) -> CylSpline:
        """Invert the direction of spline. Also invert orientation if exists.

        Returns
        -------
        CylSpline
            Inverted object
        """
        # NOTE: invert() calls clip() internally.
        # We don't have to invert the orientation here.
        new = super().invert()
        new.props.update_loc(self.props.loc[::-1], self.props.window_size)
        return new

    def clip(self, start: float, stop: float) -> CylSpline:
        """Clip spline and generate a new one.

        This method does not convert spline bases. ``_lims`` is updated instead.
        For instance, if you want to clip spline at 20% to 80% position, call
        ``spl.clip(0.2, 0.8)``. If ``stop < start``, the orientation of spline
        will be inverted, thus the ``orientation`` attribute will also be inverted.

        Parameters
        ----------
        start : float
            New starting position.
        stop : float
            New stopping position.

        Returns
        -------
        CylSpline
            Clipped spline.
        """
        clipped = super().clip(start, stop)

        clipped.props.glob = self.props.glob.clone()
        clipped.props._binsize_glob = self.props._binsize_glob.copy()
        clipped._drop_phases()
        if start > stop:
            clipped.orientation = Ori.invert(self.orientation)
        else:
            clipped.orientation = self.orientation
        return clipped

    def _get_phases(self) -> tuple[float, float] | None:
        """Phases (radian) of the h and v peaks of global CFT, if available."""
        phase_h = self.props.get_glob(H.phase_h, None)
        phase_v = self.props.get_glob(H.phase_v, None)
        if phase_h is None or phase_v is None:
            return None
        return np.deg2rad(phase_h), np.deg2rad(phase_v)

    def _drop_phases(self) -> None:
        """Drop the phases, which are only valid for this spline curve and lattice."""
        self.props.drop_glob([H.phase_h, H.phase_v], strict=False)

    def _drop_phases_if_changed(
        self, npf: int | None = None, start: int | None = None
    ) -> None:
        """Drop the phases if they are not of the peaks of the new npf or start."""
        for key, value in [(H.npf, npf), (H.start, start)]:
            if value is not None and value != self.props.get_glob(key, None):
                return self._drop_phases()

    def offsets_from_phases(self, **kwargs) -> tuple[nm, float]:
        """Calculate the offsets of the lattice from the phases of the CFT peaks.

        If a cylinder model is created with the offsets returned by this method, the
        molecules will be located at the maxima of the density waves of the two peaks,
        that is, the center of the subunits in a dark-background image. Out of the
        equivalent offsets, the one closest to (0, 0) is returned.

        Parameters
        ----------
        **kwargs
            Parameters that override the global properties. See `cylinder_params`.

        Returns
        -------
        (float, float)
            Axial offset (nm) and angular offset (radian).
        """
        if (phases := self._get_phases()) is None:
            raise ValueError(
                "Phases of the CFT peaks are not available. Run global CFT analysis "
                "first, or set `offsets` to None or a tuple of (nm, radian)."
            )
        cp = self.cylinder_params(**kwargs)
        if cp.npf != self.props.get_glob(
            H.npf, None
        ) or cp.start != self.props.get_glob(H.start, None):
            raise ValueError(
                f"Phases of the CFT peaks are not of the given npf ({cp.npf}) and start "
                f"number ({cp.start})."
            )
        phase_h, phase_v = phases
        # A subunit is at the position where the phases of both waves are zero.
        #   2 * pi * f * (y - length / 2) + n * (pi - a) + phase = 0
        # NOTE: angle in the cylindric image is pi - a, where a is the angle used in
        # `cylindrical_to_world`.
        mat = np.array(
            [
                [2 * np.pi / cp.moire_period, -cp.npf],
                [2 * np.pi / cp.pitch, -cp.start_raw],
            ]
        )
        vec = -np.array([phase_h + np.pi * cp.npf, phase_v + np.pi * cp.start_raw])
        y, a = np.linalg.solve(mat, vec)
        model = self.cylinder_model(**kwargs)
        ly, la = model.intervals
        tan_y, tan_a = model.tilts
        origin = -model.nrise * ly / 2  # axial position of the first molecule
        offset = np.array([y + self.length() / 2 - origin, a])
        # subtract the lattice vectors
        lattice = np.array([[ly, tan_a * ly], [tan_y * la, la]])
        index = np.linalg.solve(lattice, offset)
        offset_y, offset_a = lattice @ (index - np.round(index))
        return float(offset_y), float(offset_a)

    def offsets_of_molecules(self, mole: Molecules) -> tuple[nm, float] | None:
        """Calculate the offsets with which the molecules were mapped on this spline.

        Parameters
        ----------
        mole : Molecules
            Molecules with the features added by `map_monomers`.

        Returns
        -------
        (float, float) or None
            Mean axial offset (nm) and angular offset (radian). None if the molecules do
            not have the required features or the lattice of this spline is not known.
        """
        _required = [Mole.nth, Mole.pf, Mole.position]
        if len(mole) == 0 or any(c not in mole.features.columns for c in _required):
            return None
        try:
            model = self.cylinder_model()
        except ValueError:
            return None
        coords = mole.features.select(Mole.nth, Mole.pf).to_numpy()
        y = mole.features[Mole.position].to_numpy()
        lattice = model._get_mesh(coords)
        u = self.y_to_position(y)
        # inverse of `cylindrical_to_world`
        vec = self.get_rotator(u).inv().apply(mole.pos - self.map(u))
        da = np.arctan2(vec[:, 0], vec[:, 2]) - lattice[:, 2]
        offset_a = np.angle(np.mean(np.exp(1j * da)))
        return float(np.mean(y - lattice[:, 1])), float(offset_a)

    def restore(self) -> CylSpline:
        """
        Restore the original, not-clipped spline.

        Returns
        -------
        Spline
            Copy of the original spline.
        """
        original = super().restore()
        start, stop = self._lims
        if start > stop:
            original.orientation = Ori.invert(self.orientation)
        else:
            original.orientation = self.orientation
        return original

    def nrise(self, **kwargs) -> int:
        """Raw start number (minus for microtubule)"""
        if H.start in kwargs:
            start = kwargs[H.start]
        elif H.start in self.props.glob.columns:
            start = self.props.get_glob(H.start)
        else:
            start = self.cylinder_params(**kwargs).start
        return start * self.config.rise_sign

    def cylinder_params(self, **kwargs) -> CylinderParameters:
        """Get the cylinder parameters of the spline."""
        radius = _get_globalprops(self, kwargs, H.radius)
        if radius is None:
            raise ValueError("Radius is not known.")
        radius += (self.config.thickness_outer - self.config.thickness_inner) / 2
        return CylinderParameters.solve(
            spacing=_get_globalprops(self, kwargs, H.spacing),
            pitch=_get_globalprops(self, kwargs, H.pitch),
            moire_period=_get_globalprops(self, kwargs, H.moire_period),
            twist=_get_globalprops(self, kwargs, H.twist),
            skew=_get_globalprops(self, kwargs, H.skew),
            rise_angle=_get_globalprops(self, kwargs, H.rise),
            radius=radius,
            npf=_get_globalprops(self, kwargs, H.npf),
            start=_get_globalprops(self, kwargs, H.start),
            allow_duplicate=True,
            rise_sign=self.config.rise_sign,
        )

    def cylinder_model(
        self,
        offsets: tuple[float, float] = (0.0, 0.0),
        **kwargs,
    ) -> CylinderModel:
        """Return the cylinder model of the spline.

        Parameters
        ----------
        offsets : tuple of float, optional
            Offset of the model. See `map_monomers` for details.

        Returns
        -------
        CylinderModel
            The cylinder model.
        """
        length = self.length()
        cp = self.cylinder_params(**kwargs)
        nrise = cp.start_raw
        ly = cp.spacing_proj
        la = (cp.perimeter + nrise * cp.radius * cp.twist_rad) / cp.npf
        ny = roundint(length / ly) + 1  # number of monomers in y-direction

        return CylinderModel(
            shape=(ny, cp.npf),
            tilts=(cp.tan_skew * ly / la, nrise / cp.npf),
            intervals=(ly, la / cp.radius),
            radius=cp.radius,
            offsets=offsets or (0.0, 0.0),
        )

    def update_props(
        self,
        *,
        npf: int | None = None,
        start: int | None = None,
        orientation: Ori | str | None = None,
    ) -> CylSpline:
        """Update the npf or orientation parameters in place."""

        def _update_loc(exprs: list[pl.Expr]):
            # local properties may not be calculated yet
            if self.props.loc.shape[0] > 0:
                self.props.loc = with_columns(self.props.loc, exprs)

        loc = list[pl.Expr]()
        glob = list[pl.Series]()
        if npf is not None:
            loc.append(pl.repeat(npf, pl.len()).cast(pl.UInt8).alias(H.npf))
            glob.append(pl.Series([npf]).cast(pl.UInt8).alias(H.npf))
        if start is not None:
            loc.append(pl.repeat(start, pl.len()).cast(pl.Int8).alias(H.start))
            glob.append(pl.Series([start]).cast(pl.Int8).alias(H.start))
        if orientation is not None:
            glob.append(
                pl.Series([str(orientation)]).cast(pl.String).alias(H.orientation)
            )

        _update_loc(loc)
        self._drop_phases_if_changed(npf=npf, start=start)
        self.props.glob = with_columns(self.props.glob, glob)

        if start is not None:
            # because rises are dependent on start, they need to be recalculated
            self.props.drop_loc([H.rise, H.rise_length], strict=False)
            self.props.drop_glob([H.rise, H.rise_length], strict=False)
            try:
                cp = self.cylinder_params()
            except ValueError:
                pass  # not enouph properties to calculate cylinder parameters
            else:
                _update_loc(
                    [pl.repeat(cp.rise_angle, pl.len()).cast(pl.Float32).alias(H.rise)]
                )
                self.props.glob = with_columns(
                    self.props.glob,
                    [pl.Series([cp.rise_angle]).cast(pl.Float32).alias(H.rise)],
                )
                _update_loc(
                    [
                        pl.repeat(cp.rise_length, pl.len())
                        .cast(pl.Float32)
                        .alias(H.rise_length)
                    ]
                )
                self.props.glob = with_columns(
                    self.props.glob,
                    [pl.Series([cp.rise_length]).cast(pl.Float32).alias(H.rise_length)],
                )
        return self

    def update_glob_by_cylinder_params(self, cparams: CylinderParameters) -> CylSpline:
        """Update the global properties using a CylinderParameters object."""
        props = {
            H.rise: cparams.rise_angle,
            H.rise_length: cparams.rise_length,
            H.pitch: cparams.pitch,
            H.spacing: cparams.spacing,
            H.skew: cparams.skew,
            H.twist: cparams.twist,
            H.npf: cparams.npf,
            H.start: cparams.start,
            H.radius: cparams.radius,
        }
        self._drop_phases()
        self.props.update_glob(props)
        return self

    def _need_rotation(self, orientation: Ori | str | None) -> bool:
        if orientation is not None:
            orientation = Ori(orientation)
            if orientation is Ori.none or self.orientation is Ori.none:
                raise ValueError(
                    "Unknown orientation. Set the spline orientation or explicitly set "
                    " the orientation input."
                )
            if orientation is not self.orientation:
                return True
        return False

    def _segments_to_series(
        self,
        u: np.ndarray,
        column_name: str,
        default: Any | None = None,
        filter_expr: str | None = None,
        eval_expr: str | None = None,
    ) -> pl.Series | None:
        if len(self.segments) == 0:
            return None
        feat = np.full(u.size, default, dtype=object)
        is_all_numeric = isinstance(
            default, (int, np.integer, float, np.floating, type(None))
        )
        is_all_integer = isinstance(default, (int, np.integer, type(None)))
        is_all_boolean = isinstance(default, (bool, np.bool_, type(None)))
        if filter_expr is None or filter_expr.strip() == "":
            filter_expr = "True"
        if eval_expr is None or eval_expr.strip() == "":
            eval_expr = "value"
        for seg in self.segments:
            ns = {**SAFE_NAMESPACE, "value": seg.value}
            if not eval(filter_expr, ns):
                continue
            val = eval(eval_expr, ns)
            if not isinstance(val, (bool, np.bool_, type(None))):
                is_all_boolean = False
            if not isinstance(val, (int, np.integer, type(None))):
                is_all_integer = False
            if not isinstance(val, (int, np.integer, float, np.floating, type(None))):
                is_all_numeric = False
            feat[(seg.start <= u) & (u <= seg.end)] = val
        if is_all_boolean:
            ser = pl.Series(column_name, feat.tolist(), dtype=pl.Boolean)
        elif is_all_integer:
            ser = pl.Series(column_name, feat.tolist(), dtype=pl.Int32)
        elif is_all_numeric:
            ser = pl.Series(column_name, feat.tolist(), dtype=pl.Float32)
        else:
            ser = pl.Series(column_name, feat.tolist(), dtype=pl.String, strict=False)
        return ser

    def map_monomers_by_cylinder_model(
        self,
        cylinder_model: CylinderModel | None = None,
        extensions: tuple[int, int] = (0, 0),
        local_displace: bool = False,
        edge_processing: Literal["none", "flat"] = "none",
    ) -> Molecules:
        _fill_needed = cylinder_model.tilts[1] != 0 and edge_processing != "none"
        if _fill_needed:
            # To locate molecules properly, the rise at the edges need to be
            # considered as well. The "." below represents the molecules that need
            # to be filled.
            #   <--- spline --->
            # oooooooooooooooo..
            #   oooooooooooooooo
            #   ..oooooooooooooooo
            ext0, ext1 = extensions
            ext_more = abs(cylinder_model.nrise)
            coords = cylinder_model.prep_coords((ext0 + ext_more, ext1 + ext_more))
        else:
            coords = cylinder_model.prep_coords(extensions)
        mole = cylinder_model.locate_molecules(
            self,
            coords,
            local_displace=local_displace,
        )

        if _fill_needed:
            # Molecules outside the expected range should be filtered out (x).
            #   <--- spline --->
            # xxoooooooooooooooo
            #   oooooooooooooooo
            #   ooooooooooooooooxx
            eps = 0.05
            pitch = cylinder_model.intervals[0]
            low = (-extensions[0] - eps) * pitch
            high = self.length() + (extensions[1] + eps) * pitch
            mole = mole.filter(
                pl.col(Mole.position).is_between(low, high, closed="both")
            )
        return mole

    @classmethod
    def _dummy_spline(cls) -> CylSpline:
        spl = CylSpline().fit([[0, 0, 0], [1, 1, 1]])
        spl.props.update_glob(pitch=4, start=0, npf=9999, twist=0, radius=10)
        return spl


def _get_globalprops(spl: CylSpline, kwargs: dict[str, Any], name: str):
    if name in kwargs:
        return kwargs[name]
    return spl.props.get_glob(name, None)


SAFE_NAMESPACE = {
    "bool": bool,
    "int": int,
    "float": float,
    "str": str,
    "list": list,
    "dict": dict,
    "set": set,
    "tuple": tuple,
    "isinstance": isinstance,
    "len": len,
    "sum": sum,
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
    "__builtins__": {},
}
