"""Common functions of the simulation scripts.

A straight 13_3 microtubule is projected to a tilt series with the CTF, the decay of the
signal during the acquisition and white noise. The same images are analyzed in all the
conditions, so that the results can be compared as pairs.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

try:
    import xarray  # noqa: F401
except Exception:  # broken installation of an optional dependency of napari
    sys.modules["xarray"] = None

import dask
import impy as ip
import mrcfile
import numpy as np
import polars as pl
from acryo import Molecules, pipe
from acryo.ctf import CTFModel, TiltSeriesCTF
from numpy.typing import NDArray

from cylindra._projection import project_molecules, tilt_bfactors
from cylindra.components import CylSpline, CylTomogram
from cylindra.components.spline import SplineConfig
from cylindra.widgets.subwidgets.simulator import (
    _noise_sd,
    _simulated_tilt_series,
    _template_2d_intensity_of,
)

ANGLES = (0.0, 20.0, 45.0, 80.0)
DEFAULT_TEMPLATE = Path(__file__).parents[1] / "tests" / "beta-tubulin.mrc"

SCALE = 0.5  # nm/pixel
DEGREES = np.linspace(-60.0, 60.0, 61)
VOLTAGE, CS, DEFOCUS, AMPLITUDE = 300.0, 2.7, -3.5, 0.07
BFACTOR = 5.0  # nm^2, B-factor of the first image

NPF, START, RADIUS = 13, 3, 11.2
SPACING = 4.1  # nm
TWIST = 0.3  # deg, must not be 0 as the errors of the twist cancel out
MARGIN = 25.0  # nm, around the microtubule
HEIGHT = 70.0  # nm, thickness of the tomogram
TRIM = 27.0  # nm, splines are shorter than the microtubule by this length at each end

CONFIG = SplineConfig.from_dict(
    {
        "npf_range": (11, 17),
        "spacing_range": (3.9, 4.3),
        "twist_range": (-1.2, 1.2),
        "rise_range": (5.0, 13.0),
        "rise_sign": -1,
        "clockwise": "MinusToPlus",
        "thickness_inner": 2.8,
        "thickness_outer": 2.8,
        "fit_depth": 49.0,
        "fit_width": 40.0,
    }
)

_T0 = time.time()


def log(*args):
    print(f"[{time.time() - _T0:.0f}s]", *args, flush=True)


def make_parser(description: str, *, seeds: int, length: float, noises: list[float]):
    """The argument parser common to all the benchmarks."""
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    add = parser.add_argument
    add(
        "--angles",
        type=float,
        nargs="+",
        default=list(ANGLES),
        help="angles (deg) between the microtubule and the tilt axis",
    )
    add(
        "--increments",
        type=float,
        nargs="+",
        default=[0.0, 120.0],
        help="bfactor_increment (nm^2) used in the analysis; 0 is always the control",
    )
    add(
        "--damage",
        type=float,
        default=120.0,
        help="true increment of the B-factor (nm^2) in the simulation",
    )
    add(
        "--noises",
        type=float,
        nargs="+",
        default=noises,
        help="SD of the noise relative to the 2D intensity of the template",
    )
    add("--seeds", type=int, default=seeds, help="number of the simulations")
    add(
        "--first-seed",
        type=int,
        default=0,
        help="first seed, to run the simulations in several processes",
    )
    add("--length", type=float, default=length, help="length of the microtubule (nm)")
    add(
        "--template",
        type=Path,
        default=DEFAULT_TEMPLATE,
        help="template image of a tubulin monomer",
    )
    add("--workers", type=int, default=4, help="number of the threads")
    add(
        "--out",
        type=Path,
        default=Path(__file__).parent / "results",
        help="output directory",
    )
    add("--tag", default="", help="suffix of the output file")
    return parser  # fmt: skip


def parse_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    args = parser.parse_args()
    if any(noise <= 0 for noise in args.noises):
        parser.error("--noises must be positive")
    if not args.template.exists():
        parser.error(f"template {args.template} does not exist")
    args.increments = [0.0] + sorted({x for x in args.increments if x != 0})
    args.out.mkdir(parents=True, exist_ok=True)
    dask.config.set(num_workers=args.workers)
    return args


def output_path(args: argparse.Namespace, name: str) -> Path:
    suffix = f"_{args.tag}" if args.tag else ""
    return args.out / f"{name}{suffix}.csv"


@dataclass
class Simulation:
    """A straight microtubule, inclined by `angle` from the tilt axis in the plane."""

    angle: float
    length: float
    template: Path
    damage: float
    spline: CylSpline = field(init=False)

    def __post_init__(self):
        rad = np.deg2rad(self.angle)
        self.axis = np.array([0.0, np.cos(rad), np.sin(rad)])
        width = 2 * RADIUS + 6.0
        size = (
            HEIGHT,
            self.length * np.cos(rad) + width * np.sin(rad) + 2 * MARGIN,
            self.length * np.sin(rad) + width * np.cos(rad) + 2 * MARGIN,
        )
        self.shape = tuple(int(round(s / SCALE / 2)) * 2 for s in size)
        self.center = (np.array(self.shape) - 1) / 2 * SCALE
        self.spline = self.line(0.0)
        params = self.spline.cylinder_params(
            spacing=SPACING, twist=TWIST, start=START, npf=NPF, radius=RADIUS
        )
        self.spline.update_glob_by_cylinder_params(params)
        # columns are the z (vertical), y (axis) and x (in-plane) directions
        self.frame = self.spline.anchors_to_molecules(0.5).rotator.as_matrix()[0]

    def line(self, trim: float, shift: NDArray[np.floating] | float = 0.0) -> CylSpline:
        """The straight spline shorter than the microtubule by `trim` at each end."""
        half = self.length / 2 - trim
        coords = np.linspace(-half, half, 20)[:, np.newaxis] * self.axis
        spl = CylSpline(config=CONFIG).fit(self.center + shift + coords, err_max=1e-6)
        spl.radius = RADIUS
        return spl

    def with_true_lattice(self, spl: CylSpline) -> CylSpline:
        """Set the true global properties to the spline."""
        spl.props.glob = self.spline.props.glob.clone()
        return spl

    def molecules(self, azimuth: float) -> Molecules:
        model = self.spline.cylinder_model(offsets=(0.0, azimuth))
        return model.to_molecules(self.spline)

    def project(self, mole: Molecules) -> NDArray[np.float32]:
        """Tilt series without noise."""
        ctf = CTFModel.from_kv(VOLTAGE, CS, defocus=DEFOCUS, amplitude=AMPLITUDE)
        # tilt angles of the output are inverted, see `_simulated_tilt_series`
        bfactors = tilt_bfactors(-DEGREES, BFACTOR, self.damage)
        template = pipe.from_file(self.template).provide(SCALE)
        out = project_molecules(
            [(mole, template)], DEGREES, self.shape, SCALE, ctf=ctf, bfactors=bfactors
        )
        return np.asarray(out, dtype=np.float32)

    def open(self, images: NDArray[np.float32], path: Path) -> CylTomogram:
        """Save the tilt series and open it as in the GUI."""
        with mrcfile.new(path, overwrite=True) as mrc:
            mrc.set_data(-images)  # light background
            mrc.voxel_size = SCALE * 10
        ctf = TiltSeriesCTF(
            defocus_u=np.full(DEGREES.size, DEFOCUS),
            voltage=VOLTAGE,
            spherical_aberration=CS,
            amplitude_contrast=AMPLITUDE,
        )
        ts = _simulated_tilt_series(DEGREES, SCALE, self.shape[1:], ctf=ctf)
        # the reference is only for visualization
        ref_shape = tuple(max(s // 8, 1) for s in self.shape)
        reference = ip.zeros(ref_shape, dtype=np.float32, axes="zyx")
        reference.set_scale(zyx=SCALE * 8, unit="nm")
        return CylTomogram.from_tilt_series(
            ts.replace(image_path=path),
            reference,
            reference_binsize=8,
            tomo_hand=-1,
            shape=self.shape,
            tomogram_center=tuple(self.center),
        )

    def spline_errors(self, spl: CylSpline) -> dict[str, float]:
        """RMS distances (nm) and angles (deg) from the true axis.

        "z" is vertical and "xy" is in the plane, both perpendicular to the axis.
        """
        u = np.linspace(0, 1, 60)
        dist = (spl.map(u) - self.center) @ self.frame
        vec = spl.map(u, der=1) @ self.frame
        out = dict[str, float]()
        for name, i in [("z", 0), ("xy", 2)]:
            out[name] = _rms(dist[:, i])
            out[f"{name}_mean"] = float(dist[:, i].mean())
            out[f"angle_{name}"] = _rms(np.rad2deg(np.arctan2(vec[:, i], vec[:, 1])))
        return out


@dataclass
class Dataset:
    """A simulated tilt series opened as a tomogram."""

    sim: Simulation
    tomo: CylTomogram
    molecules: Molecules
    rng: np.random.Generator
    info: dict[str, float]


def iter_datasets(args: argparse.Namespace, name: str) -> Iterator[Dataset]:
    """Iterate over the simulated tilt series of all the conditions.

    The noise is only different in the scale between the different noise levels of the
    same seed. The random generator of a dataset depends on the angle and the seed.
    """
    intensity = _template_2d_intensity_of(args.template)
    path = args.out / f"{output_path(args, name).stem}_{args.first_seed}.mrc"
    try:
        for angle in args.angles:
            sim = Simulation(angle, args.length, args.template, args.damage)
            for seed in range(args.first_seed, args.first_seed + args.seeds):
                rng = np.random.default_rng([int(round(angle * 10)), seed])
                mole = sim.molecules(rng.uniform(0, 2 * np.pi / NPF))
                signal = sim.project(mole)
                noise = rng.standard_normal(signal.shape, dtype=np.float32)
                for level in args.noises:
                    sd = np.float32(_noise_sd(intensity, level, SCALE))
                    tomo = sim.open(signal + noise * sd, path)
                    info = {"angle": angle, "noise": level, "seed": seed}
                    sub_rng = np.random.default_rng([int(round(angle * 10)), seed, 1])
                    yield Dataset(sim, tomo, mole, sub_rng, info)
                    tomo.tilt_series.release_cache()
                    log(name, info)
    finally:
        path.unlink(missing_ok=True)


def save(rows: list[dict], args: argparse.Namespace, name: str) -> pl.DataFrame:
    """Save the results so far."""
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_csv(output_path(args, name))
    return df


def summarize(
    df: pl.DataFrame, keys: Sequence[str], columns: Sequence[str], n_boot: int = 2000
) -> pl.DataFrame:
    """RMSE of each condition, and its ratio to that without the weights.

    `columns` are the errors. The 95% confidence interval of the ratio is calculated by
    resampling the seeds, as the values of the same seed are not independent.
    """
    rng = np.random.default_rng(0)
    rows = list[dict]()
    for group_key, group in df.group_by(keys, maintain_order=True):
        for col in columns:
            # sum of the squared errors and the number of the values of each seed
            mean_sq = (
                group.drop_nulls(col)
                .group_by("increment", "seed")
                .agg(pl.col(col).pow(2).sum().alias("sum"), pl.len().alias("n"))
            )
            control = mean_sq.filter(pl.col("increment") == 0)
            for inc in sorted(group["increment"].unique()):
                target = mean_sq.filter(pl.col("increment") == inc)
                joined = control.join(target, on="seed", suffix="_t").sort("seed")
                row = dict(zip(keys, group_key, strict=True))
                row |= {"increment": inc, "error": col}
                row["rmse"] = np.sqrt(target["sum"].sum() / max(target["n"].sum(), 1))
                if inc != 0 and len(joined) > 0:
                    values = joined.select("sum", "n", "sum_t", "n_t").to_numpy()
                    idx = rng.integers(0, len(values), (n_boot, len(values)))
                    boot = _rmse_ratio(values[idx].sum(axis=1))
                    row["ratio"] = float(_rmse_ratio(values.sum(axis=0)))
                    row["ci_low"], row["ci_high"] = np.quantile(boot, [0.025, 0.975])
                else:
                    row["ratio"] = row["ci_low"] = row["ci_high"] = None
                rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


def print_summary(summary: pl.DataFrame, args: argparse.Namespace, name: str) -> None:
    summary.write_csv(output_path(args, f"{name}_summary"))
    with pl.Config(
        tbl_rows=-1,
        tbl_cols=-1,
        tbl_width_chars=200,
        tbl_formatting="ASCII_MARKDOWN",
        tbl_hide_dataframe_shape=True,
        tbl_hide_column_data_types=True,
        float_precision=4,
    ):
        print(summary)


def _rms(values: NDArray[np.floating]) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _rmse_ratio(values: NDArray[np.floating]) -> NDArray[np.floating]:
    """RMSE ratio from (sum, count) of the control and (sum, count) of the target."""
    sum0, n0, sum1, n1 = np.moveaxis(values, -1, 0)
    return np.sqrt((sum1 / n1) / (sum0 / n0))
