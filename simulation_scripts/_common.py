"""Common functions of the simulation scripts.

A straight 13_3 microtubule is projected to a tilt series with the CTF, the decay of the
signal during the acquisition and white noise. The same images are analyzed in all the
conditions, so that the results can be compared as pairs.
"""

from __future__ import annotations

import argparse
import copy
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
import numpy as np
import polars as pl
from _monitor import ProgressMonitor, SummaryFunc
from acryo import Molecules
from numpy.typing import NDArray

from cylindra.components import CylSpline, CylTomogram
from cylindra.components.spline import SplineConfig
from cylindra.simulate import (
    AcquisitionScheme,
    CTFInput,
    SimulatedTiltSeries,
    simulate_tilt_series,
)

ANGLES = (0.0, 20.0, 45.0, 80.0)
DEFAULT_TEMPLATE = Path(__file__).parents[1] / "tests" / "beta-tubulin.mrc"

SCALE = 0.5  # nm/pixel
TILT_RANGE = (-60.0, 60.0)  # deg
CTF = CTFInput.from_dict(
    {
        "kv": 300.0,
        "spherical_aberration": 2.7,
        "defocus": -3.5,
        "amplitude": 0.07,
        "correct": "none",  # corrected when the tilt series is opened
    }
)
BFACTOR = 5.0  # nm^2, B-factor common to all the images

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


class CommonArgs(argparse.Namespace):
    """Arguments common to all the scripts, which are added by `make_parser`.

    The options only for a script are also the attributes, but they are not typed.
    """

    angles: list[float]
    """Angles (deg) between the microtubule and the tilt axis."""
    doses: list[float]
    """Dose per tilt (e/A^2) used in the analysis, sorted. The first one is 0."""
    true_dose: float
    """True dose per tilt (e/A^2) in the simulation."""
    tilts: int
    """Number of the tilt images."""
    noises: list[float]
    """SD of the noise relative to the 2D intensity of the template (positive)."""
    seeds: int
    """Number of the simulations of each condition."""
    first_seed: int
    """First seed."""
    length: float
    """Length of the microtubule (nm)."""
    template: Path
    """Path to the template image of a tubulin monomer, which exists."""
    workers: int
    """Number of the threads."""
    out: Path
    """Output directory, which exists."""
    tag: str
    """Suffix of the output files. Empty if not given."""


def make_parser(description: str, *, seeds: int, length: float):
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
        "--doses",
        type=float,
        nargs="+",
        default=[0.0, 2.0],
        help="dose per tilt (e/A^2) used in the analysis; 0 is always the control",
    )
    add(
        "--true-dose",
        type=float,
        default=2.0,
        help="true dose per tilt (e/A^2) in the simulation",
    )
    add("--tilts", type=int, default=41, help="number of the tilt images (+/-60 deg)")
    add(
        "--noises",
        type=float,
        nargs="+",
        default=[5.0, 10.0],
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


def parse_args(parser: argparse.ArgumentParser) -> CommonArgs:
    """Parse and check the command line arguments, and prepare for the simulation."""
    args = parser.parse_args(namespace=CommonArgs())
    if any(noise <= 0 for noise in args.noises):
        parser.error("--noises must be positive")
    if not args.template.exists():
        parser.error(f"template {args.template} does not exist")
    args.doses = [0.0] + sorted({x for x in args.doses if x != 0})
    args.out.mkdir(parents=True, exist_ok=True)
    dask.config.set(num_workers=args.workers)
    return args


def output_path(args: CommonArgs, name: str) -> Path:
    suffix = f"_{args.tag}" if args.tag else ""
    return args.out / f"{name}{suffix}.csv"


@dataclass
class Simulation:
    """A straight microtubule, inclined by `angle` from the tilt axis in the plane."""

    angle: float
    length: float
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

    def simulate(self, mole: Molecules, args: CommonArgs) -> SimulatedTiltSeries:
        """Simulate the tilt series without noise."""
        return simulate_tilt_series(
            [(mole, args.template)],
            np.linspace(*TILT_RANGE, args.tilts),
            self.shape,
            SCALE,
            ctf=CTF,
            bfactor=BFACTOR,
            acquisition_scheme=AcquisitionScheme(args.true_dose),
        )

    def open(self, path: Path) -> CylTomogram:
        """Open the simulated tilt series without the coarse tomogram."""
        # the reference is only for visualization
        ref_shape = tuple(max(s // 8, 1) for s in self.shape)
        reference = ip.zeros(ref_shape, dtype=np.float32, axes="zyx")
        reference.set_scale(zyx=SCALE * 8, unit="nm")
        return CylTomogram.from_tilt_series(
            path, reference, reference_binsize=8, tomo_hand=-1, shape=self.shape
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

    def set_dose(self, dose_per_tilt: float) -> None:
        """Set the dose used to weight the tilt images, which are not weighted if 0."""
        ts = self.tomo.tilt_series.tilt_series
        if dose_per_tilt == 0:
            ts = ts.replace(cumulative_dose=None)
        else:
            ts = ts.with_dose_per_tilt(dose_per_tilt)
        self.tomo.update_tilt_series(ts)


def monitor_progress(
    args: CommonArgs, name: str, summary: SummaryFunc
) -> ProgressMonitor:
    """Context manager that shows the progress in a HTML file, using another thread.

    `summary` converts the errors saved by `save` into the summary.
    """
    seeds = f"{args.first_seed}"
    if args.seeds > 1:
        seeds += f"–{args.first_seed + args.seeds - 1}"
    angles = ", ".join(f"{angle:g}°" for angle in args.angles)
    return ProgressMonitor(
        name,
        output_path(args, name),
        total=len(args.angles) * args.seeds * len(args.noises),
        summary=summary,
        label=f"{angles} (seed {seeds})",
    )


def iter_datasets(
    args: CommonArgs, name: str, monitor: ProgressMonitor
) -> Iterator[Dataset]:
    """Iterate over the simulated tilt series of all the conditions.

    The noise is only different in the scale between the different noise levels of the
    same seed. The random generator of a dataset depends on the angle and the seed.
    """
    path = args.out / f"{output_path(args, name).stem}_{args.first_seed}.mrc"
    try:
        for angle in args.angles:
            sim = Simulation(angle, args.length)
            for seed in range(args.first_seed, args.first_seed + args.seeds):
                rng = np.random.default_rng([int(round(angle * 10)), seed])
                mole = sim.molecules(rng.uniform(0, 2 * np.pi / NPF))
                monitor.set_stage(f"{angle:g}°, seed {seed}: simulation")
                tilt_series = sim.simulate(mole, args)
                for level in args.noises:
                    # copied to use the same noise in all the levels
                    images = tilt_series.with_noise(level, copy.deepcopy(rng))
                    json_path = tilt_series.save(path, images, light_background=True)
                    tomo = sim.open(json_path)
                    info = {"angle": angle, "noise": level, "seed": seed}
                    monitor.set_stage(f"{angle:g}°, seed {seed}, noise {level:g}")
                    sub_rng = np.random.default_rng([int(round(angle * 10)), seed, 1])
                    yield Dataset(sim, tomo, mole, sub_rng, info)
                    tomo.tilt_series.release_cache()
                    monitor.advance()
                    log(name, info)
    finally:
        path.unlink(missing_ok=True)
        path.with_suffix(".json").unlink(missing_ok=True)


def save(rows: list[dict], args: CommonArgs, name: str) -> pl.DataFrame:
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
                .group_by("dose", "seed")
                .agg(pl.col(col).pow(2).sum().alias("sum"), pl.len().alias("n"))
            )
            control = mean_sq.filter(pl.col("dose") == 0)
            for dose in sorted(group["dose"].unique()):
                target = mean_sq.filter(pl.col("dose") == dose)
                joined = control.join(target, on="seed", suffix="_t").sort("seed")
                row = dict(zip(keys, group_key, strict=True))
                row |= {"dose": dose, "error": col}
                row["rmse"] = np.sqrt(target["sum"].sum() / max(target["n"].sum(), 1))
                if dose != 0 and len(joined) > 0:
                    values = joined.select("sum", "n", "sum_t", "n_t").to_numpy()
                    idx = rng.integers(0, len(values), (n_boot, len(values)))
                    boot = _rmse_ratio(values[idx].sum(axis=1))
                    row["ratio"] = float(_rmse_ratio(values.sum(axis=0)))
                    row["ci_low"], row["ci_high"] = np.quantile(boot, [0.025, 0.975])
                else:
                    row["ratio"] = row["ci_low"] = row["ci_high"] = None
                rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


def print_summary(summary: pl.DataFrame, args: CommonArgs, name: str) -> None:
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
