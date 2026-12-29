"""Accuracy of the spline fitting, the refinement and the radius with/without weights.

A straight spline displaced from the microtubule is fitted and refined with the same
parameters as the GUI. `refine` uses the true lattice parameters in all the conditions,
so that the errors of CFT are not included. "refine_from_true" starts from the true axis.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from _common import (
    RADIUS,
    TRIM,
    Dataset,
    iter_datasets,
    make_parser,
    monitor_progress,
    parse_args,
    print_summary,
    save,
    summarize,
)

NAME = "fit_refine"
COLUMNS = ["z", "xy", "angle_z", "angle_xy", "radius"]


def run(data: Dataset, increment: float, displacement: float, phase: float):
    sim, tomo = data.sim, data.tomo
    tomo.set_bfactor_increment(increment)
    frame = sim.frame
    shift = displacement * (np.cos(phase) * frame[:, 0] + np.sin(phase) * frame[:, 2])
    tomo.splines.clear()
    tomo.splines.append(sim.line(TRIM, shift))
    tomo.splines.append(sim.line(TRIM))

    def _row(stage: str, i: int):
        spl = tomo.splines[i]
        errors = sim.spline_errors(spl)
        radius = tomo.measure_radius(i=i, update=False)
        return {
            **data.info, "increment": increment, "stage": stage, **errors,
            "radius": float(radius) - RADIUS,
        }  # fmt: skip

    def _refine(i: int):
        sim.with_true_lattice(tomo.splines[i])
        tomo.refine(i=i, max_interval=30, err_max=0.8, corr_allowed=0.9, binsize=1)

    # the errors of the spline are 0, but not that of the radius
    rows = [_row("true", 1)]
    tomo.fit(i=0, max_interval=30, err_max=1.0, edge_sigma=2.0, max_shift=5.0)
    rows.append(_row("fit", 0))
    _refine(0)
    rows.append(_row("refine", 0))
    _refine(1)
    rows.append(_row("refine_from_true", 1))
    return rows


def summarize_errors(df: pl.DataFrame) -> pl.DataFrame:
    return summarize(df, ["angle", "noise", "stage"], COLUMNS)


def main():
    parser = make_parser(__doc__, seeds=12, length=300.0, noises=[5.0, 15.0])
    parser.add_argument(
        "--displacement", type=float, default=2.0,
        help="distance (nm) of the initial spline from the true axis",
    )  # fmt: skip
    args = parse_args(parser)
    rows = []
    with monitor_progress(args, NAME, summarize_errors) as monitor:
        for data in iter_datasets(args, NAME, monitor):
            phase = data.rng.uniform(0, 2 * np.pi)
            for increment in args.increments:
                rows += run(data, increment, args.displacement, phase)
            df = save(rows, args, NAME)
    print_summary(summarize_errors(df), args, NAME)


if __name__ == "__main__":
    main()
