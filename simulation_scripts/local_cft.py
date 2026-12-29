"""Accuracy of the local lattice parameters measured by CFT with/without weights.

By default, the true spline is used, so that only CFT is compared. With
`--spline refined`, the spline is fitted and refined with the weights of each condition.
The errors of the spacing and the twist are calculated only for the windows in which the
protofilament number is correct in all the conditions.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from _common import (
    NPF,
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

from cylindra.const import PropertyNames as H
from cylindra.widgets.main import _norm_npf_prior

NAME = "local_cft"
KEYS = ["angle", "noise", "templates", "mirror"]


def prepare_spline(data: Dataset, kind: str, displacement: float, phase: float):
    """Prepare the spline with the current weights."""
    sim, tomo = data.sim, data.tomo
    tomo.splines.clear()
    if kind == "true":
        tomo.splines.append(sim.line(TRIM))
        return
    frame = sim.frame
    shift = displacement * (np.cos(phase) * frame[:, 0] + np.sin(phase) * frame[:, 2])
    tomo.splines.append(sim.line(TRIM, shift))
    # same as the runner of the GUI
    tomo.fit(i=0, max_interval=30, err_max=1.0, edge_sigma=2.0, max_shift=5.0)
    tomo.measure_radius(i=0)
    prior = _norm_npf_prior(5.35, tomo.splines[0])
    tomo.global_cft_params(i=0, npf_prior_mean_sd=prior)
    tomo.refine(i=0, max_interval=30, err_max=0.8, corr_allowed=0.9)
    tomo.measure_radius(i=0)


def summarize_errors(df: pl.DataFrame) -> pl.DataFrame:
    # the errors of the wrong protofilament numbers are meaningless
    is_correct = pl.col("npf") == NPF
    all_correct = is_correct.all().over([*KEYS, "seed", "window"])
    summary = summarize(df.filter(all_correct), KEYS, ["spacing", "twist"])
    npf = df.group_by(*KEYS, "increment", maintain_order=True).agg(
        is_correct.mean().alias("npf_correct"),
        all_correct.mean().alias("windows_used"),
    )
    return npf.join(summary, on=[*KEYS, "increment"], how="left", maintain_order="left")


def main():
    parser = make_parser(__doc__, seeds=10, length=500.0, noises=[5.0, 15.0])
    add = parser.add_argument
    add(
        "--spline",
        choices=["true", "refined"],
        default="true",
        help="spline used for CFT",
    )
    add(
        "--displacement",
        type=float,
        default=2.0,
        help="distance (nm) of the initial spline from the true axis, if refined",
    )
    add("--interval", type=float, default=25.0, help="interval of the windows (nm)")
    add("--depth", type=float, default=50.0, help="length of each window (nm)")
    add(
        "--templates",
        nargs="+",
        choices=["none", "global"],
        default=["none", "global"],
        help="radial templates",
    )
    add("--mirror", action="store_true", help="also correct the mirror image")
    args = parse_args(parser)  # fmt: skip
    rows = []
    with monitor_progress(args, NAME, summarize_errors) as monitor:
        for data in iter_datasets(args, NAME, monitor):
            tomo, glob = data.tomo, data.sim.spline.props
            phase = data.rng.uniform(0, 2 * np.pi)
            for increment in args.increments:
                tomo.set_bfactor_increment(increment)
                prepare_spline(data, args.spline, args.displacement, phase)
                tomo.make_anchors(i=0, interval=args.interval)
                prior = _norm_npf_prior(5.35, tomo.splines[0])
                for mirror in [False, True] if args.mirror else [False]:
                    for templates in args.templates:
                        res = tomo.local_cft_params(
                            i=0,
                            depth=args.depth,
                            npf_prior_mean_sd=prior,
                            radial_templates=None if templates == "none" else templates,
                            correct_mirror_image=mirror,
                            update=False,
                        )
                        rows += [
                            {
                                **data.info, "increment": increment,
                                "templates": templates, "mirror": mirror, "window": j,
                                "npf": int(res[H.npf][j]),
                                "spacing": res[H.spacing][j] - glob.get_glob(H.spacing),
                                "twist": res[H.twist][j] - glob.get_glob(H.twist),
                            }
                            for j in range(len(res))
                        ]  # fmt: skip
            df = save(rows, args, NAME)
    print_summary(summarize_errors(df), args, NAME)


if __name__ == "__main__":
    main()
