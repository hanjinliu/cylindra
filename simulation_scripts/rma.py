"""Accuracy of RMA (restricted mesh annealing) with/without weights.

Molecules are displaced from the true positions by the same random shift, which is
smaller than the spacing of the lattice, and aligned by RMA with the default parameters
of the GUI. The positions are compared with the true positions. "independent" is the
best position of each molecule without the restriction. As the weights are also a
low-pass filter, `--isotropic` adds the control in which all the tilt images are
weighted by half of the increment, irrespective of the order of the acquisition.
"""

from __future__ import annotations

import numpy as np
from _common import (
    SCALE,
    TRIM,
    Dataset,
    iter_datasets,
    make_parser,
    parse_args,
    print_summary,
    save,
    summarize,
)
from acryo import BackProjectionLoader, pipe
from acryo.alignment import ZNCCAlignment

from cylindra.components.landscape import Landscape
from cylindra.components.tomogram._tilt_series import _BFactorWeight

NAME = "rma"
COLUMNS = ["total", "radial", "longitudinal", "lateral"]


def run(data: Dataset, template, increment: float, isotropic: bool, shift, trials: int):
    sim, tomo, true = data.sim, data.tomo, data.molecules
    tomo.set_bfactor_increment(0.0 if isotropic else increment)
    loader = tomo.get_subtomogram_loader(true.translate_internal(shift), order=3)
    assert isinstance(loader, BackProjectionLoader)  # opened from the tilt series
    if isotropic:
        num = len(tomo.tilt_series.tilt_series.tilt_angles)
        loader = loader.with_reconstruction_filters(
            _BFactorWeight((increment / 2,) * num)
        )
    landscape = Landscape.from_loader(
        loader,
        template,
        mask=pipe.soft_otsu(sigma=0.5, radius=0.5),
        max_shifts=(0.8, 0.8, 0.8),
        upsample_factor=5,
        alignment_model=ZNCCAlignment.with_params(cutoff=0.5, tilt=loader.tilt_model),
    ).normed()
    independent, _ = landscape.run_min_energy()
    restricted, _ = landscape.run_annealing_along_spline(
        sim.spline,
        range_long=(4.0, 4.28),
        range_lat=("d.mean() - 0.1", "d.mean() + 0.1"),
        angle_max=5.0,
        random_seeds=range(trials),
    )
    # molecules at the ends are not compared
    dist = (true.pos - sim.center) @ sim.axis
    inside = np.abs(dist) < sim.length / 2 - TRIM
    inv = true.rotator.inv()
    rows = []
    for method, mole in [("independent", independent), ("rma", restricted)]:
        err = inv.apply(mole.pos - true.pos)[inside]
        rms = np.sqrt(np.mean(err**2, axis=0))
        rows.append(
            {
                **data.info, "increment": increment, "isotropic": isotropic,
                "method": method, "molecules": int(inside.sum()),
                "total": np.sqrt(np.sum(rms**2)),
                "radial": rms[0], "longitudinal": rms[1], "lateral": rms[2],
            }
        )  # fmt: skip
    return rows


def main():
    parser = make_parser(__doc__, seeds=6, length=200.0, noises=[5.0])
    add = parser.add_argument
    add("--isotropic", action="store_true", help="add the low-pass control")
    add(
        "--max-offset",
        type=float,
        default=0.3,
        help="maximum shift (nm) of the initial molecules in each direction",
    )
    add("--trials", type=int, default=5, help="number of the trials of the annealing")
    args = parse_args(parser)  # fmt: skip
    template = pipe.from_file(args.template).provide(SCALE)
    rows = []
    for data in iter_datasets(args, NAME):
        shift = data.rng.uniform(-args.max_offset, args.max_offset, 3)
        for increment in args.increments:
            for isotropic in [False, True] if args.isotropic and increment else [False]:
                rows += run(data, template, increment, isotropic, shift, args.trials)
        df = save(rows, args, NAME)

    keys = ["angle", "noise", "method"]
    summary = summarize(df.filter(~df["isotropic"]), keys, COLUMNS)
    print_summary(summary, args, NAME)
    if args.isotropic:
        # increment 0 is the control of both
        sub = df.filter(df["isotropic"] | (df["increment"] == 0))
        print("Isotropic weights (low-pass control)")
        print_summary(summarize(sub, keys, COLUMNS), args, f"{NAME}_isotropic")


if __name__ == "__main__":
    main()
