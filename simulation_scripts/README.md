# Simulation scripts

Scripts to check the accuracy of the analyses using simulated tilt series, of which the
true structure is known. They are not a part of the package or the tests.

| Script | What is evaluated | What is compared |
| --- | --- | --- |
| `fit_refine.py` | Spline fitting, refinement and the radius | Dose weighting |
| `local_cft.py` | Spacing, twist and the protofilament number of local-CFT | Dose weighting |
| `rma.py` | Positions of the molecules aligned by RMA | Dose weighting |

`_common.py` contains the simulation, the command line options and the summary shared by
the scripts, and `_monitor.py` creates the page to track the progress. See [Adding a script](#adding-a-script) to check other things.

## Usage

```shell
python simulation_scripts/fit_refine.py
python simulation_scripts/local_cft.py
python simulation_scripts/rma.py
```

All the options are shown by `--help`.

### Common options

- `--angles 0 80`: angles between the microtubule and the tilt axis. The default is 0, 20,
  45 and 80°.
- `--noises 5 10`: noise levels, in the unit of `noise_sd_relative` of the simulator.
- `--tilts 41`: number of the tilt images between ±60°.
- `--seeds 12 --first-seed 0`: seeds. Use `--first-seed` and `--tag` to run in several
  processes.
- `--template path/to/template.mrc`: template of a tubulin monomer. The default is
  `tests/beta-tubulin.mrc`, whose pixel size is only 0.51 nm. Use a finer one if possible.
- `--workers 4`: number of the threads.
- `--out path/to/directory --tag name`: output directory and the suffix of the files.

### Scripts that compare dose weighting

The accuracy is compared with and without the weights of the tilt images, which are
determined by the cumulative dose of the tilt series.

- `--doses 0 2 4`: doses per tilt (e/Å²) used in the analyses. 0 (no weight) is always
  calculated as the control.
- `--true-dose 2`: true dose per tilt in the simulation. If it is different from `--doses`,
  the effect of a wrong value can be checked.
- `local_cft.py --spline refined`: fit and refine the spline with the weights of each
  condition, instead of using the true spline.
- `local_cft.py --mirror`: also run with `correct_mirror_image=True`.
- `rma.py --isotropic`: add the control in which all the tilt images are weighted by the
  same dose. The weights are also a low-pass filter, so this is needed to see the
  effect of the order of the acquisition.

### Progress

All the scripts update `<name>_progress.html` in the output directory every 3 seconds using
another thread. The path is printed at the beginning. Open it in a browser to see the
progress, the remaining time and the errors so far. It does not have to be reloaded.

Processes running at the same time with the same `--out` are shown in a single page. For
example, the angles can be calculated in parallel as follows.

```shell
python simulation_scripts/rma.py --angles 0 20 --tag low --out path/to/directory
python simulation_scripts/rma.py --angles 45 80 --tag high --out path/to/directory
```

Do not mix different conditions, such as `--true-dose`, in the same directory, because the
results are summarized together in the page.

## Simulation

This is the simulation of `_common.py`, used by all the scripts at present. A straight
13_3 microtubule in 41 tilt images (`--tilts`) of ±60°, 0.5 nm/pixel, with the CTF
(-3.5 µm). The twist is not 0, because the errors of the twist cancel out if it is 0. The signal of
each image decays by the cumulative dose (dose-symmetric), and white noise is
added. All the conditions of the same seed are analyzed using the same images, so that
they can be compared as pairs.

The images are created by `cylindra.simulate`, which is also used by the simulator of the
GUI. The GUI is not needed.

## Output

Files are saved in `simulation_scripts/results` (`--out`).

- `<name>.csv`: errors of each simulation, updated after each tilt series.
- `<name>_progress.html`: see [Progress](#progress). The `.js` file is the contents of the
  page and the `.json` file is the status of each process.
- `<name>_summary.csv`: RMSE of each condition (also printed). `ratio` is the RMSE divided
  by that of the control (< 1 if better than the control), and `ci_low` and `ci_high` are
  its 95% confidence interval, calculated by resampling the seeds.

To compare two versions of the source code, run the same script with the same seeds in each
version, and use different output directories (`--out`).

In `local_cft.py`, the errors of the spacing and the twist are calculated from the windows
in which the protofilament number is correct in all the conditions. `npf_correct` is the
fraction of the correct protofilament numbers of each condition and `windows_used` is that
of the windows used for the errors.

In `fit_refine.py`, "z" is the vertical direction and "xy" is the direction in the plane,
both perpendicular to the microtubule. The error of the radius is the difference from the
radius of the centers of the template images, so that it is not 0 on average.

## Adding a script

1. Create the options by `make_parser` and `parse_args`. Options only for the script can be
   added to the parser. The common options are typed in `CommonArgs`.
2. Start `monitor_progress` in the `with` statement, using the function that converts the
   errors into the summary, to update the progress page.
3. Iterate over the simulated tilt series by `iter_datasets`. Each `Dataset` has the
   tomogram, the true molecules and the true structure (`sim`).
4. Analyze the tomogram in each condition, and append the errors to a list of dictionaries
   with `Dataset.info`. Save them by `save` every time.
5. Summarize the errors by `summarize` and `print_summary`. They compare the values of the
   `dose` column, so other conditions need their own summary.
6. Add the script to the table at the top, and describe the options and the definition of
   the errors in this file.
