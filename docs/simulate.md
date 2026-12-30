# Simulate Tomograms

`cylindra` implements several methods to simulate cylindric structures.

## Open simulator widget

:material-arrow-right-thin-circle-outline: GUI: `Image > Simulate cylindric structure` or ++ctrl+k++ &rarr; ++i++

The simulator widget is available at `ui.simulator`.

## Prepare a spline with arbitrary shape

Before running simulation, you have to place molecules at the desired positions and
orientations. To do this, you can first create an empty image, and [draw splines](fit_splines.md#draw-splines) of any shape on it.

:material-arrow-right-thin-circle-outline: API: [`create_empty_image`][cylindra.widgets.subwidgets.Simulator.create_empty_image]

:material-arrow-right-thin-circle-outline: GUI: `Simulator widget > Create > Create empty image`

![create_empty_image](images/create_empty_image.png){ loading=lazy, width=480px }

The image size and the pixel scale will be directly used as the simulated tomograms.

!!! note
    You can also call [mapping functions](molecules/spline_to_molecules.md) on splines
    tagged with helical parameters measured by [CFT](lattice_params.md).

## Simulate cylinder with constant periodicity

:material-arrow-right-thin-circle-outline: API: [`generate_molecules`][cylindra.widgets.subwidgets.Simulator.generate_molecules]

:material-arrow-right-thin-circle-outline: GUI: `Simulator widget >` ![](images/toolbutton_generate_molecules.png){ width=28px }

With [spline-to-molecules mapping functions](molecules/spline_to_molecules.md), the
molecules were initialized based on the helical parameters of the spline. Instead of
referring to the measured parameters, you can generate molecules along the spline with
arbitrary parameters. Following GIF shows how to adjust parameters while previewing the
result.

![generate_molecules](images/generate_molecules.gif){ loading=lazy, width=400px }

The generated molecules will be added to the viewer with some names like `Mole(Sim)-0`.

## Apply local conformational changes to molecules

The method above can only generate molecules with constant parameters. To simulate
local conformational changes, you can use the following method. Common parameters are:

- `by`: the amount of change.
- `yrange`: the longitudinal range of the local region. `yrange=(5, 10)` means that the
  5th molecules to the 9th (end excluded!) molecules from the edge will be affected.
- `arange`: the lateral range of the local region. `arange=(2, 5)` means that the
  molecules in the 2nd to 4th (end excluded!) protofilaments will be affected.

and the preview is also available.

### Local expansion/compaction

:material-arrow-right-thin-circle-outline: API: [`expand`][cylindra.widgets.subwidgets.Simulator.expand]

:material-arrow-right-thin-circle-outline: GUI: `Simulator widget >` ![expand](images/toolbutton_expand.png){ width=28px }

??? example "Programatically apply local expansion"

    This script will expand the 10th to 20th molecules (all the protofilaments) from the
    tip in the layer named `"Mole(Sim)-0"` by 0.1 nm.

    ``` python
    ui.simulator.expand("Mole(Sim)-0", by=0.1, yrange=(10, 20))
    ```

### Local twisting

:material-arrow-right-thin-circle-outline: API: [`twist`][cylindra.widgets.subwidgets.Simulator.twist]

:material-arrow-right-thin-circle-outline: GUI: `Simulator widget >` ![twist](images/toolbutton_twist.png){ width=28px }

### Local dilation

:material-arrow-right-thin-circle-outline: API: [`dilate`][cylindra.widgets.subwidgets.Simulator.dilate]

:material-arrow-right-thin-circle-outline: GUI: `Simulator widget >` ![dilate](images/toolbutton_dilate.png){ width=28px }

### Define conformational changes by expressions

:material-arrow-right-thin-circle-outline: API: [`displace`][cylindra.widgets.subwidgets.Simulator.displace]

:material-arrow-right-thin-circle-outline: GUI: `Simulator widget >` ![displace](images/toolbutton_displace.png){ width=28px }

??? example "simulate supertwist"

    After [seam-searching](case_studies/seam_search.md), column "isotype-id" will be added to the
    molecules layer, which indicates the alpha/beta isotype of each molecule.

    ``` python
    dtheta = 0.05
    ui.simulator.displace(
        layer="Mole(Sim)-0",
        twist=pl.when(pl.col("isotype-id").eq(1)).then(-dtheta).otherwise(dtheta)
    )
    ```

## Asign Density to Molecules

:material-arrow-right-thin-circle-outline: API: [`add_component`][cylindra.widgets.subwidgets.Simulator.add_component]

:material-arrow-right-thin-circle-outline: GUI: `Simulator widget >` ![add_component](images/toolbutton_add_component.png){ width=28px }

!!! note
    Before this step, you can run any operations on the molecules, such as [filtration](molecules/filter_molecules.md) and [split/combine](molecules/split_and_combine.md).

Once the molecules are ready, you have to assign a template image to each molecules
layer for simulation. In this method, you can select image files and assign them to one
of the molecules layers in the viewer. The image doesn't need to be scaled; it will
automatically be rescaled to the pixel scale of the tomogram.

!!! warning
    If you use more than one density, they should be in the same contrast range;
    otherwise, some components will be dimmer than others.

## Simulate Tomograms from Molecules

There are several methods to simulate images from molecules.

??? warning "Changes in v1.4.0"

    v1.4.0 introduced several breaking changes.

    1. Projection and back-projection are now performed in Fourier space. Results may
       differ from previous versions that performed projection in real space.
    2. The noise-to-signal ratio `nsr` was replaced by `noise_sd_relative`, which is
       relative to the [2D intensity of the templates](#template-2d-intensity)
       normalized by the pixel size. Therefore, same value can be used for different
       pixel size in the future. For microtubules, `noise_sd_relative = 30 × nsr × (pixel size in nm)` roughly gives the same
       noise as `nsr` of the previous versions.
    3. The CTF is now applied to each molecule with the defocus at its depth, instead
       of applying the same CTF to the whole images. The CTF correction also considers
       the defocus at each position of the tilt images.
    4. The B-factor was moved from the CTF parameters to the `bfactor` argument, and now
       increases with the order of the acquisition by default. Set `bfactor_increment=0`
       to use the same B-factor for all the tilt images, as in the previous versions. See
       [B-factor](#b-factor) for the details.
    5. `simulate_tomogram_from_tilt_series` now reads the tilt angles and the CTF
       parameters from the files saved by `simulate_tilt_series`. The arguments
       `tilt_range` and `ctf` were removed.

### 1. Simulate tomograms and save as image files

:material-arrow-right-thin-circle-outline: API: [`simulate_tomogram`][cylindra.widgets.subwidgets.Simulator.simulate_tomogram]

:material-arrow-right-thin-circle-outline: GUI: `Simulator widget > Simulate > Simulate tomogram`

This method is composed of following steps:

1. **Simulate tilt series**: Tilt series images are simulated by summing all the
   projections of [registered densities](#asign-density-to-molecules). After this step,
   you will get a "perfect" tilt series.
2. **Apply CTF** *(optional)*: Contrast transfer function (CTF) is applied to the
   projection of each molecule, if CTF parameters are specified. The `defocus` parameter
   is the defocus at the center of the tomogram, and the defocus of each molecule is
   determined by its depth in the tilted tomogram. If specified, the simulated CTF at
   the center of the tomogram will be plotted in the logger.
3. **Apply B-factor** *(optional)*: The projections are blurred by the
   [B-factor](#b-factor) of each tilt image, which is specified by `bfactor` and
   `bfactor_increment`.
4. **Add white Gaussian noise** *(optional)*: White Gaussian noise is added to the tilt
   series images. The [noise level](#noise-level) is specified by `noise_sd_relative`.
   You can specify multiple values for `noise_sd_relative`, as they use the same tilt
   series prepared in the previous steps.
5. **Simulate CTF correction** *(optional)*: In the daily cryo-ET analysis, CTF
   correction is usually performed on the tilt series images. You can simulate this step
   by setting the `correct` parameter. The phase is flipped with the defocus at each
   position of the tilt images, in the same way as
   [`open_tilt_series`][cylindra.widgets.main.CylindraMainWidget.open_tilt_series].
6. **Back-projection**: The tilt series images are back-projected to generate a
   tomogram by direct Fourier inversion (`acryo.projection.reconstruct_tomogram`),
   which is also used by
   [`open_tilt_series`][cylindra.widgets.main.CylindraMainWidget.open_tilt_series].
   The simulated tomogram has the same shape as the current tomogram and the molecules
   are at the same coordinates.
7. **Save as image files**: The simulated tomograms are saved as image files. The
   molecules used for simulation will also be saved as a [project](project_io.md).

#### B-factor

The B-factor $B$ is the decay of the signal at high resolution. The projections are
multiplied by $e^{-B k^2 / 4}$ in Fourier space, where $k$ is the spatial frequency.
Using the provided B-factor `bfactor` as $B_0$ and `bfactor_increment` as $\Delta B$, the
B-factor of each tilt image is given by

$$
B = B_0 + \Delta B r
$$

where $r$ is the order of the acquisition, from 0 (the first image) to 1 (the last
image). $\Delta B$ simulates the radiation damage, which is accumulated during the
acquisition of the tilt series.

The order is determined from the tilt angles in the JSON file of the
[tilt series](#3-simulate-tilt-series), in the same way as the
[analysis](lattice_params.md) of the tilt series. For example, the tilt angles of -6°,
-3°, 0°, 3° and 6° are the 3, 2, 0, 1 and 4-th images, and $r$ is 0.75, 0.5, 0, 0.25 and
1. Note that the signs of the tilt angles in the JSON file are opposite to those of
`tilt_range`.

#### Noise level

`noise_sd_relative` is the standard deviation of the noise relative to the
[2D intensity of the templates](#template-2d-intensity). All the tilt images have the
same noise level, but the signal decreases at higher tilt angles, resulting in a lower
S/N ratio.

#### Template 2D intensity

The template 2D intensity is the mean of the maximum values of the projections of a
template, over (almost) uniformly distributed projection directions, in-plane rotations
and subpixel shifts (`cylindra._projection.mean_projection_max`), per 1 Å/pixel. If
there are multiple components, the values of the templates are averaged with the number
of molecules as weights.

The standard deviation of the noise added to the tilt images of pixel size $p$ is

$$
\sigma = \mathrm{noise\_sd\_relative} \times I_{2D} \times
\left( \frac{1\ \mathrm{Å}}{p} \right)^2
$$

where $I_{2D}$ is the template 2D intensity. The same `noise_sd_relative` gives the same
electron dose at any pixel size. At 1 Å/pixel, `noise_sd_relative` is roughly the ratio
of the noise SD to the maximum of the projections of the template.

### 2. Simulate a tomogram and open it in the viewer

:material-arrow-right-thin-circle-outline: API: [`simulate_tomogram_and_open`][cylindra.widgets.subwidgets.Simulator.simulate_tomogram_and_open]

:material-arrow-right-thin-circle-outline: GUI: `Simulator widget > Simulate > Simulate tomogram and open`

This method is similar to the [previous one](#1-simulate-tomograms-and-save-as-image-files),
but the simulated tomogram is immediately opened in the viewer. Because only one
tomogram can be opened at a time, only one `noise_sd_relative` can be specified.

The simulated image is saved in the cache directory and opened by
[`open_image`][cylindra.widgets.main.CylindraMainWidget.open_image]. If
`as_tilt_series=True`, the tilt series is saved and opened by
[`open_tilt_series`][cylindra.widgets.main.CylindraMainWidget.open_tilt_series] instead.
In this case, `bfactor_increment` is also used to
[weight the tilt images](lattice_params.md) in the analysis.

!!! note

    The files in the cache directory are deleted when another image is opened or the
    application is closed, so they cannot be read again from a saved project. If you
    need the files, use [`simulate_tomogram`](#1-simulate-tomograms-and-save-as-image-files)
    or [`simulate_tilt_series`](#3-simulate-tilt-series).

### 3. Simulate tilt series

:material-arrow-right-thin-circle-outline: API: [`simulate_tilt_series`][cylindra.widgets.subwidgets.Simulator.simulate_tilt_series]

:material-arrow-right-thin-circle-outline: GUI: `Simulator widget > Simulate > Simulate tilt series`

This method is used to simulate tilt series images from the registered densities,
without back-projection. The simulated tilt series will be saved as an image stack
("image-{i}.mrc"), together with a JSON file of the tilt series ("image-{i}.json").
The JSON file can be directly opened by
[`open_tilt_series`][cylindra.widgets.main.CylindraMainWidget.open_tilt_series]
(with the default handedness `tomo_hand=-1`), so that you can simulate the analysis of
tilt series. If the CTF is simulated with `correct="none"`, the CTF parameters are
written to the JSON file and the CTF is corrected when the tilt series is opened. A
[`.cylindra-defaults.toml`](open_image.md#directory-specific-defaults) file is also
saved in the directory, so that the "Scan" button of the dialog fills in the parameters
determined by the simulation (pixel size, `tomo_hand = -1` and the height of the
simulated tomogram). The information of the simulation (the pixel size, the
[template 2D intensity](#template-2d-intensity) of each component, the noise level of
each tilt series, the CTF parameters, the B-factors and so on) is saved as `simulation-info.json`.

Because `open_tilt_series` expects the tilt series to be light-background, as in the
cryo-EM images, set `light_background=True` to invert the intensity of the tilt series
if you are going to open it as a tilt series.

This method can also be combined with
[the next reconstruction method](#4-simulate-tomogram-from-a-tilt-series)
to repetitively generate multiple tomograms with different noise levels. In this case,
keep `light_background=False` (default).

### 4. Simulate tomogram from a tilt series

:material-arrow-right-thin-circle-outline: API: [`simulate_tomogram_from_tilt_series`][cylindra.widgets.subwidgets.Simulator.simulate_tomogram_from_tilt_series]

:material-arrow-right-thin-circle-outline: GUI: `Simulator widget > Simulate > Simulate tomogram from tilt series`

This method back-projects the tilt series images saved by
[the previous method](#3-simulate-tilt-series) to generate a tomogram, after adding
noise. The tilt axis is always the y-axis.

The tilt angles and the CTF parameters are read from the JSON file of the same name as
the image ("image-{i}.json"), so they don't have to be specified again. Keep the JSON
file in the same directory as the image. If the CTF was simulated with `correct="none"`,
it is corrected by phase flipping after adding the noise, as in
[`open_tilt_series`][cylindra.widgets.main.CylindraMainWidget.open_tilt_series]. The CTF
and the [B-factor](#b-factor) are those specified when the tilt series was simulated.

To add noise, the [template 2D intensity](#template-2d-intensity) is needed. If
`template_2d_intensity` is not given, it is read from `simulation-info.json` saved by
`simulate_tilt_series` in the same directory as the tilt series. Because the template 2D
intensity is defined at 1 Å/pixel, the same value can be used for the binned tilt
series. It is not used if `noise_sd_relative` is zero.

The tomogram is saved in the cache directory and opened, as in the case of
[`simulate_tomogram_and_open`](#2-simulate-a-tomogram-and-open-it-in-the-viewer).

## Estimate the Noise Level of Real Data

:material-arrow-right-thin-circle-outline: API: [`estimate_noise_from_tilt_series`][cylindra.widgets.subwidgets.Simulator.estimate_noise_from_tilt_series]

:material-arrow-right-thin-circle-outline: GUI: `Simulator widget > Simulate > Estimate noise from tilt series`

This method estimates `noise_sd_relative`, `bfactor` and `bfactor_increment` using a
experimentally acquired tilt series, so that you can simulate images of similar quality
and frequency profile.

1. Open the raw (not CTF-corrected) tilt series with
   [`open_tilt_series`][cylindra.widgets.main.CylindraMainWidget.open_tilt_series],
   with the CTF parameters.
2. Prepare molecules that are aligned to the structures in the tomogram, for example by
   mapping monomers and running
   [`align_averaged`][cylindra.widgets.sta.SubtomogramAveraging.align_averaged].
3. [Assign the template images](#asign-density-to-molecules) to the molecules, in the
   same way as the simulation. Use the same templates as those used for the simulation,
   because the noise level is relative to the template.
4. Run this method. The results are shown in the logger.

The templates are projected to the raw tilt images at the positions of the molecules,
with the CTF at the defocus of each molecule. Using parameters $a_t$ and $\Delta B$,
each tilt image $I_t$ around the molecules is then described by the projection $P_t$ in
Fourier space as

$$
I_t(k) = a_t \, e^{-B_t k^2 / 4} \, \mathrm{CTF}_t(k) \, P_t(k) + (\mathrm{noise})
$$

within `resolution_range`.

The line is fitted to all the tilt images at once by the maximum likelihood, together
with the amplitudes $a_t$ and the standard deviation of the noise $\sigma_t$. The slope
of the line is `bfactor_increment` and the intercept is `bfactor`.

The intercept also includes the difference between the templates and the actual
structures. To measure `bfactor` without using the templates, use
`Analysis > B-factor > Measure B-factor by Thon rings`
([`measure_bfactor_by_thon_rings`][cylindra.widgets.main.CylindraMainWidget.measure_bfactor_by_thon_rings])
of the main window. It fits the decay of the contrast of the Thon rings in the tilt
image closest to 0°, and shows the B-factor and the contrast in the logger. The raw tilt
series and its CTF parameters are needed, but splines and molecules are not.

The logger also shows

- the noise level of each tilt with the average,
- the B-factor determined for each tilt image from the molecules, with the fitted line,
  and
- the average decay of the signal with the curve expected from the line.

To simulate images of similar quality, set the estimated `noise_sd_relative`, `bfactor`
and `bfactor_increment`.
