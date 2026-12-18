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

!!! warning "Change in v1.4.0"
    1. Projection and back-projection are now performed in Fourier space. Results may
       differ from previous versions that performed projection in real space.
    2. The noise-to-signal ratio `nsr` was replaced by `noise_sd_relative`, which is
       relative to the [2D intensity of the templates](#template-2d-intensity)
       normalized by the pixel size. Therefore, same value can be used for different
       pixel size in the future. For microtubules, `noise_sd_relative = 30 × nsr × (pixel size in nm)` roughly gives the same noise as `nsr` of the previous
       versions.

### 1. Simulate tomograms and save as image files

:material-arrow-right-thin-circle-outline: API: [`simulate_tomogram`][cylindra.widgets.subwidgets.Simulator.simulate_tomogram]

:material-arrow-right-thin-circle-outline: GUI: `Simulator widget > Simulate > Simulate tomogram`

This method is composed of following steps:

1. **Simulate tilt series**: Tilt series images are simulated by summing all the
   projections of [registered densities](#asign-density-to-molecules). After this step,
   you will get a "perfect" tilt series.
2. **Apply CTF** *(optional)*: Contrast transfer function (CTF) is applied to the tilt
   series images, if CTF parameters are specified. If specified, the simulated CTF will
   be plotted in the logger.
3. **Add white Gaussian noise** *(optional)*: White Gaussian noise is added to the tilt
   series images. The standard deviation of the noise is `noise_sd_relative` times the
   [2D intensity of the templates](#template-2d-intensity). You can specify multiple
   values, as they use the same tilt series prepared in the previous steps.
4. **Simulate CTF correction** *(optional)*: In the daily cryo-ET analysis, CTF
   correction is usually performed on the tilt series images. You can simulate this step
   by setting the `correct` parameter.
5. **Back-projection**: The tilt series images are back-projected to generate a
   tomogram by direct Fourier inversion (`acryo.projection.reconstruct_tomogram`),
   which is also used by
   [`open_tilt_series`][cylindra.widgets.main.CylindraMainWidget.open_tilt_series].
   The simulated tomogram has the same shape as the current tomogram and the molecules
   are at the same coordinates.
6. **Save as image files**: The simulated tomograms are saved as image files. The
   molecules used for simulation will also be saved as a [project](project_io.md).

#### Template 2D intensity

The template 2D intensity is the mean of the maximum values of the projections of a
template, over (almost) uniformly distributed projection directions, in-plane rotations
and subpixel shifts (`cylindra._projection.mean_projection_max`), per 1 Å/pixel. If there are multiple components, the values of the
templates are averaged with the number of molecules as weights.

The standard deviation of the noise added to the tilt series of pixel size $p$ is

$$
\sigma = \mathrm{noise\_sd\_relative} \times I_{2D} \times
\left( \frac{1\ \mathrm{Å}}{p} \right)^2
$$

where $I_{2D}$ is the template 2D intensity. Because a projection is the sum of the
voxel values along the beam, the signal per pixel is proportional to $1/p$, while the
same electron dose gives the noise per pixel proportional to $1/p^2$ in this unit.
Therefore, the same `noise_sd_relative` gives the same electron dose at any pixel size.
At 1 Å/pixel, `noise_sd_relative` is roughly the ratio of the noise SD to the maximum of
the projections of the template. The template 2D intensity is computed at a fixed pixel
size, because the maximum values of the projections are lowered by a coarse pixel size.

### 2. Simulate a tomogram and open it in the viewer

:material-arrow-right-thin-circle-outline: API: [`simulate_tomogram_and_open`][cylindra.widgets.subwidgets.Simulator.simulate_tomogram_and_open]

:material-arrow-right-thin-circle-outline: GUI: `Simulator widget > Simulate > Simulate tomogram and open`

This method is similar to the [previous one](#1-simulate-tomograms-and-save-as-image-files),
but the simulated tomogram is immediately opened in the viewer. Because only one
tomogram can be opened at a time, only one `noise_sd_relative` can be specified.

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
each tilt series, the CTF parameters and so on) is saved as `simulation-info.json`.

Because `open_tilt_series` expects the tilt series to be light-background, as in the
cryo-EM images, set `light_background=True` to invert the intensity of the tilt series
if you are going to open it as a tilt series.

This method can also be combined with
[the next reconstruction method](#4-simulate-tomogram-from-a-tilt-series)
to repetitively generate multiple tomograms with different settings. In this case, keep
`light_background=False` (default).

### 4. Simulate tomogram from a tilt series

:material-arrow-right-thin-circle-outline: API: [`simulate_tomogram_from_tilt_series`][cylindra.widgets.subwidgets.Simulator.simulate_tomogram_from_tilt_series]

:material-arrow-right-thin-circle-outline: GUI: `Simulator widget > Simulate > Simulate tomogram from tilt series`

This method simply back-projects the tilt series images to generate a tomogram. The tilt
axis is always the y-axis. If the tilt series is generated by
[the previous method](#3-simulate-tilt-series), you can directly pass the file to this
method. If you want to use the tilt series generated outside `cylindra`, it must be
correctly aligned.

To add noise, the [template 2D intensity](#template-2d-intensity) is needed. If
`template_2d_intensity` is not given, it is read from `simulation-info.json` saved by
`simulate_tilt_series` in the same directory as the tilt series. For the tilt series
generated in other ways, give `template_2d_intensity` explicitly. Because the template
2D intensity is defined at 1 Å/pixel, the same value can be used for the binned tilt
series. It is not used if `noise_sd_relative` is zero.
