# Measure Lattice Parameters

In this section, we will see how to measure the lattice parameters and store the results
in the `Spline` object.

## Estimate the Radius

### The global radius

:material-arrow-right-thin-circle-outline: API: [`measure_radius`][cylindra.widgets.main.CylindraMainWidget.measure_radius]

:material-arrow-right-thin-circle-outline: GUI: `Analysis > Radius > Measure radius`

To run many of the lattice analyses, you have to know the size of the cylinders.
This is the simplest method to estimate the radius using the radial profile of sampled
sub-volumes along the spline. This method should only be used if the radius is almost
constant along the cylindric structure.

![Measure radius](images/measure_radius.png){ loading=lazy, width=400px }

??? info "List of parameters"

    1. The registered splines should be shown in the top "splines" row.
    2. Available bin sizes are shown in the "bin size" combo box. Since peak detection
       is performed by calculating the centroid, scaling down does not affect a lot.
       usually ~0.5 nm/pixel is enough.
    3. "min radius" is the minimum radius to be considered as a valid peak.

After this estimation, the radius is stored as a global property of the spline. It is
available in the `spline` properties.

```python
spl = ui.splines[0]  # the first Spline object
print(spl.props.get_glob("radius"))  # print the global radius of the spline
print(spl.radius)  # a shorthand for spl.props.get_glob("radius")
```

??? info "If the estimated value is not appropriate"

    - If you forgot to invert the image, this step will be the first step that the
      result goes wrong. Make sure the image is inverted.
    - This method uses the radial profile of the raw intensity values. If the cylinder
      structure is coated with dense components inside and/or outside of the cylinder,
      the result will be affected. If there's any a priori knowledge about the radius,
      you can set it manually with [`set_radius` method](#set-global-radius-manually).

!!! note

    If the cylinder structure is supposed to change, you may want to
    [measure local radius](#the-local-radius).

### Set global radius manually

:material-arrow-right-thin-circle-outline: API: [`set_radius`][cylindra.widgets.main.CylindraMainWidget.set_radius]

:material-arrow-right-thin-circle-outline: GUI: `Analysis > Radius > Set radius`

If you already know the radius, or the rule to calculate the radius, you can set it
manually. If the latter, you'll use the [expression system](molecules/expressions.md).

![Set radius](images/set_radius.png){ loading=lazy, width=400px }

??? info "List of parameters"

    1. The registered splines should be shown in the top "splines" row.
    2. "radius" is the radius in nm. If a scalar is given, radii of all the selected
       splines will be updated with the same value. If an expression is given, radius
       values will be calculated by evaluating the expression using the global
       properties of the spline.

??? example "set radius using an expression"

    Calculate the radius based on the number of protofilaments.

    ```python
    ui.set_radius(splines=[0, 1], radius="col('npf') * 0.78")
    ```

    The [replace](https://docs.pola.rs/py-polars/html/reference/expressions/api/polars.Expr.replace.html)
    method is useful to map the number of protofilaments to the radius value.

    ```python
    ui.set_radius(splines=[0, 1], radius="col('npf').replace({13: 10.0, 14: 11.0})")
    ```

### The local radius

:material-arrow-right-thin-circle-outline: API: [`measure_local_radius`][cylindra.widgets.main.CylindraMainWidget.measure_local_radius]

:material-arrow-right-thin-circle-outline: GUI: `Analysis > Radius > Measure local radius`

In some cases, the radius is not constant. This method will measure the radius of each
sub-volume along the spline and store it as a local property of the spline.

![Measure local radius](images/measure_local_radius.png){ loading=lazy, width=400px }

??? info "List of parameters"

    1. The registered splines should be shown in the top "splines" row.
    2. "interval" is the sampling interval in nm. If you already analyzed some local
       parameters, the spline should be tagged with the anchors. In this case, you can
       directly use the anchors instead of manually setting this value.
    3. "depth" is the size of sub-volumes in nm parallel to the spline.
    4. Available bin sizes are shown in the "bin size" combo box. Since peak detection
       is performed by calculating the centroid, scaling down does not affect a lot.
       usually ~0.5 nm/pixel is enough.
    5. "min radius" is the minimum radius to be considered as a valid peak.
    6. If you want to update the global property of "radius" by the mean of local
       radius, check the "Also update the global radius" checkbox.

## Infer Polarity

:material-arrow-right-thin-circle-outline: API: [`infer_polarity`][cylindra.widgets.main.CylindraMainWidget.infer_polarity]

:material-arrow-right-thin-circle-outline: GUI: `Splines > Orientation > Infer polarity`

Many biological filamentous structures have polarity. This feature usually needs to be
determined by subtomogram averaging, but in some cases we can undoubtedly distinguish
the polarity by seeing the chirality of the molecules.

In `cylindra`, an automatic polarity inference method is available. This method works
very well for microtubules, using the fact that clockwise appearance of tubulin
molecules corresponds to the minus-to-plus direction. Theoretically, it should also
work for other helical structures.

The protofilament number is needed to infer the polarity. If the global properties are
already measured, the protofilament number of the spline is used. Otherwise, it is
estimated from the same image, which is less reliable.

If the tomogram is opened from a tilt series, the tilt images can be weighted (see
[Weighting tilt images](#weighting-tilt-images)).

!!! note

    If the polarity is not inferred correctly, you can set it manually using the
    [`set_spline_props` method][cylindra.widgets.main.CylindraMainWidget.set_spline_props].

!!! tip

    In situ tomograms or misaligned tomograms may cause the inference to fail. In this
    case, you can try to increase "depth" and/or decrease "sample every" parameter.

## Running CFT

CFT (cylindric Fourier Transformation) is a method introduced in our work to measure
the local and global lattice parameters of microtubules. It composed of following steps:

1. Coordinate transformation from the Cartesian coordinate $(z, y, x)$ to the
   cylindrical coordinate $(r, y', \theta)$.
2. 3D Discrete Fourier Transformation around the peak locations with up-sampling. The
   expected peak locations are defined in the spline configurations.
3. Project the 3D cylindric power spectrum to $(y', \theta)$. The peak frequencies are
   used to calculate the lattice parameters.

Note that the $y'$ coordinate is parallel to the spline in the Cartesian coordinate.
If the tilt axis of your tomogram is $y$, you should have drawn splines almost parallel
to the $y$ axis. Therefore, you can assume $y \approx y'$.

??? info "Why not FFT?"
    The FFT (Fast Fourier Transformation) is a widely used algorithm to calculate the
    Fourier Transformation very efficiently. However, FFT is not suitable for
    up-sampling because it results in a very large output image (10&times; up-sampling
    in two axes results in a 100&times; larger image). In this case, discrete Fourier
    transformation is must faster and more memory efficient.

After the radius is estimated, you can run CFT to measure the lattice parameters.

### local-CFT

:material-arrow-right-thin-circle-outline: API: [`local_cft_analysis`][cylindra.widgets.main.CylindraMainWidget.local_cft_analysis]

:material-arrow-right-thin-circle-outline: GUI: `Analysis > Local CFT analysis`

Local-CFT is a CFT analysis performed by building local cylindric coordinate systems
along the spline. The local coordinate system is "straight"; the $y'$ axis is not
curved when it's viewed in the Cartesian coordinate system.

![Local CFT](images/local_cft_analysis.png){ loading=lazy, width=400px }

??? info "List of parameters"

    1. The registered splines should be shown in the top "splines" row.
    2. "interval" is the sampling interval in nm. You can use existing spline anchors
       if you already have ones, such as after running "Measure local radius".
    3. "depth" is the size of sub-volumes in nm parallel to the spline ($y'$ axis).
    4. Available bin sizes are shown in the "bin size" combo box. Since power spectra
       will be up-sampled, ~0.5 nm/pixel is usually enough.
    5. If you want to build local cylindric coordinate systems using the global radius,
       the "radius" parameter should be "global". Change to "local" if you'll use the
       local radius.
    6. If you want to update all the global properties, check the "Also update the
       global properties" checkbox.
    7. "monomer diameter prior" is the expected diameter of monomers in nm. It is used
       as a prior of the number of protofilaments.
    8. Set "radial_templates" to "global" for precise and noise-robust peak detection.
    9. Check "Correct the mirror image by the missing wedge" to
       [correct the mirror image](#correcting-the-mirror-image).

??? info "Use of radial template"

    By default, the power spectrum of a local CFT is the sum of the power of the
    Fourier coefficients at each radius, $\sum_r |c(r)|^2$. Because the signal of a
    lattice peak has a consistent phase along the radius, the coefficients can instead
    be summed coherently with the expected radial profile $w(r)$ of the peak before
    taking the power, $|\sum_r w^*(r) c(r)|^2$.

    Profile $w(r)$ can be calculated from the global CFT. Since the filter is made from
    the same spline, this method may not be optimal for very heterogeneous structures.

??? example "Use your own radial templates"

    From the Python API, a `RadialTemplates` object can be passed instead of
    `"global"`, for example to use templates averaged over many splines or made from
    another tomogram. The radii of templates are offsets from the spline radius, so a
    template is placed at the radius of each anchor, and templates of 13- and
    14-protofilament microtubules can be compared at the same position of the wall.

    ```python
    from cylindra.components import RadialTemplates

    tomo = ui.tomogram
    prof = tomo.global_radial_ft_profiles(i=0)  # radial profiles of the h and v peaks
    tmpl = RadialTemplates.from_profiles(prof)
    tomo.local_cft_params(i=1, radial_templates=tmpl)
    ```

    Templates depend on the direction of the spline. If the target spline has the
    opposite direction, use `tmpl.invert()`. Radii not covered by the templates are
    ignored, so the templates should cover the whole radial range of the analysis.

!!! important

    Double-check that the tomogram is dark-background and the spline configuration is
    correct! The contours of cylindrical coordinate system will be shown in the 2D
    projection images. If the contours look a few pixels off in the XZ projection, the
    results may not be accurate.

After local-CFT, the spline local properties are updated. You can access them as a
`DataFrame` by:

```python
ui.splines[0].props.loc
```

``` title="Output:"
shape: (3, 8)
┌────────────┬─────────────┬──────────┬───┬─────┬───────┐
│ rise_angle ┆ rise_length ┆ pitch    ┆ … ┆ npf ┆ start │
│ ---        ┆ ---         ┆ ---      ┆   ┆ --- ┆ ---   │
│ f32        ┆ f32         ┆ f32      ┆   ┆ u8  ┆ i8    │
╞════════════╪═════════════╪══════════╪═══╪═════╪═══════╡
│ 9.999075   ┆ 0.944843    ┆ 4.099899 ┆ … ┆ 13  ┆ 3     │
│ 10.028508  ┆ 0.947809    ┆ 4.099899 ┆   ┆ 13  ┆ 3     │
│ 10.003416  ┆ 0.945541    ┆ 4.095563 ┆   ┆ 13  ┆ 3     │
└────────────┴─────────────┴──────────┴───┴─────┴───────┘
```

... or as a series:

```python
ui.splines[0].props.get_loc("rise_angle")
```

``` title="Output:"
shape: (3,)
Series: 'rise_angle' [f32]
[
	9.999075
	10.028508
	10.003416
]
```

### global-CFT

:material-arrow-right-thin-circle-outline: API: [`global_cft_analysis`][cylindra.widgets.main.CylindraMainWidget.global_cft_analysis]

:material-arrow-right-thin-circle-outline: GUI: `Analysis > Global CFT analysis`

Unlike local-CFT, global-CFT builds a distorted cylindric coordinate system; The $y'$
axis is exactly the spline. This coordinate mapping will straighten the lattice, which
makes it possible to measure the average lattice parameters.

![Global CFT](images/global_cft_analysis.png){ loading=lazy, width=400px }

??? info "List of parameters"

    1. The registered splines should be shown in the top "splines" row.
    2. Available bin sizes are shown in the "bin size" combo box. Global-CFT uses a
       a very long region, you can use larger bin sizes.
    3. :sparkles: *New in 1.3.1*: Monomer diameter prior (nm) is useful for computing
       the expected protofilament number using the radius. Due to the missing wedge,
       `npf - 2` and `npf + 2` usually have equally strong signals in the power spectrum,
       but the monomer diameter prior can help to resolve this ambiguity.
    4. Check "Correct the mirror image by the missing wedge" to
       [correct the mirror image](#correcting-the-mirror-image).

This method will update the global properties of the spline. You can access them
similarly.

```python
ui.splines[0].props.glob
```

``` title="Output:"
┌───────────┬─────────────┬────────────┬───┬──────────┬─────┬───────┐
│ radius    ┆ orientation ┆ rise_angle ┆ … ┆ twist    ┆ npf ┆ start │
│ ---       ┆ ---         ┆ ---        ┆   ┆ ---      ┆ --- ┆ ---   │
│ f32       ┆ str         ┆ f32        ┆   ┆ f32      ┆ u8  ┆ i8    │
╞═══════════╪═════════════╪════════════╪═══╪══════════╪═════╪═══════╡
│ 11.086255 ┆ MinusToPlus ┆ 10.027519  ┆ … ┆ 0.036526 ┆ 13  ┆ 3     │
└───────────┴─────────────┴────────────┴───┴──────────┴─────┴───────┘
```

... or as a scalar:

```python
ui.splines[0].props.get_glob("rise_angle")
```

``` title="Output:"
10.027519226074219
```

## Properties of the splines

After running CFT, splines will have the following properties:

1. `"rise_angle"`
2. `"rise_length"`
3. `"pitch"`
4. `"spacing"`
5. `"skew_angle"`
6. `"twist"`
7. `"radius"`
8. `"npf"`
9. `"start"`
10. `"orientation"` (global only)

![Definition of lattice parameters](images/lattice_params.png){ loading=lazy, width=320px }

??? note "Phase of peaks"

    :sparkles: *New in v1.4.0*
    Global-CFT also measures the phases of the two peaks. They represent the position of
    the lattice, and are used by
    [`map_monomers`](molecules/spline_to_molecules.md#molecules-on-the-cylinder-surface) to
    place molecules at the center of the density.

## Sweep along the splines

After running local-CFT, you'll find the GUI being updated.

In the "Spline Control" panel, you can check the fitting results by seeing the
projections of each sub-volume along the spline.

![SplineControl](images/spline_control.png){ loading=lazy, width=400px }

Local lattice parameters are plotted in the "Local Properties" panel. You can
interactively see the profiles in the figures.

![LocalProperties](images/local_props_gui.png){ loading=lazy, width=400px }

## Run this workflow easily

The "fit &rarr; refine &rarr; measure radius &rarr; CFT" workflow can be quickly run
from the toolbar, or ++f2++ key.

![Runner](images/run_workflow_dialog.png){ loading=lazy, width=400px }

??? info "Manually set parameters"

    :material-arrow-right-thin-circle-outline: API: [`set_spline_props`][cylindra.widgets.main.CylindraMainWidget.set_spline_props]

    :material-arrow-right-thin-circle-outline: GUI: `Splines > Set spline properties`

    This method is useful when you want to set the protofilament number, start number
    and/or orientation of the splines manually, especially when the automatic inference
    fails but you are sure about the values.

### Weighting tilt images

:sparkles: *New in 1.4.0*

If the tomogram is [opened from a tilt series][cylindra.widgets.main.CylindraMainWidget.open_tilt_series],
the tilt images can be weighted before the reconstruction by the `bfactor_increment`
argument. It is a property of the tilt series, so that it is saved in the project and
used in all the analyses. It can be updated later from the `Analysis > B-factor` menu:

- `Analysis > B-factor > Measure B-factor increment`
  ([`measure_bfactor_increment`](#measuring-the-b-factor-increment)) measures the value
  from the tilt images and updates the tilt series.
- `Analysis > B-factor > Set B-factor increment`
  ([`set_bfactor_increment`][cylindra.widgets.main.CylindraMainWidget.set_bfactor_increment])
  sets the value manually.

Existing results, such as splines and their properties, are not updated. Run the analyses
again if needed.

Because of the radiation damage, the signal at high resolution is weaker in the tilt
images taken later, while the noise is not. With `bfactor_increment` as $\Delta B$,
the preprocessed tilt images are multiplied by the expected decay of the signal in
Fourier space, so that the images with little signal do not add noise to the
reconstruction:

$$
w = e^{-\Delta B r k^2 / 4}
$$

where $k$ is the spatial frequency and $r$ is the order of the acquisition, from 0 (the
first image) to 1 (the last image). This is the same model as the
[B-factor of the simulator](simulate.md#b-factor).

The weights are applied to all the images and the subtomograms reconstructed from the
tilt series:

- Spline fitting, refinement and the measurement of the radius.
- CFT-based methods, including the polarity inference.
- Subtomogram averaging and alignment. As the high-frequency components of the
  subtomograms get weaker, the averages are divided by the root mean square of $w$ at
  each frequency. This does not change the FSC.

!!! warning

    - Do not use this option if the tilt images are already dose-weighted (such as by
      `mtffilter` of IMOD). The images would be weighted twice.
    - If the spline is almost perpendicular to the tilt axis, the signal of the
      protofilament number is mainly in the images at high tilt angles, which are
      weighted less. Check if the protofilament number is correct.

### Measuring the B-factor increment

:sparkles: *New in 1.4.0*

:material-arrow-right-thin-circle-outline: API: [`measure_bfactor_increment`][cylindra.widgets.main.CylindraMainWidget.measure_bfactor_increment]

:material-arrow-right-thin-circle-outline: GUI: `Analysis > B-factor > Measure B-factor increment`

This method measures $\Delta B$ from the raw tilt images using splines. Molecules and
template images are not needed.

Each tilt image is straightened along the projected spline, and the power of the layer
line of the pitch (~4 nm for microtubules) is measured. The power in the
tilt image of the order $r$ is:

$$
P_r(k) = \mathrm{CTF}_r(k)^2 I(k) e^{-\Delta B r k^2 / 2}
$$

The profile of the layer line $I(k)$ is unknown but the same in all the tilt images, so
that $I(k)$ and $\Delta B$ are determined together. All the splines are used to determine
a single $\Delta B$.

1. Open the raw (not CTF-corrected, not dose-weighted) tilt series with
   [`open_tilt_series`][cylindra.widgets.main.CylindraMainWidget.open_tilt_series], with
   the CTF parameters.
2. Fit splines, and measure the radius and the pitch in advance. The pitch is measured by
   [global-CFT](#global-cft).
3. Run this method. $\Delta B$ and the power of the layer line in each tilt image are shown
   in the logger, and the tilt images are [weighted](#weighting-tilt-images) using the
   measured $\Delta B$.
4. If you want to check the result before updating the tilt series, uncheck "Update the
   tilt series now" (`update_now=False`) and give the result to
   [`set_bfactor_increment`][cylindra.widgets.main.CylindraMainWidget.set_bfactor_increment].

The simulator has a similar method, [`estimate_noise_from_tilt_series`][cylindra.widgets.subwidgets.Simulator.estimate_noise_from_tilt_series].
It compares the tilt images with the template images projected to the positions of the
molecules, using a wide range of the resolution. The results of these two methods may
differ, because

- the actual decay of the signal is not exactly the same as that of a B-factor, so the
  result depends on the resolution.
- the power of the layer line is not affected by the shift of the tilt images, while the
  comparison with the templates is.

Use `measure_bfactor_increment` for the analysis of the lattice parameters, and
`estimate_noise_from_tilt_series` for the simulation.

### Correcting the mirror image

:sparkles: *New in 1.4.0*

If a spline is almost perpendicular to the tilt axis, the cross section of the cylinder
is strongly elongated in the z direction by the missing wedge. The protofilaments on the
upper side are extended to the lower side, and vice versa, so the mirror image of the
cylinder is mixed into the tomogram. The twist of the mirror image is opposite.
Therefore, the measured twist has an error, which changes periodically with the
rotation of the protofilaments around the cylinder axis. The error is zero if the
cylinder is not twisted, and is small if the region is long enough to separate the two
peaks of the opposite twists, such as global-CFT of a long spline.

For each possible number of protofilaments $n$, let $c(r, y)$ be the coefficient of the
angular frequency $n$ of the cylinder at each radius and longitudinal position. The
observed coefficient is:

$$
c_{obs} = c + \epsilon c^*
$$

where $\epsilon$ is the contamination of the mirror image. If the tomogram is
[opened from a tilt series][cylindra.widgets.main.CylindraMainWidget.open_tilt_series],
it can be corrected by the `correct_mirror_image` argument of `local_cft_analysis` and
`global_cft_analysis`:

$$
c = \frac{c_{obs} - \epsilon c_{obs}^*}{1 - |\epsilon|^2}
$$

$\epsilon$ is calculated for each position of the spline. A single straight protofilament
in the direction of the spline is projected to the tilt images and reconstructed in the
same way as the tomogram. The blurred image of the protofilament is placed on the circle
of the spline radius to calculate $\epsilon$ of all the protofilament numbers in the
range of the spline config. Therefore, the protofilament number does not have to be
determined before the correction.

!!! warning

    - The radius of the spline must be measured beforehand.
    - The signal in the tilt images is supposed to decay by the `bfactor_increment`
      of the tilt series. [Measure it](#measuring-the-b-factor-increment) in advance if
      possible. Otherwise, $\epsilon$ may be wrong, especially if the spline is close to
      90° from the tilt axis.
    - If the spline is close to 90° from the tilt axis, $\epsilon$ is very sensitive to
      the direction of the spline. It is limited to 0.5, so the mirror image is not
      fully corrected. Fit the spline precisely before the analysis.
