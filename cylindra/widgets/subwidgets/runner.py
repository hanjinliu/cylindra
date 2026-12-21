from typing import Annotated, Sequence

import numpy as np
from magicclass import (
    do_not_record,
    field,
    magicclass,
    set_design,
    vfield,
)
from magicclass.types import Optional
from magicclass.utils import thread_worker

from cylindra.const import nm
from cylindra.widgets._widget_ext import CheckBoxes
from cylindra.widgets.subwidgets._child_widget import ChildWidget


@magicclass(widget_type="groupbox", name="Fitting parameters", record=False)
class runner_params1(ChildWidget):
    """Parameters used in spline fitting.

    Attributes
    ----------
    edge_sigma : nm
        Sharpness of dense-mode mask at the edges. Useful if cylindric structures are
        densely packed. Initial spline position must be 'almost' fitted in dense-mode.
    max_shift : nm
        Maximum shift in nm of manually selected spline to the true center.
    """

    edge_sigma = vfield(Optional[float], label="Edge σ (nm)").with_options(
        value=2.0,
        options={"step": 0.1, "min": 0.0, "max": 50.0},
        text="Don't use dense mode",
    )
    max_shift = vfield(5.0, label="Max shift (nm)").with_options(max=50.0, step=0.5)


@magicclass(widget_type="groupbox", name="Local-CFT parameters", record=False)
class runner_params2(ChildWidget):
    """Parameters used in calculation of local properties.

    Attributes
    ----------
    interval : nm
        Interval of sampling points of cylinder fragments.
    depth: nm
        Longitudinal length of local discrete Fourier transformation used
        for structural analysis.
    """

    interval = vfield(50.0, label="Interval (nm)").with_options(min=1.0, max=200.0)
    depth = vfield(50.0, label="FT window size (nm)").with_options(min=1.0, max=200.0)


@magicclass(
    record=False,
    properties={"margins": (0, 0, 0, 0)},
    labels=False,
    layout="horizontal",
)
class runner_params3(ChildWidget):
    """Parameters used for inferring spline polarity.

    Attributes
    ----------
    infer_every : nm
        Sample every this length along the spline to get polar images for polarity
        inference.
    """

    infer_polarity = vfield(True).with_options(text="Infer polarity every ")
    infer_every = field(9999.0).with_options(min=1.0, max=9999.0, step=1.0)  # fmt: skip
    label_0 = vfield(" nm", widget_type="Label")

    @infer_polarity.connect
    def _toggle_infer_polarity_params(self, val: bool):
        self.infer_every.enabled = val


@magicclass(name="_Run cylindrical fitting", record=False)
class Runner(ChildWidget):
    """
    Attributes
    ----------
    splines : list of int
        Splines that will be analyzed
    bin_size : int
        Set to >1 to use binned image for fitting.
    n_refine : int
        Iteration number of spline refinement.
    monomer_diameter_prior : nm, optional
        Prior for the monomer diameter. If given, it will be used to compute the
        expected PF number and apply a Gaussian prior to the power spectrum of local-CFT
        and global-CFT. 5.35 nm is useful for typical microtubules.
    local_props : bool
        Check if calculate local properties.
    global_props : bool
        Check if calculate global properties.
    infer_polarity : bool
        Check if infer spline polarity after run.
    infer_every : nm
        Sample every this length along the spline to get polar images for polarity
        inference.
    map_monomers : bool
        Map monomers on the cylinder surface using the measured lattice parameters.
    bfactor_increment : float
        Increment of the B-factor used in the CFT.
    correct_mirror_image : bool
        Correct the mirror image by the missing wedge. This option is important for
        accurate measurement of twist parameters when the filaments are almost
        perpendicular to the tilt axis.
    """

    def _get_splines(self, _=None) -> list[tuple[str, int]]:
        """Get list of spline objects for categorical widgets."""
        try:
            tomo = self._get_main().tomogram
        except Exception:
            return []
        if tomo is None:
            return []
        return [(f"({i}) {spl}", i) for i, spl in enumerate(tomo.splines)]

    def _get_available_binsize(self, _=None) -> list[int]:
        try:
            main = self._get_main()
        except Exception:
            return [1]
        return main._get_available_binsize()

    splines = vfield(widget_type=CheckBoxes).with_choices(_get_splines)
    bin_size = vfield(int).with_choices(choices=_get_available_binsize)

    fit = vfield(True, label="Fit splines")
    params1 = runner_params1
    n_refine = vfield(1, label="Refinement iteration").with_options(max=10)
    monomer_diameter_prior = vfield(
        Optional[float], label="Monomer diameter prior (nm)"
    ).with_options(text="No prior", options={"value": 5.35, "step": 0.01, "min": 0.1})
    bfactor_increment = vfield(0.0, label="B-factor increment (nm^2)").with_options(
        min=0.0, max=1000.0, step=1.0
    )
    correct_mirror_image = vfield(False).with_options(
        text="Correct the mirror image by the missing wedge"
    )
    local_props = vfield(True, label="Calculate local properties")
    params2 = runner_params2
    global_props = vfield(True, label="Calculate global properties")
    infer_polarity_params = runner_params3
    map_monomers = vfield(False, label="Map monomers")

    @fit.connect
    def _toggle_fit_params(self, val: bool):
        self.params1.enabled = val

    @local_props.connect
    def _toggle_localprops_params(self, val: bool):
        self.params2.enabled = val

    def _get_max_shift(self, w=None):
        if self.fit:
            return self.params1.max_shift
        else:
            return -1.0

    def __post_init__(self):
        self._binsize_auto_adjusted = False

    def _auto_adjust_binsize(self):
        if self._binsize_auto_adjusted:
            return
        main = self._get_main()
        tomo = main.tomogram
        ideal_pixel_size = 0.6  # nm
        bin_sizes = [b for _, b in main._get_available_binsize()]
        pixel_sizes = np.array([tomo.scale * b for b in bin_sizes])
        self.bin_size = bin_sizes[np.argmin(np.abs(pixel_sizes - ideal_pixel_size))]
        self._binsize_auto_adjusted = True

    @set_design(text="Fit and Measure")
    @do_not_record(recursive=False)
    @thread_worker.with_progress(
        desc="Running fit/measure workflow",
        total="max_shift>0 + n_refine + local_props + global_props + infer_polarity + map_monomers",
    )
    def run(
        self,
        splines: Annotated[Sequence[int], {"bind": splines, "widget_type": "EmptyWidget"}] = (),
        bin_size: Annotated[int, {"bind": bin_size}] = 1,
        max_shift: Annotated[nm, {"bind": _get_max_shift}] = 5.0,
        edge_sigma: Annotated[nm, {"bind": params1.edge_sigma}] = 2.0,
        n_refine: Annotated[int, {"bind": n_refine}] = 1,
        monomer_diameter_prior: Annotated[nm, {"bind": monomer_diameter_prior}] = 5.35,
        local_props: Annotated[bool, {"bind": local_props}] = True,
        interval: Annotated[nm, {"bind": params2.interval}] = 50.0,
        depth: Annotated[nm, {"bind": params2.depth}] = 50.0,
        global_props: Annotated[bool, {"bind": global_props}] = True,
        infer_polarity: Annotated[bool, {"bind": infer_polarity_params.infer_polarity}] = True,
        infer_every: Annotated[nm, {"bind": infer_polarity_params.infer_every}] = 9999.0,
        map_monomers: Annotated[bool, {"bind": map_monomers}] = False,
        bfactor_increment: Annotated[nm, {"bind": bfactor_increment}] = 0.0,
        correct_mirror_image: Annotated[bool, {"bind": correct_mirror_image}] = False,
    ):  # fmt: skip
        """Run workflow."""
        main = self._get_main()
        if main._reserved_layers.work.data.size > 0:
            raise ValueError("The last spline is not registered yet.")
        if len(main.tomogram.splines) == 0:
            raise ValueError("No spline is added to the viewer canvas.")
        elif len(splines) == 0:
            splines = list(range(len(main.tomogram.splines)))
        yield thread_worker.callback(main._runner.close)

        if max_shift > 0.0:
            yield from main.fit_splines.arun(
                splines=splines,
                bin_size=bin_size,
                edge_sigma=edge_sigma,
                max_shift=max_shift,
            )
            yield
        for _ in range(n_refine):
            yield from main.refine_splines.arun(
                splines=splines,
                max_interval=max(interval, 30),
                bin_size=bin_size,
            )
            yield
        yield from main.measure_radius.arun(splines=splines, bin_size=bin_size)
        yield
        if local_props:
            yield from main.local_cft_analysis.arun(
                splines=splines,
                interval=interval,
                depth=depth,
                bin_size=bin_size,
                monomer_diameter_prior=monomer_diameter_prior,
                bfactor_increment=bfactor_increment,
                correct_mirror_image=correct_mirror_image,
            )
            yield
        if global_props:
            yield from main.global_cft_analysis.arun(
                splines=splines,
                bin_size=bin_size,
                monomer_diameter_prior=monomer_diameter_prior,
                bfactor_increment=bfactor_increment,
                correct_mirror_image=correct_mirror_image,
            )
            yield
        if infer_polarity:
            yield from main.infer_polarity.arun(
                splines=splines,
                bin_size=bin_size,
                sample_every=infer_every,
                bfactor_increment=bfactor_increment,
            )
            yield
        if map_monomers:
            yield from main.map_monomers.arun(splines, orientation="MinusToPlus")
            yield
