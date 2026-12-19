import json
import weakref
from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, Any, Callable, Iterator, NamedTuple

import impy as ip
import numpy as np
import polars as pl
from acryo import pipe
from acryo.ctf import CTFModel
from magicclass import (
    abstractapi,
    confirm,
    do_not_record,
    field,
    impl_preview,
    magicclass,
    magicmenu,
    magictoolbar,
    set_design,
    set_preprocessor,
    setup_function_gui,
    vfield,
)
from magicclass.ext.dask import dask_thread_worker
from magicclass.logging import getLogger
from magicclass.types import ExprStr, Optional, Path
from magicclass.undo import undo_callback
from magicclass.utils import thread_worker
from magicgui.types import Separator
from magicgui.widgets import FunctionGui, Label, RangeSlider
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from cylindra._dask import compute, delayed
from cylindra._napari import MoleculesLayer
from cylindra._noise_estimation import (
    RingStatistics,
    TiltNoiseEstimate,
    estimate_noise,
    ring_statistics,
)
from cylindra._projection import (
    mean_projection_max,
    project_molecules,
    tilt_bfactors,
)
from cylindra._thon_rings import ThonRingFit, fit_thon_rings
from cylindra.components import (
    CylinderModel,
    CylindricSliceConstructor,
    CylSpline,
    CylTomogram,
    indexer,
)
from cylindra.components.tomogram._tilt_series import read_tilt_series
from cylindra.const import PREVIEW_LAYER_NAME, FileFilter, nm
from cylindra.const import MoleculesHeader as Mole
from cylindra.const import PropertyNames as H
from cylindra.project._defaults import TOMOGRAM_DEFAULTS_PATH_NAME
from cylindra.utils import ceilint, roundint
from cylindra.widget_utils import POLARS_NAMESPACE, capitalize
from cylindra.widgets._annotated import (
    MoleculesLayersType,
    _as_layer_name,
    assert_layer,
    assert_list_of_layers,
)
from cylindra.widgets._callbacks import on_ctf_finished
from cylindra.widgets._widget_ext import CTFDict, CTFParams
from cylindra.widgets.subwidgets._child_widget import ChildWidget

if TYPE_CHECKING:
    import napari
    from acryo import Molecules
    from acryo.ctf import TiltSeriesCTF
    from acryo.projection import TiltSeries
    from napari.layers import Layer

    from cylindra.components.tomogram._tilt_series import TiltSeriesSource

_TiltRange = Annotated[
    tuple[float, float],
    {
        "label": "Tilt range (deg)",
        "widget_type": "FloatRangeSlider",
        "min": -90.0,
        "max": 90.0,
    },
]

_NoiseSD = Annotated[
    float, {"label": "Relative noise S.D.", "min": 0.0, "max": 1000.0, "step": 0.1}
]
_NoiseSDs = Annotated[
    list[float],
    {
        "label": "Relative noise S.D.",
        "options": {"min": 0.0, "max": 1000.0, "step": 0.1},
    },
]
_BFactor = Annotated[
    float, {"label": "B-factor (nm²)", "min": 0.0, "max": 1000.0, "step": 1.0}
]
_BFactorIncrement = Annotated[
    float, {"label": "B-factor increment (nm²)", "min": 0.0, "max": 1000.0, "step": 1.0}
]
_ImageSize = Annotated[
    tuple[nm, nm, nm],
    {"label": "image size of Z, Y, X (nm)", "options": {"max": 10000.0}},
]
_Point3D = Annotated[
    tuple[nm, nm, nm],
    {"label": "coordinates of Z, Y, X (nm)", "options": {"max": 10000.0}},
]
PROJECT_NAME = "simulation-project.tar"
SIMULATION_INFO_NAME = "simulation-info.json"
# The pixel size (nm) at which the template 2D intensity is defined. The noise SD is
# scaled by (TEMPLATE_2D_INTENSITY_SCALE / pixel size)**2 so that the same relative
# noise SD gives the same electron dose at any pixel size.
TEMPLATE_2D_INTENSITY_SCALE = 0.1  # 1 A/pixel
# The pixel size (nm) at which the template 2D intensity is actually computed. The
# value is converted to TEMPLATE_2D_INTENSITY_SCALE assuming that it is inversely
# proportional to the pixel size, because the noise level is calibrated anyway.
_TEMPLATE_2D_INTENSITY_COMPUTE_SCALE = 0.5
SIMULATION_MODEL_KEY = "simulation-model"
SIMULATED_IMAGE_NAME = "Simulated tomogram"
_Logger = getLogger("cylindra")
_ICON_PATH = Path(__file__).parent.parent / "icons"


def _check_removed_args(kwargs: dict[str, Any]) -> dict[str, Any]:
    # images are projected and back-projected in Fourier space
    if "interpolation" in kwargs:
        kwargs.pop("interpolation")
        _Logger.warning("The 'interpolation' argument no longer has any effect.")
    if "nsr" in kwargs:
        raise TypeError(
            "The 'nsr' argument was replaced by 'noise_sd_relative', whose definition "
            "is different. Now the same value gives the same electron dose at any "
            "pixel size. For microtubules, noise_sd_relative = 30 * nsr * (pixel size "
            "in nm) gives roughly the same noise as before."
        )
    ctf = kwargs.get("ctf")
    if isinstance(ctf, dict) and "bfactor" in ctf:
        # B-factor used to be one of the CTF parameters
        kwargs["ctf"] = {k: v for k, v in ctf.items() if k != "bfactor"}
        if ctf["bfactor"]:
            if kwargs.get("bfactor"):
                raise TypeError("'bfactor' is also given in the CTF parameters.")
            kwargs["bfactor"] = ctf["bfactor"]
            _Logger.warning("'bfactor' is no longer one of the CTF parameters.")
    return kwargs


def _check_removed_args_from_tilt_series(kwargs: dict[str, Any]) -> dict[str, Any]:
    if removed := [repr(k) for k in ("tilt_range", "ctf") if k in kwargs]:
        raise TypeError(
            f"{' and '.join(removed)} cannot be given anymore. The tilt angles and the "
            "CTF parameters are read from the JSON file saved by "
            "`simulate_tilt_series`. Please give the CTF parameters to "
            "`simulate_tilt_series` instead."
        )
    return _check_removed_args(kwargs)


@magicclass(labels=False, record=False, layout="horizontal")
class Component(ChildWidget):
    layer_name = vfield(str).with_options(enabled=False)
    path = vfield(str).with_options(enabled=False)

    def __init__(self, path: str, layer: MoleculesLayer):
        self._layer_ref = weakref.ref(layer)
        self._path = str(path)

    def __post_init__(self):
        self.path = self._path
        self.layer_name = self._layer_ref().name

    @property
    def layer(self) -> MoleculesLayer | None:
        return self._layer_ref()

    @set_design(text="✕")
    def remove_me(self):
        """Remove this component"""
        parent = self.find_ancestor(ComponentList)
        idx = parent.index(self)
        del parent[idx]
        parent._on_children_change()


@magicclass(widget_type="scrollable", record=False)
class ComponentList(ChildWidget):
    """List of components"""

    def __post_init__(self):
        self._empty_label = Label(value="No components added.")
        self.append(self._empty_label)

    def _iter_components(self) -> Iterator[Component]:
        for wdt in self:
            if isinstance(wdt, Component):
                yield wdt

    def _as_input(self) -> list[tuple[str, Path]]:
        return [(comp.layer_name, Path(comp.path)) for comp in self._iter_components()]

    def reset_choices(self, *_):
        to_remove = []
        for i, comp in enumerate(self._iter_components()):
            if layer := comp.layer:
                comp.layer_name = layer.name
            else:
                to_remove.append(i)
        for i in reversed(to_remove):
            self.pop(i)
        self._on_children_change()

    def _on_children_change(self):
        self._empty_label.visible = len(list(self._iter_components())) == 0


@magicclass(use_native_menubar=False)
class Simulator(ChildWidget):
    @magicmenu(name="Create")
    class CreateMenu(ChildWidget):
        create_empty_image = abstractapi()
        create_straight_line = abstractapi()
        create_image_with_straight_line = abstractapi()

    @magicmenu(name="Simulate")
    class SimulateMenu(ChildWidget):
        simulate_tomogram = abstractapi()
        simulate_tomogram_from_tilt_series = abstractapi()
        simulate_tomogram_and_open = abstractapi()
        simulate_tilt_series = abstractapi()
        sep0 = Separator
        estimate_noise_from_tilt_series = abstractapi()

    @magictoolbar
    class SimulatorTools(ChildWidget):
        add_component = abstractapi()
        sep0 = Separator
        generate_molecules = abstractapi()
        expand = abstractapi()
        twist = abstractapi()
        dilate = abstractapi()
        displace = abstractapi()

    component_list = field(ComponentList, name="components")

    def _prep_radon(
        self,
        components: list[tuple[str, Path]],
        degrees: NDArray[np.floating],
        ctf_model: CTFModel | None,
        bfactors: NDArray[np.floating],
    ) -> "tuple[ip.ImgArray, float, list[_ComponentInfo]]":
        """The noise-free tilt series, the template 2D intensity and the components.

        The CTF (if given) and the B-factor of each tilt are applied to the projection
        of each molecule.
        """
        tomo = self._get_main().tomogram
        scale = tomo.scale
        _components, infos = self._read_components(components)
        intensity = _template_2d_intensity(infos)
        _Logger.print(
            f"Template 2D intensity: {intensity:.4g} (per "
            f"{TEMPLATE_2D_INTENSITY_SCALE} nm/pixel)"
        )
        tilt_series = project_molecules(
            _components, degrees, tomo.shape, scale, ctf=ctf_model, bfactors=bfactors
        )
        tilt_series = ip.asarray(
            tilt_series, axes=["degree", "y", "x"], name="Simulated"
        )
        return tilt_series.set_scale(y=scale, x=scale), intensity, infos

    def _read_components(
        self, components: list[tuple[str, Path]]
    ) -> "tuple[list[tuple[Molecules, NDArray[np.float32]]], list[_ComponentInfo]]":
        """Molecules and templates in the pixel size of the tomogram, and their info."""
        main = self._get_main()
        scale = main.tomogram.scale
        _components = list[tuple["Molecules", NDArray[np.float32]]]()
        infos = list[_ComponentInfo]()
        for layer_name, temp_path in components:
            mole = main.mole_layers[layer_name].molecules
            template = pipe.from_file(temp_path).provide(scale)
            _components.append((mole, template))
            infos.append(
                _ComponentInfo(
                    layer=layer_name,
                    template=Path(temp_path),
                    count=mole.count(),
                    template_2d_intensity=_template_2d_intensity_of(temp_path),
                )
            )
        return _components, infos

    def _get_proper_molecules_layers(self, *_):
        out = list[MoleculesLayer]()
        for layer in self._get_main().mole_layers:
            if layer.source_spline is None:
                continue
            mole = layer.molecules
            cols = mole.features.columns
            if Mole.nth in cols and Mole.pf in cols and mole.count() > 0:
                out.append(layer)
        return out

    _ModeledMoleculesLayer = Annotated[
        MoleculesLayer,
        {"choices": _get_proper_molecules_layers, "validator": _as_layer_name},
    ]

    @set_design(icon="fluent:cloud-add-16-filled", location=SimulatorTools)
    @do_not_record
    def add_component(
        self,
        layers: MoleculesLayersType,
        template_path: Path.Read[FileFilter.IMAGE],
    ):
        """Add a set of template and a molecules as a simulation component.

        A component defines which molecules corresponds to what template image.
        Multiple components can be added to simulate a tomogram with different
        materials.

        Parameters
        ----------
        layers : MoleculesLayersType
            Layers to be used for simulation.
        template_path : Path
            Path to the template image that will be used to simulate the
            corresponding molecules layer.
        """
        layers = assert_list_of_layers(layers, self.parent_viewer)
        for layer in layers:
            self.component_list.append(Component(template_path, layer))
        self.component_list._on_children_change()

    @set_design(text=capitalize, location=CreateMenu)
    @thread_worker.with_progress(desc="Creating an image")
    @confirm(
        text="You have an opened image. Run anyway?",
        condition="not self._get_main().tomogram.is_dummy",
    )
    def create_empty_image(
        self,
        size: _ImageSize = (60.0, 200.0, 60.0),
        scale: Annotated[nm, {"label": "pixel scale (nm/pixel)"}] = 0.25,
    ):  # fmt: skip
        """Create an empty image with the given size and scale, and send it to the viewer.

        Parameters
        ----------
        size : (nm, nm, nm), default (60., 200., 60.)
            Size of the image in nm, of (Z, Y, X).
        scale : nm, default 0.25
            Pixel size of the image.
        """
        main = self._get_main()
        shape = tuple(roundint(s / scale) for s in size)

        binsize = ceilint(0.96 / scale)
        # NOTE: zero-filled image breaks contrast limit calculation, and bad for
        # visual detection of the image edges.
        tomo = CylTomogram.dummy(scale=scale, binsize=binsize, shape=shape)
        main._init_macro_state()

        @thread_worker.callback
        def _out():
            main._send_tomogram_to_viewer(tomo)
            main._reserved_layers.image.bounding_box.visible = True

        return _out

    @set_design(text=capitalize, location=CreateMenu)
    def create_straight_line(self, start: _Point3D, end: _Point3D):
        """Create a straight line as a spline.

        Parameters
        ----------
        start : (nm, nm, nm)
            Start point of the line.
        end : (nm, nm, nm)
            End point of the line.
        """
        main = self._get_main()
        spl = CylSpline.line(start, end).with_config(main.default_config)
        main.tomogram.splines.append(spl)
        main._add_spline_instance(spl)
        return undo_callback(main.delete_spline).with_args(-1)

    @set_design(text=capitalize, location=CreateMenu)
    @thread_worker.with_progress(desc="Creating an image")
    @confirm(
        text="You have an opened image. Run anyway?",
        condition="not self._get_main().tomogram.is_dummy",
    )
    def create_image_with_straight_line(
        self,
        length: nm = 150.0,
        size: _ImageSize = (60.0, 200.0, 60.0),
        scale: Annotated[nm, {"label": "pixel scale (nm/pixel)"}] = 0.25,
        yxrotation: Annotated[float, {"max": 90, "step": 1, "label": "Rotation in YX plane (deg)"}] = 0.0,
        zxrotation: Annotated[float, {"max": 90, "step": 1, "label": "Rotation in ZX plane (deg)"}] = 0.0,
    ):  # fmt: skip
        """Create a straight line as a cylinder spline.

        Parameters
        ----------
        length : nm, default 150.0
            Length if the straight line in nm.
        size : (nm, nm, nm), (60.0, 200.0, 60.0)
            Size of the tomogram in which the spline will reside.
        scale : nm, default 0.25
            Scale of pixel in nm/pixel.
        yxrotation : float, optional
            Rotation in YX plane. This rotation will be applied before ZX rotation.
        zxrotation : float, optional
            Rotation in ZX plane. This rotation will be applied before YX rotation.
        """
        yxrot = Rotation.from_rotvec([np.deg2rad(yxrotation), 0.0, 0.0])
        zxrot = Rotation.from_rotvec([0.0, 0.0, np.deg2rad(zxrotation)])
        start_shift = zxrot.apply(yxrot.apply(np.array([0.0, -length / 2, 0.0])))
        end_shift = zxrot.apply(yxrot.apply(np.array([0.0, length / 2, 0.0])))
        center = np.array(size) / 2
        yield from self.create_empty_image.arun(size=size, scale=scale)
        cb = thread_worker.callback(self.create_straight_line)
        yield cb.with_args(start_shift + center, end_shift + center)

    def _get_spline_idx(self, *_) -> int:
        return self._get_main()._get_spline_idx()

    @set_design(icon="fluent:select-object-skew-20-regular", location=SimulatorTools)
    def generate_molecules(
        self,
        spline: Annotated[int, {"bind": _get_spline_idx}] = 0,
        spacing: Annotated[nm, {"min": 0.2, "max": 100.0, "step": 0.01, "label": "spacing (nm)"}] = 1.0,
        twist: Annotated[float, {"min": -45.0, "max": 45.0, "label": "twist (deg)"}] = 0.0,
        start: Annotated[int, {"min": -50, "max": 50, "label": "start"}] = 3,
        npf: Annotated[int, {"min": 1, "label": "number of PF"}] = 2,
        radius: Annotated[nm, {"min": 0.5, "max": 50.0, "step": 0.5, "label": "radius (nm)"}] = 10.0,
        offsets: tuple[float, float] = (0.0, 0.0),
        update_glob: Annotated[bool, {"label": "update spline global properties"}] = True,
    ):  # fmt: skip
        """Update cylinder model with new parameters.

        Local structural displacement will be deleted because this function may change
        the number of molecules. This function should be called first.

        Parameters
        ----------
        spacing : nm
            Axial spacing between molecules.
        twist : float
            Monomer twist of the cylinder.
        start : int
            The start number.
        npf : int
            Number of protofilaments.
        radius : nm
            Radius of the cylinder.
        """
        # NOTE: these parameters are hard-coded for microtubule for now.
        main = self._get_main()
        spl = main.splines[spline]
        model = self._prep_model(spl, spacing, twist, start, npf, radius, offsets)
        mole = model.to_molecules(spl)
        name = _make_simulated_mole_name(main.parent_viewer)
        layer = main.add_molecules(mole, name=name, source=spl)
        _set_simulation_model(layer, model)
        old_props = spl.props.glob
        if update_glob:
            cparams = spl.copy(copy_props=False).cylinder_params(
                spacing=spacing, twist=twist, start=start, npf=npf, radius=radius
            )
            spl.update_glob_by_cylinder_params(cparams)

        @undo_callback
        def _out():
            main._undo_callback_for_layer(layer).run()
            spl.props.glob = old_props

        return _out

    @impl_preview(generate_molecules, auto_call=True)
    def _preview_generate_molecules(
        self,
        spline: int,
        spacing: nm,
        twist: float,
        start: int,
        npf: int,
        radius: nm,
        offsets: tuple[float, float],
    ):
        main = self._get_main()
        spl = main.splines[spline]
        model = self._prep_model(spl, spacing, twist, start, npf, radius, offsets)
        out = model.to_molecules(spl)
        viewer = main.parent_viewer
        if PREVIEW_LAYER_NAME in viewer.layers:
            layer: Layer = viewer.layers[PREVIEW_LAYER_NAME]
            layer.data = out.pos
        else:
            layer = main.add_molecules(
                out, name=PREVIEW_LAYER_NAME, face_color="crimson"
            )
        is_active = yield
        if not is_active and layer in viewer.layers:
            viewer.layers.remove(layer)

    def _prep_model(
        self,
        spl: CylSpline,
        spacing: nm,
        twist: float,
        start: int,
        npf: int,
        radius: nm,
        offsets: tuple[float, float],
    ) -> CylinderModel:
        kwargs = {
            H.spacing: spacing,
            H.twist: twist,
            H.start: start,
            H.npf: npf,
            H.radius: radius,
        }
        model = spl.copy(copy_props=False).cylinder_model(offsets=offsets, **kwargs)
        return model

    def _get_components(self, *_):
        return self.component_list._as_input()

    @set_design(text=capitalize, location=SimulateMenu)
    @dask_thread_worker.with_progress()
    @set_preprocessor(_check_removed_args)
    def simulate_tomogram(
        self,
        components: Annotated[Any, {"bind": _get_components}],
        save_dir: Annotated[Path.Save, {"label": "Save at"}],
        noise_sd_relative: _NoiseSDs = [10.0],
        tilt_range: _TiltRange = (-60.0, 60.0),
        n_tilt: Annotated[int, {"label": "Number of tilts"}] = 41,
        ctf: Annotated[CTFDict, {"widget_type": CTFParams, "label": "CTF Parameters"}] = None,
        bfactor: _BFactor = 5.0,
        bfactor_increment: _BFactorIncrement = 100.0,
        seed: Optional[Annotated[int, {"min": 0, "max": 1e8}]] = None,
    ):  # fmt: skip
        """Simulate tomographic images using the current model and save the images.

        This function projects the template image to each tilt series, adding
        Gaussian noise, and back-projects the noisy tilt series to the tomogram.

        Parameters
        ----------
        components : list of (str, Path)
            List of tuples of layer name and path to the template image.
        save_dir : Path
            Path to the directory where the images will be saved.
        noise_sd_relative : list of float
            Standard deviation of the Gaussian noise added to the tilt images, relative
            to the average 2D max intensity of the templates (before applying the CTF
            and the B-factor). The noise SD is the same in all the tilt images. It is
            scaled by 1 A/pixel, so that the same value gives the same electron dose at
            any pixel size.
            Duplicate values are allowed, which is useful for simulation of multiple
            images with the same noise level.
        tilt_range : tuple of float
            Minimum and maximum tilt angles in degree.
        n_tilt : int
            Number of tilt angles between minimum and maximum angles.
        ctf : CTFDict
            Parameters to construct a CTF (Contrast Transfer Function) model that will
            be applied to the projection of each molecule. The defocus is that of the
            center of the tomogram, and changes with the depth of the molecule.
        bfactor : float, default 5.0
            B-factor (nm^2) of the first image of the tilt series, which is the decay of
            the signal, `exp(-bfactor * freq**2 / 4)`.
        bfactor_increment : float, default 100.0
            Increase of the B-factor (nm^2) from the first to the last image of the tilt
            series due to the radiation damage and the weaker electron dose.
        seed : int, optional
            Random seed used for the Gaussian noise.
        """
        save_dir = _norm_save_dir(save_dir)
        components = _norm_components(components)
        noise_sd_relative = [round(float(sd), 4) for sd in noise_sd_relative]
        N = len(noise_sd_relative)
        yield thread_worker.callback().with_desc("Simulating projections")
        main = self._get_main()
        degrees = np.linspace(*tilt_range, n_tilt)
        _ctf = _CTFInputTuple.from_dict(ctf)
        bfactors = tilt_bfactors(degrees, bfactor, bfactor_increment)
        ts, ref, _ = self._prep_radon(components, degrees, _ctf.ctf_model, bfactors)

        yield _on_radon_finished.with_args(
            ts, degrees, _ctf.with_bfactor(bfactor)
        ).with_desc(f"Back-projection of 0/{N}-th image")

        rng = ip.random.default_rng(seed)
        for i, sd in enumerate(noise_sd_relative):
            noise_sd = _noise_sd(ref, sd, main.tomogram.scale)
            rec = _back_project(
                _ctf.recover(_add_noise(ts, noise_sd, rng), degrees),
                degrees,
                scale=main.tomogram.scale,
                height=main.tomogram.shape[0],
            )
            yield (
                _on_back_projection_finished.with_args(
                    rec.mean("z"), _noise_title(sd)
                ).with_desc(f"Back-projection of {i + 1}/{N}-th image")
            )

            file_name = save_dir / f"image-{i}.mrc"
            rec.imsave(file_name)
            _Logger.print(f"Image saved at {file_name}.")

        main.save_project(save_dir / PROJECT_NAME, molecules_ext=".parquet")

    @set_design(text=capitalize, location=SimulateMenu)
    @dask_thread_worker.with_progress()
    @confirm(
        text="You have an opened image. Run anyway?",
        condition="not self._get_main().tomogram.is_dummy",
    )
    @set_preprocessor(_check_removed_args_from_tilt_series)
    def simulate_tomogram_from_tilt_series(
        self,
        path: Path.Read[FileFilter.IMAGE],
        template_2d_intensity: Annotated[Optional[float], {"options": {"value": 1.0, "max": 1e8}}] = None,
        noise_sd_relative: _NoiseSD = 10.0,
        bin_size: Annotated[list[int], {"options": {"min": 1, "max": 32}}] = [1],
        height: Annotated[nm, {"label": "height (nm)"}] = 50,
        seed: Optional[Annotated[int, {"min": 0, "max": 1e8}]] = None,
        invert: bool = False,
    ):  # fmt: skip
        """Simulate tomographic images using a tilt series.

        The tilt series must be saved by `simulate_tilt_series` (with
        `light_background=False`). The tilt angles and the CTF parameters are read from
        the JSON file next to the image. If the CTF is left in the tilt series
        (`correct="none"`), it is corrected by phase flipping after adding the noise, in
        the same way as `open_tilt_series`. The B-factor is already applied to the tilt
        series. The tomogram is reconstructed by direct Fourier inversion, in the same
        frame as the tomogram of the simulation.

        Parameters
        ----------
        path : Path
            Path to the tilt series image ("image-{i}.mrc"). The JSON file of the same
            name ("image-{i}.json") must be in the same directory.
        template_2d_intensity : float, optional
            2D intensity of the templates, the mean of the maximum values of the
            projections of the templates per 0.1 nm/pixel, whatever the pixel size of
            the tilt series is. If not given, the value saved by `simulate_tilt_series`
            in "simulation-info.json" next to the tilt series is used. Not used if
            `noise_sd_relative` is zero.
        noise_sd_relative : float
            Standard deviation of the Gaussian noise added to the tilt images, relative
            to the average 2D max intensity of the templates (before applying the CTF
            and the B-factor). The noise SD is the same in all the tilt images. It is
            scaled by 1 A/pixel, so that the same value gives the same electron dose at
            any pixel size.
        bin_size : list of int
            Bin sizes used to create multi-scaled images from the simulated image.
        height : int
            Height of the simulated tomogram in nm.
        seed : int, optional
            Random seed used for the Gaussian noise.
        invert : bool, default False
            If true, the intensity of the simulated tomogram is inverted.
        """
        main = self._get_main()
        yield thread_worker.callback().with_desc("(0/3) Reading tilt series")
        ts = ip.imread(path)
        scale = ts.scale.x
        if ts.ndim != 3:
            raise ValueError("Input image must be a 3D image.")
        if template_2d_intensity is None:
            if noise_sd_relative > 0:
                template_2d_intensity = _read_template_2d_intensity(path)
            else:
                template_2d_intensity = 0.0  # not used
        noise_sd = _noise_sd(template_2d_intensity, noise_sd_relative, scale)
        degrees, ctf = _read_degrees_and_ctf(path, ts.shape[0])
        rng = ip.random.default_rng(seed)
        yield thread_worker.callback().with_desc("(1/3) Back-projection")
        ts = _add_noise(ts, noise_sd, rng)
        if ctf is not None:
            ts = _flip_phase(ts, degrees, ctf)
        rec = _back_project(ts, degrees, scale=scale, height=roundint(height / scale))
        yield (
            _on_back_projection_finished.with_args(
                rec.mean("z"), _noise_title(noise_sd_relative)
            ).with_desc("(2/3) Reading tomogram")
        )
        rec.name = SIMULATED_IMAGE_NAME
        tilt_range = (float(degrees.min()), float(degrees.max()))
        tomo = CylTomogram.from_image(
            rec, scale=scale, tilt=tilt_range, binsize=bin_size
        )
        main._init_macro_state()
        return main._send_tomogram_to_viewer.with_args(tomo, invert=invert)

    @set_design(text=capitalize, location=SimulateMenu)
    @dask_thread_worker.with_progress(desc="Simulating tomogram...")
    @confirm(
        text="You have an opened image. Run anyway?",
        condition="not self._get_main().tomogram.is_dummy",
    )
    @set_preprocessor(_check_removed_args)
    def simulate_tomogram_and_open(
        self,
        components: Annotated[Any, {"bind": _get_components}],
        noise_sd_relative: _NoiseSD = 10.0,
        bin_size: Annotated[list[int], {"options": {"min": 1, "max": 32}}] = [1],
        tilt_range: _TiltRange = (-60.0, 60.0),
        n_tilt: Annotated[int, {"label": "Number of tilts"}] = 41,
        ctf: Annotated[CTFDict, {"widget_type": CTFParams, "label": "CTF Parameters"}] = None,
        bfactor: _BFactor = 5.0,
        bfactor_increment: _BFactorIncrement = 100.0,
        seed: Optional[Annotated[int, {"min": 0, "max": 1e8}]] = None,
    ):  # fmt: skip
        """Simulate a tomogram and open the image immediately.

        This function projects the template image to each tilt series, adding
        Gaussian noise, and back-projects the noisy tilt series to the tomogram.

        Parameters
        ----------
        components : list of (str, Path)
            List of tuples of layer name and path to the template image.
        noise_sd_relative : float
            Standard deviation of the Gaussian noise added to the tilt images, relative
            to the average 2D max intensity of the templates (before applying the CTF
            and the B-factor). The noise SD is the same in all the tilt images. It is
            scaled by 1 A/pixel, so that the same value gives the same electron dose at
            any pixel size.
        bin_size : list of int
            Bin sizes used to create multi-scaled images from the simulated image.
        tilt_range : tuple of float
            Minimum and maximum tilt angles in degree.
        n_tilt : int
            Number of tilt angles between minimum and maximum angles.
        ctf : CTFDict
            Parameters to construct a CTF (Contrast Transfer Function) model that will
            be applied to the projection of each molecule. The defocus is that of the
            center of the tomogram, and changes with the depth of the molecule.
        bfactor : float, default 5.0
            B-factor (nm^2) of the first image of the tilt series, which is the decay of
            the signal, `exp(-bfactor * freq**2 / 4)`.
        bfactor_increment : float, default 100.0
            Increase of the B-factor (nm^2) from the first to the last image of the tilt
            series due to the radiation damage and the weaker electron dose.
        seed : int, optional
            Random seed used for the Gaussian noise.
        """
        noise_sd_relative = round(float(noise_sd_relative), 4)
        components = _norm_components(components)
        main = self._get_main()
        degrees = np.linspace(*tilt_range, n_tilt)
        mole_layers = [main.mole_layers[layer_name] for layer_name, _ in components]
        sources = [layer.source_spline for layer in mole_layers]
        yield thread_worker.callback().with_desc("Simulating projections")
        _ctf = _CTFInputTuple.from_dict(ctf)
        bfactors = tilt_bfactors(degrees, bfactor, bfactor_increment)
        ts, ref, _ = self._prep_radon(components, degrees, _ctf.ctf_model, bfactors)

        yield _on_radon_finished.with_args(
            ts, degrees, _ctf.with_bfactor(bfactor)
        ).with_desc("Back-projection ...")

        rng = ip.random.default_rng(seed)
        noise_sd = _noise_sd(ref, noise_sd_relative, ts.scale.x)
        rec = _back_project(
            _ctf.recover(_add_noise(ts, noise_sd, rng), degrees),
            degrees,
            scale=ts.scale.x,
            height=main.tomogram.shape[0],
        )
        yield _on_back_projection_finished.with_args(
            rec.mean("z"), _noise_title(noise_sd_relative)
        )

        rec.name = SIMULATED_IMAGE_NAME
        tomo = CylTomogram.from_image(
            rec, scale=ts.scale.x, tilt=tilt_range, binsize=bin_size
        )
        tomo.splines.extend(sources)
        yield main._send_tomogram_to_viewer.with_args(tomo)

        @thread_worker.callback
        def _on_return():
            for layer, source_spline in zip(mole_layers, sources, strict=True):
                main.parent_viewer.add_layer(layer)
                if source_spline is not None:
                    layer.source_component = source_spline
            if len(main.splines) > 0:
                main._update_splines_in_images()

        return _on_return

    @set_design(text=capitalize, location=SimulateMenu)
    @dask_thread_worker.with_progress(desc="Simulating tilt series...")
    @set_preprocessor(_check_removed_args)
    def simulate_tilt_series(
        self,
        components: Annotated[Any, {"bind": _get_components}],
        save_dir: Annotated[Path.Save, {"label": "Save at"}],
        noise_sd_relative: _NoiseSDs = [0],
        tilt_range: _TiltRange = (-60.0, 60.0),
        n_tilt: Annotated[int, {"label": "Number of tilts"}] = 41,
        ctf: Annotated[CTFDict, {"widget_type": CTFParams, "label": "CTF Parameters"}] = None,
        bfactor: _BFactor = 5.0,
        bfactor_increment: _BFactorIncrement = 100.0,
        seed: Optional[Annotated[int, {"min": 0, "max": 1e8}]] = None,
        light_background: bool = False,
    ):  # fmt: skip
        """Simulate tilt series using the current model and save the images.

        Each tilt series is saved as an image stack ("image-{i}.mrc") together with a
        JSON file of `acryo.projection.TiltSeries` ("image-{i}.json"), which can be
        directly opened by `open_tilt_series` with `tomo_hand=-1` (default). The JSON
        file describes the tilt series as saved: if the CTF is simulated without
        correction, its parameters are written to the JSON file so that the CTF can be
        corrected when the tilt series is opened. The JSON file is also used by
        `simulate_tomogram_from_tilt_series`. The default settings to open the tilt
        series (pixel size, `tomo_hand=-1` and the height of the simulated tomogram) are
        also saved as ".cylindra-defaults.toml" in the directory. The information of the
        simulation, such as the template 2D intensity and the noise level of each tilt
        series, is saved as "simulation-info.json", which is used by
        `simulate_tomogram_from_tilt_series` to add noise.

        Parameters
        ----------
        components : list of (str, Path)
            List of tuples of layer name and path to the template image.
        save_dir : Path
            Directory path where the tilt series will be saved.
        noise_sd_relative : list of float
            Standard deviation of the Gaussian noise added to the tilt images, relative
            to the average 2D max intensity of the templates (before applying the CTF
            and the B-factor). The noise SD is the same in all the tilt images. It is
            scaled by 1 A/pixel, so that the same value gives the same electron dose at
            any pixel size.
            Duplicate values are allowed, which is useful for simulation of multiple
            images with the same noise level.
        tilt_range : tuple of float
            Minimum and maximum tilt angles in degree.
        n_tilt : int
            Number of tilt angles between minimum and maximum angles.
        ctf : CTFDict
            Parameters to construct a CTF (Contrast Transfer Function) model that will
            be applied to the projection of each molecule. The defocus is that of the
            center of the tomogram, and changes with the depth of the molecule.
        bfactor : float, default 5.0
            B-factor (nm^2) of the first image of the tilt series, which is the decay of
            the signal, `exp(-bfactor * freq**2 / 4)`.
        bfactor_increment : float, default 100.0
            Increase of the B-factor (nm^2) from the first to the last image of the tilt
            series due to the radiation damage and the weaker electron dose.
        seed : int, optional
            Random seed used for the Gaussian noise.
        light_background : bool, default False
            If true, the intensity of the tilt series is inverted so that the density
            is dark on a light background, as in the cryo-EM images. Tilt series opened
            by `open_tilt_series` are expected to be light-background. Set this to
            false to pass the images to `simulate_tomogram_from_tilt_series`.
        """
        save_dir = _norm_save_dir(save_dir)
        components = _norm_components(components)
        degrees = np.linspace(*tilt_range, n_tilt)
        _ctf = _CTFInputTuple.from_dict(ctf)
        scale = self._get_main().tomogram.scale
        bfactors = tilt_bfactors(degrees, bfactor, bfactor_increment)
        yield on_ctf_finished.with_args(_ctf.with_bfactor(bfactor), scale=scale)
        ts, ref, infos = self._prep_radon(components, degrees, _ctf.ctf_model, bfactors)
        _Logger.print(
            f"Tilt series simulated. Shape: {ts.shape}, size: {ts.nbytes / 2**20:.2f} MB"
        )

        rng = ip.random.default_rng(seed)
        tilt_series = _simulated_tilt_series(
            degrees, scale, ts.shape[1:], ctf=_ctf.remaining_ctf(n_tilt)
        )
        image_names = list[str]()
        for i, sd in enumerate(noise_sd_relative):
            noise_sd = _noise_sd(ref, sd, scale)
            ts_noise = _ctf.recover(_add_noise(ts, noise_sd, rng), degrees)
            if light_background:
                ts_noise = -ts_noise
            save_path = save_dir / f"image-{i}.mrc"
            image_names.append(save_path.name)
            ts_noise.set_axes("zyx").set_scale(zyx=scale, unit="nm").imsave(save_path)
            json_path = save_path.with_suffix(".json")
            # relative to the JSON file
            ts_i = tilt_series.replace(image_path=Path(save_path.name))
            json_path.write_text(ts_i.dump_json())
            _Logger.print(
                f"{i}-th tilt series saved at {save_path} ({json_path.name})."
            )
        main = self._get_main()
        _write_tilt_series_defaults(save_dir, scale, main.tomogram.shape[0] * scale)
        _write_simulation_info(
            save_dir,
            scale=scale,
            components=infos,
            images=dict(zip(image_names, noise_sd_relative, strict=True)),
            tilt_range=tilt_range,
            ctf=ctf,
            bfactor=bfactor,
            bfactor_increment=bfactor_increment,
            seed=seed,
            light_background=light_background,
        )
        main.save_project(save_dir / PROJECT_NAME, molecules_ext=".parquet")

    @set_design(text=capitalize, location=SimulateMenu)
    @dask_thread_worker.with_progress(desc="Estimating noise level...")
    def estimate_noise_from_tilt_series(
        self,
        components: Annotated[Any, {"bind": _get_components}],
        resolution_range: Annotated[tuple[nm, nm], {"label": "resolution range (nm)", "options": {"min": 0.1, "max": 1000.0, "step": 0.1}}] = (2.0, 20.0),
    ):  # fmt: skip
        """Estimate the noise level and the B-factor of the opened tilt series.

        This method estimates `noise_sd_relative`, `bfactor` and `bfactor_increment` with
        which the simulation reproduces the signal and the noise of the tilt series of
        the current tomogram. The molecules must be aligned to the actual structures in
        the tomogram, and the templates must be those used for the simulation. The
        templates are projected to the raw tilt images at the molecules (with the CTF of
        the tilt series), and the amplitude and the decay of the projections and the
        remaining noise around the molecules are measured.

        The B-factor is a linear function of the order of the acquisition, which is
        determined from the tilt angles in the same way as the simulation. The line is
        fitted to the decay of the projections, and its slope is `bfactor_increment`.
        `bfactor` is measured from the Thon rings of the tilt image closest to 0 degree,
        because the intercept of the line is affected by the difference between the
        templates and the actual structures. The intercept is used as `bfactor` only if
        the Thon rings are not detected.

        `noise_sd_relative` is the average of the noise levels of all the tilts, because
        the simulated tilt images have the same noise level. The results are shown in
        the logger.

        Parameters
        ----------
        components : list of (str, Path)
            List of tuples of layer name and path to the template image.
        resolution_range : (float, float)
            Range of the resolution in nm used for the comparison with the templates
            (not for the Thon rings). The lower resolution side should exclude the
            variation of the background such as the thickness of the ice.
        """
        source = self._get_main().tomogram.tilt_series
        if source is None:
            raise ValueError(
                "The noise level can only be estimated for a tomogram opened from a "
                "tilt series. Please use `open_tilt_series` to open it."
            )
        result = _estimate_noise(
            source,
            *self._read_components(_norm_components(components)),
            resolution_range=resolution_range,
        )
        return _on_noise_estimated.with_args(result)

    @set_design(icon=_ICON_PATH / "expand.svg", location=SimulatorTools)
    def expand(
        self,
        layer: _ModeledMoleculesLayer,
        by: Annotated[float, {"min": -100, "max": 100}] = 0.0,
        yrange: Annotated[tuple[int, int], {"widget_type": RangeSlider}] = (0, 1),
        arange: Annotated[tuple[int, int], {"widget_type": RangeSlider}] = (0, 1),
        allev: bool = False,
    ):
        """Apply local expansion to molecules.

        Parameters
        ----------
        layer : MoleculesLayer
            Layer to be transformed.
        by : float
            Amount of expansion in nm.
        yrange : tuple of int
            Range of Y axis to be transformed. Range is [a, b).
        arange : tuple of int
            Range of angle axis to be transformed. Range is [a, b).
        allev : bool
            Alleviation of the local expansion. If true, the surrounding molecules
            will be shifted to alleviate the local expansion.
        """
        layer = assert_layer(layer, self.parent_viewer)
        spl, model = _local_transform(
            CylinderModel.expand, layer, by, yrange, arange, allev
        )
        layer.molecules = model.to_molecules(spl, layer.molecules.features)
        return _set_simulation_model(layer, model)

    @set_design(icon=_ICON_PATH / "twist.svg", location=SimulatorTools)
    def twist(
        self,
        layer: _ModeledMoleculesLayer,
        by: Annotated[float, {"min": -100, "max": 100}] = 0.0,
        yrange: Annotated[tuple[int, int], {"widget_type": RangeSlider}] = (0, 1),
        arange: Annotated[tuple[int, int], {"widget_type": RangeSlider}] = (0, 1),
        allev: bool = False,
    ):
        """Apply local twist to molecules.

        Parameters
        ----------
        layer : MoleculesLayer
            Layer to be transformed.
        by : float
            Amount of twist in degree.
        yrange : tuple of int
            Range of Y axis to be transformed. Range is [a, b).
        arange : tuple of int
            Range of angle axis to be transformed. Range is [a, b).
        allev : bool
            Alleviation of the local expansion. If true, the surrounding molecules
            will be shifted to alleviate the local expansion.
        """
        layer = assert_layer(layer, self.parent_viewer)
        spl, model = _local_transform(
            CylinderModel.twist, layer, np.deg2rad(by), yrange, arange, allev
        )
        layer.molecules = model.to_molecules(spl, layer.molecules.features)
        return _set_simulation_model(layer, model)

    @set_design(icon=_ICON_PATH / "dilate.svg", location=SimulatorTools)
    def dilate(
        self,
        layer: _ModeledMoleculesLayer,
        by: Annotated[float, {"min": -100, "max": 100}] = 0.0,
        yrange: Annotated[tuple[int, int], {"widget_type": RangeSlider}] = (0, 1),
        arange: Annotated[tuple[int, int], {"widget_type": RangeSlider}] = (0, 1),
        allev: bool = False,
    ):
        """Apply local dilation to molecules.

        Parameters
        ----------
        layer : MoleculesLayer
            Layer to be transformed.
        by : float
            Amount of dilation in nm.
        yrange : tuple of int
            Range of Y axis to be transformed. Range is [a, b).
        arange : tuple of int
            Range of angle axis to be transformed. Range is [a, b).
        allev : bool
            Alleviation of the local expansion. If true, the surrounding molecules
            will be shifted to alleviate the local expansion.
        """
        layer = assert_layer(layer, self.parent_viewer)
        spl, model = _local_transform(
            CylinderModel.dilate, layer, by, yrange, arange, allev
        )
        layer.molecules = model.to_molecules(spl, layer.molecules.features)
        return _set_simulation_model(layer, model)

    @set_design(icon=_ICON_PATH / "displace.svg", location=SimulatorTools)
    def displace(
        self,
        layer: _ModeledMoleculesLayer,
        expand: ExprStr.In[POLARS_NAMESPACE] = 0.0,
        twist: ExprStr.In[POLARS_NAMESPACE] = 0.0,
        dilate: ExprStr.In[POLARS_NAMESPACE] = 0.0,
    ):
        """Apply low-level local transformation of molecules (advanced).

        In this method, you'll have to specify the displacement for each molecule
        using polars expressions. For example, if you want to expand the molecules
        with odd numbering by 0.1 nm, you can set `expand` to
        >>> pl.when(pl.col("nth") % 2 == 0).then(0).otherwise(0.1)

        Parameters
        ----------
        layer : ModelLayer
            Layer to be transformed.
        expand : str, pl.Expr or constant
            Displacement in the longitudinal direction (nm).
        twist : str, pl.Expr or constant
            Displacement in the angular direction (degree).
        dilate : str, pl.Expr or constant
            Displacement from the center (nm).
        """
        layer = assert_layer(layer, self.parent_viewer)
        new_model = _get_shifted_model(layer, expand, twist, dilate)
        layer.molecules = new_model.to_molecules(
            layer.source_spline, layer.molecules.features
        )
        return _set_simulation_model(layer, new_model)


def _normalize_expression(expr: Any) -> pl.Expr:
    if isinstance(expr, pl.Expr):
        return expr
    elif isinstance(expr, str):
        out = ExprStr(expr, POLARS_NAMESPACE).eval()
        if not isinstance(out, pl.Expr):
            return pl.repeat(float(out), pl.len())
        return out
    else:
        return pl.repeat(float(expr), pl.len())


def _get_simulation_model(layer: MoleculesLayer) -> CylinderModel:
    out = layer.metadata.get(SIMULATION_MODEL_KEY)
    if out is None:
        raise ValueError("No simulation model is associated with this layer.")
    return out


def _set_simulation_model(layer: MoleculesLayer, model: CylinderModel):
    layer.metadata[SIMULATION_MODEL_KEY] = model


def _fill_shift(yrange, arange, val: float, shape):
    shift = np.zeros(shape, dtype=np.float32)
    ysl = slice(*yrange)
    asl = slice(*arange)
    shift[ysl, asl] = val
    return shift, indexer[ysl, asl]


def _norm_components(components) -> list[tuple[str, Path]]:
    out = []
    if not components:
        raise ValueError(
            "No component is added. Add sets of molecules and template images to "
            "the component list."
        )
    for obj, path in components:
        if isinstance(obj, MoleculesLayer):
            name = obj.name
        elif isinstance(obj, str):
            name = obj
        else:
            raise ValueError(f"Invalid component type: {obj}")
        out.append((name, Path(path)))
    return out


class _ComponentInfo(NamedTuple):
    """A component of the simulation."""

    layer: str
    template: Path
    count: int
    template_2d_intensity: float  # see `_template_2d_intensity_of`


def _template_2d_intensity_of(path: str | Path) -> float:
    """The 2D intensity of a template.

    The mean of the maximum values of the projections of the template (see
    `mean_projection_max`) per `TEMPLATE_2D_INTENSITY_SCALE` nm/pixel. It is computed
    at `_TEMPLATE_2D_INTENSITY_COMPUTE_SCALE` nm/pixel and converted assuming that it
    is inversely proportional to the pixel size, because the computation at 0.1
    nm/pixel takes a few seconds even for a template of 10 nm.
    """
    template = pipe.from_file(path).provide(_TEMPLATE_2D_INTENSITY_COMPUTE_SCALE)
    factor = _TEMPLATE_2D_INTENSITY_COMPUTE_SCALE / TEMPLATE_2D_INTENSITY_SCALE
    return mean_projection_max(template) * factor


def _template_2d_intensity(components: list[_ComponentInfo]) -> float:
    """The template 2D intensity of the simulation, the unit of the noise.

    The 2D intensities of the templates weighted by the number of the molecules.
    """
    counts = np.array([c.count for c in components], dtype=np.float64)
    if counts.sum() == 0:
        raise ValueError("No molecule to simulate.")
    values = np.array([c.template_2d_intensity for c in components])
    return float(np.dot(counts, values) / counts.sum())


def _write_simulation_info(
    save_dir: Path,
    *,
    scale: nm,
    components: list[_ComponentInfo],
    images: dict[str, float],
    tilt_range: tuple[float, float],
    ctf: "CTFDict | None",
    bfactor: float,
    bfactor_increment: float,
    seed: int | None,
    light_background: bool,
) -> Path:
    """Write the information of the simulated tilt series.

    `images` is the mapping from the image file names to the relative noise SDs.
    """
    from cylindra import __version__

    info = {
        "cylindra_version": __version__,
        "scale": float(scale),
        "template_2d_intensity": _template_2d_intensity(components),
        "template_2d_intensity_scale": TEMPLATE_2D_INTENSITY_SCALE,
        "components": [
            {
                "layer": c.layer,
                "template": c.template.as_posix(),
                "count": int(c.count),
                "template_2d_intensity": float(c.template_2d_intensity),
            }
            for c in components
        ],
        "tilt_range": [float(t) for t in tilt_range],
        "ctf": None if ctf is None else {k: _as_builtin(v) for k, v in ctf.items()},
        "bfactor": float(bfactor),
        "bfactor_increment": float(bfactor_increment),
        "seed": None if seed is None else int(seed),
        "light_background": bool(light_background),
        "images": {
            name: {"noise_sd_relative": float(sd)} for name, sd in images.items()
        },
    }
    path = save_dir / SIMULATION_INFO_NAME
    path.write_text(json.dumps(info, indent=2))
    return path


def _as_builtin(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def _read_template_2d_intensity(path: str | Path) -> float:
    """Read the template 2D intensity of a tilt series saved by `simulate_tilt_series`.

    The value is read from "simulation-info.json" in the same directory, which must
    list the tilt series image. The template 2D intensity does not depend on the pixel
    size of the tilt series, so the value can also be used for binned images.
    """
    path = Path(path)
    info_path = path.parent / SIMULATION_INFO_NAME
    if not info_path.exists():
        raise ValueError(
            f"{info_path.as_posix()} does not exist, so the template 2D intensity of "
            f"{path.name} is unknown. Please give `template_2d_intensity`."
        )
    info = json.loads(info_path.read_text())
    if path.name not in info.get("images", {}):
        raise ValueError(
            f"{path.name} was not saved by the simulation described in "
            f"{info_path.as_posix()}. Please give `template_2d_intensity`."
        )
    ref_scale = info.get("template_2d_intensity_scale")
    if ref_scale is None or not np.isclose(ref_scale, TEMPLATE_2D_INTENSITY_SCALE):
        raise ValueError(
            f"The template 2D intensity in {info_path.as_posix()} is defined at "
            f"{ref_scale} nm/pixel, not at {TEMPLATE_2D_INTENSITY_SCALE} nm/pixel. "
            "Please give `template_2d_intensity`."
        )
    value = float(info["template_2d_intensity"])
    _Logger.print(f"Template 2D intensity: {value:.4g} (from {info_path.name})")
    return value


def _read_degrees_and_ctf(
    path: str | Path, ntilts: int
) -> "tuple[NDArray[np.float64], TiltSeriesCTF | None]":
    """Read the tilt angles of the projections and the CTF left in the tilt images.

    They are read from the JSON file saved by `simulate_tilt_series` with the image. The
    CTF is None if it was not simulated or already corrected.
    """
    path = Path(path)
    json_path = path.with_suffix(".json")
    if not json_path.exists():
        raise ValueError(
            f"{json_path.as_posix()} does not exist, so the tilt angles and the CTF "
            f"parameters of {path.name} are unknown. Please use the tilt series saved "
            "by `simulate_tilt_series`."
        )
    ts = read_tilt_series(json_path)
    if ts.ntilts != ntilts:
        raise ValueError(
            f"{path.name} has {ntilts} images, but {json_path.name} has {ts.ntilts} "
            "tilt angles."
        )
    shift = np.abs(ts.sample_translations).max()
    if not np.allclose(ts.tilt_axis_angle, 0) or shift > ts.scale:
        raise ValueError(
            f"{path.name} is not projected around the y axis. Please use "
            "`open_tilt_series` to open tilt series that need the alignment."
        )
    # the tilt angles in the file are inverted, see `_simulated_tilt_series`
    return 0.0 - np.asarray(ts.tilt_angles), ts.ctf


def _noise_sd(
    template_2d_intensity: float, noise_sd_relative: float, scale: nm
) -> float:
    """Absolute standard deviation of the noise of the images of pixel size `scale`.

    A projection is the sum of the voxel values along the beam, so the signal per pixel
    is proportional to `1 / scale`. For the same electron dose, the SD of the white
    noise per pixel is proportional to `1 / scale**2`.
    """
    if noise_sd_relative < 0:
        raise ValueError(
            f"noise_sd_relative must be non-negative, got {noise_sd_relative}."
        )
    if noise_sd_relative > 0 and not template_2d_intensity > 0:
        raise ValueError(
            "template_2d_intensity must be positive to add noise, got "
            f"{template_2d_intensity}."
        )
    factor = (TEMPLATE_2D_INTENSITY_SCALE / scale) ** 2
    return template_2d_intensity * noise_sd_relative * factor


class _NoiseInfo(NamedTuple):
    """Result of `estimate_noise_from_tilt_series`."""

    noise_sd_relative: float
    noise_sd_relative_error: float
    noise_sd_relative_per_tilt: NDArray[np.float64]  # NaN if no signal was detected
    bfactor: float  # nm^2, of the first image
    bfactor_error: float
    bfactor_intercept: float  # nm^2, of the line fitted to `bfactor_per_tilt`
    bfactor_increment: float  # nm^2, from the first to the last image
    bfactor_increment_error: float
    bfactor_per_tilt: NDArray[np.float64]  # NaN if it could not be determined
    bfactor_per_tilt_error: NDArray[np.float64]
    rank: NDArray[np.float64]  # order of the acquisition, 0 (first) to 1 (last)
    tilt_angles: NDArray[np.float64]
    freq: NDArray[np.float64]  # 1/nm
    signal_decay: NDArray[np.float64]  # relative signal amplitude at `freq`
    signal_decay_error: NDArray[np.float64]
    signal_decay_fit: NDArray[np.float64]  # expected from the B-factors
    is_light_background: bool
    has_ctf: bool
    thon_rings: ThonRingFit | None  # None if the Thon rings were not detected


def _signal_decay(
    stats: RingStatistics, est: TiltNoiseEstimate
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Signal amplitudes of each frequency relative to the amplitudes of `est`.

    The average of all the tilts, its error and the value expected from the B-factors.
    """
    amp = np.nan_to_num(est.amplitude)[:, np.newaxis]
    weight = 1 / np.nan_to_num(est.noise_sd, nan=np.inf)[:, np.newaxis] ** 2
    info = amp**2 * stats.model * weight
    info_sum = info.sum(axis=0)
    info_sum = np.where(info_sum > 0, info_sum, np.nan)
    bfactors = est.bfactor + est.bfactor_increment * est.rank
    fit = np.exp(-bfactors[:, np.newaxis] * stats.freq**2 / 4)
    return (
        (amp * stats.cross * weight).sum(axis=0) / info_sum,
        1 / np.sqrt(info_sum),
        (info * fit).sum(axis=0) / info_sum,
    )


def _estimate_noise(
    source: "TiltSeriesSource",
    components: "list[tuple[Molecules, NDArray[np.float32]]]",
    infos: list[_ComponentInfo],
    resolution_range: tuple[nm, nm] = (2.0, 20.0),
) -> _NoiseInfo:
    """Estimate the noise level of the simulation that reproduces the tilt series."""
    res_min, res_max = sorted(resolution_range)
    if res_min <= 0:
        raise ValueError(f"Resolution must be positive, got {resolution_range}.")
    # noise SD for noise_sd_relative = 1, when the signal amplitude is 1
    unit = _noise_sd(_template_2d_intensity(infos), 1.0, source.scale)
    stats = ring_statistics(source, components, (1 / res_max, 1 / res_min))
    tilt_angles = np.asarray(source.tilt_series.tilt_angles, dtype=np.float64)
    est = estimate_noise(stats, tilt_angles)
    if not est.is_detected:
        raise ValueError(
            "The signal of the molecules was not detected in the tilt images. Please "
            "check if the molecules are aligned to the structures in the tomogram and "
            "the CTF parameters of the tilt series are correct."
        )
    decay, decay_error, decay_fit = _signal_decay(stats, est)
    rings = fit_thon_rings(source)
    return _NoiseInfo(
        noise_sd_relative=est.noise_to_signal / unit,
        noise_sd_relative_error=est.noise_to_signal_error / unit,
        noise_sd_relative_per_tilt=est.noise_to_signal_per_tilt / unit,
        bfactor=est.bfactor if rings is None else rings.bfactor,
        bfactor_error=est.bfactor_error if rings is None else rings.bfactor_error,
        bfactor_intercept=est.bfactor,
        bfactor_increment=est.bfactor_increment,
        bfactor_increment_error=est.bfactor_increment_error,
        bfactor_per_tilt=est.bfactor_per_tilt,
        bfactor_per_tilt_error=est.bfactor_per_tilt_error,
        rank=est.rank,
        tilt_angles=tilt_angles,
        freq=stats.freq,
        signal_decay=decay,
        signal_decay_error=decay_error,
        signal_decay_fit=decay_fit,
        is_light_background=est.sign < 0,
        has_ctf=source.tilt_series.ctf is not None,
        thon_rings=rings,
    )


def _noise_title(noise_sd_relative: float) -> str:
    return f"Relative noise S.D. = {noise_sd_relative:.2f}"


def _add_noise(
    ts: ip.ImgArray, sd: float, rng: ip.random.ImageGenerator
) -> ip.ImgArray:
    """Add Gaussian noise of standard deviation `sd` to the tilt series."""
    if sd < 1e-6:
        return ts
    return ts + rng.normal(scale=sd, size=ts.shape, axes=ts.axes)


@thread_worker.callback
def _on_radon_finished(
    ts: ip.ImgArray,
    degrees: np.ndarray,
    ctf_model: CTFModel | None = None,
):
    import matplotlib.pyplot as plt

    on_ctf_finished(ctf_model=ctf_model, scale=ts.scale.x)
    with _Logger.set_plt():
        n_tilt = len(degrees)
        if n_tilt < 3:
            deg_indices = list(range(n_tilt))
        else:
            deg_indices = [0, n_tilt // 2, -1]
        _, ny, nx = ts.shape
        n_deg = len(deg_indices)
        if nx < ny:
            ysize = max(4 / nx * ny, 4)
            _, axes = plt.subplots(nrows=1, ncols=n_deg, figsize=(12, ysize))
        else:
            xsize = max(4 / ny * nx, 4)
            _, axes = plt.subplots(nrows=n_deg, ncols=1, figsize=(xsize, 12))
        axes: list[plt.Axes]
        vmin, vmax = ts.min(), ts.max()
        for i, idx in enumerate(deg_indices):
            axes[i].imshow(ts[idx], cmap="gray", vmin=vmin, vmax=vmax)
            axes[i].set_title(f"deg = {degrees[idx]:.1f}")
            axes[i].set_axis_off()
        plt.tight_layout()
        plt.show()


@thread_worker.callback
def _on_back_projection_finished(rec: ip.ImgArray, title: str):
    import matplotlib.pyplot as plt

    with _Logger.set_plt():
        plt.imshow(rec, cmap="gray")
        plt.title(title)
        plt.tight_layout()
        plt.show()


@thread_worker.callback
def _on_noise_estimated(info: _NoiseInfo):
    import matplotlib.pyplot as plt

    _Logger.print_html("<b>Noise level and B-factor of the tilt series</b>")
    _Logger.print_html(
        f"noise_sd_relative = <b>{info.noise_sd_relative:.2f}</b> "
        f"&plusmn; {info.noise_sd_relative_error:.2f}<br>"
        f"bfactor = <b>{info.bfactor:.1f}</b> "
        f"&plusmn; {info.bfactor_error:.1f} nm<sup>2</sup><br>"
        f"bfactor_increment = <b>{info.bfactor_increment:.1f}</b> "
        f"&plusmn; {info.bfactor_increment_error:.1f} nm<sup>2</sup>"
    )
    if not info.has_ctf:
        _Logger.warning(
            "The tilt series has no CTF parameters, so the CTF was not considered. The "
            "noise level is overestimated if the tilt images are affected by the CTF."
        )
    if info.thon_rings is None:
        _Logger.warning(
            "Thon rings were not detected in the tilt image closest to 0 degree. "
            "`bfactor` was determined from the molecules instead, which may be larger "
            "than the actual value due to the difference from the templates."
        )
    if not info.is_light_background:
        _Logger.warning(
            "The molecules are bright in the tilt images. The molecules may not be "
            "aligned well, unless the contrast of the tilt images is inverted."
        )
    with _Logger.set_plt():
        _, axes = plt.subplots(nrows=2, ncols=2, figsize=(9, 7))
        axes = axes.ravel()
        plt.sca(axes[0])
        plt.plot(info.tilt_angles, info.noise_sd_relative_per_tilt, "o", ms=4)
        plt.axhline(info.noise_sd_relative, color="gray", ls="--")
        plt.ylim(bottom=0)
        plt.xlabel("Tilt angle (deg)")
        plt.ylabel("Relative noise S.D.")
        plt.sca(axes[1])
        bfactors, errors = info.bfactor_per_tilt, info.bfactor_per_tilt_error
        plt.errorbar(info.rank, bfactors, errors, fmt="o", ms=4, elinewidth=0.8)
        line = info.bfactor_intercept + info.bfactor_increment * np.array([0.0, 1.0])
        plt.plot([0, 1], line, color="gray", ls="--")
        # tilts of weak signals should not determine the range
        ymax = max(np.nanmax(bfactors, initial=0.0), line[1], 10.0)
        plt.ylim(min(np.nanmin(bfactors, initial=0.0), 0.0) - ymax * 0.1, ymax * 1.1)
        plt.xlabel("Order of acquisition (0: first, 1: last)")
        plt.ylabel("B-factor (nm$^2$)")
        plt.sca(axes[2])
        plt.errorbar(
            info.freq, info.signal_decay, info.signal_decay_error, fmt="o", ms=4
        )
        plt.plot(info.freq, info.signal_decay_fit, color="gray", ls="--")
        plt.xlabel("Spatial frequency (1/nm)")
        plt.ylabel("Relative signal amplitude")
        plt.sca(axes[3])
        if (rings := info.thon_rings) is None:
            plt.axis("off")
        else:
            plt.errorbar(
                rings.freq, rings.contrast, rings.contrast_error, fmt="o", ms=4
            )
            freq = np.linspace(0, rings.freq.max(), 100)
            plt.plot(freq, rings.contrast_at(freq), color="gray", ls="--")
            plt.title(f"Thon rings at {rings.tilt_angle:.1f} deg")
            plt.xlabel("Spatial frequency (1/nm)")
            plt.ylabel("Contrast / background")
        plt.tight_layout()
        plt.show()


def _simulated_tilt_series(
    degrees: NDArray[np.floating],
    scale: nm,
    image_shape: tuple[int, int],
    ctf: "TiltSeriesCTF | None" = None,
) -> "TiltSeries":
    """The tilt series of the projections of `project_molecules`.

    The tilt series reproduces the simulated tomogram if opened with `tomo_hand=-1`.
    """
    from acryo.projection import TiltSeries

    # The tomogram is mirrored along the z axis if `tomo_hand=-1`, which inverts the
    # tilt angles. The simulator projects the center of the tomogram to the pixel
    # `(n - 1) / 2` of the tilt images, while the tilt series projects it to `n // 2`.
    # With the translation, the origin of the tilt series is the center of the
    # simulated tomogram, which is the default origin of `open_tilt_series`.
    center_shift = np.array([(n - 1) / 2 - n // 2 for n in image_shape]) * scale
    return TiltSeries(
        tilt_angles=-np.asarray(degrees, dtype=np.float64),
        tilt_axis_angle=0.0,
        sample_translations=np.tile(center_shift, (len(degrees), 1)),
        scale=scale,
        ctf=ctf,
    )


def _flip_phase(
    tilt_images: ip.ImgArray, degrees: NDArray[np.floating], ctf: "TiltSeriesCTF"
) -> ip.ImgArray:
    """Correct the CTF of the projections of `project_molecules` by phase flipping.

    The phase is flipped with the defocus at each position of the tilt images, in the
    same way as `open_tilt_series`.
    """
    from acryo.projection import TiltImagePreprocessor

    scale = tilt_images.scale.x
    images = np.asarray(tilt_images)
    ts = _simulated_tilt_series(degrees, scale, images.shape[1:], ctf=ctf)
    # only corrects the CTF (high=1.0 keeps the corners of the Fourier space)
    preprocessor = TiltImagePreprocessor(
        high=1.0,
        subtract_background=False,
        normalize=False,
        filters=(ts.ctf_correction(),),
    )
    out = compute(*[delayed(preprocessor)(im, i, scale) for i, im in enumerate(images)])
    # the preprocessor subtracts the mean
    out = np.stack(out) + images.mean(axis=(1, 2), keepdims=True)
    return ip.asarray(out, like=tilt_images)


def _back_project(
    tilt_images: ip.ImgArray,
    degrees: NDArray[np.floating],
    scale: nm,
    height: int,
) -> ip.ImgArray:
    """Reconstruct the tomogram from the projections of the simulator.

    The tilt images must be projected around the y axis as in `project_molecules`.
    The tomogram is reconstructed by direct Fourier inversion
    (`acryo.projection.reconstruct_tomogram`), and its voxel `i` is at `i * scale` in
    the simulated tomogram for any shape.
    """
    from acryo.projection import reconstruct_tomogram

    images = np.array(tilt_images, dtype=np.float32)  # copy
    images -= images.mean(axis=(1, 2), keepdims=True)
    shape = (height, *images.shape[1:])
    tilt_series = _simulated_tilt_series(degrees, scale, images.shape[1:])
    # The tilt series is of the tomogram mirrored along the z axis (`tomo_hand=-1`),
    # and its origin is the center `(n - 1) / 2` of the simulated tomogram, while the
    # voxel `i` of `reconstruct_tomogram` is at `i - n // 2` from the origin.
    offset = np.array(shape) // 2 - (np.array(shape) - 1) / 2
    to_tomo = np.diag([-1.0, 1.0, 1.0, 1.0])
    to_tomo[:3, 3] = -offset * scale
    tilt_series = tilt_series.replace(levelled2tomo=to_tomo @ tilt_series.levelled2tomo)
    tomogram = reconstruct_tomogram(tilt_series, images, shape, dtype=np.float32)
    return ip.asarray(tomogram, axes="zyx").set_scale(zyx=scale, unit="nm")


def _write_tilt_series_defaults(save_dir: Path, scale: nm, height: nm) -> Path:
    """Write the default settings to open the simulated tilt series.

    The pixel size, the handedness and the height of the simulated tomogram are
    determined by the simulation, so they are used by the "Scan" button of the dialog
    of `open_tilt_series`.
    """
    path = save_dir / TOMOGRAM_DEFAULTS_PATH_NAME
    path.write_text(
        f"scale = {float(scale)!r}\n"
        "\n"
        "[tilt_series]\n"
        "tomo_hand = -1\n"
        f"tomo_height = {round(float(height), 4)!r}\n"
    )
    return path


def _norm_save_dir(save_dir) -> Path:
    save_dir = Path(save_dir)
    if save_dir.suffix:
        raise ValueError(f"{save_dir.as_posix()} is not a directory.")

    # add noise and save image
    if not save_dir.exists():
        save_dir.mkdir()
        _Logger.print(f"Directory created at {save_dir}.")
    return save_dir


@setup_function_gui(Simulator.expand)
@setup_function_gui(Simulator.twist)
@setup_function_gui(Simulator.dilate)
def _fetch_shape(self: Simulator, gui: FunctionGui):
    @gui.layer.changed.connect
    def _on_layer_change(layer: MoleculesLayer | None):
        if layer is None:
            return
        df = layer.molecules.features
        try:
            nth = df[Mole.nth].n_unique()
            npf = df[Mole.pf].n_unique()
            if len(df) != nth * npf:
                raise ValueError
        except (KeyError, ValueError):
            gui.yrange.enabled = gui.arange.enabled = False
        else:
            gui.yrange.enabled = gui.arange.enabled = True
            gui.yrange.min = df[Mole.nth].min()
            gui.yrange.max = df[Mole.nth].max() + 1
            gui.arange.min = df[Mole.pf].min()
            gui.arange.max = df[Mole.pf].max() + 1
            gui.yrange.value = (gui.yrange.min, gui.yrange.max)
            gui.arange.value = (gui.arange.min, gui.arange.max)

    _on_layer_change(gui.layer.value)


def _local_transform(
    transformer: Callable[
        [CylinderModel, float, CylindricSliceConstructor], CylinderModel
    ],
    layer: MoleculesLayer,
    by: float,
    yrange: tuple[int, int],
    arange: tuple[int, int],
    allev: bool,
) -> tuple[CylSpline, CylinderModel]:
    model = _get_simulation_model(layer)
    spl = layer.source_spline
    if spl is None:
        raise ValueError("No spline is associated with this layer.")
    shift, indexer = _fill_shift(yrange, arange, by, model.shape)
    new_model = transformer(model, by, indexer)
    if allev:
        new_model = new_model.alleviate(shift != 0)
    return spl, new_model


@impl_preview(Simulator.expand, auto_call=True)
def _preview_local_expand(
    self: Simulator,
    layer: MoleculesLayer,
    by: float,
    yrange: tuple[int, int],
    arange: tuple[int, int],
    allev: bool,
):
    spl, model = _local_transform(
        CylinderModel.expand, layer, by, yrange, arange, allev
    )
    yield from _select_molecules(layer, yrange, arange, model, spl)


@impl_preview(Simulator.twist, auto_call=True)
def _preview_local_twist(
    self: Simulator,
    layer: MoleculesLayer,
    by: float,
    yrange: tuple[int, int],
    arange: tuple[int, int],
    allev: bool,
):
    spl, model = _local_transform(CylinderModel.twist, layer, by, yrange, arange, allev)
    yield from _select_molecules(layer, yrange, arange, model, spl)


@impl_preview(Simulator.dilate, auto_call=True)
def _preview_local_dilate(
    self: Simulator,
    layer: MoleculesLayer,
    by: float,
    yrange: tuple[int, int],
    arange: tuple[int, int],
    allev: bool,
):
    spl, model = _local_transform(
        CylinderModel.dilate, layer, by, yrange, arange, allev
    )
    yield from _select_molecules(layer, yrange, arange, model, spl)


@impl_preview(Simulator.displace, auto_call=True)
def _preview_displace(self, layer: MoleculesLayer, expand, twist, dilate):
    try:
        new_model = _get_shifted_model(layer, expand, twist, dilate)
    except Exception:
        yield
        return
    old_data = layer.data
    layer.data = new_model.to_molecules(layer.source_spline).pos
    yield
    layer.data = old_data


def _get_shifted_model(layer: MoleculesLayer, expand, twist, dilate):
    spl = layer.source_spline
    if spl is None:
        raise ValueError("No spline is associated with this layer.")
    model = _get_simulation_model(layer)
    df = layer.molecules.features
    shifts = list[NDArray[np.floating]]()
    for dx in [dilate, expand, twist]:
        _dx = _normalize_expression(dx)
        _shift = df.select(_dx).to_series().to_numpy()
        shifts.append(_shift.reshape(model.shape))
    shifts = np.stack(shifts, axis=2)
    shifts[:, :, 2] = np.deg2rad(shifts[:, :, 2])
    return model.add_shift(shifts)


def _select_molecules(
    layer: MoleculesLayer,
    yrange: tuple[int, int],
    arange: tuple[int, int],
    model: CylinderModel,
    spl: CylSpline,
):
    out = model.to_molecules(spl)
    layer.data = out.pos
    if_select = (
        out.features.select(
            pl.col(Mole.nth).is_between(*yrange, closed="left")
            & pl.col(Mole.pf).is_between(*arange, closed="left"),
        )
        .to_series()
        .to_numpy()
    )
    layer.selected_data = np.where(if_select)[0]
    layer.refresh()
    yield
    layer.data = layer.molecules.pos
    layer.selected_data = {}


def _make_simulated_mole_name(viewer: "napari.Viewer"):
    num = 0
    name = "Mole(Sim)"
    existing_names = {layer.name for layer in viewer.layers}
    while f"{name}-{num}" in existing_names:
        num += 1
    return f"{name}-{num}"


class _CTFInputTuple(NamedTuple):
    ctf_model: CTFModel | None = None
    kv: float | None = None
    corrected: bool = False

    @classmethod
    def from_dict(cls, ctf: dict | None) -> "_CTFInputTuple":
        if ctf is None:
            return cls()
        ctf = ctf.copy()
        correction_method = ctf.pop("correct", "phaseflip")
        if correction_method not in ("none", "phaseflip"):
            raise ValueError(f"Unknown CTF correction method: {correction_method}")
        return cls(
            ctf_model=CTFModel.from_kv(**ctf),
            kv=float(ctf["kv"]),
            corrected=correction_method == "phaseflip",
        )

    def with_bfactor(self, bfactor: float) -> CTFModel | None:
        """CTF model with the B-factor, for plotting."""
        if self.ctf_model is None:
            return None
        return replace(self.ctf_model, bfactor=bfactor)

    def tilt_series_ctf(self, ntilts: int) -> "TiltSeriesCTF":
        """CTF parameters of the tilt images, at the center of the tomogram."""
        from acryo.ctf import TiltSeriesCTF

        return TiltSeriesCTF(
            defocus_u=np.full(ntilts, self.ctf_model.defocus, dtype=np.float64),
            voltage=self.kv,
            spherical_aberration=self.ctf_model.spherical_aberration,
            amplitude_contrast=self.ctf_model.amplitude,
        )

    def remaining_ctf(self, ntilts: int) -> "TiltSeriesCTF | None":
        """CTF parameters of the CTF left in the simulated tilt images, if any."""
        if self.ctf_model is None or self.corrected:
            return None
        return self.tilt_series_ctf(ntilts)

    def recover(self, img: ip.ImgArray, degrees: NDArray[np.floating]) -> ip.ImgArray:
        """Correct the CTF of the projections of `project_molecules`, if needed."""
        if self.ctf_model is None or not self.corrected:
            return img
        return _flip_phase(img, degrees, self.tilt_series_ctf(len(degrees)))
