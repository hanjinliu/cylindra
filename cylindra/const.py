from __future__ import annotations

from enum import Enum
from types import SimpleNamespace

import polars as pl

nm = float  # type alias for nanometer
pf = float  # type alias for protofilament numbering

# Constant strings for layer names and metadata keys
WORKING_LAYER_NAME = "Drawing Layer"
SELECTION_LAYER_NAME = "Splines"
ALN_SUFFIX = "ALN"
PREVIEW_LAYER_NAME = "<Preview>"
LANDSCAPE_PREFIX = "Landscape_"
SPLINE_ID = "spline-id"
IS_SEGMENT = "is-segment"
SEAM_SEARCH_RESULT = "seam-search-result"
ANNEALING_RESULT = "annealing-result"
INTERPOLATION_CHOICES = (("0 (nearest)", 0), ("1 (linear)", 1), ("3 (cubic)", 3))


class strEnum(Enum):
    """Enum with string values"""

    def __str__(self):
        return self.value

    def __eq__(self, other):
        if isinstance(other, str):
            return self.value == other
        return super().__eq__(other)


class Ori(strEnum):
    """Orientations"""

    none = "none"
    PlusToMinus = "PlusToMinus"
    MinusToPlus = "MinusToPlus"

    @classmethod
    def invert(cls, ori: Ori, allow_none: bool = True) -> Ori:
        """Invert orientation.

        Parameters
        ----------
        ori : Ori
            Ori object to be inverted.
        allow_none : bool, default True
            If true, convert ``Ori.none`` into ``Ori.none``. Raise an error
            otherwise.

        Returns
        -------
        Ori
            Inverted ``Ori`` object.
        """
        if ori == Ori.PlusToMinus:
            out = Ori.MinusToPlus
        elif ori == Ori.MinusToPlus:
            out = Ori.PlusToMinus
        else:
            if allow_none:
                out = Ori.none
            else:
                raise ValueError(f"{ori} cannot be inverted.")
        return out


class ExtrapolationMode(strEnum):
    """Extrapolation mode for splines."""

    default = "default"
    linear = "linear"


class PropertyNames(SimpleNamespace):
    """Header names for result table of local properties."""

    spline_id = "spline-id"
    pos_id = "pos-id"
    spl_dist = "spl_dist"
    """Distance (nm) along the spline from the start."""
    spl_pos = "spl_pos"
    """Position parameter along the spline (0=start, 1=end)."""
    rise = "rise_angle"
    """Rise angle (degrees) of the lattice."""
    rise_length = "rise_length"
    """Rise length (nm) of the lattice."""
    pitch = "pitch"
    """Pitch of the lattice."""
    spacing = "spacing"
    """Longitudinal spacing of the lattice."""
    twist = "twist"
    """Twist angle (degrees) of the lattice."""
    skew = "skew_angle"
    """Skew angle (degrees) of the lattice."""
    npf = "npf"
    """Number of protofilaments (npf) of the lattice."""
    radius = "radius"
    """Radius (nm) of the lattice."""
    orientation = "orientation"  # global only
    """Orientation (MinusToPlus or PlusToMinus) of the lattice."""
    phase_h = "phase_h"  # global only
    """Phase (degrees) of the CFT peak of the protofilaments at the spline center."""
    phase_v = "phase_v"  # global only
    """Phase (degrees) of the CFT peak of the pitch at the spline center."""
    offset_radial = "offset_radial"  # global only
    offset_axial = "offset_axial"  # global only
    offset_angular = "offset_angular"  # global only
    start = "start"
    """Start number of the lattice."""
    moire_period = "moire_period"
    """Moire period of the lattice."""
    spline_tilt_angle = "spline_tilt_angle"
    """Angle (degrees) between the tilt axis and the spline."""


class FileFilter(SimpleNamespace):
    """File dialog filter strings"""

    IMAGE = "Tomograms (*.mrc *.rec *.tif *.tiff *.map);;All files (*)"
    PNG = "PNG (*.png *.jpg);;All files (*)"
    JSON = "JSON (*.json *.txt);;All files (*)"
    PROJECT = "Project file (project.json *.tar *.zip);;All files (*)"
    CSV = "CSV (*.csv *.txt *.dat);;All files (*)"
    DIRECTORY = "New directory (*)"
    MOLE = "Molecules (*.csv *.txt *.dat *.parquet);;All files (*)"
    PY = "Python (*.py);;All files (*)"
    MOD = "Model files (*.mod);;All files (*)"
    STAR = "STAR files (*.star);;All files (*)"
    STAR_JOB = "RELION job files (job.star);;All files (*)"
    PDB = "PDB files (*.pdb);;All files (*)"
    EDF = "IMOD project file (*.edf);;All files (*)"
    TILT_SERIES = "Tilt series (*.json *.edf *.xml *.star);;All files (*)"


class Mode(SimpleNamespace):
    """Padding mode used in scipy.ndimage."""

    grid_wrap = "grid-wrap"
    wrap = "wrap"
    reflect = "reflect"
    mirror = "mirror"
    constant = "constant"
    nearest = "nearest"
    grid_constant = "grid-constant"


class MoleculesHeader(SimpleNamespace):
    """Feature header names for Molecules."""

    nth = "nth"  # n-th molecule of a protofilament
    pf = "pf-id"  # protofilament ID
    isotype = "isotype-id"
    template = "template-id"
    score = "score"  # alignment score
    spacing = PropertyNames.spacing  # interval between two molecules
    twist = PropertyNames.twist  # twist between two molecules
    skew = PropertyNames.skew  # skew tilt angle between two molecules
    rise = PropertyNames.rise  # rise angle between two molecules
    lateral_interval = "lateral-interval"  # lateral interval between two molecules
    radius = "radius"  # distance between the molecule and the spline
    curve_index = "curve-index"  # curve index (1 is the inside of curve)
    inter_pf_angle = "inter-pf-angle"  # inter-protofilament angle
    elev_angle = "elevation-angle"  # elevation angle between molecules
    spline_id = "spline-id"  # ID of the spline the molecule is associated with
    position = "position-nm"  # position of the molecule along the spline
    id = "molecules-id"
    image = "image-id"
    z = "z"
    y = "y"
    x = "x"
    zvec = "zvec"
    yvec = "yvec"
    xvec = "xvec"


class EulerAxes(strEnum):
    """Sequence of Euler angles."""

    xyz = "xyz"
    yzx = "yzx"
    zxy = "zxy"
    xzy = "xzy"
    yxz = "yxz"
    zyx = "zyx"
    xyx = "xyx"
    xzx = "xzx"
    yxy = "yxy"
    yzy = "yzy"
    zxz = "zxz"
    zyz = "zyz"
    XYZ = "XYZ"
    YZX = "YZX"
    ZXY = "ZXY"
    XZY = "XZY"
    YXZ = "YXZ"
    ZYX = "ZYX"
    XYX = "XYX"
    XZX = "XZX"
    YXY = "YXY"
    YZY = "YZY"
    ZXZ = "ZXZ"
    ZYZ = "ZYZ"


def get_versions() -> dict[str, str]:
    """Return version info of relevant libraries."""
    import dask
    import impy as ip
    import magicclass as mcls
    import magicgui
    import napari
    import numpy as np

    from cylindra import __version__

    return {
        "cylindra": __version__,
        "numpy": np.__version__,
        "impy": ip.__version__,
        "magicgui": magicgui.__version__,
        "magicclass": mcls.__version__,
        "napari": napari.__version__,
        "dask": dask.__version__,
    }


class SplineColor(SimpleNamespace):
    """Color of spline used in the 2D/3D canvas."""

    DEFAULT = [0.0, 0.0, 1.0, 1.0]
    SELECTED = [0.8, 0.0, 0.5, 1.0]
    SEGMENT = [1.0, 1.0, 0.0, 1.0]


class ImageFilter(strEnum):
    """Available filters for the reference image."""

    Lowpass = "Lowpass"
    Gaussian = "Gaussian"
    DoG = "DoG"
    LoG = "LoG"


_POLARS_DTYPES = {
    PropertyNames.npf: pl.UInt8,
    PropertyNames.start: pl.Int8,
    PropertyNames.orientation: pl.Utf8,
    PropertyNames.spline_id: pl.UInt16,
    MoleculesHeader.image: pl.UInt16,
}


POLARS_INTEGER_DTYPES = (
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
)

POLARS_FLOAT_DTYPES = (pl.Float32, pl.Float64)
POLARS_NUMERIC_DTYPES = (pl.Decimal,) + POLARS_INTEGER_DTYPES + POLARS_FLOAT_DTYPES


def cast_dataframe(df: pl.DataFrame) -> pl.DataFrame:
    """Cast the dataframe to the appropriate dtype based on the columns."""
    out = list[pl.Expr]()
    for cname in df.columns:
        if dtype := _POLARS_DTYPES.get(cname, None):
            out.append(pl.col(cname).cast(dtype))
        elif df[cname].dtype in POLARS_FLOAT_DTYPES:
            out.append(pl.col(cname).cast(pl.Float32))
    return df.with_columns(out)
