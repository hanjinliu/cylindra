import io
import json
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, Field

from cylindra.project._json import project_json_encoder
from cylindra.project._utils import get_project_file

PathLike = Path | str


class BaseProject(BaseModel):
    """The basic project class."""

    datetime: str
    version: str
    dependency_versions: dict[str, str]
    project_path: Path | None = None

    def _post_init(self):
        pass

    def resolve_path(self, file_dir: PathLike):
        pass

    def model_dump(self, **kwargs) -> dict[str, Any]:
        """Return a dict."""
        d = super().model_dump(**kwargs)
        d.pop("project_path")
        return d

    def to_json(self, path: "str | Path | io.IOBase") -> None:
        """Save project as a json file."""
        if isinstance(path, io.IOBase):
            return self._dump(path)
        with open(path, mode="w") as f:
            self._dump(f)
        return None

    def _dump(self, f: io.IOBase) -> None:
        """Dump the project to a file."""
        json.dump(
            self.model_dump(),
            f,
            indent=4,
            separators=(",", ": "),
            default=project_json_encoder,
        )
        return None

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.project_path!r})"

    @classmethod
    def from_file(cls, path: "str | Path") -> Self:
        """Construct a project from a file."""
        path = Path(path).absolute()
        if not path.exists():
            raise FileNotFoundError(f"Project file {path!r} does not exist.")
        if path.is_dir():
            return cls.from_json(get_project_file(path))
        elif path.suffix == ".json":
            return cls.from_json(path)
        elif path.suffix == ".tar":
            return cls.from_tar(path)
        elif path.suffix == ".zip":
            return cls.from_zip(path)
        raise ValueError(f"Cannot construct a project from {path!r}.")

    @classmethod
    def from_json(cls, path: "str | Path") -> Self:
        """Construct a project from a json file."""
        path = get_project_file(path)
        with open(str(path).strip("'").strip('"')) as f:
            js: dict = json.load(f)
        self = cls(**js, project_path=path.parent)
        self._post_init()
        self.resolve_path(path.parent)
        return self

    @classmethod
    def from_tar(cls, path: "str | Path") -> Self:
        """Construct a project from a tar file."""
        import tarfile

        with tarfile.open(path) as tar:
            f = tar.extractfile("project.json")
            js = json.load(f)
        self = cls(**js, project_path=path)
        self._post_init()
        self.resolve_path(path.parent)
        return self

    @classmethod
    def from_zip(cls, path: "str | Path") -> Self:
        """Construct a project from a zip file."""
        import tempfile
        import zipfile

        with tempfile.TemporaryDirectory() as tmpdir:
            with zipfile.ZipFile(path) as zip:
                zip.extractall(tmpdir)
            self = cls.from_json(Path(tmpdir) / "project.json")
            self.project_path = path
        return self


_void = object()


def resolve_path(
    path: str | Path | None,
    root: Path,
    *,
    default: "Path | None" = _void,
) -> "Path | None":
    """Resolve a relative path to an absolute path."""
    if path is None:
        return None
    path = Path(path)
    if path.is_absolute():
        return path
    path_joined = root / path
    if path_joined.exists():
        return path_joined
    if default is _void:
        raise ValueError(
            f"Path {path} was resolved to be {path_joined} but does not exist."
        )
    return default


class TiltSeriesInfo(BaseModel):
    """The tilt series from which the tomogram is reconstructed."""

    path: PathLike
    """Path to the tilt series file (JSON, IMOD .edf or RELION .star), or a path
    relative to the project directory if saved in the project."""
    reference: PathLike | None = None
    """Path to the coarse tomogram for visualization, or a path relative to the
    project directory if saved in the project. If None, the coarse tomogram is
    reconstructed from the tilt series when the project is opened."""
    reference_binsize: int | float
    """Bin size of the reference tomogram, which can be non-integer."""
    reference_shape: tuple[int, int, int] | None = None
    """Shape of the reference tomogram."""
    shape: tuple[int, int, int] | None = None
    """Shape of the bin-1 tomogram. If None (such as in the projects saved by
    cylindra<=1.3.2), it is the shape of the reference tomogram multiplied by its bin
    size (see `_tilt_series.reference_tomogram_shape`)."""
    tomogram_center: tuple[float, float, float]
    """Origin of the tomogram space of the tilt series in nm."""
    tomo_hand: int = -1
    """Handedness of the tomogram (1 or -1)."""
    binsizes: list[int] = Field(default_factory=lambda: [1])
    """Bin sizes available for analysis."""
    halves: Literal["odd_even", "checkerboard"] | None = None
    """Method to split the tilt series into halves for the half tomograms (see
    `Tomogram.with_halves`), or None if the tilt series is not split."""
    ctf: bool = True
    """Whether the CTF of the tilt images is corrected using the CTF parameters of the
    tilt series."""
    bfactor_increment: float = 0.0
    """Increment of the B-factor (nm^2) from the first to the last tilt image, used to
    weight the tilt images (see `Tomogram.set_bfactor_increment`)."""

    # NOTE: The files outside the project are saved with absolute paths, and the files
    # in the project with relative paths. The relative paths are not resolved here,
    # but when the project is opened, because the project may be a tar or zip file.


class MissingWedge(BaseModel):
    """The missing wedge model."""

    params: dict[str, Any]
    """
    Missing wedge parameters.
    {"min": float, "max": float} for kind = "x" or "y".
    {"xrange": {"min": float, "max": float}, "yrange": {"min": float, "max": float}}
    for kind = "dual".
    """

    kind: str = "y"

    @classmethod
    def default(self) -> Self:
        """Return the default missing wedge model."""
        return MissingWedge(params={}, kind="none")

    @classmethod
    def parse(self, obj):
        """Parse an object as a MissingWedge model."""
        if isinstance(obj, MissingWedge):
            # make a copy of the input model
            return MissingWedge(**obj.model_dump())
        elif isinstance(obj, dict):
            # must be one of the following:
            # {"kind": "none"}
            # {"kind": "x", "range": (-40, 40)}
            # {"kind": "y", "range": (-40, 40)}
            # {"kind": "dual", "xrange": (-40, 40), "yrange": (-50, 50)}
            kind = obj["kind"]
            if kind == "none":
                params = {}
            elif kind in ("x", "y"):
                _min, _max = obj["range"]
                params = {"min": _min, "max": _max}
            elif kind == "dual":
                _xrange = {"min": obj["xrange"][0], "max": obj["xrange"][1]}
                _yrange = {"min": obj["yrange"][0], "max": obj["yrange"][1]}
                params = {"xrange": _xrange, "yrange": _yrange}
            else:
                raise ValueError(f"Unknown missing wedge kind {kind!r}.")
            return MissingWedge(kind=kind, params=params)
        elif isinstance(obj, tuple | list) and len(obj) == 2:
            return MissingWedge(params={"min": obj[0], "max": obj[1]})
        elif obj is None:
            return MissingWedge.default()
        raise TypeError(f"Cannot parse {obj!r} as a MissingWedge.")

    def as_param(self):
        """As the input parameter for tomogram creation."""
        if self.kind == "none":
            return None
        elif self.kind in ("x", "y"):
            return {
                "kind": self.kind,
                "range": (self.params["min"], self.params["max"]),
            }
        elif self.kind == "dual":
            return {
                "kind": self.kind,
                "xrange": (self.params["xrange"]["min"], self.params["xrange"]["max"]),
                "yrange": (self.params["yrange"]["min"], self.params["yrange"]["max"]),
            }
        else:
            raise ValueError(f"Unknown missing wedge kind {self.kind!r}.")
