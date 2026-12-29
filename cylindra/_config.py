from __future__ import annotations

import atexit
import json
import shutil
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from functools import wraps
from pathlib import Path
from typing import Callable, Literal

from platformdirs import user_cache_dir, user_config_dir

VAR_PATH = Path(user_config_dir("variables", "cylindra"))
SETTINGS_DIR = Path(user_config_dir("settings", "cylindra"))
WORKFLOWS_DIR = Path(user_config_dir("workflows", "cylindra"))
CACHE_DIR = Path(user_cache_dir("cache", "cylindra"))
STASH_DIR = Path(user_config_dir("stash", "cylindra"))
TEMPLATE_PATH_HIST = SETTINGS_DIR / "template_path_hist.txt"
RECOVERY_PATH = SETTINGS_DIR / "last_project.zip"

USER_SETTINGS = SETTINGS_DIR / "user-settings.json"

WORKFLOW_TEMPLATE = """import numpy as np
import impy as ip
import polars as pl
from pathlib import Path
from cylindra.widgets import CylindraMainWidget

def main(ui: 'CylindraMainWidget'):
    {}

"""


@dataclass
class AppConfig:
    """Application configuration."""

    default_spline_config: str = "microtubule"
    dask_chunk: tuple[int, int, int] = (256, 256, 256)
    point_size: float = 4.2
    molecules_color: str = "#00EA00"
    molecules_ndim: int = 3
    autosave_interval: float = 60.0
    default_dask_n_workers: int | None = None
    use_gpu: bool = True
    tomogram_cache_dir: str = CACHE_DIR.as_posix()
    camera_orientation_style: Literal["napari", "3dmod"] = "napari"
    use_light_background_colormap: bool = False
    default_localprops_to_plot: list[str] = field(
        default_factory=lambda: ["spacing", "twist", "rise_angle"]
    )

    @classmethod
    def from_user_dir(cls, ignore_error: bool = False) -> AppConfig:
        if not USER_SETTINGS.exists():
            return cls()
        with open(USER_SETTINGS) as f:
            js = json.load(f)
            if "dask_chunk" in js:
                js["dask_chunk"] = tuple(js["dask_chunk"])
                assert len(js["dask_chunk"]) == 3
        try:
            self = AppConfig(**js)
        except Exception as e:
            if ignore_error:
                print(f"Failed to load user settings. Initialize AppConfig: {e}")
                self = AppConfig()
            else:
                raise e
        return self

    def to_user_dir(self):
        """Save the config to the user settings directory."""
        with open(USER_SETTINGS, mode="w") as f:
            json.dump(asdict(self), f, indent=4, separators=(", ", ": "))

    @property
    def default_spline_config_path(self) -> Path:
        return self.spline_config_path(self.default_spline_config)

    def spline_config_path(self, name: str) -> Path:
        """Get the spline config path for the given config name."""
        return VAR_PATH / f"{name}.json"

    def list_config_paths(self) -> list[Path]:
        """List up all the available configs."""
        return list(VAR_PATH.glob("*.json"))

    def list_workflow_paths(self) -> list[Path]:
        """List up all the available workflows."""
        return list(WORKFLOWS_DIR.glob("*.py"))


_APP_CONFIG: AppConfig | None = None


@atexit.register
def _save_config():  # pragma: no cover
    if _APP_CONFIG is not None:
        try:
            _APP_CONFIG.to_user_dir()
        except Exception as e:
            print(f"Failed to save user settings: {e}")


_TOMOGRAM_CACHES: list[Path] = []


def cache_tomogram(path: Path) -> Path:
    """Cache tomogram from the given path to the cache directory."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    cache_path = new_cache_path(path.suffix)
    shutil.copy(path, cache_path)
    return cache_path


def new_cache_path(suffix: str, prefix: str = "tomogram") -> Path:
    """Path of a new file in the cache directory.

    The file, and the files of the same name but different extensions (such as the JSON
    file of a tilt series), are deleted by `uncache_tomogram` or at exit.
    """
    cache_dir = Path(get_config().tomogram_cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{prefix}-{uuid.uuid4()}{suffix}"
    _TOMOGRAM_CACHES.append(cache_path)
    return cache_path


def uncache_tomogram(path: Path) -> None:
    """Delete the cached files of the path. Do nothing if the path is not a cache."""
    stem = Path(path).resolve().with_suffix("")
    for cache_path in _TOMOGRAM_CACHES.copy():
        if cache_path.with_suffix("") == stem:
            try:
                _delete_cache_files(cache_path)
            except PermissionError:
                pass  # still opened (Windows). Will be deleted at exit.
            else:
                _TOMOGRAM_CACHES.remove(cache_path)
    return None


def _delete_cache_files(cache_path: Path) -> None:
    for path in cache_path.parent.glob(f"{cache_path.stem}.*"):
        path.unlink(missing_ok=True)


@atexit.register
def _delete_tomogram_cache():  # pragma: no cover
    for path in _TOMOGRAM_CACHES:
        try:
            print(f"Delete cached tomogram: {path}")
            _delete_cache_files(path)
        except Exception as e:
            print(f"Failed to delete cached tomogram: {e}")


def autosave_path() -> Path:
    return RECOVERY_PATH


def get_config() -> AppConfig:
    global _APP_CONFIG
    if _APP_CONFIG is None:
        _APP_CONFIG = AppConfig.from_user_dir(ignore_error=True)
    return _APP_CONFIG


def workflow_path(name: str | Path) -> Path:
    """Path to the workflow file."""
    out = WORKFLOWS_DIR / name
    if out.suffix != ".py":
        out = out.with_suffix(".py")
    return out


@contextmanager
def patch_workflow_path(dir: str | Path):
    """Temporarily change the workflow directory."""
    global WORKFLOWS_DIR

    dir = Path(dir)
    assert dir.is_dir()
    old_dir = WORKFLOWS_DIR
    WORKFLOWS_DIR = dir
    try:
        yield
    finally:
        WORKFLOWS_DIR = old_dir


@contextmanager
def patch_stash_dir(dir: str | Path):
    """Temporarily change the stash directory."""
    global STASH_DIR

    dir = Path(dir)
    assert dir.is_dir()
    old_dir = STASH_DIR
    STASH_DIR = dir
    try:
        yield
    finally:
        STASH_DIR = old_dir


@contextmanager
def patch_config_dir(dir: str | Path):
    """Temporarily change the config directory."""
    global VAR_PATH

    dir = Path(dir)
    assert dir.is_dir()
    old_dir = VAR_PATH
    VAR_PATH = dir
    try:
        yield
    finally:
        VAR_PATH = old_dir


def get_main_function(filename: str | Path) -> Callable:
    """Get the main function object from the file."""
    from runpy import run_path

    path = Path(filename)
    if not path.exists():
        path = workflow_path(filename)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {filename}")
    if path.is_dir():
        raise ValueError("You must specify a file.")

    ns = run_path(str(path))
    if callable(main := ns.get("main")):

        @wraps(main)
        def _main(*args, **kwargs):
            # TODO: stream the output to the logger optionally.
            out = main(*args, **kwargs)
            return out

        return _main
    raise ValueError(f"No main function found in file {path.as_posix()}.")


def init_config(force: bool = False):  # pragma: no cover
    # Initialize user config directory.
    _data_dir = Path(__file__).parent / "_data"
    if force or not VAR_PATH.exists() or _is_empty(VAR_PATH):
        try:
            VAR_PATH.mkdir(parents=True, exist_ok=True)
            for fp in _data_dir.iterdir():
                cfg_dict = json.loads(fp.read_text())
                VAR_PATH.joinpath(fp.name).write_text(
                    json.dumps(cfg_dict, indent=4, separators=(", ", ": "))
                )

        except Exception as e:
            print("Failed to initialize config directory.")
            print(e)
        else:
            print(f"Config directory initialized at {VAR_PATH}.")
    else:
        for fp in _data_dir.iterdir():
            cfg_dict = json.loads(fp.read_text())
            if not (VAR_PATH / fp.name).exists():
                VAR_PATH.joinpath(fp.name).write_text(
                    json.dumps(cfg_dict, indent=4, separators=(", ", ": "))
                )

    # Initialize user settings directory.
    if not SETTINGS_DIR.exists() or _is_empty(SETTINGS_DIR):
        try:
            SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
            AppConfig().to_user_dir()
        except Exception as e:
            print("Failed to initialize settings directory.")
            print(e)
        else:
            print(f"Settings directory initialized at {SETTINGS_DIR}.")

    if not WORKFLOWS_DIR.exists():
        try:
            WORKFLOWS_DIR.mkdir(parents=True)
        except Exception as e:
            print("Failed to initialize workflows directory.")
            print(e)
        else:
            print(f"Workflows directory initialized at {WORKFLOWS_DIR}.")
        Path(WORKFLOWS_DIR).joinpath("example_workflow.py").write_text(
            WORKFLOW_TEMPLATE.format(
                "\n    ".join(
                    [
                        "nsplines = len(ui.splines)",
                        "for i in range(nsplines):",
                        "    spl = ui.splines[i]",
                        "    print(f'{i}: {spl.length():.2f} nm')",
                    ]
                )
            )
        )

    # Warn if old config is used
    cfg = get_config()
    if cfg.default_spline_config == "eukaryotic_MT":
        print(
            "Config 'eukaryotic_MT' has been replaced by 'microtubule'. The twist "
            "search range of the old config turned out to be too narrow for "
            "non-standard microtubule lattice N_S types such as 14_4. Existing "
            "scripts using the old config still reproduce the old behavior.\n\n"
            "Please go to Others > Configure cylindra and set 'default spline config' "
            "to 'microtubule'."
        )


def _is_empty(path: Path) -> bool:
    """Check if a directory is empty."""
    it = path.glob("*")
    try:
        next(it)
    except StopIteration:
        return True
    return False


def get_template_path_hist() -> list[Path]:
    if TEMPLATE_PATH_HIST.exists():
        out = list[Path]()
        for line in TEMPLATE_PATH_HIST.read_text().splitlines():
            if line.strip() == "":
                continue
            try:
                out.append(Path(line))
            except ValueError:
                pass
        return out
    return []


def set_template_path_hist(paths: list[str]):
    path = TEMPLATE_PATH_HIST

    def _is_file_and_exists(p: str) -> bool:
        p0 = Path(p)
        return p0.is_file() and p0.exists()

    try:
        if not path.parent.exists():
            path.parent.mkdir(parents=True)
        path.write_text("\n".join([p for p in paths if _is_file_and_exists(p)]) + "\n")
    except Exception:
        pass
    return None


def get_stash_list() -> list[str]:
    """Get the list of stashed project names."""
    if STASH_DIR.exists():
        return [path.name for path in STASH_DIR.glob("*")]
    return []


def get_stash_dir() -> Path:
    """Get the stash directory."""
    if not STASH_DIR.exists():
        STASH_DIR.mkdir(parents=True)
    return STASH_DIR
