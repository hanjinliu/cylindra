"""Tilt series with the real-space processes of the raw tilt images."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from acryo.projection import GoldEraser, TiltImagePreprocessor, TiltSeries
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from typing import Self

_KEY = "preprocessors"
_ERASE_GOLD = "erase-gold"


@dataclass(frozen=True, eq=False)
class PreprocessedTiltSeries(TiltSeries):
    """A tilt series whose raw tilt images are modified before the reconstruction.

    The processes are saved in the "preprocessors" field of the JSON file, so that the
    tilt images are processed in the same way when the file is opened again. They are
    defined on the raw tilt images and do not depend on the alignment. `acryo` ignores
    this field, so the loaders must be created with `image_preprocessor`.

    Parameters
    ----------
    preprocessors : tuple of GoldEraser
        Processes applied to the raw tilt images in this order.
    """

    preprocessors: tuple[GoldEraser, ...] = ()

    @classmethod
    def from_tilt_series(
        cls, tilt_series: TiltSeries, *preprocessors: GoldEraser
    ) -> Self:
        """Add the processes after those of the tilt series, if any."""
        kwargs = {f.name: getattr(tilt_series, f.name) for f in fields(TiltSeries)}
        return cls(
            **kwargs, preprocessors=preprocessors_of(tilt_series) + preprocessors
        )

    def select_tilts(self, indices: ArrayLike) -> Self:
        out = super().select_tilts(indices)
        idx = np.arange(self.ntilts)[np.asarray(indices)]
        return out.replace(
            preprocessors=tuple(
                replace(p, positions=tuple(p.positions[i] for i in idx))
                for p in self.preprocessors
            )
        )

    def dump_json(self) -> str:
        data = json.loads(super().dump_json())
        data[_KEY] = [_eraser_to_dict(p) for p in self.preprocessors]
        return json.dumps(data)


def tilt_series_from_json(json_str: str) -> TiltSeries:
    """Read a tilt series with its processes of the raw tilt images, if any."""
    ts = TiltSeries.from_json(json_str)
    if not (processes := json.loads(json_str).get(_KEY)):
        return ts
    erasers = [_eraser_from_dict(d, ts.ntilts) for d in processes]
    return PreprocessedTiltSeries.from_tilt_series(ts, *erasers)


def preprocessors_of(tilt_series: TiltSeries) -> tuple[GoldEraser, ...]:
    """The processes of the raw tilt images."""
    if isinstance(tilt_series, PreprocessedTiltSeries):
        return tilt_series.preprocessors
    return ()


def image_preprocessor(tilt_series: TiltSeries) -> TiltImagePreprocessor:
    """The preprocessor of the tilt images given to `BackProjectionLoader`."""
    return TiltImagePreprocessor().with_real_space_processes(
        *preprocessors_of(tilt_series)
    )


def _eraser_to_dict(eraser: GoldEraser) -> dict[str, Any]:
    return {
        "task": _ERASE_GOLD,
        # (y, x) in nm from the center of each tilt image
        "coords": [np.round(pos, 4).tolist() for pos in eraser.positions],
        "diameter_erase": eraser.radius * 2,
        "ring_width": eraser.ring_width,
        "noise": eraser.noise,
        "seed": eraser.seed,
    }


def _eraser_from_dict(data: dict[str, Any], ntilts: int) -> GoldEraser:
    # unknown processes must not be ignored, otherwise the images will be different
    if (task := data.get("task")) != _ERASE_GOLD:
        raise ValueError(f"Unknown task {task!r} in {_KEY!r} of the tilt series file.")
    coords = data["coords"]
    if len(coords) != ntilts:
        raise ValueError(
            f"'coords' of {task!r} must be given for each of the {ntilts} tilts, got "
            f"{len(coords)}."
        )
    return GoldEraser(
        tuple(coords),
        radius=data["diameter_erase"] / 2,
        ring_width=data.get("ring_width"),
        noise=data.get("noise", False),
        seed=data.get("seed", 0),
    )
