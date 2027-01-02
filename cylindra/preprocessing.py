from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import skimage
from acryo.projection import GoldEraser, TiltSeries
from numpy.typing import ArrayLike, NDArray

from cylindra.components.tomogram._preprocessed import PreprocessedTiltSeries
from cylindra.const import nm

if TYPE_CHECKING:
    from cylindra.components import Tomogram
    from cylindra.components.tomogram._tilt_series import TiltSeriesSource


def find_beads(
    tomo: Tomogram,
    diameter: nm = 10.0,
    highpass_cutoff_size_relative: float = 10.0,
) -> NDArray[np.float64]:
    """Find gold beads in the coarse tomogram of a tilt series.

    Parameters
    ----------
    tomo : Tomogram
        Tomogram opened from a tilt series.
    diameter : float, default 10.0
        Approximate diameter of the beads in nm.
    highpass_cutoff_size_relative : float, default 10.0
        Size of the highpass filter cutoff relative to the bead diameter.

    Returns
    -------
    (N, 3) array
        (z, y, x) coordinates of the beads in the tomogram in nm.
    """
    src = _get_source(tomo)
    if src.reference is None:
        raise ValueError("The tilt series has no coarse tomogram.")
    img = -src.reference
    scale = img.scale.x
    freq_rel_cutoff = 1.0 / (diameter / scale) / highpass_cutoff_size_relative
    overlap = [min(s, 32) for s in img.shape]
    chunks = (224, 224, 224)
    img_filt = img.tiled(chunks=chunks, overlap=overlap).highpass_filter(
        freq_rel_cutoff
    )
    is_gold = img_filt.threshold("yen").opening(1).label()
    props = skimage.measure.regionprops_table(
        is_gold.value, img.value, properties=["centroid"]
    )
    centroids = np.stack([props[f"centroid-{i}"] for i in range(3)], axis=1)
    # the voxel `shape // 2` of the coarse tomogram is at the origin of the tilt series
    return (centroids - np.array(img.shape) // 2) * scale + src.tomogram_center


def erase_beads(
    tomo: Tomogram, points: ArrayLike, diameter: nm = 10.0
) -> PreprocessedTiltSeries:
    """Create a tilt series in which the beads are erased from the tilt images.

    The tomogram is not updated. Save the returned tilt series by
    `save_tilt_series` and open it.

    Parameters
    ----------
    tomo : Tomogram
        Tomogram opened from a tilt series.
    points : (N, 3) array
        (z, y, x) coordinates of the beads in the tomogram in nm.
    diameter : float, default 10.0
        Diameter of the disks erased from the tilt images in nm.
    """
    src = _get_source(tomo)
    ts: TiltSeries = src.tilt_series
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) == 0:
        raise ValueError("No beads to erase.")
    eraser = GoldEraser.from_points(
        ts, src._to_tilt_series_frame(points), radius=diameter / 2
    )
    return PreprocessedTiltSeries.from_tilt_series(ts, eraser)


def _get_source(tomo: Tomogram) -> TiltSeriesSource:
    if (src := tomo.tilt_series) is None:
        raise ValueError("The tomogram is not opened from a tilt series.")
    return src
