from __future__ import annotations

from typing import TYPE_CHECKING

import impy as ip
import numpy as np
import polars as pl
import skimage
from acryo import BackProjectionLoader
from acryo.projection import GoldEraser, TiltImagePreprocessor

if TYPE_CHECKING:
    from cylindra.components import Tomogram


def find_beads(
    tomo: Tomogram,
    diameter: float = 10.0,
) -> pl.DataFrame:
    img = -tomo.tilt_series.reference
    freq_rel_cutoff = 1.0 / (diameter / img.scale.x) / 10
    overlap = [min(s, 32) for s in img.shape]
    chunks = (224, 224, 224)
    img_filt = img.tiled(chunks=chunks, overlap=overlap).highpass_filter(
        freq_rel_cutoff
    )
    is_gold = img_filt.threshold("yen").opening(1).label()
    props = skimage.measure.regionprops_table(
        is_gold.value, img.value, properties=["centroid"]
    )
    for old_key, new_key in [
        ("centroid-0", "z"),
        ("centroid-1", "y"),
        ("centroid-2", "x"),
    ]:
        props[new_key] = props.pop(old_key) * img.scale.x
    return pl.DataFrame(props).with_columns(
        pl.lit(0.0).alias("zvec"),
        pl.lit(0.0).alias("yvec"),
        pl.lit(0.0).alias("xvec"),
    )


def erase_beads(tomo: Tomogram, beads: pl.DataFrame, diameter: float = 10.0):
    src = tomo.tilt_series
    ts = src.tilt_series
    points = beads.select(["z", "y", "x"]).to_numpy().copy()
    center = np.array(src.reference.shape) // 2 * src.reference.scale.x
    points -= center
    points *= src.loader.tomo_hand
    eraser = GoldEraser.from_points(ts, points, radius=diameter / 2)
    loader = BackProjectionLoader(
        ts,
        tomogram_center=tuple(src.tomogram_center),
        tomo_hand=src.loader.tomo_hand,
        preprocess=TiltImagePreprocessor().with_real_space_processes(eraser),
    )

    # update source
    src.release_cache()
    src._unweighted_loader = loader
    tomo.update_tilt_series(ts)
    # update coarse tomogram
    ref = loader.replace(binsize=src.reference_binsize).reconstruct_tomogram(
        src.reference.shape, patch_size=128, blend_margin=16
    )
    ref = ip.asarray(ref.astype(np.float32), axes="zyx", name=src.reference.name)
    ref.set_scale(zyx=src.scale * src.reference_binsize, unit="nm")
    src.set_reference(ref)
    return ref
