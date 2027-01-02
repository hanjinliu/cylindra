import itertools
import json
from pathlib import Path
from typing import NamedTuple

import acryo
import impy as ip
import mrcfile
import numpy as np
import polars as pl
import pytest
from acryo import Molecules
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

from cylindra._signal_decay import damage_exponent
from cylindra.components import CylTomogram
from cylindra.components.tomogram._binned_loader import BinnedSubtomogramLoader
from cylindra.const import SEAM_SEARCH_RESULT
from cylindra.const import MoleculesHeader as Mole
from cylindra.const import PropertyNames as H
from cylindra.simulate import dose_symmetric_order
from cylindra.widgets import CylindraMainWidget

from ._const import TEST_DIR

SCALE = 1.052
TOMO_HAND = 1  # handedness of the reference tomogram of the fixture
COORDS_13PF = np.array([[18.97, 190.0, 28.99], [18.97, 107.8, 51.48]])


class TiltSeriesFiles(NamedTuple):
    json: Path
    reference: Path
    offset: np.ndarray  # coordinates of the tomogram from the tilt series - original


def _project(vol: np.ndarray, degrees: np.ndarray, width: int) -> np.ndarray:
    """Projections of the volume around the y axis, as in acryo's TiltSeries."""
    nz, ny, nx = vol.shape
    nt = int(np.ceil(np.hypot(nz, nx))) + 2
    jj, uu, tt = np.meshgrid(
        np.arange(ny),
        np.arange(width) - width // 2,
        np.arange(nt) - nt // 2,
        indexing="ij",
    )
    out = np.empty((degrees.size, ny, width), dtype=np.float32)
    for k, rad in enumerate(np.deg2rad(degrees)):
        zz = uu * np.sin(rad) + tt * np.cos(rad) + nz // 2
        xx = uu * np.cos(rad) - tt * np.sin(rad) + nx // 2
        out[k] = ndi.map_coordinates(vol, [zz, jj, xx], order=1).sum(axis=-1)
    return out


@pytest.fixture(scope="module")
def tilt_series_files(tmp_path_factory: pytest.TempPathFactory) -> TiltSeriesFiles:
    """Tilt series simulated from the test tomogram and its bin-2 reconstruction."""
    from acryo import BackProjectionLoader
    from acryo.projection import TiltSeries

    tmpdir = tmp_path_factory.mktemp("tilt_series")
    vol = np.asarray(ip.imread(TEST_DIR / "13pf_MT.tif"), dtype=np.float32)
    vol -= vol.mean()
    degrees = np.arange(-60.0, 61.0, 3.0)
    # dark density on a light background, as in cryo-EM images
    with mrcfile.new(tmpdir / "ts.mrc") as f:
        f.set_data(-_project(vol, degrees, width=104))
    ts = TiltSeries(
        tilt_angles=degrees,
        tilt_axis_angle=0.0,
        scale=SCALE,
        image_path=tmpdir / "ts.mrc",
    )
    # relative path to the tilt images
    json_path = tmpdir / "ts.json"
    json_path.write_text(ts.replace(image_path=Path("ts.mrc")).dump_json())

    ref_shape = tuple(s // 2 for s in vol.shape)
    loader = BackProjectionLoader(ts, binsize=2)
    assert loader.scale == pytest.approx(SCALE * 2)
    with mrcfile.new(tmpdir / "ref.mrc") as f:
        # light background, in float32 to compare with the reconstructed references
        f.set_data(loader.reconstruct_tomogram(ref_shape, dtype=np.float32))
        f.voxel_size = SCALE * 2 * 10
    # The voxel `vol.shape // 2` is projected to the center of the tilt images, which is
    # the origin of the tomogram space. By default, the origin is at the center of the
    # bin-1 tomogram that covers the tilt images, of the height of the reference (see
    # `default_tomogram_shape` and `default_tomogram_center`).
    shape = np.array([ref_shape[0] * 2, vol.shape[1], 104])
    offset = (shape - 1) / 2 * SCALE - np.array(vol.shape) // 2 * SCALE
    return TiltSeriesFiles(json_path, tmpdir / "ref.mrc", offset)


def _set_dose(tomo: CylTomogram, dose_per_tilt: float) -> list[int]:
    """Set the dose of the tilt series of the tomogram (unknown if 0)."""
    ts = tomo.tilt_series.tilt_series
    if dose_per_tilt > 0:
        order = dose_symmetric_order(ts.tilt_angles)
        ts = ts.with_dose_per_tilt(dose_per_tilt, acquisition_order=order)
    else:
        ts = ts.replace(cumulative_dose=None)
    return tomo.update_tilt_series(ts)


def _write_relion_star(path: Path, image_names, degrees, doses) -> Path:
    """Write the STAR file of a tilt series of RELION 5."""
    columns = {
        "rlnMicrographName": image_names,
        "rlnTomoNominalStageTiltAngle": degrees,
        "rlnTomoNominalTiltAxisAngle": [0.0] * len(degrees),
        "rlnMicrographPreExposure": doses,
    }
    header = "".join(f"_{c} #{i}\n" for i, c in enumerate(columns, start=1))
    rows = "".join(
        " ".join(map(str, r)) + "\n" for r in zip(*columns.values(), strict=True)
    )
    path.write_text(f"data_TS_01\n\nloop_\n{header}{rows}\n")
    return path


def _corr(a, b) -> float:
    # in float64, as the coarse tomograms are float16
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    return float(np.sum(a * b) / np.sqrt(np.sum(a**2) * np.sum(b**2)))


def _cached_binsizes(tomo: CylTomogram) -> set[int]:
    """Bin sizes of which the preprocessed tilt images are cached."""
    # keys are (bin size, selection of the tilts)
    return {key[0] for key in tomo.tilt_series.loader._images.cache.images.keys()}


def test_from_tilt_series(tilt_series_files: TiltSeriesFiles):
    from acryo import BackProjectionLoader

    tomo = CylTomogram.from_tilt_series(
        tilt_series_files.json,
        ip.imread(tilt_series_files.reference),
        tomo_hand=TOMO_HAND,
    )
    src = tomo.tilt_series
    assert src is not None
    assert src.loader.tomo_hand == TOMO_HAND
    assert src.tilt_series.image_path == tilt_series_files.json.parent / "ts.mrc"
    assert tomo.scale == pytest.approx(SCALE)
    # the tilt images are (206, 104), and the reference is of 18 slices of bin 2
    assert tomo.shape == (36, 206, 104)
    assert tomo.tilt == {"kind": "y", "range": (-60.0, 60.0)}
    # the origin is at the center of the tomogram
    np.testing.assert_allclose(
        src.tomogram_center, np.array([17.5, 102.5, 51.5]) * SCALE
    )
    np.testing.assert_allclose(
        src.tomogram_center,
        tilt_series_files.offset + np.array([18, 103, 47]) * SCALE,
    )
    # nothing is preprocessed until needed
    assert _cached_binsizes(tomo) == set()

    # the reference is only for visualization
    assert src.reference_binsize == 2
    assert src.reference.scale.x == pytest.approx(SCALE * 2)
    assert tomo.multiscaled == []
    assert tomo.available_binsizes() == [1]
    img2 = tomo.get_multiscale_or_original(2)
    assert isinstance(img2, ip.LazyImgArray)
    assert img2.shape == (18, 103, 52)
    assert _cached_binsizes(tomo) == set()

    # bin-1 image is lazy and is reconstructed from the tilt series
    img = tomo.get_multiscale_or_original(1)
    assert isinstance(img, ip.LazyImgArray)
    assert img.shape == tomo.shape
    assert img.scale.x == pytest.approx(SCALE)
    region = img[10:30, 60:140, 30:70].compute()
    assert region.shape == (20, 80, 40)
    assert len(src._chunks._data) > 0
    assert src.is_cache_enabled
    assert _cached_binsizes(tomo) == {1}

    mole = Molecules(np.array([[18.0, 100.0, 40.0], [19.0, 150.0, 35.0]]))
    loader = tomo.get_subtomogram_loader(mole, output_shape=(10.0, 10.0, 10.0))
    assert isinstance(loader, BackProjectionLoader)
    assert loader.scale == pytest.approx(SCALE)
    assert loader.asnumpy().shape == (2, 10, 10, 10)
    assert _cached_binsizes(tomo) == {1}
    loader = tomo.get_subtomogram_loader(mole, (10.0, 10.0, 10.0), binsize=2)
    assert isinstance(loader, BackProjectionLoader)
    assert loader.scale == pytest.approx(SCALE * 2)
    assert _cached_binsizes(tomo) == {1}
    assert loader.asnumpy().shape == (2, 5, 5, 5)
    assert _cached_binsizes(tomo) == {1, 2}

    # The reference has light background. Its voxel `i` is at the bin-1 voxel
    # `center + (i - shape // 2) * 2` of the tomogram, while the voxel `j` of the
    # binned image is at `2 * j + 0.5`, so the binned image is sampled at the voxels of
    # the reference.
    ref = np.asarray(src.reference, dtype=np.float64)
    start = (src.tomogram_center / SCALE - np.array(ref.shape) // 2 * 2 - 0.5) / 2
    np.testing.assert_allclose(start, [-0.5, 0.0, 2.5])
    coords = np.indices(ref.shape, dtype=np.float64) + start[:, None, None, None]
    img2_at_ref = ndi.map_coordinates(
        np.asarray(src.reconstruct(2)), coords, order=1, mode="nearest"
    )
    assert _corr(img2_at_ref, ref) < -0.95

    with pytest.raises(ValueError):
        tomo.invert()
    with pytest.raises(ValueError):
        tomo.update_scale(1.0)

    # multiscale images are reconstructed from the tilt series
    img4 = tomo.add_multiscale(4)
    assert isinstance(img4, ip.ImgArray)
    assert img4.shape == (9, 51, 26)
    assert tomo.available_binsizes() == [1, 4]
    loader = tomo.get_subtomogram_loader(mole, (10.0, 10.0, 10.0), binsize=4)
    assert isinstance(loader, BinnedSubtomogramLoader)

    src.release_cache()
    assert not src.is_cache_enabled
    assert len(src._chunks._data) == 0
    assert _cached_binsizes(tomo) == set()
    # cache is enabled again if needed
    tomo.get_subtomogram_loader(mole, (10.0, 10.0, 10.0)).asnumpy()
    assert src.is_cache_enabled
    assert _cached_binsizes(tomo) == {1}
    src.release_cache()


def test_from_tilt_series_reference(tilt_series_files: TiltSeriesFiles):
    ref = ip.imread(tilt_series_files.reference)
    tomo = CylTomogram.from_tilt_series(tilt_series_files.json, ref, binsize=[1, 3])
    assert tomo.available_binsizes() == [1, 3]
    assert tomo.tilt_series.reference is not ref

    # the bin size of the reference can be non-integer
    ref_wrong_scale = ref.set_scale(zyx=SCALE * 2.5)
    tomo = CylTomogram.from_tilt_series(tilt_series_files.json, ref_wrong_scale)
    assert tomo.tilt_series.reference_binsize == 2.5
    # the height of the reference (18 * 2.5) and the size of the tilt images
    assert tomo.shape == (45, 206, 104)
    tomo = CylTomogram.from_tilt_series(
        tilt_series_files.json, ref_wrong_scale, reference_binsize=2
    )
    assert tomo.tilt_series.reference_binsize == 2
    assert tomo.tilt_series.reference.scale.x == pytest.approx(SCALE * 2)
    assert ref_wrong_scale.scale.x == pytest.approx(SCALE * 2.5)  # not updated


def test_relative_reference_path(
    tilt_series_files: TiltSeriesFiles, monkeypatch: pytest.MonkeyPatch
):
    # the path of the reference is saved in projects, so it must be absolute
    monkeypatch.chdir(tilt_series_files.reference.parent)
    ref = ip.imread(tilt_series_files.reference.name)
    tomo = CylTomogram.from_tilt_series(tilt_series_files.json, ref)
    assert tomo.metadata["reference"] == tilt_series_files.reference.resolve()


@pytest.mark.parametrize("binsize", [2, 3, 2.5])
@pytest.mark.parametrize("tomo_hand", [1, -1])
def test_reference_aligned_with_tilt_series(
    tilt_series_files: TiltSeriesFiles, binsize: float, tomo_hand: int
):
    from cylindra.components.tomogram import _tilt_series as _ts

    # reference created as in `prep_reference_tomogram`
    ts = _ts.read_tilt_series(tilt_series_files.json)
    shape = _ts.coarse_tomogram_shape(ts, binsize, height=36 * SCALE)
    ref = _ts.reconstruct_coarse_tomogram(ts, binsize, shape, tomo_hand)
    tomo = CylTomogram.from_tilt_series(
        tilt_series_files.json, ref, tomo_hand=tomo_hand
    )
    src = tomo.tilt_series
    assert src.reference_binsize == binsize
    if binsize == int(binsize):  # images for analysis are of integer bin sizes
        assert src.reconstruct(binsize).shape == ref.shape
    # The voxel `shape // 2` of the reference is at the origin of the tomogram space
    # (`tomogram_center`), wherever the origin is in the tomogram. The subtomogram of
    # an odd size at the tomogram center must be at the same position as the center of
    # the reference.
    size = tuple(n - 1 + n % 2 for n in ref.shape)
    mole = Molecules(src.tomogram_center[np.newaxis])
    cube = src.get_loader(mole, binsize=binsize, output_shape=size).asnumpy()[0]
    sl = tuple(
        slice(n // 2 - s // 2, n // 2 + s // 2 + 1)
        for n, s in zip(ref.shape, size, strict=True)
    )
    ref_center = -np.asarray(ref, dtype=np.float32)[sl]  # light background
    shift, *_ = phase_cross_correlation(ref_center, cube, upsample_factor=20)
    assert np.abs(shift).max() <= 0.05
    # the coarse tomogram is reconstructed with less padding than the subtomograms
    assert _corr(ref_center, cube) > 0.9
    src.release_cache()


def test_analysis_with_tilt_series(tilt_series_files: TiltSeriesFiles):
    tomo = CylTomogram.from_tilt_series(
        tilt_series_files.json,
        ip.imread(tilt_series_files.reference),
        tomo_hand=TOMO_HAND,
    )
    tomo.add_spline(COORDS_13PF + tilt_series_files.offset)
    tomo.make_anchors(0, max_interval=32.6)
    tomo.fit(0, binsize=1)
    tomo.refine(0, binsize=1)
    tomo.make_anchors(0, interval=32.6)
    tomo.measure_radius(0, binsize=1)
    tomo.local_cft_params(i=0, binsize=1)
    tomo.global_cft_params(i=0, binsize=1)
    spl = tomo.splines[0]
    assert 4.08 < spl.props.get_glob(H.spacing) < 4.12
    assert spl.props.get_glob(H.npf) == 13
    assert all(spl.props.loc[H.npf] == 13)
    assert _cached_binsizes(tomo) == {1}
    tomo.tilt_series.release_cache()


def test_dose_weighting(tilt_series_files: TiltSeriesFiles):
    tomo = CylTomogram.from_tilt_series(
        tilt_series_files.json,
        ip.imread(tilt_series_files.reference),
        tomo_hand=TOMO_HAND,
    )
    src = tomo.tilt_series
    # not weighted if the dose is unknown
    assert src.max_dose is None
    assert src.loader.reconstruction_filters == ()

    tomo.add_spline(COORDS_13PF + tilt_series_files.offset)
    spl = tomo.splines[0]
    tomo.make_anchors(0, n=2)
    spl.radius = 10.6
    df0 = tomo.local_cft_params(i=0, update=False)
    pw0 = tomo._calc_clockwise_result(0).power_spectrum
    ori = tomo.infer_polarity(i=0, update=False)
    img0 = np.asarray(tomo._get_multiscale_or_original(1)[10:20, 90:110, 40:60])
    src.enable_cache()
    images = src.loader._images.get(1)[1]
    tomo.get_multiscale(2, add=True)

    # reconstructed images are removed, but the preprocessed tilt images are not
    assert _set_dose(tomo, 3.0) == [2]
    assert tomo.multiscaled == []
    assert src.max_dose == 120.0
    assert src.is_cache_enabled
    assert src.loader._images.get(1)[1] is images

    # each tilt is multiplied by the decay of the signal
    (weight,) = src.loader.reconstruction_filters
    doses = src.tilt_series.cumulative_dose
    fy = np.array([[0.0], [0.3]], dtype=np.float32)
    fx = np.array([[0.0, 0.1, 0.4]], dtype=np.float32)
    for index in (np.argmin(doses), np.argmax(doses), 3):
        np.testing.assert_allclose(
            weight(fy, fx, index),
            np.exp(-damage_exponent(np.hypot(fy, fx), doses[index])),
            rtol=1e-5,
        )
    img1 = np.asarray(tomo._get_multiscale_or_original(1)[10:20, 90:110, 40:60])
    assert img1.std() < img0.std()
    mole = Molecules([spl.map(0.5)])
    assert tomo.get_subtomogram_loader(mole).reconstruction_filters == (weight,)

    for kwargs in [{}, {"radial_templates": "global"}]:
        df1 = tomo.local_cft_params(i=0, **kwargs)
        assert all(df1[H.npf] == 13)
        assert df1[H.spacing].is_between(4.05, 4.15).all()
        assert not np.allclose(df0[H.spacing], df1[H.spacing], atol=1e-7)
    df2 = tomo.global_cft_params(i=0)
    assert df2[H.npf][0] == 13
    assert 4.05 < df2[H.spacing][0] < 4.15
    # the polarity is inferred from the weighted images
    pw1 = tomo._calc_clockwise_result(0).power_spectrum
    assert not np.allclose(pw0, pw1, rtol=1e-2)
    assert tomo.infer_polarity(i=0) == ori

    # the weights are kept if only the alignment is updated
    ts = src.tilt_series
    tomo.update_tilt_series(ts.replace(tilt_angles=ts.tilt_angles + 20.0))
    assert src.loader.reconstruction_filters == (weight,)
    tomo.update_tilt_series(ts)
    tomo.refine(i=0)
    # the dose of each image is used in the halves
    tomo.with_halves()
    halves = [ldr.reconstruction_filters[0].decay.doses for ldr in src.half_loaders()]
    assert sorted(itertools.chain(*halves)) == sorted(doses)
    _set_dose(tomo, 0.0)
    assert src.loader.reconstruction_filters == ()
    img2 = np.asarray(tomo._get_multiscale_or_original(1)[10:20, 90:110, 40:60])
    np.testing.assert_allclose(img0, img2, atol=1e-6)
    src.release_cache()


def test_set_dose_per_tilt():
    from acryo.projection import TiltSeries

    from cylindra.components.tomogram._tilt_series import (
        infer_dose_per_tilt,
        set_dose_per_tilt,
    )

    ts = TiltSeries(tilt_angles=[-6.0, -3.0, 0.0, 3.0, 6.0], tilt_axis_angle=0.0)
    assert infer_dose_per_tilt(ts) is None
    assert set_dose_per_tilt(ts, None) is ts
    # the order is supposed to be dose-symmetric if unknown
    with pytest.warns(UserWarning, match="dose-symmetric"):
        out = set_dose_per_tilt(ts, 2.0)
    np.testing.assert_allclose(out.cumulative_dose, [6, 4, 0, 2, 8])
    out = set_dose_per_tilt(ts.replace(acquisition_order=[0, 1, 2, 3, 5]), 2.0)
    np.testing.assert_allclose(out.cumulative_dose, [0, 2, 4, 6, 10])

    # the 5th image (12 e/A^2) is excluded
    recorded = ts.replace(cumulative_dose=[9.0, 6.0, 0.0, 3.0, 15.0])
    assert infer_dose_per_tilt(recorded) == pytest.approx(3.0)
    assert set_dose_per_tilt(recorded, None) is recorded
    out = set_dose_per_tilt(recorded, 3.0)
    np.testing.assert_allclose(out.cumulative_dose, recorded.cumulative_dose)
    out = set_dose_per_tilt(recorded, 2.0)
    np.testing.assert_allclose(out.cumulative_dose, [6, 4, 0, 2, 10])
    assert set_dose_per_tilt(recorded, 0.0).cumulative_dose is None
    with pytest.raises(ValueError, match="non-negative"):
        set_dose_per_tilt(ts, -1.0)


def test_average_of_weighted_subtomograms(tilt_series_files: TiltSeriesFiles):
    from acryo import BatchLoader

    from cylindra.components.tomogram._tilt_series import AverageNormalizer

    tomo = CylTomogram.from_tilt_series(
        tilt_series_files.json,
        ip.imread(tilt_series_files.reference),
        tomo_hand=TOMO_HAND,
    )
    src = tomo.tilt_series
    _set_dose(tomo, 3.0)
    mole = Molecules.from_csv(TEST_DIR / "test_project_13pf" / "Mole-0.csv")
    mole = mole.translate(tilt_series_files.offset)
    loader = tomo.get_subtomogram_loader(mole)
    normalizer = AverageNormalizer.from_loader(loader)
    (weight,) = loader.reconstruction_filters

    # each frequency is divided by the root mean square of the weights
    rng = np.random.default_rng(0)
    img = rng.normal(size=(2, 12, 13, 14)).astype(np.float32)
    out = normalizer(img, SCALE)
    assert out.shape == img.shape
    assert out.dtype == np.float32
    ratio = np.fft.fftn(out, axes=(1, 2, 3)) / np.fft.fftn(img, axes=(1, 2, 3))
    freq = np.hypot(3 / 13 / SCALE, 2 / 14 / SCALE)
    doses = np.array(weight.decay.doses)
    expected = np.mean(np.exp(-2 * damage_exponent(freq) * doses)) ** -0.5
    np.testing.assert_allclose(ratio[:, 0, 3, 2], expected, rtol=1e-3)
    np.testing.assert_allclose(ratio[:, 0, 0, 0], 1.0, rtol=1e-3)

    # the number of molecules is considered if there are many tomograms
    batch = BatchLoader(scale=SCALE)
    batch.add_loader(loader.replace(molecules=mole.subset(slice(0, 3))))
    batch.add_loader(src._unweighted_loader.replace(molecules=mole.subset([0])))
    ratio = np.fft.fftn(
        AverageNormalizer.from_loader(batch)(img[0], SCALE)
    ) / np.fft.fftn(img[0])
    expected = ((3 * expected**-2 + 1) / 4) ** -0.5
    np.testing.assert_allclose(ratio[0, 3, 2], expected, rtol=1e-3)

    # nothing to do if not weighted
    _set_dose(tomo, 0.0)
    normalizer = AverageNormalizer.from_loader(tomo.get_subtomogram_loader(mole))
    assert normalizer(img, SCALE) is img
    src.release_cache()


def test_mirror_image_correction_needs_tilt_series():
    tomo = CylTomogram.imread(TEST_DIR / "13pf_MT.tif", scale=SCALE)
    tomo.add_spline(COORDS_13PF)
    tomo.make_anchors(0, n=2)
    tomo.splines[0].radius = 10.6
    with pytest.raises(ValueError, match="tilt series"):
        tomo.local_cft_params(i=0, correct_mirror_image=True)
    with pytest.raises(ValueError, match="tilt series"):
        tomo.global_cft_params(i=0, correct_mirror_image=True)


def _polar_image(coef: np.ndarray, npf: int, na: int = 72) -> ip.ImgArray:
    wave = np.exp(2j * np.pi * npf * np.arange(na) / na)
    arr = 3.0 + 2 * np.real(coef[..., np.newaxis] * wave)
    polar = ip.asarray(arr.astype(np.float32), axes="rya")
    return polar.set_scale(r=0.5, y=0.5, a=1.0)


def test_correct_mirror_image():
    from cylindra.components._mirror_image_correction import correct_mirror_image

    rng = np.random.default_rng(0)
    coef = rng.normal(size=(4, 20)) + 1j * rng.normal(size=(4, 20))
    other = _polar_image(coef[::-1], 12) - 3.0  # other frequencies are not changed
    expected = _polar_image(coef, 13) + other
    eps_y = np.linspace(-0.3, 0.3, 20) + 0.1j
    for eps in [0.2, 0.3 - 0.1j, eps_y]:
        observed = _polar_image(coef + eps * coef.conj(), 13) + other
        corrected = correct_mirror_image(observed, 13, eps)
        np.testing.assert_allclose(corrected, expected, atol=1e-4)
        assert corrected.dtype == np.float32
        assert corrected.scale == observed.scale
        assert not np.allclose(observed, expected, atol=1e-1)

    # correcting many frequencies at once is the same as correcting one by one
    npfs = np.array([11, 12, 13])
    eps = rng.normal(scale=0.1, size=(20, 3)) + 0.1j
    for eps_ in [eps, eps[0]]:
        one_by_one = observed
        for i, npf in enumerate(npfs):
            one_by_one = correct_mirror_image(one_by_one, npf, eps_[..., i])
        at_once = correct_mirror_image(observed, npfs, eps_)
        np.testing.assert_allclose(at_once, one_by_one, atol=1e-4)
        assert at_once.scale == observed.scale


@pytest.mark.parametrize("angle", [45.0, 78.0])
@pytest.mark.parametrize("tomo_hand", [1, -1])
def test_contamination_of_mirror_image(tmp_path: Path, angle: float, tomo_hand: int):
    """The contamination is the same as that of the images of simulated cylinders."""
    from acryo import BackProjectionLoader
    from acryo.projection import TiltSeries

    from cylindra.components._mirror_image_correction import MirrorImageModel
    from cylindra.components.spline import CylSpline
    from cylindra.components.tomogram._tilt_series import TiltSeriesSource
    from cylindra.cyltransform import get_polar_image

    radius, scale = 11.0, 1.0
    degrees = np.arange(-60.0, 61.0, 3.0)
    shape = (44, 130, 130)
    center = (np.array(shape) // 2) * scale
    rad = np.deg2rad(angle)
    # slightly out of the plane
    vec = np.array([0.08, np.cos(rad), np.sin(rad)])
    vec /= np.linalg.norm(vec)
    spl = CylSpline().fit(center + np.linspace(-0.5, 0.5, 5)[:, np.newaxis] * 80 * vec)
    frame = spl.anchors_to_molecules(0.5).rotator.as_matrix()[0]
    # the tilt series is that of the tomogram mirrored in the z direction
    frame[0] *= tomo_hand

    # projections of infinitely long protofilaments of a cylinder at two azimuths
    images = list[np.ndarray]()
    yy, xx = np.mgrid[:260, :260] - 130.0
    npfs = [11, 13, 15]
    for npf, phase in itertools.product(npfs, [0.0, 0.25]):
        ang = (np.arange(npf) + phase) / npf * 2 * np.pi
        pos = radius * np.stack([np.sin(ang), np.zeros(npf), np.cos(ang)], axis=1)
        ts_images = np.zeros((degrees.size, *yy.shape), dtype=np.float32)
        for image, deg in zip(ts_images, np.deg2rad(degrees), strict=True):
            proj = frame.T @ [[0.0, np.sin(deg)], [1.0, 0.0], [0.0, np.cos(deg)]]
            length = np.linalg.norm(proj[1])
            dy, dx = proj[1] / length
            for y0, x0 in pos @ proj:
                dist = (yy - y0) * dx - (xx - x0) * dy
                image += np.exp(-(dist**2) / 2 / 1.2**2) / length
        images.append(ts_images)

    coefs = list[np.ndarray]()
    for i, ts_images in enumerate(images):
        path = tmp_path / f"ts_{i}.mrc"
        with mrcfile.new(path) as f:
            f.set_data(-ts_images)
        ts = TiltSeries(
            tilt_angles=degrees, tilt_axis_angle=0.0, scale=scale, image_path=path
        )
        # the images must not be normalized by the signal, as they have no noise
        loader = BackProjectionLoader(
            ts, tomogram_center=tuple(center), tomo_hand=tomo_hand, preprocess=False
        )
        source = TiltSeriesSource(loader, shape)
        coords = spl.local_cylindrical((9.0, 13.0), 30.0, 0.5, scale=scale)
        polar = np.asarray(get_polar_image(source.image(1), coords, 11.0))
        na = polar.shape[2]
        wave = np.exp(-2j * np.pi * npfs[i // 2] * np.arange(na) / na)
        coefs.append(polar.mean(axis=1) @ wave)
        model = MirrorImageModel(source)
        source.release_cache()
    corrector = model.local(spl, 0.5, radius, (9.0, 13.0), 30.0)
    (eps,) = corrector.contaminations()
    assert list(corrector.npfs) == list(range(11, 18))
    assert eps.shape == (7,)
    for i, npf in enumerate(npfs):
        # c_0 = a + b and c_1 = -i a + i b, where b is of the mirror image
        c0, c1 = coefs[2 * i : 2 * i + 2]
        c_true = (c0 + 1j * c1) / 2
        c_mirror = (c0 - 1j * c1) / 2
        expected = np.sum(c_mirror * c_true) / np.sum(np.abs(c_true) ** 2)
        assert abs(eps[npf - 11] - expected) < 0.015
        if angle > 70 and npf == 13:
            assert abs(expected) > 0.04


def test_mirror_image_correction_in_cft(tilt_series_files: TiltSeriesFiles):
    tomo = CylTomogram.from_tilt_series(
        tilt_series_files.json,
        ip.imread(tilt_series_files.reference),
        tomo_hand=TOMO_HAND,
    )
    tomo.add_spline(COORDS_13PF + tilt_series_files.offset)
    spl = tomo.splines[0]
    tomo.make_anchors(0, n=2)
    spl.radius = 10.6
    # the contamination is small, as the spline is about 15 degrees from the tilt axis
    for dose_per_tilt, kwargs in [
        (0.0, {}),
        # the effect must be larger than the resolution of the peak detection
        (10.0, {"radial_templates": "global"}),
    ]:
        _set_dose(tomo, dose_per_tilt)
        df0 = tomo.local_cft_params(i=0, update=False, **kwargs)
        df1 = tomo.local_cft_params(i=0, correct_mirror_image=True, **kwargs)
        assert all(df1[H.npf] == 13)
        assert not np.allclose(df0[H.twist], df1[H.twist], atol=1e-7)
        np.testing.assert_allclose(df0[H.twist], df1[H.twist], atol=0.01)
        np.testing.assert_allclose(df0[H.spacing], df1[H.spacing], atol=0.002)
    df0 = tomo.global_cft_params(i=0, update=False)
    df1 = tomo.global_cft_params(i=0, correct_mirror_image=True)
    assert df1[H.npf][0] == df0[H.npf][0]
    assert df0[H.twist][0] != df1[H.twist][0]
    np.testing.assert_allclose(df0[H.twist], df1[H.twist], atol=0.01)
    tomo.tilt_series.release_cache()


def test_tilt_series_halves(tilt_series_files: TiltSeriesFiles, tmp_path: Path):
    from cylindra.components.tomogram._tilt_series import HalfMapLoader, split_tilts
    from cylindra.project import CylindraProject
    from cylindra.project._base import TiltSeriesInfo

    tomo = CylTomogram.from_tilt_series(
        tilt_series_files.json,
        ip.imread(tilt_series_files.reference),
        tomo_hand=TOMO_HAND,
    )
    mole = Molecules.from_csv(TEST_DIR / "test_project_13pf" / "Mole-0.csv")
    mole = mole.translate(tilt_series_files.offset).subset(slice(0, 26))
    assert not tomo.has_halves
    with pytest.raises(ValueError):
        tomo.get_subtomogram_and_noise_loader(mole)
    with pytest.raises(ValueError, match="not supported yet"):
        tomo.with_halves("checkerboard")
    with pytest.raises(ValueError):
        tomo.with_halves("random")
    with pytest.raises(ValueError):  # not from a tilt series
        CylTomogram.dummy().with_halves()
    assert not tomo.has_halves
    assert tomo.with_halves() is tomo
    assert tomo.has_halves
    assert tomo.image_halves is None
    src = tomo.tilt_series
    assert src.halves_method == "odd_even"

    # tilts are assigned to the halves alternately in the order of the tilt angles
    loader0, loader1 = src.half_loaders()
    angles = np.sort(src.tilt_series.tilt_angles)
    np.testing.assert_allclose(loader0.tilt_series.tilt_angles, angles[0::2])
    np.testing.assert_allclose(loader1.tilt_series.tilt_angles, angles[1::2])
    idx0, idx1 = split_tilts([10.0, -10.0, 0.0, 20.0, -20.0])
    np.testing.assert_array_equal(idx0, [2, 3, 4])
    np.testing.assert_array_equal(idx1, [0, 1])

    loader_s, loader_n = tomo.get_subtomogram_and_noise_loader(
        mole, output_shape=(9.0, 9.0, 9.0), binsize=1
    )
    assert isinstance(loader_s, HalfMapLoader)
    assert isinstance(loader_n, HalfMapLoader)
    # the stacks of the halves are shared, so they are reconstructed only once
    keys_s = set(loader_s.construct_dask().__dask_graph__().keys())
    keys_n = set(loader_n.construct_dask().__dask_graph__().keys())
    assert len(keys_s & keys_n) > 0
    half0, half1 = src.get_half_loaders(mole, output_shape=(9, 9, 9))
    sub0, sub1 = half0.asnumpy(), half1.asnumpy()
    sub_s, sub_n = loader_s.asnumpy(), loader_n.asnumpy()
    assert sub_s.shape == (26, 9, 9, 9)
    np.testing.assert_allclose(sub_s, sub0 + sub1, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(sub_n, sub0 - sub1, rtol=1e-5, atol=1e-5)
    # the simulated tilt series has no noise
    full = tomo.get_subtomogram_loader(mole, (9.0, 9.0, 9.0), binsize=1).asnumpy()
    assert _corr(sub_s, full) > 0.99
    assert np.var(sub_n) < 0.1 * np.var(sub_s)
    assert _cached_binsizes(tomo) == {1}
    # halves are split again from the new tilt series
    tomo.update_tilt_series(src.tilt_series.replace(tilt_axis_angle=0.5))
    assert src.halves_method == "odd_even"
    assert src.half_loaders()[0] is not loader0
    np.testing.assert_allclose(src.half_loaders()[0].tilt_series.tilt_axis_angle, 0.5)
    src.release_cache()

    # the method is recorded in the project
    info = TiltSeriesInfo(
        path=tilt_series_files.json,
        reference=tilt_series_files.reference,
        reference_binsize=2,
        tomogram_center=tuple(src.tomogram_center),
        tomo_hand=TOMO_HAND,
        halves="odd_even",
    )
    for halves in ["odd_even", None]:
        info.halves = halves
        path = tmp_path / f"project-{halves}"
        CylindraProject.new(None, SCALE, tilt_series=info).save(path)
        script = (path / "script.py").read_text()
        assert ("halves='odd_even')" in script) == bool(halves)
        tomo = CylindraProject.from_file(path).load_tomogram(compute=False)
        assert tomo.tilt_series.halves_method == halves
        tomo.tilt_series.release_cache()


def test_detect_defects_with_tilt_series_halves(
    ui: CylindraMainWidget,
    tilt_series_files: TiltSeriesFiles,
    tmp_path: Path,
    qtbot,
):
    from cylindra.project import CylindraProject

    kwargs = {
        "scale": SCALE,
        "reference_path": tilt_series_files.reference,
        "tomo_hand": TOMO_HAND,
        "bin_size": [1],
        "filter": None,
        "invert_reference": True,
    }
    mole = Molecules.from_csv(TEST_DIR / "test_project_13pf" / "Mole-0.csv")
    mole = mole.translate(tilt_series_files.offset)
    ui.open_tilt_series_with_reference(tilt_series_files.json, **kwargs)
    assert not ui.tomogram.has_halves
    layer = ui.add_molecules(mole, name="Mole-0")
    with pytest.raises(ValueError), qtbot.capture_exceptions():  # no half tomograms
        ui.sta.detect_defects(layer, bin_size=1)
    with pytest.raises(ValueError), qtbot.capture_exceptions():
        ui.open_tilt_series_with_reference(
            tilt_series_files.json, **kwargs, halves="checkerboard"
        )
    with pytest.raises(ValueError), qtbot.capture_exceptions():
        # before the reconstruction of the coarse tomogram
        ui.open_tilt_series(tilt_series_files.json, scale=SCALE, halves="checkerboard")

    ui.open_tilt_series_with_reference(
        tilt_series_files.json, **kwargs, halves="odd_even"
    )
    assert "halves='odd_even'" in str(ui.macro[-1])
    assert ui.tomogram.tilt_series.halves_method == "odd_even"
    assert "Half tomograms: odd_even" in ui.GeneralInfo.image_info.value
    layer = ui.add_molecules(mole, name="Mole-0")
    ui.sta.detect_defects(layer, bin_size=1)
    feat = layer.molecules.features
    # the simulated tilt series has no defect
    assert (feat["prob_defect"] < 0.5).mean() > 0.9
    ui.sta.calculate_signal_noise_profiles(layer, bin_size=1)

    ui.save_project(tmp_path / "project")
    info = CylindraProject.from_file(tmp_path / "project").tilt_series
    assert info is not None
    assert info.halves == "odd_even"
    script = (tmp_path / "project" / "script.py").read_text()
    assert "halves='odd_even'" in script
    ui.load_project(tmp_path / "project", filter=None)
    assert ui.tomogram.tilt_series.halves_method == "odd_even"
    assert "Half tomograms: odd_even" in ui.GeneralInfo.image_info.value
    ui.sta.detect_defects("Mole-0", bin_size=1)
    ui.tomogram.tilt_series.release_cache()


def _write_tilt_series_with_ctf(files: TiltSeriesFiles, dir: Path) -> Path:
    """Write the tilt series of the fixture with CTF parameters to a JSON file."""
    from acryo.ctf import TiltSeriesCTF

    from cylindra.components.tomogram import _tilt_series as _ts

    ts = _ts.read_tilt_series(files.json)  # absolute path to the tilt images
    ctf = TiltSeriesCTF(defocus_u=np.full(ts.ntilts, -3.0))
    path = dir / "ts_ctf.json"
    path.write_text(ts.replace(ctf=ctf).dump_json())
    return path


def test_tilt_series_ctf_disabled(tilt_series_files: TiltSeriesFiles, tmp_path: Path):
    from cylindra.components.tomogram import _tilt_series as _ts
    from cylindra.project import CylindraProject
    from cylindra.project._base import TiltSeriesInfo
    from cylindra.project._single import _tilt_series_info

    json_path = _write_tilt_series_with_ctf(tilt_series_files, tmp_path)
    assert _ts.read_tilt_series(json_path).ctf is not None
    assert _ts.read_tilt_series(json_path, ctf=False).ctf is None

    ref = ip.imread(tilt_series_files.reference)
    for ctf in [True, False]:
        tomo = CylTomogram.from_tilt_series(
            json_path, ref, tomo_hand=TOMO_HAND, ctf=ctf
        )
        assert tomo.tilt_series.ctf is ctf
        assert (tomo.tilt_series.tilt_series.ctf is not None) is ctf
        assert _tilt_series_info(tomo).ctf is ctf
    # the CTF parameters of a tilt series object and of a new tilt series (such as a
    # refined one) are also ignored
    ts = _ts.read_tilt_series(json_path)
    src = CylTomogram.from_tilt_series(
        ts, ref, tomo_hand=TOMO_HAND, ctf=False
    ).tilt_series
    assert src.tilt_series.ctf is None
    src.set_tilt_series(ts.replace(tilt_axis_angle=0.5))
    assert src.tilt_series.ctf is None

    # saved in the project (the coarse tomogram is reconstructed when opened)
    info = TiltSeriesInfo(
        path=json_path,
        reference=None,
        reference_binsize=2,
        reference_shape=ref.shape,
        tomogram_center=tuple(src.tomogram_center),
        tomo_hand=TOMO_HAND,
    )
    assert info.ctf  # default, as in the projects of older versions
    for ctf in [True, False]:
        info.ctf = ctf
        path = tmp_path / f"project-{ctf}"
        CylindraProject.new(None, SCALE, tilt_series=info).save(path)
        script = (path / "script.py").read_text()
        assert ("ctf=False" in script) is not ctf
        project = CylindraProject.from_file(path)
        assert project.tilt_series.ctf is ctf
        tomo = project.load_tomogram(compute=False)
        assert tomo.tilt_series.ctf is ctf
        assert (tomo.tilt_series.tilt_series.ctf is not None) is ctf
        assert (project.load_tilt_series_loader().tilt_series.ctf is not None) is ctf
        tomo.tilt_series.release_cache()


def test_open_tilt_series_without_ctf(
    ui: CylindraMainWidget,
    tilt_series_files: TiltSeriesFiles,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from cylindra.components.tomogram import _tilt_series as _ts
    from cylindra.project import CylindraProject

    json_path = _write_tilt_series_with_ctf(tilt_series_files, tmp_path)
    ctf_of_reference = []
    _prep = _ts.prep_reference_tomogram

    def _prep_spy(*args, **kwargs):
        ctf_of_reference.append(kwargs.get("ctf", True))
        return _prep(*args, **kwargs)

    monkeypatch.setattr(_ts, "prep_reference_tomogram", _prep_spy)
    ui.open_tilt_series(
        json_path,
        scale=SCALE,
        reference_scale=2.104,  # bin 2
        tomo_hand=TOMO_HAND,
        tomo_height=38.0,
        bin_size=[1],
        filter=None,
        ctf=False,
    )
    # the coarse tomogram is also reconstructed without the CTF correction
    assert ctf_of_reference == [False]
    assert "ctf=False" in str(ui.macro[-1])
    assert ui.tomogram.tilt_series.tilt_series.ctf is None
    assert "CTF: Not corrected" in ui.GeneralInfo.image_info.value

    ui.save_project(tmp_path / "project")
    assert CylindraProject.from_file(tmp_path / "project").tilt_series.ctf is False
    ui.load_project(tmp_path / "project", filter=None)
    assert ui.tomogram.tilt_series.ctf is False
    assert ui.tomogram.tilt_series.tilt_series.ctf is None
    ui.tomogram.tilt_series.release_cache()


def test_open_tilt_series(
    ui: CylindraMainWidget,
    tilt_series_files: TiltSeriesFiles,
    tmp_path: Path,
):
    ref = np.asarray(ip.imread(tilt_series_files.reference))
    ui.open_tilt_series_with_reference(
        tilt_series_files.json,
        scale=SCALE,
        reference_path=tilt_series_files.reference,
        tomo_hand=TOMO_HAND,
        bin_size=[1],
        filter=None,
        invert_reference=True,
    )
    assert str(ui.macro[-1]).startswith("ui.open_tilt_series_with_reference(")
    assert not ui._need_save
    tomo = ui.tomogram
    src = tomo.tilt_series
    assert src is not None
    assert ui._current_binsize == 2
    assert [b for _, b in ui._get_available_binsize()] == [1]
    # the reference is shown as a binned image
    translation = src.tomogram_center - np.array(ref.shape) // 2 * SCALE * 2
    np.testing.assert_allclose(
        ui._reserved_layers.image.translate, translation, atol=1e-6
    )
    np.testing.assert_allclose(ui._reserved_layers.image_data, -ref)
    assert ui._reserved_layers.ref_inverted
    assert _cached_binsizes(tomo) == set()

    ui.register_path(COORDS_13PF + tilt_series_files.offset)
    # projections in the spline control are sampled from the reference
    assert _cached_binsizes(tomo) == set()
    ui._runner.run(interval=32.6, bin_size=1)
    assert _cached_binsizes(tomo) == {1}
    spl = ui.splines[0]
    assert 4.08 < spl.props.get_glob(H.spacing) < 4.12
    assert spl.props.get_glob(H.npf) == 13

    spacing_old = spl.props.get_glob(H.spacing)
    assert "Max dose: Unknown" in ui.GeneralInfo.image_info.native.toPlainText()
    _set_dose(tomo, 3.0)
    ui._runner.run(
        splines=[0],
        bin_size=1,
        max_shift=-1,
        n_refine=0,
        interval=32.6,
        correct_mirror_image=True,
    )
    # the polarity must be inferred after the protofilament number is determined
    methods = ["local_cft_analysis", "global_cft_analysis", "infer_polarity"]
    for expr, method in zip(ui.macro[-3:], methods, strict=True):
        assert str(expr).startswith(f"ui.{method}(")
        if method != "infer_polarity":
            assert "correct_mirror_image=True" in str(expr)
    assert spl.orientation != "none"
    assert 4.08 < spl.props.get_glob(H.spacing) < 4.12
    assert spl.props.get_glob(H.spacing) != spacing_old
    assert spl.props.get_glob(H.npf) == 13

    ui.map_monomers(splines=[0])
    ui.AnalysisMenu.open_sta_widget()
    ui.sta.average_all("Mole-0", size=12.0, bin_size=1)
    assert ui.sub_viewer.layers[-1].data.shape == (11, 11, 11)
    ui.sta.align_all(
        layers=["Mole-0"],
        template_path=TEST_DIR / "beta-tubulin.mrc",
        mask_params=(1, 1),
        max_shifts=(1.0, 1.0, 1.0),
        bin_size=1,
    )
    assert "Mole-0-ALN1" in ui.mole_layers
    assert _cached_binsizes(tomo) == {1}

    # save and load the project
    old_spline = ui.splines[0].copy()
    ui.save_project(tmp_path / "project")
    ui.load_project(tmp_path / "project", filter=None)
    tomo = ui.tomogram
    assert tomo.tilt_series is not None
    assert tomo.tilt_series is not src
    # the old tilt series is released
    assert not src.is_cache_enabled
    assert len(src._chunks._data) == 0
    assert tomo.tilt_series.binsizes == [1]
    # the dose is saved, and used for the weights
    assert tomo.tilt_series.max_dose == 120.0
    assert len(tomo.tilt_series.loader.reconstruction_filters) == 1
    info = ui.GeneralInfo.image_info.native.toPlainText()
    assert "Max dose: 120.0 e⁻/Å²" in info
    assert tomo.tilt_series.loader.tomo_hand == TOMO_HAND
    assert _cached_binsizes(tomo) == set()
    np.testing.assert_allclose(tomo.tilt_series.tomogram_center, src.tomogram_center)
    np.testing.assert_allclose(ui._reserved_layers.image_data, -ref)
    assert ui._reserved_layers.ref_inverted
    assert ui.splines[0].close_to(old_spline)
    assert "Mole-0" in ui.mole_layers

    # the coarse tomogram can be shown again after showing a multi-scale image
    assert [b for _, b in ui._get_displayable_binsize()] == [2]
    ui.add_multiscale(4)
    assert ui._current_binsize == 4
    assert [b for _, b in ui._get_displayable_binsize()] == [2, 4]
    ui.set_multiscale(2)
    assert ui._current_binsize == 2
    np.testing.assert_allclose(ui._reserved_layers.image_data, -ref)
    with pytest.raises(ValueError):
        ui.set_multiscale(1)  # not shown in the viewer

    # opening another tomogram releases the tilt series
    src = tomo.tilt_series
    ui.sta.average_all("Mole-0", size=12.0, bin_size=1)
    assert src.is_cache_enabled
    ui.open_image(TEST_DIR / "13pf_MT.tif", scale=SCALE, bin_size=[2], filter=None)
    assert ui.tomogram.tilt_series is None
    assert not src.is_cache_enabled

    # a project of a missing tilt series is opened with a dummy tomogram
    project_json = tmp_path / "project" / "project.json"
    js = json.loads(project_json.read_text())
    js["tilt_series"]["reference"] = str(tmp_path / "missing.mrc")
    project_json.write_text(json.dumps(js))
    ui.load_project(tmp_path / "project", filter=None)
    assert ui.tomogram.is_dummy
    assert ui.splines[0].close_to(old_spline)


def test_refine_tilt_series(
    ui: CylindraMainWidget,
    tilt_series_files: TiltSeriesFiles,
    tmp_path: Path,
    qtbot,
):
    ui.open_tilt_series_with_reference(
        tilt_series_files.json,
        scale=SCALE,
        reference_path=tilt_series_files.reference,
        tomo_hand=TOMO_HAND,
        bin_size=[1],
        filter=None,
        invert_reference=True,
    )
    tomo = ui.tomogram
    src = tomo.tilt_series
    true_ts = src.tilt_series
    ref_before = np.asarray(src.reference)
    mole = Molecules.from_csv(TEST_DIR / "test_project_13pf" / "Mole-0.csv")
    layer = ui.add_molecules(mole.translate(tilt_series_files.offset), name="Mole-0")
    ui.sta.align_all(
        layers=[layer],
        template_path=TEST_DIR / "beta-tubulin.mrc",
        mask_params=(1, 1),
        max_shifts=(1.0, 1.0, 1.0),
        bin_size=1,
    )
    # the error in the dask worker is also raised in the Qt event loop
    with pytest.raises(ValueError), qtbot.capture_exceptions():  # no layer
        ui.sta.refine_tilt_series(layers=[], size=12.0, bin_size=1)
    # The averages of the current tilt series are the references. The molecules are
    # not exactly at their centers, which shifts the tilt images systematically. The
    # shifts are estimated from the true tilt series. The simulated tilt series has
    # no CTF.
    info = ui.GeneralInfo.image_info.value
    assert "CTF: Not corrected" in info
    ui.sta.refine_tilt_series(
        layers=["Mole-0-ALN1"],
        size=12.0,
        bin_size=1,
        ctf=False,
        update_coarse_tomogram=False,
    )
    assert str(ui.macro[-1]).startswith(
        "ui.sta.refine_tilt_series(layers=['Mole-0-ALN1'], size=12.0,"
    )
    assert src.has_unsaved_tilt_series
    assert not src.has_unsaved_reference
    assert src.reference is not None
    np.testing.assert_allclose(src.reference, ref_before)
    expected = src.tilt_series.sample_translations

    rng = np.random.default_rng(0)
    shifts = rng.uniform(-1.0, 1.0, size=(true_ts.ntilts, 2))
    perturbed = true_ts.replace(
        sample_translations=true_ts.sample_translations + shifts
    )
    assert tomo.add_multiscale(4) is not None
    assert tomo.update_tilt_series(perturbed) == [4]  # stale images are removed
    assert tomo.multiscaled == []
    ui.sta.refine_tilt_series(layers=["Mole-0-ALN1"], size=12.0, bin_size=1, ctf=False)
    refined = src.tilt_series
    # the periodic lattice of microtubules is ambiguous in a few tilts
    error = np.abs(refined.sample_translations - expected).max(axis=1)  # nm
    assert np.median(error) < 0.15
    assert np.mean(error < 0.25) >= 0.85

    # the coarse tomogram is reconstructed from the refined tilt series, and shown
    # with the same inversion
    new_ref = src.reference
    assert new_ref.shape == ref_before.shape
    assert new_ref.dtype == np.float16
    assert new_ref.scale.x == pytest.approx(SCALE * 2)
    assert src.has_unsaved_reference
    assert _corr(new_ref, ref_before) > 0.95
    np.testing.assert_allclose(ui._reserved_layers.image_data, -np.asarray(new_ref))
    assert ui._reserved_layers.ref_inverted

    # both the tilt series and the coarse tomogram are restored by undo
    ui.macro.undo()
    np.testing.assert_allclose(
        src.tilt_series.sample_translations, perturbed.sample_translations
    )
    np.testing.assert_allclose(src.reference, ref_before)
    np.testing.assert_allclose(ui._reserved_layers.image_data, -ref_before)
    ui.macro.redo()
    assert src.tilt_series is refined
    assert src.reference is new_ref

    # a new coarse tomogram is shown with the same filter
    ui.filter_reference_image("Lowpass", 2.0)
    filtered = np.asarray(ui._reserved_layers.image_data)
    ui._show_coarse_tomogram(new_ref)
    np.testing.assert_allclose(ui._reserved_layers.image_data, filtered, atol=1e-5)
    assert ui._reserved_layers.ref_filter == ("Lowpass", 2.0)
    assert ui._reserved_layers.ref_inverted

    # the refined tilt series and the new reference are saved in the project
    for name in ["project", "project.tar", "project"]:
        ui.save_project(tmp_path / name)
        ui.load_project(tmp_path / name, filter=None)
        src = ui.tomogram.tilt_series
        np.testing.assert_allclose(
            src.tilt_series.sample_translations, refined.sample_translations
        )
        np.testing.assert_allclose(src.reference, new_ref, atol=1e-6)
        assert src.has_unsaved_tilt_series and src.has_unsaved_reference
        assert ui._reserved_layers.ref_inverted
    assert (tmp_path / "project" / "tilt_series.json").exists()
    # the coarse tomogram is saved in float16 (MRC mode 12)
    with mrcfile.open(tmp_path / "project" / "coarse_tomogram.mrc") as mrc:
        assert mrc.header.mode == 12
    ui.tomogram.tilt_series.release_cache()


def test_refine_tilt_series_of_layers(
    ui: CylindraMainWidget,
    tilt_series_files: TiltSeriesFiles,
    monkeypatch: pytest.MonkeyPatch,
):
    ui.open_tilt_series_with_reference(
        tilt_series_files.json,
        scale=SCALE,
        reference_path=tilt_series_files.reference,
        tomo_hand=TOMO_HAND,
        bin_size=[1],
        filter=None,
        invert_reference=True,
    )
    mole = Molecules.from_csv(TEST_DIR / "test_project_13pf" / "Mole-0.csv")
    mole = mole.translate(tilt_series_files.offset)
    moles = [mole.subset(slice(0, 20)), mole.subset(slice(20, 40))]
    for i, each in enumerate(moles):
        ui.add_molecules(each, name=f"Mole-{i}")
    calls = list[list[tuple[Molecules, np.ndarray]]]()

    def _refine(self: acryo.BackProjectionLoader, refs, **kwargs):
        calls.append(refs)
        return self

    monkeypatch.setattr(acryo.BackProjectionLoader, "refine_tilt_series", _refine)
    ui.sta.refine_tilt_series(
        layers=["Mole-0", "Mole-1"],
        size=12.0,
        bin_size=1,
        ctf=False,
        update_coarse_tomogram=False,
    )
    # the average of all the layers is the reference of all the molecules
    ((refs,),) = calls
    all_mole, template = refs
    all_expected = Molecules.concat(moles)
    np.testing.assert_allclose(all_mole.pos, all_expected.pos)
    loader = ui.tomogram.get_subtomogram_loader(all_expected, (12.0,) * 3)
    expected = loader.fsc_with_average(wedge_weighting=True)[1]
    np.testing.assert_allclose(template, expected, rtol=1e-5, atol=1e-6)
    ui.tomogram.tilt_series.release_cache()


def test_general_info_of_tilt_series():
    from acryo.ctf import TiltSeriesCTF

    from cylindra.widgets.subwidgets.misc import _ctf_info

    assert _ctf_info(None) == "Not corrected"
    ctf = TiltSeriesCTF(
        defocus_u=[-3.8, -4.0, -4.1], defocus_v=[-3.8, -3.9, -4.1], voltage=200,
        spherical_aberration=2.0,
    )  # fmt: skip
    info = _ctf_info(ctf)
    # the voltage and Cs are shown, so that the defaults of etomo are noticed
    assert "200 kV, Cs = 2.00 mm" in info
    assert "underfocus = 3.80 — 4.10 μm" in info
    assert "astigmatism ≤ 0.10 μm" in info


def test_ignore_local_alignment_in_json(tmp_path: Path):
    from acryo.projection import AffineShifts2D, LocalAlignment, TiltSeries

    from cylindra.components.tomogram import _tilt_series as _ts

    ntilts = 3
    local = LocalAlignment(
        origin=[0.0, 0.0], spacing=[10.0, 10.0], tilt_angles=np.ones((2, 3, ntilts))
    )  # fmt: skip
    mag = AffineShifts2D(np.tile(np.eye(2) * 1.01, (ntilts, 1, 1)), base=local)
    ts = TiltSeries(
        tilt_angles=[-30, 0, 30], tilt_axis_angle=0.0, scale=1.0, local_shifts_2d=mag
    )
    path = tmp_path / "tilt_series.json"
    _ts.save_tilt_series(ts, path)
    points = np.array([[5.0, 3.0, 4.0]])

    # only the local alignment is removed
    read = _ts.read_tilt_series(path)
    expected = ts.replace(local_shifts_2d=AffineShifts2D(mag.matrices))
    assert isinstance(read.local_shifts_2d, AffineShifts2D)
    assert read.local_shifts_2d.base is None
    np.testing.assert_allclose(
        read.project_points(points), expected.project_points(points)
    )
    # it is still available if specified
    for mode in ["shift", "full"]:
        read = _ts.read_tilt_series(path, local_alignment=mode)
        assert read.local_shifts_2d.base.mode == mode
        np.testing.assert_allclose(
            read.project_points(points), ts.project_points(points)
        )
    # the tilt series that only has the local alignment
    _ts.save_tilt_series(ts.replace(local_shifts_2d=local), path)
    assert _ts.read_tilt_series(path).local_shifts_2d is None


def _project_files(path: Path) -> set[str]:
    """Names of the files in a project directory, tar or zip file."""
    import tarfile
    import zipfile

    if path.suffix == ".tar":
        with tarfile.open(path) as tar:
            return set(tar.getnames())
    elif path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            return set(zf.namelist())
    return {p.name for p in path.iterdir()}


@pytest.mark.parametrize("tomo_hand", [1, -1])
def test_project_points(tilt_series_files: TiltSeriesFiles, tomo_hand: int):
    from acryo import BackProjectionLoader

    from cylindra.components.tomogram._tilt_series import (
        TiltSeriesSource,
        read_tilt_series,
    )

    ts = read_tilt_series(tilt_series_files.json, SCALE)
    loader = BackProjectionLoader(
        ts, tomogram_center=(20.0, 100.0, 50.0), tomo_hand=tomo_hand
    )
    src = TiltSeriesSource(loader, (36, 206, 94))
    points = np.array([[18.0, 120.0, 40.0], [25.0, 80.0, 60.0]])
    # the same projection as the reconstruction of the subtomograms
    pos, _ = loader._to_tilt_series_frame(Molecules(points))
    expected = ts.project_points(pos - loader.tomogram_center) / SCALE
    expected += np.array(src.tilt_image_source().image_shape) // 2
    np.testing.assert_allclose(src.project_points(points), expected)


@pytest.mark.parametrize("tomo_hand", [1, -1])
def test_transfer_points(tilt_series_files: TiltSeriesFiles, tomo_hand: int):
    from acryo import BackProjectionLoader

    from cylindra.components.tomogram._tilt_series import (
        TiltSeriesSource,
        read_tilt_series,
    )

    true_ts = read_tilt_series(tilt_series_files.json, SCALE)
    ntilts = true_ts.ntilts
    rng = np.random.default_rng(0)
    ts = true_ts.replace(
        sample_translations=true_ts.sample_translations
        + rng.normal(0.0, 3.0, (ntilts, 2)),
        tilt_axis_angle=true_ts.tilt_axis_angle + 2.0,
        tilt_angles=true_ts.tilt_angles + rng.normal(0.0, 0.5, ntilts),
        x_tilts=true_ts.x_tilts + rng.normal(0.0, 2.0, ntilts),
    )
    center = np.array([20.0, 100.0, 50.0])
    loader = BackProjectionLoader(ts, tomogram_center=center, tomo_hand=tomo_hand)
    src = TiltSeriesSource(loader, (36, 206, 94))
    points = np.array([[18.0, 120.0, 40.0], [25.0, 80.0, 60.0], [20.0, 100.0, 50.0]])
    # the objects at the points are reconstructed at the least-squares positions of
    # their projections by the wrong alignment
    pos, _ = loader._to_tilt_series_frame(Molecules(points))
    projected = true_ts.project_points(pos - center)  # (N, T, 2)
    affine = (ts.projection_matrices @ ts.tomo2sample)[:, 1:3]  # (T, 2, 4)
    picked = np.stack(
        [
            np.linalg.lstsq(
                affine[..., :3].reshape(-1, 3),
                (proj - affine[..., 3]).ravel(),
                rcond=None,
            )[0]
            for proj in projected
        ]
    )
    picked[:, 0] *= tomo_hand
    picked += center
    assert np.abs(picked - points).max() > 1.0
    np.testing.assert_allclose(src.transfer_points(picked, true_ts), points, atol=1e-6)
    # not moved without the change of the alignment
    np.testing.assert_allclose(src.transfer_points(points, ts), points, atol=1e-9)


def test_tilt_series_viewer(ui: CylindraMainWidget, tilt_series_files: TiltSeriesFiles):
    from magicclass.utils import thread_worker

    ui.open_tilt_series_with_reference(
        tilt_series_files.json,
        scale=SCALE,
        reference_path=tilt_series_files.reference,
        tomo_hand=TOMO_HAND,
        bin_size=[1],
        filter=None,
        invert_reference=True,
    )
    ui.register_path(COORDS_13PF + tilt_series_files.offset)
    src = ui.tomogram.tilt_series
    angles = src.tilt_series.tilt_angles
    # the projected spline is on the microtubule (dark) in the tilt images
    proj = src.project_points(ui.splines[0].partition(20))  # (20, T, 2)
    for t in [0, angles.size // 2, angles.size - 1]:
        img = ndi.gaussian_filter(src.tilt_image_source()[t], 3.0)
        iy, ix = np.round(proj[:, t]).astype(np.intp).T
        # 20 pixels away from the microtubule
        off = min(
            img[iy, np.clip(ix + d, 0, img.shape[1] - 1)].mean() for d in (-20, 20)
        )
        assert img[iy, ix].mean() < off - img.std() / 2

    with thread_worker.blocking_mode():
        viewer = ui.ImageMenu.open_tilt_series_viewer()
        assert viewer.sl.value == np.argmin(np.abs(angles))
        assert viewer.canvas.image.shape == (206 // 4, 104 // 4)
        assert len(viewer.canvas.layers) == 2  # the spline and its index
        # the edges of the cylinder are shown if the radius is measured
        ui.measure_radius(splines=[0], bin_size=1)
        viewer.refresh()
        assert len(viewer.canvas.layers) == 4
        viewer.sl.value = 0
        viewer.Filter.bin_size = 2
        viewer.Filter.apply_filter = True
        viewer._update_canvas()
        assert viewer.canvas.image.shape == (206 // 2, 104 // 2)
        assert viewer.canvas.text_overlay.text.startswith("tilt 0:")
        viewer.show_splines = False
        viewer._update_canvas()
        assert len(viewer.canvas.layers) == 0
        viewer.close_this()


def _shift_errors(true_ts, ts) -> np.ndarray:
    """Errors (T, 2) of the shifts of the tilt images up to a translation of the
    tomogram, which is compensated by the shifts."""
    diff = ts.sample_translations - true_ts.sample_translations
    linear = (true_ts.projection_matrices @ true_ts.tomo2sample)[:, 1:3, :3]
    translation, *_ = np.linalg.lstsq(linear.reshape(-1, 3), diff.ravel(), rcond=None)
    return diff - linear @ translation


def test_align_tilt_series(
    ui: CylindraMainWidget,
    tilt_series_files: TiltSeriesFiles,
    qtbot,
):
    ui.open_tilt_series_with_reference(
        tilt_series_files.json,
        scale=SCALE,
        reference_path=tilt_series_files.reference,
        tomo_hand=TOMO_HAND,
        bin_size=[1],
        filter=None,
        invert_reference=True,
    )
    tomo = ui.tomogram
    src = tomo.tilt_series
    true_ts = src.tilt_series
    ui.register_path(COORDS_13PF + tilt_series_files.offset)
    with pytest.raises(ValueError), qtbot.capture_exceptions():  # no radius
        ui.sta.align_tilt_series(
            splines=[0], radius_override=None, bin_size=1, ctf=False
        )
    # the segments of the spline fitted to the microtubule are the references
    ui.fit_splines(splines=[0], bin_size=1)
    ui.refine_splines(splines=[0], bin_size=1)
    ui.measure_radius(splines=[0], bin_size=1)
    spl = ui.splines[0]

    # errors across the microtubule in each tilt image
    ends = true_ts.project_points(spl.map(np.array([0.0, 1.0])) - src.tomogram_center)
    along = ends[1] - ends[0]  # (T, 2)
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    across = np.stack([-along[:, 1], along[:, 0]], axis=1)
    rng = np.random.default_rng(0)
    errors = rng.uniform(-6.0, 6.0, size=(true_ts.ntilts, 1)) * across
    perturbed = true_ts.replace(
        sample_translations=true_ts.sample_translations + errors
    )
    tomo.update_tilt_series(perturbed)
    ref_before = np.asarray(src.reference)
    # The tilt axis angle is fixed, because it is not determined by a single short
    # microtubule. The rotation of the tilt images is coupled with the opposite
    # rotation of the particles, which keeps the projections at the zero tilt.
    ui.sta.align_tilt_series(
        splines=[0],
        max_shift=10.0,
        offset_per="spline",
        fit_tilt_axis="fixed",
        max_tilt_angle_change=0.0,
        max_x_tilt_change=0.0,
        bin_size=1,
        ctf=False,
        update_coarse_tomogram=False,
    )
    assert str(ui.macro[-1]).startswith("ui.sta.align_tilt_series(splines='all',")
    aligned = src.tilt_series
    initial = (_shift_errors(true_ts, perturbed) * across).sum(axis=1)
    assert np.abs(initial).max() > 4.0  # nm
    error = _shift_errors(true_ts, aligned)
    error_across = (error * across).sum(axis=1)
    assert np.abs(error_across).max() < 2.0
    assert np.sqrt(np.mean(error_across**2)) < 0.6
    # the shifts along the microtubule cannot be determined, and are kept (they
    # drifted by 10-28 nm without the prior along the flat directions)
    assert np.abs((error * along).sum(axis=1)).max() < 3.0
    np.testing.assert_array_equal(aligned.tilt_axis_angle, perturbed.tilt_axis_angle)
    # The spline is moved by the change of the alignment, not by its offset (zero for
    # a single spline). It is not picked in the perturbed tomogram, so it is moved
    # from the true position by the errors.
    moved = ui.splines[0]
    positions = np.linspace(0, 1, 5)
    assert np.abs(moved.map(positions) - spl.map(positions)).max() < 3.0
    assert moved.radius == pytest.approx(spl.radius)
    assert moved.orientation == spl.orientation
    np.testing.assert_allclose(src.reference, ref_before)

    # the tilt series and the spline are restored by undo
    ui.macro.undo()
    assert src.tilt_series is perturbed
    assert ui.splines[0] is spl
    expected = src.transfer_points(spl.map(positions), aligned)
    np.testing.assert_allclose(moved.map(positions), expected, atol=0.1)
    ui.macro.redo()
    assert src.tilt_series is aligned
    assert ui.splines[0] is moved

    # The tilt angles are also optimized within the range, keeping their mean. They
    # are not determined by a single microtubule (at similar depths), and change by
    # the limit, approximately as the mean change is subtracted.
    ui.sta.align_tilt_series(
        splines=[0],
        max_shift=4.0,
        offset_per="spline",
        fit_tilt_axis="fixed",
        bin_size=1,
        ctf=False,
        max_tilt_angle_change=1.0,
        max_x_tilt_change=0.0,
        update_coarse_tomogram=False,
    )
    assert "max_tilt_angle_change=1.0" in str(ui.macro[-1])
    change = src.tilt_series.tilt_angles - aligned.tilt_angles
    assert np.any(change != 0)
    assert np.abs(change).max() < 2.0
    assert abs(change.mean()) < 1e-6
    ui.macro.undo()
    assert src.tilt_series is aligned

    # each segment has its own offset, but the spline is moved by the change of the
    # alignment in the same way
    spl = ui.splines[0]
    ui.sta.align_tilt_series(
        splines=[0],
        max_shift=4.0,
        bin_size=1,
        ctf=False,
        offset_per="segment",
        fit_tilt_axis="fixed",
        max_tilt_angle_change=0.0,
        max_x_tilt_change=0.0,
    )
    new_spl = ui.splines[0]
    assert new_spl is not spl
    assert new_spl.radius == pytest.approx(spl.radius)
    assert new_spl.orientation == spl.orientation
    assert np.abs(new_spl.map(positions) - spl.map(positions)).max() < 2.0
    # the coarse tomogram is reconstructed from the aligned tilt series
    assert src.has_unsaved_reference
    ui.macro.undo()
    assert ui.splines[0] is spl
    np.testing.assert_allclose(src.reference, ref_before)


def test_seam_search_on_tilt(
    ui: CylindraMainWidget, tilt_series_files: TiltSeriesFiles
):
    ui.open_tilt_series_with_reference(
        tilt_series_files.json,
        scale=SCALE,
        reference_path=tilt_series_files.reference,
        tomo_hand=TOMO_HAND,
        bin_size=[1],
        filter=None,
        invert_reference=True,
    )
    ntilts = ui.tomogram.tilt_series.tilt_series.ntilts
    mole = Molecules.from_csv(TEST_DIR / "test_project_13pf" / "Mole-0.csv")
    layer = ui.add_molecules(mole.translate(tilt_series_files.offset), name="Mole-0")
    for anti_template_path in [None, TEST_DIR / "beta-tubulin.mrc"]:
        ui.sta.seam_search_on_tilt(
            layer=layer,
            template_path=TEST_DIR / "beta-tubulin.mrc",
            mask_params=(1, 1),
            anti_template_path=anti_template_path,
            bin_size=1,
            ctf=False,
        )
        result = layer.metadata[SEAM_SEARCH_RESULT]
        assert result.scores.shape == (26,)
        assert result.tilt_scores.shape == (mole.count(), ntilts)
        assert set(layer.molecules.features[Mole.isotype].unique()) == {0, 1}


def test_save_project_with_tilt_series(
    ui: CylindraMainWidget,
    tilt_series_files: TiltSeriesFiles,
    tmp_path: Path,
):
    from cylindra.project import CylindraProject
    from cylindra.project._single import COARSE_TOMOGRAM_FILE, TILT_SERIES_FILE

    ui.open_tilt_series_with_reference(
        tilt_series_files.json,
        scale=SCALE,
        reference_path=tilt_series_files.reference,
        tomo_hand=TOMO_HAND,
        bin_size=[1],
        filter=None,
        invert_reference=True,
    )
    ui.register_path(COORDS_13PF + tilt_series_files.offset)
    old_spline = ui.splines[0].copy()
    src = ui.tomogram.tilt_series
    # the tilt series and the coarse tomogram that are not saved in any file, shown as
    # after refining the tilt series
    new_ref = src.reconstruct_reference()
    src.set_reference(new_ref)
    ui._show_coarse_tomogram(new_ref)
    src.mark_unsaved(tilt_series=True, reference=False)
    expected = np.asarray(src.reference)
    with mrcfile.mmap(tilt_series_files.json.parent / "ts.mrc", mode="r") as mrc:
        tilt_series_size = f"{mrc.data.nbytes / 1024**2:.2f} MB"

    for name in ["project", "project.tar", "project.zip"]:
        for save_coarse in [True, False]:
            path = tmp_path / f"coarse-{save_coarse}" / name
            path.parent.mkdir(exist_ok=True)
            ui.save_project(path, save_coarse_tomogram=save_coarse)
            files = _project_files(path)
            assert TILT_SERIES_FILE in files
            assert (COARSE_TOMOGRAM_FILE in files) == save_coarse

            # the coarse tomogram is reconstructed if not saved
            ui.load_project(path, filter=None)
            src = ui.tomogram.tilt_series
            assert src is not None, f"{name}, {save_coarse=}"
            assert src.has_unsaved_tilt_series and src.has_unsaved_reference
            # the coarse tomograms are float16
            np.testing.assert_allclose(src.reference, expected, rtol=1e-3, atol=1e-3)
            np.testing.assert_allclose(
                ui._reserved_layers.image_data, -expected, rtol=1e-3, atol=1e-3
            )
            assert ui.splines[0].close_to(old_spline)

            # files in the project are shown as such, not as the temporary files
            info = ui.GeneralInfo.image_info.value
            if path.suffix in (".tar", ".zip"):
                prefix = f"{path.as_posix()}:"
            else:
                prefix = f"{path.resolve().as_posix()}/"
            assert f"{prefix}{TILT_SERIES_FILE}" in info
            assert (f"{prefix}{COARSE_TOMOGRAM_FILE}" in info) == save_coarse
            assert ("Reference:" in info) == save_coarse  # not if reconstructed
            assert f"Data size: {tilt_series_size} (tilt series)" in info

            # also without GUI
            tomo = CylindraProject.from_file(path).load_tomogram()
            assert tomo.tilt_series is not None
            assert tomo.tilt_series.reference.shape == expected.shape
            assert len(tomo.splines) == 1
            tomo.tilt_series.release_cache()

    # overwriting keeps whether the coarse tomogram is saved
    ui.overwrite_project()
    assert COARSE_TOMOGRAM_FILE not in _project_files(path)


def test_batch_with_tilt_series(
    ui: CylindraMainWidget,
    tilt_series_files: TiltSeriesFiles,
    tmp_path: Path,
):
    from acryo import BackProjectionLoader

    ui.open_tilt_series_with_reference(
        tilt_series_files.json,
        scale=SCALE,
        reference_path=tilt_series_files.reference,
        tomo_hand=TOMO_HAND,
        bin_size=[1, 2],
        filter=None,
        invert_reference=True,
    )
    mole = Molecules.from_csv(TEST_DIR / "test_project_13pf" / "Mole-0.csv")
    ui.add_molecules(mole.translate(tilt_series_files.offset), name="Mole-0")
    # projects of the tilt series in a directory and in a zip file
    paths = [tmp_path / "project-0", tmp_path / "project-1.zip"]
    for path, dose_per_tilt in zip(paths, [0.0, 3.0], strict=True):
        _set_dose(ui.tomogram, dose_per_tilt)
        ui.save_project(path)

    ui.batch.constructor.add_projects(paths, clear=True)
    assert len(ui.batch.constructor.projects) == 2

    # open a project in the viewer
    ui.batch.constructor.projects[1].send_to_viewer()
    assert ui.tomogram.tilt_series is not None
    assert "Mole-0" in ui.mole_layers

    # subtomograms are reconstructed from the tilt series
    ui.batch.construct_loader(
        ui.batch._get_loader_paths(), predicate="pl.col('nth') < 3", name="Loader"
    )
    loader = ui.batch.sta.get_loader("Loader")
    nmole = mole.filter(pl.col("nth") < 3).count()
    assert loader.molecules.count() == 2 * nmole
    sub_loaders = list(loader.loaders)
    assert len(sub_loaders) == 2
    assert all(isinstance(ldr, BackProjectionLoader) for ldr in sub_loaders)
    # the tilt images are weighted by the dose of each project
    assert [len(ldr.reconstruction_filters) for ldr in sub_loaders] == [0, 1]
    np.testing.assert_allclose(
        sub_loaders[0].tomogram_center, ui.tomogram.tilt_series.tomogram_center
    )
    # subtomograms are reconstructed at the binned scale, so the molecules are not
    # translated by binning
    binned = loader.binning(2)
    np.testing.assert_allclose(binned.molecules.pos, loader.molecules.pos)
    ui.batch.sta.average_all("Loader", size=6.0, bin_size=1)
    for binsize in [1, 2]:
        ui.batch.sta.align_all(
            "Loader",
            template_path=TEST_DIR / "beta-tubulin.mrc",
            mask_params=(2.0, 2.0),
            max_shifts=(1.0, 1.0, 1.0),
            bin_size=binsize,
        )
        aligned = ui.batch.sta.get_loader(ui.batch.loader_infos[-1].name)
        assert aligned.molecules.count() == 2 * nmole

    # loader of a single project
    single = ui.batch.constructor.projects[0].get_loader(order=1)
    assert isinstance(single, BackProjectionLoader)
    assert single.molecules.count() == mole.count()


def test_batch_template_free_with_tilt_series(
    ui: CylindraMainWidget,
    tilt_series_files: TiltSeriesFiles,
    tmp_path: Path,
):
    from acryo import BackProjectionLoader

    ui.open_tilt_series_with_reference(
        tilt_series_files.json,
        scale=SCALE,
        reference_path=tilt_series_files.reference,
        tomo_hand=TOMO_HAND,
        bin_size=[1],
        filter=None,
        invert_reference=True,
    )
    # RFA needs the source splines of the molecules
    ui.register_path(COORDS_13PF + tilt_series_files.offset)
    ui.map_along_spline(0, molecule_interval=4.1, rotate_molecules=False)
    ui.save_project(tmp_path / "project")
    ui.batch.constructor.add_projects([tmp_path / "project"], clear=True)
    ui.batch.construct_loader(ui.batch._get_loader_paths(), name="Loader")
    loader_in = ui.batch.sta.get_loader("Loader")

    # subtomograms reconstructed from the tilt series are extracted
    ui.batch.sta.align_all_template_free(
        "Loader", mask_params=(2.0, 2.0), size=8.0, max_num_iters=3
    )
    ui.batch.sta.align_all_rfa_template_free(
        "Loader",
        mask_params=(2.0, 2.0),
        size=8.0,
        max_shifts=(1.2, 1.2, 1.2),
        max_rotations=(0.0, 60.0, 0.0),
        range_long=(3.8, "np.inf"),
        angle_max=20.0,
        upsample_factor=2,
        temperature_time_const=0.2,
        num_trials=2,
        max_num_iters=3,
    )
    for name in ["Loader-ALN1", "Loader-ALN2"]:
        aligned = ui.batch.sta.get_loader(name)
        assert aligned.molecules.count() == loader_in.molecules.count()
        assert all(isinstance(ldr, BackProjectionLoader) for ldr in aligned.loaders)


def test_open_tilt_series_dialog(
    ui: CylindraMainWidget,
    tilt_series_files: TiltSeriesFiles,
    tmp_path: Path,
):
    import shutil

    from acryo.projection import TiltSeries

    from cylindra.project import CylindraProject

    # the default settings are written next to the tilt series
    shutil.copy(tilt_series_files.json.parent / "ts.mrc", tmp_path / "ts.mrc")
    json_path = shutil.copy(tilt_series_files.json, tmp_path / "ts.json")
    dialog = ui.FileMenu.open_tilt_series_loader()
    dialog.path = json_path
    dialog.scan_header_or_defaults()
    assert dialog.create_reference  # no default settings yet
    # the pixel size is read from the JSON file
    assert float(dialog.scale.scale_value) == pytest.approx(SCALE, abs=1e-4)

    # the coarse tomogram is reconstructed and saved
    ui.open_tilt_series(
        json_path,
        scale=SCALE,
        reference_scale=2.104,  # bin 2
        tomo_hand=TOMO_HAND,
        tomo_height=38.0,  # nm, 18 slices of 2.104 nm
        dose_per_tilt=3.0,
        bin_size=[1],
        filter=None,
        save_coarse_tomogram=True,
    )
    assert str(ui.macro[-1]).startswith("ui.open_tilt_series(")
    src = ui.tomogram.tilt_series
    assert src.reference_binsize == 2
    assert src.reference.shape == (18, 103, 52)  # tilt images are (206, 104)
    ref_path = tmp_path / "ts_rec_bin2.mrc"
    assert ref_path.exists()
    assert not src.has_unsaved_reference
    assert src.max_dose == 120.0

    # the dose is saved in the project, as it is not in the tilt series file
    assert not src.has_unsaved_tilt_series
    ui.save_project(tmp_path / "project")
    prj = CylindraProject.from_file(tmp_path / "project")
    assert prj.tilt_series.dose_per_tilt == 3.0
    assert "dose_per_tilt=3.0" in prj._open_image_script()
    loaded = prj.load_tomogram(tmp_path / "project").tilt_series
    (weight,) = src.loader.reconstruction_filters
    assert loaded.loader.reconstruction_filters == (weight,)
    assert prj.load_tilt_series_loader().reconstruction_filters == (weight,)
    # the coarse tomogram is shown with inverted contrast
    np.testing.assert_allclose(
        ui._reserved_layers.image_data, -np.asarray(src.reference)
    )

    # the default settings are used next time
    assert dialog.dose_per_tilt == 2.0
    dialog.scan_header_or_defaults()
    assert dialog.dose_per_tilt == 3.0
    assert not dialog.create_reference
    assert Path(dialog.reference_path) == ref_path
    assert dialog.tomo_hand == TOMO_HAND
    assert dialog.tomo_height == pytest.approx(38.0)
    assert dialog.reference_scale == pytest.approx(2.104)
    assert float(dialog.scale.scale_value) == pytest.approx(SCALE, abs=1e-4)

    # the pixel size of the coarse tomogram must not be smaller than the tilt series
    from cylindra.components.tomogram import _tilt_series as _ts

    with pytest.raises(ValueError):
        _ts.prep_reference_tomogram(json_path, SCALE, 0.5, TOMO_HAND, 38.0)

    # the coarse tomogram of a non-integer bin size, which is not saved
    ui.open_tilt_series(
        json_path,
        scale=SCALE,
        reference_scale=2.63,  # bin 2.5
        tomo_hand=TOMO_HAND,
        tomo_height=38.0,  # nm, 14 slices of 2.63 nm
        bin_size=[1],
        filter=None,
        save_coarse_tomogram=False,
    )
    src = ui.tomogram.tilt_series
    assert src.reference_binsize == 2.5
    assert src.reference.shape == (14, 82, 41)
    assert src.reference.scale.x == pytest.approx(SCALE * 2.5)
    # the bin-1 tomogram is of the given height and the size of the tilt images
    assert ui.tomogram.shape == (36, 206, 104)
    assert ui._current_binsize == 2.5
    assert [b for _, b in ui._get_displayable_binsize()] == [2.5]
    np.testing.assert_allclose(
        ui._reserved_layers.image.translate,
        src.tomogram_center - np.array([7, 41, 20]) * SCALE * 2.5,
        atol=1e-6,
    )
    assert src.has_unsaved_reference
    assert not (tmp_path / "ts_rec_bin2.5.mrc").exists()

    # the bin size is in the file name of the saved coarse tomogram
    ui.open_tilt_series(
        json_path,
        scale=SCALE,
        reference_scale=2.63,
        tomo_hand=TOMO_HAND,
        tomo_height=38.0,
        bin_size=[1],
        filter=None,
        save_coarse_tomogram=True,
    )
    ref_path = tmp_path / "ts_rec_bin2.5.mrc"
    assert ref_path.exists()
    dialog.scan_header_or_defaults()
    assert dialog.reference_scale == pytest.approx(2.63)
    ui.open_tilt_series_with_reference(
        json_path,
        scale=SCALE,
        reference_path=ref_path,
        tomo_hand=TOMO_HAND,
        bin_size=[1],
        filter=None,
    )
    # inferred from the pixel size in the header
    assert ui.tomogram.tilt_series.reference_binsize == 2.5

    # size of the tilt series is unknown if the images are missing
    ts = TiltSeries.from_json(json_path.read_text())
    tomo = CylTomogram.from_tilt_series(
        ts.replace(image_path=tmp_path / "missing.mrc", scale=SCALE),
        ip.imread(ref_path),
    )
    ui.GeneralInfo._refer_tomogram(tomo)
    assert "Data size: Unknown (tilt series)" in ui.GeneralInfo.image_info.value


def test_open_simulated_tilt_series_frame(ui: CylindraMainWidget, tmp_path: Path):
    """A simulated tilt series is opened in the frame of the simulation.

    The coarse tomogram of a non-integer bin size (2.6) and of odd sizes does not
    cover the tilt images, and its center voxel is not at their center, so the bin-1
    tomogram must not be derived from it.
    """
    from acryo import TomogramSimulator, pipe

    from cylindra.components.tomogram import _tilt_series as _ts
    from cylindra.project import CylindraProject

    scale = 0.5
    template = TEST_DIR / "beta-tubulin.mrc"
    ui.simulator.create_image_with_straight_line(25, (40, 42, 41.5), scale=scale)
    ui.simulator.generate_molecules(0, 4.06, -0.05, 3, 13, 11.8, (0.0, 0.0))
    sim_shape = tuple(ui.tomogram.shape)
    assert sim_shape == (80, 84, 83)
    layer = ui.mole_layers.last()
    mole = layer.molecules
    spl_true = ui.splines[0].copy()
    ui.simulator.simulate_tilt_series(
        components=[(layer.name, template)],
        save_dir=tmp_path,
        noise_sd_relative=[0],
        tilt_range=(-60.0, 60.0),
        n_tilt=11,
        bfactor=0,
        acquisition_scheme={"dose_per_tilt": 0},
        light_background=True,
    )
    ui.open_tilt_series(
        tmp_path / "image-0.json",
        reference_scale=1.3,  # bin 2.6
        tomo_hand=-1,
        tomo_height=sim_shape[0] * scale,
        bin_size=[1],
    )
    src = ui.tomogram.tilt_series
    assert src.reference_binsize == 2.6
    assert src.reference.shape == (31, 32, 31)
    assert ui.tomogram.shape == sim_shape
    center = (np.array(sim_shape) - 1) / 2 * scale
    np.testing.assert_allclose(src.tomogram_center, center)
    # the old origin at the center voxel of the reference is off by 1 nm along x
    old_center = _ts.reference_tomogram_center(src.reference.shape, 2.6, scale)
    np.testing.assert_allclose(np.asarray(old_center) - center, [-0.25, 0.05, -1.0])

    # the density reconstructed from the tilt series is at the true molecules
    simulator = TomogramSimulator(order=1, scale=scale)
    simulator.add_molecules(mole, pipe.from_file(template))
    truth = simulator.simulate(sim_shape)
    sl = (slice(6, 74), slice(6, 78), slice(6, 76))
    img = np.asarray(ui.tomogram.image[sl].compute())
    shift, _, _ = phase_cross_correlation(truth[sl], img, upsample_factor=20)
    np.testing.assert_allclose(shift, 0.0, atol=0.15)  # (0.5, -0.1, 2.0) if old

    # The coarse tomogram is shown at the same position as the bin-1 tomogram, not at
    # `multiscale_translation` (0.4 nm) in all the axes.
    layers = ui._reserved_layers
    np.testing.assert_allclose(layers.translate, [0.25, -0.05, 1.0])
    ref = np.asarray(layers.image_data, dtype=np.float32)
    grid = np.indices(ref.shape).reshape(3, -1) * 1.3 + layers.translate[:, np.newaxis]
    smooth = ndi.gaussian_filter(np.asarray(ui.tomogram.image.compute()), 1.0)
    img_at_ref = ndi.map_coordinates(smooth, grid / scale, order=1).reshape(ref.shape)
    sl = (slice(3, -3),) * 3
    shift, _, _ = phase_cross_correlation(img_at_ref[sl], -ref[sl], upsample_factor=20)
    np.testing.assert_allclose(shift * 1.3, 0.0, atol=0.15)

    # a denoised image of the coarse tomogram is also at the same position
    path_denoised = tmp_path / "denoised.mrc"
    (-src.reference).set_scale(zyx=1.3, unit="nm").astype(np.float32).imsave(
        path_denoised
    )
    ui.open_reference_image(path_denoised)
    np.testing.assert_allclose(layers.translate, [0.25, -0.05, 1.0])

    # tools that sample the displayed image find the center at the true spline
    ui.tomogram.splines.append(spl_true)
    ui.SplinesMenu.Fitting.fit_splines_manually()
    fitter = ui.spline_fitter
    for pos in range(fitter.pos.max + 1):  # both ends
        fitter.pos.value = pos
        fitter.auto_center()
    assert np.abs(np.mean(fitter.shifts[0], axis=0) * 1.3).max() < 0.25
    fitter.close()
    ui.tomogram.splines.clear()

    # the shape is saved in the project
    ui.save_project(tmp_path / "project")
    project = CylindraProject.from_file(tmp_path / "project")
    assert project.tilt_series.shape == sim_shape
    ui.load_project(tmp_path / "project", filter=None)
    assert ui.tomogram.shape == sim_shape
    np.testing.assert_allclose(ui.tomogram.tilt_series.tomogram_center, center)
    ui.tomogram.tilt_series.release_cache()

    # Projects saved by older versions have no shape, which is that of the reference.
    # Their saved origin is kept.
    json_path = tmp_path / "project" / "project.json"
    js = json.loads(json_path.read_text())
    del js["tilt_series"]["shape"]
    js["tilt_series"]["tomogram_center"] = list(old_center)
    json_path.write_text(json.dumps(js))
    tomo = CylindraProject.from_file(tmp_path / "project").load_tomogram(compute=False)
    assert tomo.shape == (81, 83, 81)  # (31, 32, 31) * 2.6, rounded
    np.testing.assert_allclose(tomo.tilt_series.tomogram_center, old_center)
    tomo.tilt_series.release_cache()
    ui.simulator.close()


def test_tilt_series_source_errors(tilt_series_files: TiltSeriesFiles, tmp_path: Path):
    from cylindra.components.tomogram import _tilt_series as _ts

    tomo = CylTomogram.from_tilt_series(
        tilt_series_files.json,
        ip.imread(tilt_series_files.reference),
        tomo_hand=TOMO_HAND,
    )
    src = tomo.tilt_series
    assert "TiltSeriesSource" in repr(src)
    assert src.shape == (36, 206, 104)
    for kwargs in [{"chunk_size": 63}, {"chunk_margin": -1}, {"binsizes": [0]}]:
        with pytest.raises(ValueError):
            _ts.TiltSeriesSource(src.loader, src.shape, **kwargs)
    with pytest.raises(ValueError):
        src.image(0)

    # without a reference
    no_ref = _ts.TiltSeriesSource(src.loader, src.shape)
    assert no_ref.reference_binsize is None
    with pytest.raises(ValueError):
        no_ref.reconstruct_reference()

    # the reference must be of the same shape and bin size
    with pytest.raises(ValueError):
        src.set_reference(src.reference[:-1])
    other_bin = src.reference.copy()
    other_bin.set_scale(zyx=SCALE * 3, unit="nm")
    with pytest.raises(ValueError):
        src.set_reference(other_bin)
    # bin sizes are integers if close to integers
    assert _ts.normalize_binsize(2.0004) == 2
    assert isinstance(_ts.normalize_binsize(2.0004), int)
    assert _ts.normalize_binsize(2.50000003) == 2.5
    assert _ts.infer_reference_binsize(SCALE * 12.048192771, SCALE) == 12.0482
    assert _ts.normalize_binsize(0.9995) == 1
    for binsize in [0, -1.5, 0.5, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            _ts.normalize_binsize(binsize)
    with pytest.raises(ValueError):  # such as the default scale of 1.0 nm
        _ts.infer_reference_binsize(1.0, SCALE)
    with pytest.raises(ValueError):
        _ts.coarse_tomogram_shape(src.tilt_series, 2, height=0.0)
    with pytest.raises(ValueError):
        _ts.coarse_tomogram_shape(src.tilt_series.replace(scale=None), 2, 30.0)
    with pytest.raises(ValueError):
        _ts.tilt_image_shape(src.tilt_series.replace(image_path=None))
    with pytest.raises(ValueError):
        _ts.reconstruct_coarse_tomogram(src.tilt_series, 2, None, TOMO_HAND)
    with pytest.raises(ValueError):
        _ts.reconstruct_coarse_tomogram(
            src.tilt_series.replace(scale=None), 2, src.reference.shape, TOMO_HAND
        )

    # size of the tilt images
    ts = src.tilt_series
    assert src.nbytes == ts.ntilts * 206 * 104 * 4
    per_tilt = ts.replace(image_path=(ts.image_path,) * ts.ntilts)
    assert _ts.tilt_images_nbytes(per_tilt) == src.nbytes
    assert _ts.tilt_images_nbytes(ts.replace(image_path=None)) is None
    missing = ts.replace(image_path=tmp_path / "missing.mrc")
    assert _ts.tilt_images_nbytes(missing) is None

    # file types of the tilt series
    with pytest.raises(ValueError):
        _ts.read_tilt_series(tmp_path / "tilt_series.txt")
    with pytest.raises(ValueError):
        _ts.read_tilt_series(tmp_path / "tilt_series.edf")  # needs the pixel size
    # the paths of the tilt images are relative to the json file
    (tmp_path / "per_tilt.json").write_text(
        ts.replace(image_path=("ts.mrc",) * ts.ntilts).dump_json()
    )
    read = _ts.read_tilt_series(tmp_path / "per_tilt.json")
    assert read.image_path == (tmp_path / "ts.mrc",) * ts.ntilts
    src.release_cache()


def test_chunk_cache():
    from cylindra.components.tomogram._tilt_series import _ChunkCache

    arr = np.zeros(1, dtype=np.float32)  # 4 bytes
    cache = _ChunkCache(max_bytes=12)
    for key in "abc":
        cache.put(key, arr)
    assert cache.get("a") is arr  # "a" is used recently
    cache.put("d", arr)  # "b" is removed
    assert cache.get("b") is None
    assert cache.get("a") is arr
    cache.put("a", np.zeros(2, dtype=np.float32))  # "c" is removed
    assert cache.get("c") is None
    assert cache.get("a").size == 2
    cache.put("large", np.zeros(4, dtype=np.float32))  # too large to be cached
    assert cache.get("large") is None
    cache.clear()
    assert cache.get("a") is None


def test_scan_relion_tilt_series(ui: CylindraMainWidget, tmp_path: Path):
    """The pixel size and the dose are filled using the STAR file of RELION."""
    # paths in the STAR file are relative to the project directory
    image_dir = tmp_path / "MotionCorr" / "job002"
    star_dir = tmp_path / "AlignTiltSeries" / "job005" / "tilt_series"
    image_dir.mkdir(parents=True)
    star_dir.mkdir(parents=True)
    degrees = np.arange(-15.0, 16.0, 3.0)
    rng = np.random.default_rng(0)
    for i in range(degrees.size):
        with mrcfile.new(image_dir / f"{i}.mrc") as f:
            f.set_data(rng.normal(size=(40, 30)).astype(np.float32))
            f.voxel_size = 8.0
    # not the same as the dose-symmetric scheme assumed by default
    order = np.array([10, 9, 8, 3, 2, 0, 1, 4, 5, 6, 7])
    doses = order * 3.05
    names = [f"MotionCorr/job002/{i}.mrc" for i in range(degrees.size)]
    path = _write_relion_star(star_dir / "TS_01.star", names, degrees, doses)

    dialog = ui.FileMenu.open_tilt_series_loader()
    dialog.path = path
    dialog.scan_header_or_defaults()
    assert dialog.dose_per_tilt == pytest.approx(3.05)
    assert float(dialog.scale.scale_value) == pytest.approx(0.8)
    # not changed if the dose is not recorded
    dialog.dose_per_tilt = 1.5
    dialog.path = _write_relion_star(
        star_dir / "TS_02.star", names, degrees, [0.0] * degrees.size
    )
    dialog.scan_header_or_defaults()
    assert dialog.dose_per_tilt == 1.5

    kwargs = {"reference_scale": 1.6, "tomo_height": 16.0, "bin_size": [1]}
    for dose_per_tilt in [None, 3.05]:
        ui.open_tilt_series(path, **kwargs, dose_per_tilt=dose_per_tilt)
        ts = ui.tomogram.tilt_series.tilt_series
        np.testing.assert_allclose(ts.cumulative_dose, doses)
        np.testing.assert_array_equal(ts.acquisition_order, order)
    ui.open_tilt_series(path, **kwargs, dose_per_tilt=0.0)
    assert ui.tomogram.tilt_series.max_dose is None
    ts = ui.tomogram.tilt_series.tilt_series
    np.testing.assert_array_equal(ts.acquisition_order, order)


def test_infer_tilt_series_scale(tmp_path: Path):
    from acryo.projection import TiltSeries

    from cylindra.widgets.subwidgets.misc import (
        _format_nbytes,
        _get_tilt_series_image_path,
        _infer_scale_for_tilt_series,
        _resolve_path_str,
    )

    image_path = tmp_path / "TS_01.mrc"
    with mrcfile.new(image_path) as f:
        f.set_data(np.zeros((3, 8, 8), dtype=np.float32))
        f.voxel_size = 2.5
    # IMOD
    (tmp_path / "TS_01.edf").write_text("")
    assert _infer_scale_for_tilt_series(tmp_path / "TS_01.edf") == pytest.approx(0.25)
    # RELION 5
    star_path = tmp_path / "TS_01.star"
    names = [f"{i}@{image_path.as_posix()}" for i in (1, 2)]
    _write_relion_star(star_path, names, [3.0, -3.0], [0.0, 3.0])
    assert _infer_scale_for_tilt_series(star_path) == pytest.approx(0.25)
    assert _get_tilt_series_image_path(star_path) == image_path.as_posix()
    # acryo TiltSeries: the pixel size in the JSON file is used
    json_path = tmp_path / "tilt_series.json"
    ts = TiltSeries(
        tilt_angles=[3.0, -3.0],
        tilt_axis_angle=0.0,
        scale=0.2512,
        image_path=Path("TS_01.mrc"),  # relative to the JSON file
    )
    json_path.write_text(ts.dump_json())
    assert _infer_scale_for_tilt_series(json_path) == pytest.approx(0.2512)
    assert _get_tilt_series_image_path(json_path) == image_path.as_posix()
    # the pixel size in the image header if the JSON file does not have it
    json_path.write_text(ts.replace(scale=None).dump_json())
    assert _infer_scale_for_tilt_series(json_path) == pytest.approx(0.25)
    # unknown without the tilt images
    json_path.write_text(ts.replace(scale=None, image_path=None).dump_json())
    assert _infer_scale_for_tilt_series(json_path) is None

    assert _format_nbytes(3 * 1024**3) == "3.00 GB"
    assert _format_nbytes(3 * 1024**2) == "3.00 MB"
    assert _resolve_path_str(f"{image_path};{tmp_path / 'b.mrc'}") == image_path
    assert _resolve_path_str(tmp_path / "TS_*.mrc") == image_path
