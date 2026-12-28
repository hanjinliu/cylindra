import impy as ip
import numpy as np
import polars as pl
import pytest
from acryo.tilt import single_axis
from matplotlib import pyplot as plt
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.transform import Rotation

from cylindra.components import CylSpline, CylTomogram, RadialTemplates
from cylindra.components.tomogram._misc import (
    average_without_missing_wedge,
    create_cross_section_mask,
    mask_missing_wedge,
)
from cylindra.components.visualize import flat_view
from cylindra.const import PropertyNames as H
from cylindra.project._base import MissingWedge

from ._const import TEST_DIR
from .utils import TUBE_X0, TUBE_Z0, tube_image

coords_13pf = [[18.97, 190.0, 28.99], [18.97, 107.8, 51.48], [18.97, 35.2, 79.90]]
coords_14pf = [[21.97, 123.1, 32.98], [21.97, 83.3, 40.5], [21.97, 17.6, 64.96]]

params = [(coords_13pf, 13, 8.3, (0.0, 0.05)), (coords_14pf, 14, 7.5, (-0.25, -0.13))]


@pytest.mark.parametrize(["coords", "npf", "rise", "twist_range"], params)
def test_run_all(coords, npf, rise, twist_range):
    path = TEST_DIR / f"{npf}pf_MT.tif"
    tomo = CylTomogram.imread(path)
    repr(tomo)

    assert tomo.scale == pytest.approx(1.052, abs=1e-6)

    # the length of spline is ~80 nm
    tomo.add_spline(coords=coords)
    tomo.fit()
    tomo.refine()
    tomo.make_anchors(n=3)
    assert tomo.splines.collect_localprops() is None
    assert tomo.splines.collect_globalprops() is None
    tomo.measure_radius(positions="auto")
    tomo.measure_radius(positions=[0.2, 0.8])
    tomo.measure_radius()
    assert tomo.splines.collect_localprops() is None
    assert H.radius in tomo.splines.collect_globalprops(allow_none=False).columns

    tomo.make_anchors(interval=30)
    assert tomo.splines.collect_localprops() is None
    assert H.radius in tomo.splines.collect_globalprops(allow_none=False).columns
    assert H.spacing not in tomo.splines.collect_globalprops(allow_none=False).columns

    tomo.local_cft_params(i=0)
    assert tomo.splines.collect_localprops() is not None
    assert H.radius in tomo.splines.collect_globalprops(allow_none=False).columns
    assert H.spacing not in tomo.splines.collect_globalprops(allow_none=False).columns

    tomo.make_anchors(interval=30)
    assert tomo.splines.collect_localprops() is not None
    assert H.radius in tomo.splines.collect_globalprops(allow_none=False).columns
    assert H.spacing not in tomo.splines.collect_globalprops(allow_none=False).columns

    tomo.global_cft_params(i=0)
    assert tomo.splines.collect_localprops() is not None
    assert H.radius in tomo.splines.collect_globalprops(allow_none=False).columns
    assert H.spacing in tomo.splines.collect_globalprops(allow_none=False).columns

    spl = tomo.splines[0]
    spacing_mean = spl.props.loc[H.spacing].mean()
    spacing_glob = spl.props.get_glob(H.spacing)

    # GDP-bound microtubule has spacing in this range
    assert 4.08 < spacing_glob < 4.11
    assert spacing_glob == pytest.approx(spacing_mean, abs=5e-3)
    assert all(spl.props.loc[H.npf] == npf)
    assert all(spl.props.loc[H.rise] > rise)
    tw_min, tw_max = twist_range
    assert tw_min < spl.props.get_glob(H.twist) < tw_max

    # check cylinder parameters
    cp = tomo.splines[0].cylinder_params()
    assert cp.spacing == pytest.approx(spl.props.get_glob(H.spacing), abs=1e-6)
    assert cp.twist == pytest.approx(spl.props.get_glob(H.twist), abs=1e-6)
    assert cp.skew == pytest.approx(spl.props.get_glob(H.skew), abs=1e-6)
    assert cp.rise_angle == pytest.approx(spl.props.get_glob(H.rise), abs=1e-6)

    tomo.local_radii()
    tomo.local_cft_params(radius="local")
    tomo.local_cft_params(radius=10.2, update_glob=True)
    # global properties updated by the local ones must be self-consistent
    spl = tomo.splines[0]
    spacing_glob = spl.props.get_glob(H.spacing)
    twist_glob = spl.props.get_glob(H.twist)
    assert spacing_glob == pytest.approx(spl.props.loc[H.spacing].mean(), abs=1e-5)
    assert twist_glob == pytest.approx(spl.props.loc[H.twist].mean(), abs=1e-5)
    cp = spl.cylinder_params(radius=10.2)
    assert cp.spacing == pytest.approx(spacing_glob, abs=1e-4)
    assert cp.twist == pytest.approx(twist_glob, abs=1e-4)

    repr(tomo.splines[0].props)
    tomo.splines[0].props[H.spacing]
    tomo.splines[0].props.select([H.spacing])
    tomo.splines[0].props.update_glob({H.spacing: 4.0})
    tomo.splines[0].props.drop_glob(H.spacing)
    tomo.splines[0].props.drop_loc(H.spacing)
    tomo.splines[0].props.clear_loc()
    tomo.splines[0].props.clear_glob()
    del tomo.splines[0].anchors


def test_chunked_straightening():
    path = TEST_DIR / "14pf_MT.tif"
    tomo = CylTomogram.imread(path, binsize=[1, 2])

    # the length of spline is ~80 nm
    tomo.add_spline(
        np.array([[21.97, 123.1, 32.98], [21.97, 83.3, 40.5], [21.97, 17.6, 64.96]])
    )
    tomo.fit()
    tomo.make_anchors(n=3)
    tomo.measure_radius()

    # chunks are interpolated separately, so they may differ by float32 rounding
    st0 = tomo.straighten(i=0, chunk_length=200)
    st1 = tomo.straighten(i=0, chunk_length=32)
    assert st0.shape == st1.shape
    assert_allclose(st0.value, st1.value, rtol=1e-6)
    st0 = tomo.straighten_cylindric(i=0, chunk_length=200)
    st1 = tomo.straighten_cylindric(i=0, chunk_length=32)
    assert st0.shape == st1.shape
    assert_allclose(st0.value, st1.value, rtol=1e-6)

    st0 = tomo.straighten(i=0, chunk_length=200, binsize=2)
    st1 = tomo.straighten(i=0, chunk_length=32, binsize=2)
    assert st0.shape == st1.shape
    assert_allclose(st0.value, st1.value, rtol=1e-6)
    st0 = tomo.straighten_cylindric(i=0, chunk_length=200, binsize=2)
    st1 = tomo.straighten_cylindric(i=0, chunk_length=32, binsize=2)
    assert st0.shape == st1.shape
    assert_allclose(st0.value, st1.value, rtol=1e-6)


def _tube_tomogram() -> CylTomogram:
    tomo = CylTomogram.from_image(tube_image(), binsize=[2, 4])
    tomo.add_spline(
        [[TUBE_Z0, 15.0, TUBE_X0], [TUBE_Z0, 85.0, TUBE_X0]],
        config={"fit_width": 40.0},
    )
    tomo.splines[0].radius = 11.0
    return tomo


@pytest.mark.parametrize("binsize", [1, 2, 4])
def test_fit_binned_on_axis(binsize: int):
    tomo = _tube_tomogram()
    tomo.fit(i=0, binsize=binsize, max_interval=20.0)
    pos = tomo.splines[0].map(np.linspace(0.1, 0.9, 5))
    assert_allclose(pos[:, 0], TUBE_Z0, atol=0.1)
    assert_allclose(pos[:, 2], TUBE_X0, atol=0.1)


@pytest.mark.parametrize("binsize", [1, 2, 4])
def test_straighten_binned_centered(binsize: int):
    tomo = _tube_tomogram()
    st = tomo.straighten(0, size=40.0, binsize=binsize)
    proj = -np.asarray(st.mean(axis="y"))  # (z, x)
    proj -= proj.min()
    for prof in [proj.sum(axis=1), proj.sum(axis=0)]:
        center = np.sum(prof * np.arange(prof.size)) / prof.sum()
        assert center == pytest.approx((prof.size - 1) / 2, abs=0.05)


@pytest.mark.parametrize("orientation", [None, "PlusToMinus", "MinusToPlus"])
def test_mapping(orientation):
    from cylindra.widgets._annealing import get_distances

    path = TEST_DIR / "13pf_MT.tif"
    tomo = CylTomogram.imread(path)
    tomo.add_spline(coords=[[18.97, 190.0, 28.99], [18.97, 107.8, 51.48]])
    tomo.fit()
    tomo.splines[0].radius = 9
    tomo.splines[0].orientation = "PlusToMinus"
    tomo.global_cft_params(nsamples=2)
    mole = tomo.map_monomers(i=None, orientation=orientation)[0]
    dist_lon, dist_lat = get_distances(mole, tomo.splines[0], scale_factor=1)
    # should be uniquely distributed
    assert np.quantile(dist_lon, 0.95) - np.quantile(dist_lon, 0.05) < 0.015
    assert np.quantile(dist_lat, 0.95) - np.quantile(dist_lat, 0.05) < 0.015
    tomo.map_centers(orientation=orientation)
    tomo.map_pf_line(orientation=orientation)


@pytest.mark.parametrize("prop_to_use", ["local", "both"])
def test_map_monomers_heterogeneous(prop_to_use):
    from cylindra.components._cylinder_params import CylinderParameters

    tomo = CylTomogram.dummy(scale=1.0, shape=(10, 10, 10))
    tomo.add_spline([[5.0, y, 5.0] for y in np.linspace(0, 300, 40)])
    spl = tomo.splines[0]
    spl.make_anchors(interval=10.0)
    # compacted (4.0 nm) and expanded (4.2 nm) halves, and the twist changes its sign
    # between the halves, so that the local moire periods diverge.
    is_second_half = spl.anchors > 0.5
    rows = []
    spacings = np.where(is_second_half, 4.2, 4.0)
    twists = np.where(is_second_half, 0.1, -0.1)
    for sp, tw in zip(spacings, twists, strict=True):
        cp = CylinderParameters.solve(
            spacing=sp, twist=tw, radius=11.5, npf=13, start=3, rise_sign=-1
        )
        rows.append(
            {H.spacing: cp.spacing, H.twist: cp.twist, H.skew: cp.skew,
             H.pitch: cp.pitch, H.moire_period: cp.moire_period, H.npf: 13,
             H.start: 3, H.rise: cp.rise_angle, H.radius: 11.0}
        )  # fmt: skip
    spl.props.update_loc(pl.DataFrame(rows), 50.0)
    spl.props.update_glob(
        {H.spacing: 4.1, H.twist: 0.0, H.npf: 13, H.start: 3, H.radius: 11.0}
    )
    mole_glob = tomo.map_monomers(i=0, radius=11.0, offsets=None)
    mole = tomo.map_monomers(i=0, radius=11.0, prop_to_use=prop_to_use, offsets=None)

    # longitudinal intervals should follow the local spacing
    df = mole.features.with_columns(pl.Series("i", np.arange(mole.count())))
    for pf in range(13):
        sub = df.filter(pl.col("pf-id") == pf).sort("nth")
        pos = mole.pos[sub["i"].to_numpy()]
        dist = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        y = sub["position-nm"].to_numpy()[:-1]
        assert_allclose(dist[y < 120], 4.0, atol=0.01)
        assert_allclose(dist[y > 180], 4.2, atol=0.01)

    # the lattice phase determined by the offsets should be kept
    assert np.abs(np.mean(mole.pos - mole_glob.pos, axis=0)).max() < 0.05

    # the result should not depend on the extensions
    mole_ext = tomo.map_monomers(
        i=0, radius=11.0, prop_to_use=prop_to_use, extensions=(3, 2), offsets=None
    )
    sl = (mole_ext.features["nth"] >= 0) & (
        mole_ext.features["nth"] < mole.features["nth"].max() + 1
    )
    assert_allclose(mole_ext.pos[sl.to_numpy()], mole.pos, atol=0.02)

    if prop_to_use == "both":
        # skew is used if twist is not available
        spl.props.drop_loc(H.twist)
        mole_skew = tomo.map_monomers(
            i=0, radius=11.0, prop_to_use=prop_to_use, offsets=None
        )
        assert_allclose(mole_skew.pos, mole.pos, atol=1e-3)

    # global radius is used if local radius is not available
    spl.props.drop_loc(H.radius)
    mole_no_local_radius = tomo.map_monomers(
        i=0, radius=11.0, prop_to_use=prop_to_use, offsets=None
    )
    assert_allclose(mole_no_local_radius.pos, mole.pos, atol=1e-3)

    # either local or global radius is required
    spl.props.drop_glob(H.radius)
    with pytest.raises(ValueError, match="Neither local nor global radius"):
        tomo.map_monomers(i=0, radius=11.0, prop_to_use=prop_to_use, offsets=None)

    # not implemented yet
    with pytest.raises(NotImplementedError, match="by_phase"):
        tomo.map_monomers(i=0, radius=11.0, prop_to_use=prop_to_use)


@pytest.mark.parametrize("npf, start, twist", [(13, 3, 0.05), (12, 2, 0.4)])
def test_map_monomers_by_phase(npf: int, start: int, twist: float):
    from scipy.spatial import cKDTree

    scale = 1.0
    shape = (40, 90, 40)
    glob = {H.spacing: 4.08, H.twist: twist, H.npf: npf, H.start: start, H.radius: 9.0}
    tomo = CylTomogram.dummy(scale=scale, shape=shape)
    tomo.add_spline([[17.0, 10.0, 16.0], [21.0, 80.0, 23.0]])
    tomo.splines[0].props.update_glob(glob)
    offsets = (1.3, 0.15)
    truth = tomo.map_monomers(i=0, offsets=offsets, extensions=(3, 3))

    # dark-background image of Gaussian blobs
    zz, yy, xx = np.indices(shape, dtype=np.float32) * scale
    img = np.zeros(shape, dtype=np.float32)
    for z, y, x in truth.pos:
        img += np.exp(-((zz - z) ** 2 + (yy - y) ** 2 + (xx - x) ** 2) / 2)

    def _max_dist(tomo: CylTomogram, **kwargs):
        mole = tomo.map_monomers(i=0, **kwargs)
        return cKDTree(truth.pos).query(mole.pos)[0].max()

    spl = tomo.splines[0].copy(copy_props=False)
    spl.radius = 9.0
    tomo = CylTomogram.from_image(ip.asarray(img, axes="zyx"), scale=scale)
    tomo.splines.append(spl)
    df = tomo.global_cft_params(i=0, nsamples=2)
    assert (df[H.npf][0], df[H.start][0]) == (npf, start)
    assert spl.props.has_glob([H.phase_h, H.phase_v])
    assert _max_dist(tomo) < 0.15
    assert _max_dist(tomo, offsets=None) > 1.0

    # offsets can be restored from the molecules
    mole = tomo.map_monomers(i=0)
    assert_allclose(
        spl.offsets_of_molecules(mole), spl.offsets_from_phases(), atol=1e-3
    )

    # other mapping methods must be consistent with `map_monomers`
    coords = mole.features.select("nth", "pf-id").to_numpy()
    assert_allclose(tomo.map_on_grid(i=0, coords=coords).pos, mole.pos, atol=1e-3)
    for kwargs in [{}, {"offsets": None}, {"offsets": offsets}, {"radius": 8.0}]:
        spacing = spl.props.get_glob(H.spacing)
        mole = tomo.map_monomers(i=0, **kwargs)
        mole_pf = tomo.map_pf_line(i=0, interval=spacing, **kwargs)
        mole_pf0 = mole.filter(pl.col("pf-id") == 0)
        assert_allclose(mole_pf.pos, mole_pf0.pos, atol=1e-3)
        assert_allclose(mole_pf.y, mole_pf0.y, atol=1e-3)
        mole_pf = tomo.map_pf_line(i=0, interval=spacing * 2, **kwargs)
        assert_allclose(mole_pf.pos, mole_pf0.pos[::2], atol=1e-3)

    # the phases are not correct after the spline coordinates are changed
    for lims in [(0.1, 0.8), (1.0, 0.0)]:
        tomo.splines[0] = spl.clip(*lims)
        with pytest.raises(ValueError, match="not available"):
            tomo.map_monomers(i=0)
    # measure again using the inverted spline
    tomo.global_cft_params(i=0, nsamples=2)
    assert _max_dist(tomo) < 0.15

    # phases are not correct for different lattice
    spl_new = spl.copy().update_props(npf=npf, start=start)
    assert spl_new.offsets_from_phases() == spl.offsets_from_phases()
    with pytest.raises(ValueError, match="not of the given npf"):
        spl.offsets_from_phases(npf=npf + 1)
    spl_new.update_props(npf=npf + 1)
    assert not spl_new.props.has_glob(H.phase_h)
    tomo.splines[0] = spl_new
    with pytest.raises(ValueError, match="not available"):
        tomo.map_monomers(i=0)
    with pytest.raises(ValueError, match="'by_phase' or None"):
        tomo.map_monomers(i=0, offsets="xyz")


def test_local_cft():
    path = TEST_DIR / "13pf_MT.tif"
    tomo = CylTomogram.imread(path, binsize=[1, 2])
    tomo.add_spline(coords=[[18.97, 190.0, 28.99], [18.97, 107.8, 51.48]])
    with pytest.raises(IndexError):
        tomo.fit(i=1)
    with pytest.raises(ValueError):
        tomo.fit(i=[0, 0])
    with pytest.raises(TypeError):
        tomo.fit(i="x")
    tomo.fit(i=-1)
    tomo.splines[0].radius = 9
    tomo.make_anchors(n=3)
    tomo.local_cft(i=0)
    tomo.local_cft(i=0, binsize=2)
    tomo.local_cps(i=0)


def test_peak_detector_radial_weight():
    from cylindra.components._peak import PeakDetector

    rng = np.random.default_rng(0)
    img = ip.asarray(rng.normal(size=(3, 20, 30)).astype(np.float32), axes="rya")
    key = ip.slicer.y[2:6].a[5:9]
    det = PeakDetector(img, nsamples=2)
    pw_inc = det.dft(key, upsample_factor=[1, 3, 3])
    # coherent sum with unit weight on a single radius is the power of that radius
    for r in range(3):
        weight = np.zeros(3, dtype=np.complex128)
        weight[r] = 1.0
        pw_r = PeakDetector(img[r : r + 1], nsamples=2).dft(key, [1, 3, 3])
        assert_allclose(
            det.dft(key, [1, 3, 3], radial_weight=weight), pw_r, rtol=1e-4, atol=1e-6
        )
    # incoherent sum is the sum of the radial powers
    pw_each = [
        det.dft(key, [1, 3, 3], radial_weight=np.eye(3)[r].astype(np.complex128))
        for r in range(3)
    ]
    assert_allclose(np.sum(pw_each, axis=0), pw_inc, rtol=1e-4, atol=1e-3)
    with pytest.raises(ValueError):
        det.dft(key, [1, 3, 3], radial_weight=np.ones(2, dtype=np.complex128))


@pytest.mark.parametrize("nsamples", [1, 3, 8])
@pytest.mark.parametrize("range_y, range_a", [((2, 6), (5, 9)), ((-2, 3), (-4, -1))])
def test_peak_detector_dft_of_rotated_images(nsamples: int, range_y, range_a):
    from cylindra.components._peak import PeakDetector

    rng = np.random.default_rng(0)
    img = ip.asarray(rng.normal(size=(3, 20, 31)).astype(np.float32), axes="rya")
    img.set_scale(r=0.5, y=0.6, a=0.7)
    weight = rng.normal(size=3) + 1j * rng.normal(size=3)
    key = ip.slicer.y[slice(*range_y)].a[slice(*range_a)]

    # rotate the image and calculate DFT for each sample
    pw, pw_weighted = [], []
    for i in range(nsamples):
        rotated = np.roll(img.value, -int(31 / nsamples * i), axis=2)
        rotated = ip.asarray(rotated, axes="rya")
        ft = np.asarray(rotated.local_dft(key, upsample_factor=[4, 5], dims="ya"))
        pw.append(np.sum(np.abs(ft) ** 2, axis=0))
        pw_weighted.append(np.abs(np.tensordot(weight.conj(), ft, axes=(0, 0))) ** 2)

    det = PeakDetector(img, nsamples=nsamples)
    out = det.dft(key, [1, 4, 5])
    assert_allclose(out, np.mean(pw, axis=0), rtol=1e-3, atol=1e-2)
    assert (out.scale.y, out.scale.a) == pytest.approx((0.6, 0.7))
    out = det.dft(key, [1, 4, 5], radial_weight=weight)
    assert_allclose(out, np.mean(pw_weighted, axis=0), rtol=1e-3, atol=1e-2)


@pytest.mark.parametrize("sigma, width", [(1.2, 1.35), (2.5, 2.7), (4.0, 5.4)])
def test_find_centroid_peak_subpixel(sigma: float, width: float):
    from cylindra.components._peak import find_centroid_peak

    # the result should not depend on where the peak falls on the sampling grid
    x = np.arange(40)
    for center in np.linspace(20.3, 21.3, 21):
        prof = np.exp(-((x - center) ** 2) / (2 * sigma**2)) + 0.1
        assert find_centroid_peak(prof, width, width) == pytest.approx(center, abs=5e-3)
    with pytest.raises(ValueError):
        find_centroid_peak(np.full(40, np.nan), width, width)


def test_local_cft_radial_templates():
    path = TEST_DIR / "13pf_MT.tif"
    tomo = CylTomogram.imread(path)
    tomo.add_spline(coords=coords_13pf)
    tomo.fit()
    tomo.measure_radius()
    tomo.make_anchors(interval=20)
    df0 = tomo.local_cft_params(i=0, update=False)
    df1 = tomo.local_cft_params(i=0, update=False, radial_templates="global")
    assert df0.columns == df1.columns
    assert_array_equal(df1[H.npf], 13)
    assert_array_equal(df1[H.start], 3)
    assert_allclose(df1[H.spacing], df0[H.spacing], atol=0.02)
    # too short to make leave-one-out templates
    tomo.local_cft_params(i=0, update=False, radial_templates="global", depth=100)

    # custom templates
    tmpl = RadialTemplates.from_profiles(tomo.global_radial_ft_profiles(i=0))
    df2 = tomo.local_cft_params(i=0, update=False, radial_templates=tmpl)
    assert_array_equal(df2[H.npf], 13)
    assert_array_equal(df2[H.start], 3)
    assert_allclose(df2[H.spacing], df1[H.spacing], atol=0.02)
    df3 = tomo.local_cft_params(i=0, update=False, radial_templates=tmpl.invert())
    assert_array_equal(df3[H.npf], 13)
    tomo.add_multiscale(2)  # templates are in nm, so they can be used at any bin
    df4 = tomo.local_cft_params(i=0, update=False, radial_templates=tmpl, binsize=2)
    assert_array_equal(df4[H.npf], 13)

    tomo.local_radii()
    dfl0 = tomo.local_cft_params(i=0, update=False, radius="local")
    dfl1 = tomo.local_cft_params(i=0, radius="local", radial_templates="global")
    assert_allclose(dfl1[H.spacing], dfl0[H.spacing], atol=0.02)
    tomo.local_cft_params(i=0, radius="local", radial_templates=tmpl)
    with pytest.raises(ValueError):
        tomo.local_cft_params(i=0, update=False, radial_templates="local")
    with pytest.raises(ValueError):  # no overlap
        tomo.local_cft_params(
            i=0, update=False, radial_templates=tmpl._replace(dr=tmpl.dr + 100)
        )
    with pytest.raises(ValueError):  # not increasing
        tomo.local_cft_params(
            i=0, update=False, radial_templates=tmpl._replace(dr=tmpl.dr[::-1])
        )


def test_global_radial_templates_cover_anchors():
    from cylindra.components.tomogram._cyl_tomo import _prep_radial_templates

    tomo = CylTomogram.imread(TEST_DIR / "13pf_MT.tif")
    tomo.add_spline(coords=coords_13pf)
    tomo.fit()
    tomo.measure_radius()
    tomo.make_anchors(interval=20)
    spl = tomo.splines[0]
    # radii of anchors whose radial samples are not all inside the samples of the
    # whole range
    radii = [10.6, 10.7, 11.3, 10.9, 10.8, 11.0, 10.65, 11.1, 10.95]
    assert spl.anchors.size == len(radii)
    r_ranges = [spl.radius_range(r) for r in radii]
    img = tomo.get_multiscale_or_original(1)
    out = _prep_radial_templates(spl, radii, r_ranges, 20.0, img)
    for tmpl in out:
        if tmpl is not None:
            assert np.all(tmpl.h != 0)
            assert np.all(tmpl.v != 0)


def test_place_radial_templates():
    from cylindra.components.tomogram._cyl_tomo import _place_radial_templates

    dr = np.linspace(-2.5, 2.5, 6)
    h = np.exp(1j * dr) * np.hanning(6)
    tmpl = RadialTemplates(dr=dr, h=h, v=None)
    # the template follows the radius of each anchor
    ranges = [(9.0, 14.0), (10.0, 15.0)]
    out = _place_radial_templates([tmpl, tmpl], [11.5, 12.5], ranges, scale=1.0)
    assert out[1].v is None
    assert_allclose(out[0].dr, [-2.0, -1.0, 0.0, 1.0, 2.0])
    assert_allclose(out[1].dr, out[0].dr)
    assert_allclose(out[1].h, out[0].h)
    assert_allclose(
        out[0].h,
        np.interp(out[0].dr, dr, h.real) + 1j * np.interp(out[0].dr, dr, h.imag),
    )
    assert_allclose(tmpl.invert().h, h.conj())

    # rounding errors must not put the samples at the edges outside the template
    dr = np.linspace(-2.0, 2.0, 9)
    h = np.exp(1j * dr) + 1.0
    tmpl = RadialTemplates(dr=dr, h=h, v=h)
    for eps in [1e-12, -1e-12]:
        out = _place_radial_templates([tmpl], [11.5 + eps], [(9.0, 14.0)], scale=1.0)
        assert_allclose(out[0].h, h[::2], rtol=0, atol=1e-9)
        out = _place_radial_templates([tmpl], [11.5 + eps], [(9.25, 13.75)], scale=0.5)
        assert_allclose(out[0].h, h, rtol=0, atol=1e-9)


def _wave(amp, phase, yfreq: int, afreq: int, shape: tuple[int, int]):
    """Plane waves of the given (y, a) frequency for each radius, axes "rya"."""
    ny, na = shape
    y = np.arange(ny)[np.newaxis, :, np.newaxis]
    a = np.arange(na)[np.newaxis, np.newaxis, :]
    amp = np.asarray(amp)[:, np.newaxis, np.newaxis]
    phase = np.asarray(phase)[:, np.newaxis, np.newaxis]
    return amp * np.cos(2 * np.pi * (yfreq * y / ny + afreq * a / na) + phase)


def test_estimate_r_profiles_polar():
    from cylindra.components._ftprops import LatticeAnalyzer
    from cylindra.components.spline import SplineConfig

    nr, ny, na = 5, 82, 69
    rc = 11.0
    amp_h = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    phase_h = 0.4 * np.arange(nr) - 0.3
    amp_v = np.array([0.5, 1.0, 2.0, 1.5, 0.5])
    phase_v = -0.3 * np.arange(nr) - 0.4
    # h peak at (y, a) = (0, 13); v peak at (20, -3), i.e. spacing = 82 / 20 = 4.1 nm
    arr = (
        _wave(amp_h, phase_h, 0, 13, (ny, na))
        + _wave(amp_v, phase_v, 20, -3, (ny, na))
        + 5.0
    )
    img = ip.asarray(arr.astype(np.float32), axes="rya").set_scale(
        r=1.0, y=1.0, a=2 * np.pi * rc / na, unit="nm"
    )
    prof = LatticeAnalyzer(SplineConfig()).estimate_r_profiles_polar(
        img, rc, nsamples=2
    )
    assert_allclose(prof.radius, rc + np.arange(nr) - (nr - 1) / 2)
    assert_allclose(prof.dr, np.arange(nr) - (nr - 1) / 2)
    prof_r0 = LatticeAnalyzer(SplineConfig()).estimate_r_profiles_polar(
        img, rc, nsamples=2, r0=10.5
    )
    assert prof_r0.r0 == 10.5
    assert_allclose(prof_r0.dr, prof.radius - 10.5)
    assert_allclose(prof_r0.radius, prof.radius)
    assert_allclose(prof_r0.h, prof.h)
    # coefficient of cos(...) at its frequency is amp * ny * na / 2 * exp(i * phase)
    norm = ny * na / 2
    assert_allclose(prof.h_amp, amp_h * norm, rtol=1e-5)
    assert_allclose(prof.v_amp, amp_v * norm, rtol=1e-5)
    assert_allclose(np.exp(1j * prof.h_phase), np.exp(1j * phase_h), atol=1e-5)
    assert_allclose(np.exp(1j * prof.v_phase), np.exp(1j * phase_v), atol=1e-5)
    assert np.all(np.abs(prof.h_phase) <= np.pi)
    assert np.all(np.abs(prof.v_phase) <= np.pi)


def test_radial_ft_profiles():
    from cylindra.components._ftprops import LatticeAnalyzer, radial_grid

    def _complex(amp, phase):
        return amp * np.exp(1j * phase)

    def _similarity(p, q):
        return abs(np.vdot(p, q)) / np.linalg.norm(p) / np.linalg.norm(q)

    path = TEST_DIR / "13pf_MT.tif"
    tomo = CylTomogram.imread(path, binsize=[1, 2])
    tomo.add_spline(coords=coords_13pf)
    tomo.fit()
    tomo.measure_radius()
    tomo.make_anchors(interval=20)
    spl = tomo.splines[0]
    rmin, rmax = spl.radius_range()
    radii = radial_grid(rmin, rmax, tomo.scale)

    glob = tomo.global_radial_ft_profiles(i=0)
    loc = tomo.local_radial_ft_profiles(i=0)
    assert len(loc) == spl.anchors.size
    for prof in [glob, *loc]:
        # radii are relative to the spline radius
        assert prof.r0 == pytest.approx(spl.radius)
        assert_allclose(prof.dr, radii - spl.radius)
        assert_allclose(prof.radius, radii)
        for arr in [prof.h_amp, prof.h_phase, prof.v_amp, prof.v_phase]:
            assert arr.shape == radii.shape
        assert np.all(prof.h_amp >= 0)
        assert np.all(prof.v_amp >= 0)

    # local profiles are the global one with noise, up to a phase factor that
    # depends on the lattice offset
    glob_h = _complex(glob.h_amp, glob.h_phase)
    glob_v = _complex(glob.v_amp, glob.v_phase)
    assert_allclose(glob.h, glob_h)
    assert_allclose(glob.v, glob_v)
    for prof in loc:
        assert _similarity(glob_h, _complex(prof.h_amp, prof.h_phase)) > 0.95
        assert _similarity(glob_v, _complex(prof.v_amp, prof.v_phase)) > 0.95

    # the radial template is the normalized global profile if nothing is excluded
    img_st = tomo.straighten_cylindric(0, radii=(rmin, rmax))
    tmpl = LatticeAnalyzer(spl.config).estimate_radial_templates(
        img_st, (rmin + rmax) / 2, [(-2.0, -1.0)], r0=spl.radius
    )[0]
    assert_allclose(tmpl.h, glob_h / np.linalg.norm(glob_h), atol=1e-8)
    assert_allclose(tmpl.v, glob_v / np.linalg.norm(glob_v), atol=1e-8)
    assert_allclose(tmpl.dr, glob.dr)
    tmpl_glob = RadialTemplates.from_profiles(glob)
    for a, b in zip(tmpl, tmpl_glob, strict=True):
        assert_allclose(a, b, atol=1e-8)

    # with a radial margin, the templates cover one more sample on each side while the
    # peaks are detected in the original range
    img_wide = tomo.straighten_cylindric(
        0, radii=(rmin - tomo.scale, rmax + tomo.scale)
    )
    tmpl_m = LatticeAnalyzer(spl.config).estimate_radial_templates(
        img_wide, (rmin + rmax) / 2, [(-2.0, -1.0)], r0=spl.radius, margin=1
    )[0]
    assert_allclose(tmpl_m.dr[1:-1], glob.dr)
    assert _similarity(tmpl_m.h[1:-1], glob_h) > 0.9999
    assert _similarity(tmpl_m.v[1:-1], glob_v) > 0.9999
    with pytest.raises(ValueError):
        LatticeAnalyzer(spl.config).estimate_radial_templates(
            img_st, (rmin + rmax) / 2, [(-2.0, -1.0)], margin=3
        )

    # inverting the spline conjugates the profiles
    tomo.splines[0] = spl.invert()
    glob_inv = tomo.global_radial_ft_profiles(i=0)
    tomo.splines[0] = spl
    assert _similarity(glob.h.conj(), glob_inv.h) > 0.999
    assert _similarity(glob.v.conj(), glob_inv.v) > 0.999

    # binned image
    glob_bin2 = tomo.global_radial_ft_profiles(i=0, binsize=2)
    loc_bin2 = tomo.local_radial_ft_profiles(i=0, binsize=2)
    assert_allclose(glob_bin2.radius, radial_grid(rmin, rmax, tomo.scale * 2))
    for prof in loc_bin2:
        assert_allclose(prof.radius, glob_bin2.radius)
        assert_allclose(prof.dr, glob_bin2.dr)

    # multiple splines
    tomo.add_spline(coords=coords_13pf[:2])
    tomo.splines[1].radius = spl.radius
    tomo.make_anchors(i=1, n=2)
    loc_all = tomo.local_radial_ft_profiles()
    assert [len(profs) for profs in loc_all] == [spl.anchors.size, 2]
    glob_all = tomo.global_radial_ft_profiles(i=[0, 1])
    assert len(glob_all) == 2
    assert_allclose(glob_all[0].h_amp, glob.h_amp)

    # local radius
    tomo.local_radii(i=0)
    loc_r = tomo.local_radial_ft_profiles(i=0, radius="local")
    for prof, r0 in zip(loc_r, spl.props.get_loc(H.radius), strict=True):
        assert prof.r0 == pytest.approx(r0)
        assert_allclose(prof.radius, radial_grid(*spl.radius_range(r0), tomo.scale))


def test_global_cft():
    path = TEST_DIR / "13pf_MT.tif"
    tomo = CylTomogram.imread(path, binsize=[1, 2])
    tomo.add_spline(coords=[[18.97, 190.0, 28.99], [18.97, 107.8, 51.48]])
    tomo.fit()
    tomo.splines[0].radius = 9
    tomo.make_anchors(n=3)
    tomo.global_cft(0)
    tomo.global_cft(0, binsize=2)
    tomo.splines[0].props.loc = {"x": [0, 1, -1]}
    tomo.splines[0].props.glob = {"x": 0}
    with pytest.raises(ValueError):
        tomo.splines[0].props.glob = {"y": [0, 1]}
    tomo.splines[0].props.get_loc(pl.col("x") + 1)
    _DEFAULT = object()
    assert tomo.splines[0].props.get_loc("z", default=_DEFAULT) is _DEFAULT
    with pytest.raises(ValueError):
        tomo.splines[0].props.get_loc(pl.col("x") + 1, default=0)
    with pytest.raises(TypeError):
        tomo.splines[0].props.get_loc(1)
    assert tomo.splines[0].props.get_glob(pl.col("x") + 1) == 1
    assert tomo.splines[0].props.get_glob("z", default=11) == 11
    with pytest.raises(ValueError):
        tomo.splines[0].props.get_glob(pl.col("x") + 1, default=0)
    with pytest.raises(TypeError):
        tomo.splines[0].props.get_glob(1)


@pytest.mark.parametrize(
    "tilt",
    [
        None,
        (-40, 40),
        {"kind": "none"},
        {"kind": "x", "range": (-40, 40)},
        {"kind": "y", "range": (-40, 40)},
        {"kind": "dual", "xrange": (-40, 40), "yrange": (-50, 50)},
    ],
)
def test_imread(tilt):
    path = TEST_DIR / "13pf_MT.tif"
    tomo = CylTomogram.imread(path, binsize=[1], tilt=tilt, compute=False)
    tilt0 = tomo.tilt
    wedge_model = MissingWedge.parse(tomo.tilt)
    tomo = CylTomogram.imread(
        path, binsize=[1], tilt=wedge_model.as_param(), compute=False
    )
    assert tilt0 == tomo.tilt


def test_spline_list():
    path = TEST_DIR / "13pf_MT.tif"
    tomo = CylTomogram.imread(path, binsize=[1], compute=False)
    tomo.add_spline(coords=[[18.97, 190.0, 28.99], [18.97, 107.8, 51.48]])
    tomo.add_spline(coords=[[18.97, 190.0, 28.99], [18.97, 107.8, 51.48]])
    tomo.add_spline(coords=[[18.97, 190.0, 28.99], [18.97, 187.8, 30.00]])
    for spl in tomo.splines.iter():
        assert isinstance(spl, CylSpline)
        spl.props.update_glob(length=spl.length())
    for _, spl in tomo.splines.enumerate():
        spl.make_anchors(n=3)
    splines_filt = tomo.splines.filter(pl.col("length") > 60)
    assert len(splines_filt) == 2
    assert len(tomo.splines.sort(pl.col("length"))) == 3
    for coords in tomo.splines.iter_anchor_coords():
        assert isinstance(coords, np.ndarray)
    tomo.splines.remove(tomo.splines[1])
    assert len(tomo.splines[:]) == 2


def test_cylinder_params():
    from cylindra.components._cylinder_params import CylinderParameters

    p = CylinderParameters.solve(
        spacing=4.0,
        twist=0.02,
        rise_angle=9.0,
        radius=10.1,
        npf=13,
    )
    assert p.spacing == pytest.approx(4.0, abs=1e-6)
    assert p.radius == pytest.approx(10.1, abs=1e-6)
    assert p.npf == 13
    assert p.start == 3
    assert p.twist == pytest.approx(0.02, abs=1e-6)
    assert p.skew > 0
    assert p.pitch == pytest.approx(4.0, abs=1e-2)
    assert p.lat_spacing == pytest.approx(5, abs=0.1)

    p = CylinderParameters.solve(
        pitch=4.0,
        skew=0.02,
        start=3,
        radius=10.5,
        npf=14,
    )
    assert p.pitch == pytest.approx(4.0, abs=1e-6)
    assert p.skew == pytest.approx(0.02, abs=1e-6)
    assert p.start == 3

    p = CylinderParameters.solve(
        spacing=4.0,
        skew=0.22,
        start=2,
        radius=10.5,
        npf=14,
    )
    assert p.spacing == pytest.approx(4.0, abs=1e-6)
    assert p.skew == pytest.approx(0.22, abs=1e-6)
    assert p.start == 2

    p = CylinderParameters.solve(
        pitch=4.0,
        skew=-0.4,
        rise_length=0.87,
        radius=10.5,
        npf=14,
    )
    assert p.pitch == pytest.approx(4.0, abs=1e-6)
    assert p.skew == pytest.approx(-0.4, abs=1e-6)
    assert p.start == 3

    p = CylinderParameters.solve(
        pitch=4.0,
        twist=-0.27,
        rise_length=0.87,
        radius=10.5,
        npf=14,
    )
    assert p.pitch == pytest.approx(4.0, abs=1e-6)
    assert p.twist == pytest.approx(-0.27, abs=1e-6)
    assert p.skew < 0
    assert p.start == 3

    p = CylinderParameters.solve(
        pitch=4.0,
        skew=0.1,
        start=0,
        radius=6.6,
        npf=5,
    )

    assert p.pitch == pytest.approx(4.0, abs=1e-6)
    assert p.twist > 0
    assert p.skew == pytest.approx(0.1, abs=1e-6)
    assert p.start == 0

    p = CylinderParameters.solve(
        spacing=4.0,
        skew=0.1,
        rise_length=0.9,
        radius=6.6,
        npf=5,
    )

    assert p.spacing == pytest.approx(4.0, abs=1e-6)
    assert p.twist > 0
    assert p.skew == pytest.approx(0.1, abs=1e-6)

    # not enough information
    with pytest.raises(ValueError):
        CylinderParameters.solve(
            skew=0.1,
            rise_length=0.9,
            radius=6.6,
            npf=5,
        )

    with pytest.raises(ValueError):
        CylinderParameters.solve(
            pitch=4.0,
            start=1,
            radius=6.6,
            npf=5,
        )

    with pytest.raises(ValueError):
        CylinderParameters.solve(
            spacing=4.0,
            start=1,
            radius=6.6,
            npf=5,
        )

    with pytest.raises(ValueError):
        CylinderParameters.solve(
            pitch=4.0,
            twist=0.02,
            start=1,
            radius=6.6,
        )


def test_mean_lattice_params():
    from cylindra.components._cylinder_params import CylinderParameters
    from cylindra.components._ftprops import LatticeParams, mean_lattice_params

    # twist changes its sign, so that moire periods diverge in both directions
    rows = [
        LatticeParams.from_cylinder_params(
            CylinderParameters.solve(spacing=sp, twist=tw, radius=11.5, npf=13, start=3)
        )
        for sp, tw in [(4.08, 0.08), (4.1, -0.02), (4.12, 0.03), (4.1, -0.05)]
    ]
    df = pl.DataFrame(rows, schema=LatticeParams.polars_schema())
    assert df[H.moire_period].mean() < 0  # arithmetic mean is meaningless

    lattice = mean_lattice_params(df, radius=11.5)
    assert lattice.spacing == pytest.approx(4.1, abs=1e-5)
    assert lattice.twist == pytest.approx(0.01, abs=1e-5)
    assert lattice.moire_period > 0
    assert lattice.npf == 13
    assert lattice.start == 3

    # parameters must be consistent with each other (same as `cylinder_params`, pitch
    # and moire period are used in priority)
    cp = CylinderParameters.solve(
        pitch=lattice.pitch,
        moire_period=lattice.moire_period,
        skew=lattice.skew,
        rise_angle=lattice.rise_angle,
        radius=11.5,
        npf=13,
        allow_duplicate=True,
    )
    assert cp.spacing == pytest.approx(lattice.spacing, abs=1e-6)
    assert cp.twist == pytest.approx(lattice.twist, abs=1e-6)
    assert cp.skew == pytest.approx(lattice.skew, abs=1e-6)
    assert cp.start == 3

    with pytest.raises(ValueError):
        mean_lattice_params(df.drop(H.twist), radius=11.5)


def test_flat_view():
    spl = CylSpline().fit(coords_13pf)
    spl.props.update_glob(spacing=4.1, skew_angle=0.1, radius=10, npf=13, start=3)
    model = spl.cylinder_model()
    mole = model.to_molecules(spl).with_features(
        pl.len().mod(7).cast(pl.Float32).alias("x")
    )
    flat_view(mole, "x", spl, colors="jet")
    flat_view(mole, pl.col("x") * 2, spl, colors=lambda _: np.zeros(4))
    plt.close("all")


def test_imscale():
    from cylindra.components.imscale import ScaleOptimizer

    opt = ScaleOptimizer(0.95, 1.05)
    img_ref = ip.gaussian_kernel((11, 11, 11), sigma=2, axes="zyx").set_scale(xyz=0.33)
    img = ip.gaussian_kernel((11, 11, 11), sigma=2.03, axes="zyx").set_scale(xyz=0.33)
    res = opt.fit(img, img_ref, freq_min=0.1, freq_max=100)
    assert res.score_optimal > 0.99
    assert res.scale_optimal == pytest.approx(0.33 * 2 / 2.03, abs=1e-3)


def test_multiscale():
    img_orig = ip.lazy.random.random((48, 48, 48), axes="zyx")
    img_b2 = ip.lazy.random.random((24, 24, 24), axes="zyx")
    img_b4 = ip.lazy.random.random((12, 12, 12), axes="zyx")

    tomo = CylTomogram.from_multiscale(
        [(1, img_orig), (2, img_b2), (4, img_b4)], scale=0.5
    )
    tomo.get_multiscale(2)
    tomo.get_multiscale(4)
    with pytest.raises(ValueError):
        tomo.get_multiscale(6)


def test_interaction_net_features():
    from acryo import Molecules

    from cylindra.components.interaction import InterMoleculeNet

    mole0 = Molecules(np.array([[0, 0, 0], [0, 4, 0], [0, 8, 0]], dtype=np.float32))
    mole1 = Molecules(np.array([[0, 2, 0], [0, 6, 0]], dtype=np.float32))
    net = InterMoleculeNet.from_molecules(mole0, mole1, 0.0, 3.0)
    assert net.count() == 4
    # features can be added to the net without any feature
    net = net.with_standard_features()
    assert net.features.shape == (4, 7)
    assert_allclose(net.features["distance"], 2.0)
    filt = net.filter(pl.col("projection-origin-y") > 0)
    assert filt.count() == 2
    assert filt.features.shape == (2, 7)


def test_check_handedness():
    img = ip.imread(TEST_DIR / "13pf_MT.tif")

    tomo = CylTomogram.from_image(img, binsize=[1])
    tomo.add_spline(coords=coords_13pf)
    tomo.fit()
    tomo.measure_radius(0)
    assert tomo.check_handedness(0)

    tomo = CylTomogram.from_image(img[::-1], binsize=[1])
    coords_zfilpped = np.array(coords_13pf)
    coords_zfilpped[:, 0] = tomo.shape[0] * img.scale.z - coords_zfilpped[:, 0]
    tomo.add_spline(coords=coords_zfilpped)
    tomo.fit()
    tomo.measure_radius(0)
    assert not tomo.check_handedness(0)


@pytest.mark.parametrize("degree", [0.0, 45.0, 80.0])
def test_missing_wedge_is_applied_once_to_average(degree):
    rng = np.random.default_rng(0)
    ideal = ip.asarray(rng.normal(size=(39, 41)), axes="zx", dtype=np.float32)
    # the cylinder is rotated by `degree` from the tilt axis, and around its axis
    rotators = Rotation.from_rotvec([[np.deg2rad(degree), 0, 0]] * 4)
    rotators = rotators * Rotation.from_rotvec([[0, a, 0] for a in (0, 0.1, 0.2, 0.3)])
    model = single_axis((-60, 60))
    masks = np.stack(
        [create_cross_section_mask(model, q, ideal.shape) for q in rotators.as_quat()]
    )
    images = np.stack([mask_missing_wedge(ideal, mask) for mask in masks], axis="p")
    average = average_without_missing_wedge(images, masks)
    for img, mask in zip(images, masks, strict=True):
        assert_allclose(mask_missing_wedge(average, mask), img, atol=1e-5)
        # not the same if averaged without considering the missing wedge
        simple = mask_missing_wedge(images.mean(axis="p"), mask)
        assert np.abs(simple - img).max() > 1e-2
