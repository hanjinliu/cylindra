import impy as ip
import numpy as np
import pytest
from acryo import BatchLoader, Molecules, SubtomogramLoader
from acryo.alignment import ZNCCAlignment
from numpy.testing import assert_allclose

from cylindra.components import CylTomogram
from cylindra.components.landscape import Landscape

SCALE = 0.5
POS = np.array([[12.1, 11.8, 12.3], [12.4, 28.2, 11.9], [11.7, 20.1, 27.6]])
SIGMA = np.array([0.9, 1.3, 1.8])  # nm


def _blobs(shape, scale, centers):
    """Gaussian blobs, where the voxel `i` is at `i * scale`."""
    grid = np.stack(np.indices(shape), axis=-1) * scale
    out = np.zeros(shape, dtype=np.float32)
    for center in centers:
        out += np.exp(-np.sum(((grid - center) / SIGMA) ** 2, axis=-1) / 2)
    return out


def _tomogram(binsize):
    return CylTomogram.from_image(
        _blobs((80, 80, 80), SCALE, POS), scale=SCALE, binsize=binsize
    )


def _template(scale):
    size = int(16 / scale) // 2 * 2 + 1
    return _blobs((size,) * 3, scale, [np.full(3, (size - 1) / 2 * scale)])


@pytest.mark.parametrize("binsize", [1, 2, 4])
def test_molecules_in_tomogram_coordinates(binsize: int):
    tomo = _tomogram([binsize])
    mole = Molecules(POS + [0.3, -0.4, 0.2])
    loader = tomo.get_subtomogram_loader(mole, binsize=binsize, order=3)
    assert_allclose(loader.molecules.pos, mole.pos)
    assert loader.scale == pytest.approx(SCALE * binsize)

    # the landscape is used by RMA
    template = _template(loader.scale)
    landscape = Landscape.from_loader(
        loader, template, alignment_model=ZNCCAlignment.with_params()
    )
    assert_allclose(landscape.molecules.pos, mole.pos)

    if binsize <= 2:  # the blobs are too small for bin 4
        kwargs = {"max_shifts": (1.0, 1.0, 1.0)}
        aligned = loader.order_optimize().align(template, **kwargs).order_restore()
        assert_allclose(aligned.molecules.pos, POS, atol=0.12)


def test_binned_subtomograms(tmp_path):
    tomo = _tomogram([2])
    mole = Molecules(POS).rotate_by_rotvec([0.3, 0.2, -0.5])
    shape = (9, 9, 9)
    loader = tomo.get_subtomogram_loader(mole, (9.0, 9.0, 9.0), binsize=2, order=1)
    # the voxel `i` of the binned image is at `i * 2 * SCALE + SCALE / 2`
    expected = SubtomogramLoader(
        np.asarray(tomo.get_multiscale(2)),
        mole.translate([-SCALE / 2] * 3),
        order=1,
        scale=SCALE * 2,
        output_shape=shape,
    ).asnumpy()
    assert_allclose(loader.asnumpy(), expected)
    assert_allclose(np.stack(list(loader.load_iter())), expected)
    assert_allclose(loader.replace(order=1).reshape(shape=shape).asnumpy(), expected)

    # the translation is kept in the other loaders
    batch = BatchLoader.from_loaders(
        [loader], order=1, scale=loader.scale, output_shape=shape
    )
    assert_allclose(batch.molecules.pos, mole.pos)
    assert_allclose(batch.asnumpy(), expected)
    for pre_transform in [False, True]:
        extracted = loader.extract_subtomograms(
            tmp_path / f"{pre_transform}", pre_transform=pre_transform
        )
        assert_allclose(extracted.molecules.pos, mole.pos)
        assert_allclose(extracted.asnumpy(), expected, atol=1e-4)

    # binning of the binned loader
    binned = loader.binning(2)
    direct = _tomogram([4]).get_subtomogram_loader(mole, binsize=4, order=1)
    assert_allclose(binned.molecules.pos, mole.pos)
    assert binned.scale == pytest.approx(direct.scale)
    sub0, sub1 = (
        ldr.replace(output_shape=(5, 5, 5)).asnumpy() for ldr in (binned, direct)
    )
    assert np.corrcoef(sub0.ravel(), sub1.ravel())[0, 1] > 0.9999


def test_binned_half_loaders():
    img = ip.asarray(_blobs((80, 80, 80), SCALE, POS), axes="zyx")
    tomo = CylTomogram.from_image_halves(img, img.copy(), scale=SCALE)
    mole = Molecules(POS)
    loader_s, loader_n = tomo.get_subtomogram_and_noise_loader(
        mole, (9.0, 9.0, 9.0), binsize=2
    )
    assert_allclose(loader_s.molecules.pos, POS)
    assert_allclose(loader_n.molecules.pos, POS)
    expected = _tomogram([2]).get_subtomogram_loader(mole, (9.0, 9.0, 9.0), binsize=2)
    sub_s, sub = loader_s.asnumpy(), expected.asnumpy()
    assert np.corrcoef(sub_s.ravel(), sub.ravel())[0, 1] > 0.9999
    assert_allclose(loader_n.asnumpy(), 0, atol=1e-5)
