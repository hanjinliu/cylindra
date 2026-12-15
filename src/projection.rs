use std::f64::consts::PI;

use numpy::{
    Complex32, IntoPyArray, PyArray3, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods, ndarray::Array3,
};
use pyo3::{prelude::*, Python};

use crate::value_error;

/// Number of the extra samples on each side of the DFT, needed by the cubic kernel.
const MARGIN: usize = 2;

/// Weights of the cubic B-spline at the samples -1, 0, 1 and 2, for 0 <= t < 1.
#[inline(always)]
fn cubic_bspline(t: f32) -> [f32; 4] {
    let u = 1.0 - t;
    let (t2, u2) = (t * t, u * u);
    [
        u2 * u / 6.0,
        (4.0 - 6.0 * t2 + 3.0 * t2 * t) / 6.0,
        (4.0 - 6.0 * u2 + 3.0 * u2 * u) / 6.0,
        t2 * t / 6.0,
    ]
}

/// DFT of a real (n, n, n) volume in the range of 0 <= x <= n / 2.
///
/// The origin is the (n / 2 + MARGIN, n / 2 + MARGIN, MARGIN)-th sample.
struct VolumeDft<'a> {
    data: &'a [Complex32],
    size_zy: usize,
    size_x: usize,
    origin_zy: f32,
}

impl<'a> VolumeDft<'a> {
    fn new(data: &'a [Complex32], n: usize) -> Self {
        Self {
            data,
            size_zy: n + 1 + 2 * MARGIN,
            size_x: n / 2 + 1 + 2 * MARGIN,
            origin_zy: (n / 2 + MARGIN) as f32,
        }
    }

    /// Value at the frequency (z, y, x), or 0 if it is out of the range.
    #[inline(always)]
    fn interpolate(&self, freq: [f32; 3]) -> Complex32 {
        // Only x >= 0 is given. The other half is the conjugate.
        let is_conj = freq[2] < 0.0;
        let sign = if is_conj { -1.0 } else { 1.0 };
        let z = sign * freq[0] + self.origin_zy;
        let y = sign * freq[1] + self.origin_zy;
        let x = sign * freq[2] + MARGIN as f32;
        if z < 1.0 || y < 1.0 {
            return Complex32::new(0.0, 0.0);
        }
        let (iz, iy, ix) = (z as usize, y as usize, x as usize);
        if iz + 2 >= self.size_zy || iy + 2 >= self.size_zy || ix + 2 >= self.size_x {
            return Complex32::new(0.0, 0.0);
        }
        let wz = cubic_bspline(z - iz as f32);
        let wy = cubic_bspline(y - iy as f32);
        let wx = cubic_bspline(x - ix as f32);
        // sum up along z and y first, as the samples are contiguous along x
        let mut line = [Complex32::new(0.0, 0.0); 4];
        for (i, w0) in wz.iter().enumerate() {
            for (j, w1) in wy.iter().enumerate() {
                let w = w0 * w1;
                let start =
                    ((iz + i - 1) * self.size_zy + iy + j - 1) * self.size_x + ix - 1;
                let samples = &self.data[start..start + 4];
                for k in 0..4 {
                    line[k].re += w * samples[k].re;
                    line[k].im += w * samples[k].im;
                }
            }
        }
        let mut out = Complex32::new(0.0, 0.0);
        for k in 0..4 {
            out.re += wx[k] * line[k].re;
            out.im += wx[k] * line[k].im;
        }
        if is_conj { out.conj() } else { out }
    }
}

/// Phase factors of the frequencies that translate an image by `shift`.
fn phase_factors(shift: f64, freqs: impl Iterator<Item = i64>, n: usize) -> Vec<Complex32> {
    freqs
        .map(|k| {
            let (sin, cos) = (-2.0 * PI * shift * k as f64 / n as f64).sin_cos();
            Complex32::new(cos as f32, sin as f32)
        })
        .collect()
}

#[pyfunction]
/// Extract the central slices of the 3D DFT of a volume as the rfft2 of its projections.
///
/// `dft` is the DFT of a real (n, n, n) volume, whose frequencies are from
/// `-n / 2 - 2` to `n / 2 + 2` along z and y, and from `-2` to `n / 2 + 2` along x. It
/// is interpolated with the cubic B-spline kernel without prefiltering, so the volume
/// must be divided by the Fourier transform of the kernel in advance. `matrices` are
/// the (M, 3, 3) rotation matrices that map the zyx coordinates of the projections to
/// those of the volume. The origin of the volume is projected to `origins`, the (M, 2)
/// yx coordinates in pixel. Frequencies beyond the Nyquist frequency are filled with 0.
pub fn extract_central_slices<'py>(
    py: Python<'py>,
    dft: PyReadonlyArray3<Complex32>,
    matrices: PyReadonlyArray3<f32>,
    origins: PyReadonlyArray2<f64>,
) -> PyResult<Py<PyArray3<Complex32>>> {
    let shape = dft.shape();
    if shape[0] < 2 * MARGIN + 3 || shape[0] % 2 == 0 {
        return value_error!("`dft` must be the DFT of an even-sized volume with margins");
    }
    let n = shape[0] - 1 - 2 * MARGIN;
    let nx = n / 2 + 1;
    if shape[1] != shape[0] || shape[2] != nx + 2 * MARGIN {
        return value_error!(format!("Inconsistent shape of `dft`: {shape:?}"));
    }
    let count = matrices.shape()[0];
    if matrices.shape()[1..] != [3, 3] {
        return value_error!("`matrices` must be M x 3 x 3");
    }
    if origins.shape() != [count, 2] {
        return value_error!("`origins` must be M x 2");
    }
    let volume = VolumeDft::new(dft.as_slice()?, n);
    let matrices = matrices.as_array();
    let origins = origins.as_array();

    let out = py.detach(|| {
        let mut out = Array3::<Complex32>::zeros((count, n, nx));
        let half = (n / 2) as i64;
        let freq_y = |iy: usize| {
            let iy = iy as i64;
            if iy < half { iy } else { iy - n as i64 }
        };
        for (m, mut slice) in out.outer_iter_mut().enumerate() {
            let phase_y = phase_factors(origins[[m, 0]], (0..n).map(freq_y), n);
            let phase_x = phase_factors(origins[[m, 1]], 0..nx as i64, n);
            let axis_y: [f32; 3] = std::array::from_fn(|i| matrices[[m, i, 1]]);
            let axis_x: [f32; 3] = std::array::from_fn(|i| matrices[[m, i, 2]]);
            for iy in 0..n {
                let ky = freq_y(iy);
                for ix in 0..nx {
                    let kx = ix as i64;
                    if ky * ky + kx * kx > half * half {
                        break;
                    }
                    let freq = std::array::from_fn(|i| {
                        axis_y[i] * ky as f32 + axis_x[i] * kx as f32
                    });
                    slice[[iy, ix]] =
                        volume.interpolate(freq) * phase_y[iy] * phase_x[ix];
                }
            }
        }
        out
    });
    Ok(out.into_pyarray(py).into())
}
