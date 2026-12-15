use pyo3::prelude::*;
pub mod viterbi;
pub mod coordinates;
pub mod cylindric;
pub mod alleviate;
pub mod array;
pub mod annealing;
pub mod filters;
pub mod exceptions;
pub mod regionprops;
pub mod hash;
pub mod cluster;
pub mod projection;


// Python module
#[pymodule]
fn _cylindra_ext(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Add __version__
    let mut version = env!("CARGO_PKG_VERSION").to_string();
    version = version.replace("-alpha", "a").replace("-beta", "b");
    m.add("__version__", version)?;

    m.add_class::<viterbi::ViterbiGrid>()?;
    m.add_class::<cylindric::CylinderGeometry>()?;
    m.add_class::<cylindric::Index>()?;
    m.add_class::<annealing::EnergyLandscape>()?;
    m.add_class::<annealing::CylindricAnnealingModel>()?;
    m.add_class::<annealing::CylindricAnnealingModelLJ>()?;
    m.add_class::<annealing::FilamentousAnnealingModel>()?;
    m.add_class::<annealing::DefectiveCylindricAnnealingModel>()?;
    m.add_class::<annealing::MicrotubuleAnnealingModel>()?;
    m.add_class::<annealing::MicrotubuleAnnealingModelLJ>()?;
    m.add_class::<filters::CylindricArray>()?;
    m.add_class::<regionprops::RegionProfiler>()?;
    m.add_function(pyo3::wrap_pyfunction!(alleviate::alleviate, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(array::oblique_coordinates, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(array::cylinder_faces, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(array::find_changing_point, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(array::labels_to_segments, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(cluster::activate_longitudinal, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(cluster::activate_lateral, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(projection::extract_central_slices, m)?)?;

    Ok(())
}
