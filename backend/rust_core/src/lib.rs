mod actor;
mod controller;
mod ubet;

use pyo3::prelude::*;

#[pyfunction]
fn version() -> &'static str {
    "0.1.0"
}

#[pymodule]
fn odonata_fast(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(actor::build_sensor_frame_41, m)?)?;
    m.add_class::<ubet::RustUbetSim>()?;
    m.add_class::<controller::RustClassicalController>()?;
    m.add_class::<actor::RustGruActor>()?;
    Ok(())
}
