//! Dedicated browser worker for the showcase model map.

#[cfg(target_arch = "wasm32")]
fn main() {
    // No console panic hook here: worker failures select the inline fallback.
    let _ = atune_showcase::model_worker::run();
}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    println!("atune_showcase_model is the browser model worker");
}
