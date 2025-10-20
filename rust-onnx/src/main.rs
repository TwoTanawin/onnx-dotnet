use ndarray::Array;
use ort::{session::Session, value::Value};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    // 1. Build session from ONNX file
    let session = Session::builder()?
        .commit_from_file("E:/Two/Machine-Learning/rust-inf/rust-onnx/src/model/signal_predictor.onnx")?;

    // 2. Example input [1, 20]
    let latest_sequence: Vec<f32> = (0..20).map(|i| ((i as f32) * 0.1).sin()).collect();
    let input_array = Array::from_shape_vec((1, 20), latest_sequence)?;

    // 3. Wrap ndarray into ORT Value
    let input_value = Value::from_array(session.allocator(), &input_array)?;

    // 4. Run inference (replace "input" with your actual input name)
    let outputs = session.run(ort::inputs!["input" => input_value])?;

    // 5. Extract results (replace "output" with your actual output name)
    let result: Vec<f32> = outputs["output"].try_extract()?;
    println!("Next predicted signal value: {:?}", result);

    Ok(())
}
