import numpy as np
import onnxruntime as ort

def load_onnx_model(onnx_path=r"E:\Two\Machine-Learning\rust-inf\py\src\models\signal_predictor.onnx"):
    """Load ONNX model into an inference session."""
    return ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

def predict_with_onnx(session, latest_sequence):
    """Run ONNX inference for latest sequence."""
    input_name = session.get_inputs()[0].name
    latest_sequence = np.array(latest_sequence, dtype=np.float32).reshape(1, -1)
    result = session.run(None, {input_name: latest_sequence})
    return result[0][0]

if __name__ == "__main__":
    # Load ONNX model
    session = load_onnx_model("signal_predictor.onnx")

    # Example: last 20 points (replace with your data)
    latest_sequence = np.sin(np.arange(0, 20, 0.1))[-20:]

    prediction = predict_with_onnx(session, latest_sequence)
    print("Next predicted signal value (ONNX):", prediction)
