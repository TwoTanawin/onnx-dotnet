import numpy as np
import joblib
import skl2onnx
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

def convert_model_to_onnx(model_path=r"E:\Two\Machine-Learning\rust-inf\py\src\models\signal_predictor.pkl", onnx_path="signal_predictor.onnx", lag=20):
    # Load the trained model
    model = joblib.load(model_path)

    # Define input type (shape: [None, lag])
    initial_type = [("input", FloatTensorType([None, lag]))]

    # Convert
    onnx_model = convert_sklearn(model, initial_types=initial_type)

    # Save to file
    with open(onnx_path, "wb") as f:
        f.write(onnx_model.SerializeToString())
    
    print(f"Model converted and saved to {onnx_path}")


if __name__ == "__main__":
    convert_model_to_onnx()
