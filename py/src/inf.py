import numpy as np
import joblib


def load_model(model_path=r"E:\Two\Machine-Learning\rust-inf\py\src\models\signal_predictor.pkl"):
    """Load a trained model from disk."""
    return joblib.load(model_path)


def predict_next(model, latest_sequence):
    """Predict the next signal value given the latest sequence."""
    latest_sequence = np.array(latest_sequence).reshape(1, -1)
    return model.predict(latest_sequence)[0]


if __name__ == "__main__":
    # Load model
    model = load_model(r"E:\Two\Machine-Learning\rust-inf\py\src\models\signal_predictor.pkl")

    # Example latest sequence (replace with your real last 20 values)
    latest_sequence = np.sin(np.arange(0, 20, 0.1))[-20:]

    # Predict
    prediction = predict_next(model, latest_sequence)
    print("Next predicted signal value:", prediction)
