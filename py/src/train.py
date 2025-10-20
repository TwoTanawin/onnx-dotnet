import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import GradientBoostingRegressor
import joblib


def create_features(data, lag=20):
    """Convert time series into supervised learning features."""
    X, y = [], []
    for i in range(lag, len(data)):
        X.append(data[i-lag:i])
        y.append(data[i])
    return np.array(X), np.array(y)


def train_model(signal, lag=20, test_size=0.2, save_path="signal_predictor.pkl"):
    """Train GradientBoostingRegressor on signal data."""
    X, y = create_features(signal, lag=lag)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=False
    )

    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        random_state=42
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"Test RMSE: {rmse:.4f}")

    joblib.dump(model, save_path)
    return model, rmse


def predict_next(model_path, latest_sequence):
    """Load model and predict next value from latest sequence."""
    model = joblib.load(model_path)
    latest_sequence = np.array(latest_sequence).reshape(1, -1)
    return model.predict(latest_sequence)[0]


if __name__ == "__main__":
    # Example: generate synthetic data
    np.random.seed(42)
    time = np.arange(0, 1000, 0.1)
    signal = np.sin(time) + 0.1 * np.random.randn(len(time))

    # Train and save model
    model, rmse = train_model(signal, lag=20)

    # Example inference
    latest_seq = signal[-20:]  # last 20 points
    prediction = predict_next("signal_predictor.pkl", latest_seq)
    print("Next predicted signal value:", prediction)
