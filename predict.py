import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

FEATURES = ['NaHCO3_ppm', 'NaCl_ppm', 'CaCl2_ppm', 'MgCl2_ppm', 'KCl_ppm', 'Na2SO4_ppm', 'Pressure_psi', 'Temperature', 'Time_hour']
ROOT = Path(__file__).resolve().parent


def predict_frame(frame):
    missing = set(FEATURES).difference(frame.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    inputs = frame[FEATURES].apply(pd.to_numeric, errors='raise')
    if inputs.empty or not np.isfinite(inputs.to_numpy()).all():
        raise ValueError('Inputs must contain finite numeric values and at least one row.')
    scaler_x = joblib.load(ROOT / 'models/scaler_X.joblib')
    scaler_y = joblib.load(ROOT / 'models/scaler_y.joblib')
    model = joblib.load(ROOT / 'models/best_predictor.joblib')
    scaled = scaler_x.transform(inputs)
    if ((scaled < 0) | (scaled > 1)).any():
        print('Some inputs are outside the training ranges. Predictions may extrapolate.')
    predictions = scaler_y.inverse_transform(np.asarray(model.predict(scaled)).reshape(-1, 1)).ravel()
    return pd.DataFrame({'prediction_id': np.arange(1, len(inputs) + 1), 'predicted_angle_deg': predictions})


def main():
    parser = argparse.ArgumentParser(description='Predict contact angle using the released SWAF-MIND MLP.')
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error('Input and output paths must differ.')
    result = predict_frame(pd.read_csv(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f'Saved {len(result)} predictions to {args.output}')


if __name__ == '__main__':
    main()
