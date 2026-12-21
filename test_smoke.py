from pathlib import Path
import json
import numpy as np
import pandas as pd
from joblib import load
from src.core import read_data, split_data, FEATURES
ROOT = Path(__file__).resolve().parent
P = ROOT / 'private_run'
raw, audit = read_data(ROOT / 'data/original/MS.csv')
assert audit['original_rows'] == 13032
assert audit['duplicate_rows'] == 538
assert audit['unique_rows'] == 12494
splits = split_data(raw)
assert len(set(splits['train'].group_id).intersection(splits['test'].group_id)) == 0
assert sum((len(x) for x in splits.values())) == 12494
sx = load(P / 'models/scaler_X.joblib')
sy = load(P / 'models/scaler_y.joblib')
assert np.isclose(sx.transform(splits['train'][FEATURES]).min(), 0)
assert np.isclose(sx.transform(splits['train'][FEATURES]).max(), 1)
m = load(P / 'models/best_predictor.joblib')
y = sy.inverse_transform(np.asarray(m.predict(sx.transform(splits['test'][FEATURES]))).reshape(-1, 1)).ravel()
assert np.isfinite(y).all()
mt = pd.read_csv(P / 'results/model_metrics.csv')
chosen = json.loads((P / 'results/model_selection.json').read_text())['selected']
assert chosen == mt[mt.split == 'validation'].sort_values('RMSE_deg').iloc[0].model
assert len(list((P / 'figures/SVG').glob('*.svg'))) == 16
assert len(list((P / 'figures/JPG').glob('*.jpg'))) == 16
assert len(pd.read_csv(P / 'results/top_30_candidate_designs.csv')) == 30
assert (P / 'results/SWAF_MIND_Numerical_Results.xlsx').exists()
assert (P / 'results/SWAF_MIND_All_Predictions.xlsx').exists()
print(f'PASS | chosen={chosen!r} | len(y)={len(y)!r} | 16 SVG, 16 JPG, 2 Excel workbooks')
