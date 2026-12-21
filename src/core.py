from __future__ import annotations
import json, warnings, copy
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, median_absolute_error
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from joblib import dump
SEED = 42
TARGET = 'contact_angle'
SALT = ['NaHCO3_ppm', 'NaCl_ppm', 'CaCl2_ppm', 'MgCl2_ppm', 'KCl_ppm', 'Na2SO4_ppm']
OPERATING = ['Pressure_psi', 'Temperature', 'Time_hour']
FEATURES = SALT + OPERATING

def as_json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(str(type(o)))

def read_data(path: Path):
    df = pd.read_csv(path)
    missing = set([TARGET] + FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {missing}')
    data = df[[TARGET] + FEATURES].copy()
    for c in data.columns:
        data[c] = pd.to_numeric(data[c], errors='raise')
    if not np.all(np.isfinite(data.to_numpy())):
        raise ValueError('NaN/Inf in dataset')
    data['source_row'] = np.arange(2, len(data) + 2)
    n_duplicates = int(data.duplicated(subset=[TARGET] + FEATURES).sum())
    data = data.drop_duplicates(subset=[TARGET] + FEATURES).reset_index(drop=True)
    dup_feature_only = int(data.duplicated(subset=FEATURES).sum())
    data['group_id'] = (data['NaCl_ppm'] // 1000).astype(int)
    return (data, dict(original_rows=len(df), unique_rows=len(data), duplicate_rows=n_duplicates, same_features_different_target_possible=dup_feature_only, missing_values=int(df.isna().sum().sum()), group_width_NaCl_ppm=1000, groups=int(data['group_id'].nunique()), synthetic_origin='mixed/augmented; row-level provenance unavailable'))

def split_data(df):
    groups = df['group_id']
    g1 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    dev_idx, test_idx = next(g1.split(df, groups=groups))
    dev = df.iloc[dev_idx]
    g2 = GroupShuffleSplit(n_splits=1, test_size=0.118, random_state=SEED + 1)
    remaining_idx_local, cal_idx_local = next(g2.split(dev, groups=dev['group_id']))
    remain = dev.iloc[remaining_idx_local]
    cal = df.loc[dev.index[cal_idx_local]]
    g3 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED + 2)
    train_idx_local, val_idx_local = next(g3.split(remain, groups=remain['group_id']))
    parts = {'train': remain.iloc[train_idx_local].copy(), 'validation': remain.iloc[val_idx_local].copy(), 'calibration': cal.copy(), 'test': df.iloc[test_idx].copy()}
    groupsets = [set(x.group_id) for x in parts.values()]
    for i, ga in enumerate(groupsets):
        for gb in groupsets[i + 1:]:
            assert not ga.intersection(gb), 'Group leakage'
    assert sum(map(len, parts.values())) == len(df)
    return parts

def make_models():
    return {'Ridge': Ridge(alpha=0.25), 'RandomForest': RandomForestRegressor(n_estimators=180, min_samples_leaf=2, max_features=0.85, n_jobs=4, random_state=SEED), 'XGBoost': XGBRegressor(n_estimators=340, max_depth=5, learning_rate=0.045, subsample=0.85, colsample_bytree=0.9, reg_lambda=2, n_jobs=4, tree_method='hist', random_state=SEED, objective='reg:squarederror'), 'CatBoost': CatBoostRegressor(iterations=350, depth=6, learning_rate=0.05, l2_leaf_reg=4, loss_function='RMSE', thread_count=4, random_seed=SEED, verbose=False, allow_writing_files=False), 'MLP': MLPRegressor(hidden_layer_sizes=(96, 48), activation='relu', solver='adam', learning_rate_init=0.001, alpha=0.0007, max_iter=180, early_stopping=True, validation_fraction=0.15, n_iter_no_change=18, batch_size=128, random_state=SEED)}

def metrics(y_true, y_pred, scaler_y, label, model, split):
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    tscale = scaler_y.data_range_[0]
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    return dict(model=model, split=split, n=len(yt), R2=float(r2_score(yt, yp)), RMSE_deg=rmse, MAE_deg=mae, MedAE_deg=float(median_absolute_error(yt, yp)), nRMSE_train_range=rmse / tscale, nMAE_train_range=mae / tscale, bias_deg=float(np.mean(yp - yt)), sMAPE_pct=float(np.mean(2 * np.abs(yt - yp) / np.maximum(np.abs(yt) + np.abs(yp), 1e-10)) * 100))

def fit_models(parts, model_path, results_path):
    scaler_x = MinMaxScaler()
    scaler_y = MinMaxScaler()
    X_train = scaler_x.fit_transform(parts['train'][FEATURES])
    scaler_y.fit(parts['train'][[TARGET]])
    Ys = {s: scaler_y.transform(p[[TARGET]]).ravel() for s, p in parts.items()}
    Xs = {s: scaler_x.transform(p[FEATURES]) for s, p in parts.items()}
    assert np.isclose(Xs['train'].min(), 0, atol=1e-08) and np.isclose(Xs['train'].max(), 1, atol=1e-08)
    dump(scaler_x, model_path / 'scaler_X.joblib')
    dump(scaler_y, model_path / 'scaler_y.joblib')
    metric_rows = []
    models = {}
    pred_frames = []
    for name, m in make_models().items():
        print(f'  Training {name}', flush=True)
        m.fit(X_train, Ys['train'])
        models[name] = m
        dump(m, model_path / (name + '.joblib'))
        for split, p in parts.items():
            ys = m.predict(Xs[split]).reshape(-1, 1)
            pred = scaler_y.inverse_transform(ys).ravel()
            obs = p[TARGET].to_numpy()
            metric_rows.append(metrics(obs, pred, scaler_y, TARGET, name, split))
            pred_frames.append(pd.DataFrame(dict(row_id=p.source_row.to_numpy(), group_id=p.group_id.to_numpy(), split=split, model=name, observed_deg=obs, predicted_deg=pred, residual_deg=pred - obs, predicted_scaled=ys.ravel(), observed_scaled=Ys[split])))
    mt = pd.DataFrame(metric_rows)
    preds = pd.concat(pred_frames, ignore_index=True)
    mt.to_csv(results_path / 'model_metrics.csv', index=False)
    preds.to_csv(results_path / 'predictions_all_models.csv', index=False, float_format='%.9g')
    winner = str(mt[mt.split == 'validation'].sort_values(['RMSE_deg', 'MAE_deg', 'model']).iloc[0]['model'])
    dump(models[winner], model_path / 'best_predictor.joblib')
    (results_path / 'model_selection.json').write_text(json.dumps({'chosen_on': 'validation RMSE (degrees); test not used for selection', 'selected': winner, 'seed': SEED, 'features': FEATURES, 'normalized_y': 'min-max fitted exclusively on training'}, indent=2), encoding='utf-8')
    return (models, winner, scaler_x, scaler_y, Xs, Ys, mt, preds)

class Reliability:

    def __init__(self, base_model, scaler_x, scaler_y, Xval, yval, Xcal, ycal):
        self.model = base_model
        self.sx = scaler_x
        self.sy = scaler_y
        self.errval = np.abs(yval - self.predict(Xval))
        self.floor = max(float(np.median(self.errval)) * 0.2, 0.05)
        self.neighbors = NearestNeighbors(n_neighbors=min(35, len(Xval))).fit(Xval)
        self.Xval = Xval
        self.qs = {}
        local = self.local_scale(Xcal)
        self.cal_scores = np.abs(ycal - self.predict(Xcal)) / local
        for alpha in (0.5, 0.3, 0.2, 0.1, 0.05):
            self.qs[alpha] = self.quantile(self.cal_scores, alpha)

    def predict(self, X):
        return self.sy.inverse_transform(np.asarray(self.model.predict(X)).reshape(-1, 1)).ravel()

    @staticmethod
    def quantile(scores, alpha):
        n = len(scores)
        rank = min(n, int(np.ceil((n + 1) * (1 - alpha))))
        return float(np.sort(scores)[rank - 1])

    def local_scale(self, X):
        inds = self.neighbors.kneighbors(X, return_distance=False)
        return np.maximum(self.floor, np.median(self.errval[inds], axis=1))

    def predict_interval(self, X, alpha=0.1):
        pred = self.predict(X)
        width = self.qs[alpha] * self.local_scale(X)
        return (pred, pred - width, pred + width, width)

    def curve(self, Xtest, ytest):
        rows = []
        for alpha in (0.5, 0.3, 0.2, 0.1, 0.05):
            p, low, high, w = self.predict_interval(Xtest, alpha)
            rows.append(dict(nominal_coverage=1 - alpha, empirical_coverage=float(np.mean((ytest >= low) & (ytest <= high))), avg_width_deg=float(np.mean(2 * w)), median_width_deg=float(np.median(2 * w)), n=len(ytest), conformal_q=self.qs[alpha]))
        return pd.DataFrame(rows)

def fit_domain(Xtrain, Xval, Xtest):
    pca_all = PCA().fit(Xtrain)
    dim = int(np.searchsorted(np.cumsum(pca_all.explained_variance_ratio_), 0.995) + 1)
    dim = min(3, max(1, dim))
    model = PCA(n_components=dim).fit(Xtrain)
    knn = NearestNeighbors(n_neighbors=5).fit(Xtrain)

    def scored(X):
        recon = model.inverse_transform(model.transform(X))
        rec = np.sqrt(np.mean((X - recon) ** 2, axis=1))
        neighbor = knn.kneighbors(X, return_distance=True)[0][:, -1]
        return (rec, neighbor)
    rval, distval = scored(Xval)
    rec_cut = float(np.quantile(rval, 0.95))
    dist_cut = float(np.quantile(distval, 0.95))

    def evaluate(X):
        rec, dist = scored(X)
        valid = (rec <= rec_cut) & (dist <= dist_cut)
        return pd.DataFrame(dict(pca_reconstruction_error=rec, knn5_distance=dist, in_applicability_domain=valid.astype(int)))
    return dict(pca=model, pca_all=pca_all, knn=knn, cut_recon=rec_cut, cut_knn=dist_cut, dim=dim, eval=evaluate)

def pareto_front(arr):
    arr = np.asarray(arr)
    keep = np.ones(len(arr), dtype=bool)
    for i in range(len(arr)):
        if keep[i] and np.any(np.all(arr <= arr[i], axis=1) & np.any(arr < arr[i], axis=1)):
            keep[i] = False
    return keep

def inverse_screen(parts, sx, rel, domain, out, seed=SEED):
    rng = np.random.default_rng(seed)
    train = parts['train'].reset_index(drop=True)
    Xtrain = sx.transform(train[FEATURES])
    op_pos = [FEATURES.index(c) for c in OPERATING]
    operating_target = np.median(Xtrain[:, op_pos], axis=0)
    op_distance = np.linalg.norm(Xtrain[:, op_pos] - operating_target, axis=1)
    nearest = np.argsort(op_distance)[:min(1300, len(train))]
    pool = Xtrain[nearest]
    local_nn = NearestNeighbors(n_neighbors=min(12, len(pool))).fit(pool)
    picked = rng.integers(len(pool), size=2700)
    nbh = local_nn.kneighbors(pool[picked], return_distance=False)
    nbr = nbh[np.arange(len(picked)), rng.integers(1, nbh.shape[1], size=len(picked))]
    weights = rng.uniform(0.1, 0.9, size=(len(picked), 1))
    synthetic = (1 - weights) * pool[picked] + weights * pool[nbr]
    cand = np.vstack([pool, synthetic])
    cand = np.unique(np.round(cand, 7), axis=0)
    dom = domain['eval'](cand)
    predicted, lo, hi, width = rel.predict_interval(cand, 0.1)
    opdist = np.linalg.norm(cand[:, op_pos] - operating_target, axis=1)
    unscaled = sx.inverse_transform(cand)
    salt_sum = unscaled[:, :len(SALT)].sum(axis=1)
    res = pd.DataFrame(unscaled, columns=FEATURES)
    res.insert(0, 'candidate_id', ['SWAFM-%05d' % (k + 1) for k in range(len(res))])
    res['predicted_angle_deg'] = predicted
    res['interval_lower90_deg'] = lo
    res['interval_upper90_deg'] = hi
    res['half_width90_deg'] = width
    res['total_salt_ppm_proxy'] = salt_sum
    res['operating_distance_scaled'] = opdist
    for col in dom.columns:
        res[col] = dom[col].to_numpy()
    res['candidate_origin'] = 'observed-or-local-convex-interpolation; NOT laboratory validated'
    op_cut = np.quantile(opdist, 0.4)
    selected = (res.in_applicability_domain == 1) & (opdist <= op_cut)
    res['eligible_for_screening'] = selected.astype(int)
    res['pareto_optimal'] = 0
    if selected.sum() >= 2:
        subset = res.loc[selected].copy()
        objs = subset[['predicted_angle_deg', 'half_width90_deg', 'operating_distance_scaled', 'total_salt_ppm_proxy']].to_numpy()
        pareto = pareto_front(objs)
        res.loc[subset.index, 'pareto_optimal'] = pareto.astype(int)
        denom = np.ptp(objs, axis=0)
        denom = np.where(denom > 1e-10, denom, 1)
        norm = (objs - np.min(objs, axis=0)) / denom
        score = 0.5 * norm[:, 0] + 0.2 * norm[:, 1] + 0.2 * norm[:, 2] + 0.1 * norm[:, 3]
        res['screening_score'] = np.nan
        res.loc[subset.index, 'screening_score'] = score
    else:
        res['screening_score'] = np.nan
    res.to_csv(out / 'screened_candidate_pool.csv', index=False, float_format='%.8g')
    eligible_sorted = res[res.eligible_for_screening == 1].sort_values(['screening_score']).copy()
    selected_idx = []
    selected_nacl = []
    min_nacl_difference_ppm = 160.0
    for idx, row in eligible_sorted.iterrows():
        c = float(row['NaCl_ppm'])
        if all((abs(c - prev) >= min_nacl_difference_ppm for prev in selected_nacl)):
            selected_idx.append(idx)
            selected_nacl.append(c)
            if len(selected_idx) >= 30:
                break
    if len(selected_idx) < 30:
        for idx, row in eligible_sorted.iterrows():
            if idx not in selected_idx:
                selected_idx.append(idx)
                if len(selected_idx) >= 30:
                    break
    finalists = res.loc[selected_idx].copy()
    finalists['selection_note'] = 'Ranked with NaCl diversity spacing >=160 ppm where possible; not laboratory validated'
    finalists.to_csv(out / 'top_30_candidate_designs.csv', index=False, float_format='%.8g')
    random_features = rng.uniform(0, 1, size=(2500, len(FEATURES)))
    random_features[:, op_pos] = operating_target
    validity = domain['eval'](random_features)
    candidates_stats = dict(total_candidates=len(res), eligible=int(selected.sum()), pareto_count=int(res.pareto_optimal.sum()), scenario_temperature=float(np.median(train.Temperature)), scenario_pressure_psi=float(np.median(train.Pressure_psi)), scenario_time_hour=float(np.median(train.Time_hour)), domain_accept_rate_interpolated=float(res.in_applicability_domain.mean()), domain_accept_rate_naive_independent=float(validity.in_applicability_domain.mean()), operating_gate_distance_quantile_40=float(op_cut), best_candidate_predicted_deg=float(finalists.iloc[0].predicted_angle_deg) if len(finalists) else None, shortlist_diversity_criterion_NaCl_ppm=min_nacl_difference_ppm, no_field_validation=True, no_foam_property_data=True)
    (out / 'screening_summary.json').write_text(json.dumps(candidates_stats, indent=2, default=as_json))
    return (res, finalists, candidates_stats)
