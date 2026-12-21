import argparse, sys, json, os, platform, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import dump
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.core import SEED, TARGET, FEATURES, SALT, OPERATING, as_json, read_data, split_data, fit_models, Reliability, fit_domain, inverse_screen
from src import figures

def main():
    parser = argparse.ArgumentParser(description='SWAF-MIND complete modelling and inverse screening')
    parser.add_argument('--skip-figures', action='store_true')
    parser.add_argument('--skip-excel', action='store_true')
    parser.add_argument('--data', type=Path, default=ROOT / 'data/original/MS.csv')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'private_run')
    args = parser.parse_args()
    output_root = args.output_dir.resolve()
    if output_root == ROOT or ROOT.is_relative_to(output_root):
        parser.error('Choose an output directory separate from the repository root.')
    if args.data.resolve().is_relative_to(output_root):
        parser.error('The input dataset must be outside the output directory.')
    for sub in ['models', 'results', 'figures/SVG', 'figures/JPG', 'data/processed']:
        (output_root / sub).mkdir(parents=True, exist_ok=True)
    results = output_root / 'results'
    models_path = output_root / 'models'
    print('[1/7] Data audit and group-disjoint partitions', flush=True)
    clean, quality = read_data(args.data)
    parts = split_data(clean)
    clean.to_csv(output_root / 'data/processed/unique_cleaned.csv', index=False)
    sizes = {k: dict(n=len(v), percent=round(100 * len(v) / len(clean), 2), groups=int(v.group_id.nunique()), min_angle=float(v.contact_angle.min()), max_angle=float(v.contact_angle.max())) for k, v in parts.items()}
    quality['group_split'] = sizes
    quality['correlation_feature_pair_min'] = float(clean[FEATURES].corr().values[np.triu_indices(9, 1)].min())
    quality['max_abs_corr_target'] = float(clean[FEATURES + [TARGET]].corr()[TARGET].drop(TARGET).abs().max())
    (results / 'data_audit.json').write_text(json.dumps(quality, indent=2, default=as_json))
    for name, p in parts.items():
        p.to_csv(output_root / f'data/processed/{name}_raw.csv', index=False)
    print('[2/7] Fit scalers exclusively on training data; train and compare 5 regressors', flush=True)
    fitted, winner, sx, sy, Xs, Ys, mt, preds = fit_models(parts, models_path, results)
    scaled = []
    for name, d in parts.items():
        xframe = pd.DataFrame(Xs[name], columns=[c + '_scaled' for c in FEATURES])
        xframe.insert(0, 'source_row', d.source_row.to_numpy())
        xframe.insert(1, 'split', name)
        xframe['contact_angle_scaled'] = Ys[name]
        xframe['group_id'] = d.group_id.to_numpy()
        scaled.append(xframe)
    pd.concat(scaled, ignore_index=True).to_csv(output_root / 'data/processed/all_splits_scaled.csv', index=False)
    (results / 'minmax_scaling_train_only.json').write_text(json.dumps(dict(feature_min=dict(zip(FEATURES, sx.data_min_.tolist())), feature_max=dict(zip(FEATURES, sx.data_max_.tolist())), target_min_deg=float(sy.data_min_[0]), target_max_deg=float(sy.data_max_[0]), warning='Held-out values can fall outside [0,1]. Never clip them, since that hides extrapolation.'), indent=2))
    print('   Validation-selected model:', winner, flush=True)
    print('[3/7] Calibrate adaptive split-conformal prediction intervals', flush=True)
    rel = Reliability(fitted[winner], sx, sy, Xs['validation'], parts['validation'].contact_angle.to_numpy(), Xs['calibration'], parts['calibration'].contact_angle.to_numpy())
    dump(rel, models_path / 'reliability_calibrator.joblib')
    curve = rel.curve(Xs['test'], parts['test'].contact_angle.to_numpy())
    curve.to_csv(results / 'conformal_coverage.csv', index=False)
    for name in ['train', 'validation', 'calibration', 'test']:
        predicted, lo, hi, w = rel.predict_interval(Xs[name], 0.1)
        actual = parts[name].contact_angle.to_numpy()
        p = parts[name]
        z = pd.DataFrame(dict(source_row=p.source_row.to_numpy(), split=name, group_id=p.group_id.to_numpy(), actual_angle_deg=actual, predicted_angle_deg=predicted, low90_deg=lo, high90_deg=hi, half_width90_deg=w, covered90=((actual >= lo) & (actual <= hi)).astype(int), abs_error_deg=np.abs(actual - predicted)))
        if name == 'train':
            all_rel = [z]
        else:
            all_rel.append(z)
    reliability_predictions = pd.concat(all_rel, ignore_index=True)
    reliability_predictions.to_csv(results / 'best_model_calibrated_predictions.csv', index=False)
    print('[4/7] Fit data support / applicability domain', flush=True)
    domain = fit_domain(Xs['train'], Xs['validation'], Xs['test'])
    dump(domain['pca'], models_path / 'manifold_PCA.joblib')
    dump(domain['knn'], models_path / 'manifold_NearestNeighbors.joblib')
    domain_stats = dict(pca_dimension=domain['dim'], explained_variance_ratio=domain['pca_all'].explained_variance_ratio_.tolist(), reconstruction_cutoff_validation95=domain['cut_recon'], knn5_distance_cutoff_validation95=domain['cut_knn'])
    for name in parts:
        ed = domain['eval'](Xs[name])
        domain_stats[name + '_acceptance_fraction'] = float(ed.in_applicability_domain.mean())
        ed['source_row'] = parts[name].source_row.to_numpy()
        ed['split'] = name
        if name == 'train':
            domain_rows = [ed]
        else:
            domain_rows.append(ed)
    pd.concat(domain_rows, ignore_index=True).to_csv(results / 'applicability_domain_scores.csv', index=False)
    (results / 'applicability_domain.json').write_text(json.dumps(domain_stats, indent=2, default=as_json))
    print('[5/7] Run local manifold-constrained inverse screening', flush=True)
    cand, finalists, screen_stats = inverse_screen(parts, sx, rel, domain, results)
    print(f"   Candidates: {len(cand):,}, eligible: {screen_stats['eligible']:,}, top: {len(finalists)}", flush=True)
    if not args.skip_figures:
        print('[6/7] Render article plots as SVG and 600-dpi JPG', flush=True)
        font = figures.init_style()
        fg = output_root / 'figures'
        figures.flowchart(fg)
        figures.dependence(clean, sx, domain, fg)
        figures.scatter_sets(parts, Xs, rel, fg)
        figures.comparison(mt, fg)
        figures.residuals(mt, preds, fg)
        figures.learning_curves(fitted, winner, parts, sx, sy, fg)
        figures.embedding(parts, sx, fg)
        figures.uncertainty(curve, parts, Xs, rel, fg)
        figures.domain_fig(domain, parts, Xs, screen_stats, fg)
        figures.candidate_fig(cand, finalists, fg)
        figures.subgroup_fig(parts, Xs, rel, fg)
        explanation = figures.explain(fitted, winner, Xs, parts, fg, {'scaler_y': sy})
    else:
        font = 'Tinos/Times New Roman'
        explanation = {'status': 'skipped'}
    print('[7/7] Export spreadsheets and a machine-readable run summary', flush=True)
    summary = dict(project='SWAF-MIND', winner=winner, quality=quality, split_info=sizes, uncertainty_test_coverage90=float(curve.loc[np.isclose(curve.nominal_coverage, 0.9), 'empirical_coverage'].iloc[0]), uncertainty_test_mean_width90_deg=float(curve.loc[np.isclose(curve.nominal_coverage, 0.9), 'avg_width_deg'].iloc[0]), screening=screen_stats, domain=domain_stats, shap=explanation, scientific_limitations=['All available rows originate from augmented/mixed dataset; original experiments unidentifiable.', 'Group-disjoint concentration bins are NOT study-wise independent validation.', 'Strong ionic/operating-feature collinearity prevents independent ion-effect claims.', 'Candidate screening is conditional on correlated operating variables and NOT chemical feasibility, foam stability, oil recovery, or experimental optimum.', 'Global interval calibration is marginal, not a guarantee of validity for new operating environments.', 'All outcome error metrics are reported in degrees and optionally scaled by training target range; R2 can be negative and scaled errors can exceed 1.'], font_family_used=font, python=platform.python_version())
    (results / 'RUN_SUMMARY.json').write_text(json.dumps(summary, indent=2, default=as_json), encoding='utf-8')
    if not args.skip_excel:
        from src.excel_export import export_all
        export_all(results, output_root)
    print('SUCCESS. All outputs:', output_root, flush=True)
if __name__ == '__main__':
    main()
