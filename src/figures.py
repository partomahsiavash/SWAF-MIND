from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import MaxNLocator
from sklearn.decomposition import PCA
from sklearn.base import clone
from .core import TARGET, FEATURES, SALT, OPERATING, SEED
NAVY = '#15324A'
BLUE = '#2269A8'
TEAL = '#138F86'
ORANGE = '#DC8A35'
PURPLE = '#785FA6'
RED = '#B24D52'
PALETTE = [NAVY, TEAL, BLUE, ORANGE, PURPLE, RED]

def init_style():
    available = [x.name for x in matplotlib.font_manager.fontManager.ttflist]
    font = 'Times New Roman' if 'Times New Roman' in available else 'Tinos'
    plt.rcParams.update({'font.family': 'serif', 'font.serif': [font, 'Liberation Serif'], 'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 10, 'axes.linewidth': 0.8, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white', 'svg.fonttype': 'none', 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.16})
    return font

def save(fig, slug, root):
    root = Path(root)
    fig.savefig(root / 'SVG' / (slug + '.svg'), format='svg')
    fig.savefig(root / 'JPG' / (slug + '.jpg'), dpi=600, format='jpg', quality=92) if False else None
    fig.savefig(root / 'JPG' / (slug + '.jpg'), dpi=600, format='jpg', pil_kwargs={'quality': 91, 'optimize': True})
    plt.close(fig)

def label(ax, lab):
    ax.text(-0.09, 1.065, lab, transform=ax.transAxes, weight='bold', size=11, color=NAVY)

def flowchart(root):
    fig, ax = plt.subplots(figsize=(11.5, 4.0))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4)
    ax.axis('off')
    blocks = [('Augmented SWAF CSV\n13,032 rows', 'Data audit &\ngroup-aware split'), ('Forward regression\n5 benchmark models', 'Validation-selected\npredictor'), ('Calibrated intervals\n+ applicability domain', 'Reliability gate'), ('Local candidate search\n+ Pareto screening', 'Inverse design shortlist')]
    xx = [0.35, 3.35, 6.35, 9.35]
    for i, ((main, foot), x) in enumerate(zip(blocks, xx)):
        patch = FancyBboxPatch((x, 1.25), 2.3, 1.65, boxstyle='round,pad=0.16,rounding_size=0.18', facecolor='#EAF4F6' if i in (0, 2) else '#EEF2F8', edgecolor=NAVY, lw=1.2)
        ax.add_patch(patch)
        ax.text(x + 1.15, 2.38, main, ha='center', va='center', weight='bold', color=NAVY, size=10)
        ax.text(x + 1.15, 1.6, foot, ha='center', va='center', color=BLUE, size=8.5)
        if i < 3:
            ax.add_patch(FancyArrowPatch((x + 2.48, 2.08), (xx[i + 1] - 0.17, 2.08), arrowstyle='-|>', mutation_scale=16, color=TEAL, lw=1.75))
    ax.text(6, 3.55, 'SWAF-MIND  |  Reliable inverse brine screening', ha='center', weight='bold', size=15, color=NAVY)
    ax.text(6, 0.65, 'Screening outputs are computational hypotheses, not experimental or foam-stability validation.', ha='center', size=9.5, color=RED)
    save(fig, 'Fig01_SWAF_MIND_Architecture', root)

def dependence(df, sx, domain, root):
    corr = df[FEATURES].corr().values
    fig, axs = plt.subplots(1, 3, figsize=(15.4, 4.3), gridspec_kw={'width_ratios': [1.35, 1, 1.1]})
    im = axs[0].imshow(corr, vmin=0.995, vmax=1, cmap='Blues', aspect='auto')
    names = [s.replace('_ppm', '').replace('Pressure_psi', 'P').replace('Temperature', 'T').replace('Time_hour', 'Time') for s in FEATURES]
    axs[0].set_xticks(range(len(names)), names, rotation=55, ha='right')
    axs[0].set_yticks(range(len(names)), names)
    fig.colorbar(im, ax=axs[0], fraction=0.045, pad=0.035, label='Pearson r')
    label(axs[0], 'A')
    axs[0].set_title('Input correlations')
    ratio = domain['pca_all'].explained_variance_ratio_
    axs[1].plot(range(1, len(ratio) + 1), np.cumsum(ratio), marker='o', color=TEAL, lw=2)
    axs[1].set_ylim(0, 1.02)
    axs[1].set_xlabel('Principal component')
    axs[1].set_ylabel('Cumulative explained variance')
    axs[1].grid(alpha=0.17)
    label(axs[1], 'B')
    axs[1].set_title('Latent dimensionality')
    v = df.NaCl_ppm.to_numpy()
    y = df.contact_angle.to_numpy()
    ind = np.linspace(0, len(df) - 1, min(4500, len(df)), dtype=int)
    axs[2].scatter(v[ind] / 1000, y[ind], s=7, alpha=0.32, c=TEAL, rasterized=True)
    axs[2].set_xlabel('NaCl (thousand ppm)')
    axs[2].set_ylabel('Contact angle (°)')
    axs[2].set_title('Observed association (not causality)')
    label(axs[2], 'C')
    fig.tight_layout(w_pad=2.2)
    save(fig, 'Fig02_Data_Dependency_and_PCA', root)

def scatter_sets(parts, Xs, rel, root):
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 4))
    for idx, split in enumerate(['train', 'validation', 'test']):
        y = parts[split][TARGET].to_numpy()
        pred = rel.predict(Xs[split])
        ax = axs[idx]
        if len(y) > 2500:
            sel = np.linspace(0, len(y) - 1, 2500, dtype=int)
            a, b = (y[sel], pred[sel])
        else:
            a, b = (y, pred)
        ax.scatter(a, b, s=8, alpha=0.35, color=TEAL, rasterized=True)
        m = min(y.min(), pred.min())
        M = max(y.max(), pred.max())
        ax.plot([m, M], [m, M], '--', lw=1.3, color=RED)
        rmse = np.sqrt(np.mean((pred - y) ** 2))
        ax.text(0.05, 0.95, f'n = {len(y):,}\nRMSE = {rmse:.3f}°', ha='left', va='top', transform=ax.transAxes, bbox=dict(facecolor='white', alpha=0.9, edgecolor='#DDE4E7'))
        ax.set_title(split.capitalize())
        ax.set_xlabel('Observed angle (°)')
        if idx == 0:
            ax.set_ylabel('Predicted angle (°)')
        label(ax, 'ABC'[idx])
        ax.grid(alpha=0.14)
    fig.tight_layout()
    save(fig, 'Fig03_Observed_vs_Predicted', root)

def comparison(mt, root):
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 3.85))
    valid = mt[mt.split == 'validation'].sort_values('RMSE_deg')
    test = mt[mt.split == 'test'].set_index('model').loc[valid.model]
    x = np.arange(len(valid))
    w = 0.37
    axs[0].bar(x - w / 2, valid.RMSE_deg, width=w, label='Validation', color=BLUE)
    axs[0].bar(x + w / 2, test.RMSE_deg, width=w, label='Test', color=TEAL)
    axs[0].set_xticks(x, valid.model, rotation=25, ha='right')
    axs[0].set_ylabel('RMSE (°)')
    axs[0].set_title('Regression errors')
    axs[0].legend(frameon=False)
    label(axs[0], 'A')
    axs[1].bar(x - w / 2, valid.nMAE_train_range, width=w, label='Validation', color=BLUE)
    axs[1].bar(x + w / 2, test.nMAE_train_range, width=w, label='Test', color=TEAL)
    axs[1].set_xticks(x, valid.model, rotation=25, ha='right')
    axs[1].set_ylabel('nMAE (training target range)')
    axs[1].set_title('Normalized error comparison')
    label(axs[1], 'B')
    fig.tight_layout()
    save(fig, 'Fig04_Benchmark_Model_Comparison', root)

def residuals(mt, preds, root):
    mods = mt[mt.split == 'validation'].sort_values('RMSE_deg').model.tolist()
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.1))
    frame = preds[preds.split == 'test']
    arrays = [frame.loc[frame.model == m, 'residual_deg'].to_numpy() for m in mods]
    axs[0].boxplot(arrays, labels=mods, showfliers=False, medianprops={'color': RED}, boxprops={'color': BLUE}, whiskerprops={'color': BLUE})
    axs[0].tick_params(axis='x', rotation=35)
    axs[0].axhline(0, color=RED, ls='--', lw=1)
    axs[0].set_ylabel('Prediction residual (°)')
    axs[0].set_title('Test residual dispersion')
    label(axs[0], 'A')
    best = mods[0]
    p = frame[frame.model == best]
    axs[1].hist(p.residual_deg, bins=42, color=TEAL, alpha=0.85)
    axs[1].axvline(0, color=RED, ls='--')
    axs[1].set_xlabel('Residual (°)')
    axs[1].set_ylabel('Count')
    axs[1].set_title(f'{best} residual histogram')
    label(axs[1], 'B')
    axs[2].scatter(p.predicted_deg, p.residual_deg, s=8, color=BLUE, alpha=0.4, rasterized=True)
    axs[2].axhline(0, color=RED, ls='--')
    axs[2].set_xlabel('Predicted angle (°)')
    axs[2].set_ylabel('Residual (°)')
    axs[2].set_title('Residuals versus prediction')
    label(axs[2], 'C')
    fig.tight_layout()
    save(fig, 'Fig05_Residual_Diagnostics', root)

def learning_curves(models, winner, parts, sx, sy, root):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupShuffleSplit
    train = parts['train']
    valid = parts['validation']
    X = sx.transform(train[FEATURES])
    y = sy.transform(train[[TARGET]]).ravel()
    Xv = sx.transform(valid[FEATURES])
    yv = valid[TARGET].to_numpy()
    model_names = ['Ridge', winner] if winner != 'Ridge' else ['Ridge', 'XGBoost']
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for i, mname in enumerate(model_names):
        from .core import make_models
        base = make_models()[mname]
        fractions = [0.1, 0.25, 0.5, 0.75, 1.0]
        train_error = []
        validation_error = []
        rr = np.random.default_rng(SEED).permutation(len(train))
        for frac in fractions:
            indices = rr[:max(80, int(frac * len(train)))]
            m = clone(base)
            if mname == 'MLP':
                m.set_params(max_iter=100)
            m.fit(X[indices], y[indices])
            ypred_tr = sy.inverse_transform(np.asarray(m.predict(X[indices])).reshape(-1, 1)).ravel()
            ypred_va = sy.inverse_transform(np.asarray(m.predict(Xv)).reshape(-1, 1)).ravel()
            train_error.append(float(np.sqrt(np.mean((ypred_tr - train[TARGET].to_numpy()[indices]) ** 2))))
            validation_error.append(float(np.sqrt(np.mean((ypred_va - yv) ** 2))))
        ax = axs[i]
        ax.plot(fractions, train_error, '-o', color=BLUE, label='Training RMSE')
        ax.plot(fractions, validation_error, '-s', color=ORANGE, label='Validation RMSE')
        ax.set_xlabel('Proportion of training set')
        ax.set_ylabel('RMSE (°)')
        ax.set_title(f'{mname} learning curve')
        ax.grid(alpha=0.16)
        ax.legend(frameon=False)
        label(ax, 'AB'[i])
    fig.tight_layout()
    save(fig, 'Fig06_Learning_Curves', root)
    if hasattr(models['MLP'], 'loss_curve_'):
        fig, ax = plt.subplots(figsize=(6.3, 3.8))
        ax.plot(models['MLP'].loss_curve_, color=TEAL, lw=1.8)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Training MSE (scaled target)')
        ax.set_title('MLP training loss')
        ax.grid(alpha=0.18)
        save(fig, 'Fig07_MLP_Loss_Curve', root)

def embedding(parts, sx, root):
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 4))
    Xtr = sx.transform(parts['train'][FEATURES])
    Xt = sx.transform(parts['test'][FEATURES])
    pca = PCA(n_components=2).fit(Xtr)
    tr = pca.transform(Xtr)
    te = pca.transform(Xt)
    a = np.linspace(0, len(tr) - 1, min(2400, len(tr)), dtype=int)
    axs[0].scatter(tr[a, 0], tr[a, 1], s=9, alpha=0.36, color=BLUE, label='Training', rasterized=True)
    axs[0].scatter(te[:, 0], te[:, 1], s=9, alpha=0.4, color=ORANGE, label='Test', rasterized=True)
    axs[0].set_xlabel('PC1')
    axs[0].set_ylabel('PC2')
    axs[0].set_title('PCA projection: group-disjoint holdout')
    axs[0].legend(frameon=False)
    label(axs[0], 'A')
    axs[1].scatter(tr[a, 0], parts['train'].contact_angle.to_numpy()[a], s=9, alpha=0.32, color=TEAL, rasterized=True)
    axs[1].set_xlabel('PC1')
    axs[1].set_ylabel('Observed angle (°)')
    axs[1].set_title('Contact angle along dominant manifold')
    label(axs[1], 'B')
    fig.tight_layout()
    save(fig, 'Fig08_PCA_Embedding', root)

def uncertainty(curve, parts, Xs, rel, root):
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4))
    axs[0].plot(curve.nominal_coverage, curve.empirical_coverage, '-o', color=TEAL, lw=2, label='Empirical')
    axs[0].plot([0.45, 1], [0.45, 1], ls='--', c=RED, label='Ideal')
    axs[0].set(xlim=(0.45, 1.01), ylim=(0.3, 1.01), xlabel='Nominal coverage', ylabel='Empirical coverage')
    axs[0].legend(frameon=False)
    axs[0].set_title('Test interval calibration')
    label(axs[0], 'A')
    y = parts['test'].contact_angle.to_numpy()
    p, lo, hi, w = rel.predict_interval(Xs['test'], 0.1)
    ids = np.argsort(y)
    ids = ids[np.linspace(0, len(ids) - 1, min(150, len(ids)), dtype=int)]
    axs[1].plot(np.arange(len(ids)), y[ids], 'o', markersize=2, color=NAVY, label='Observed')
    axs[1].plot(np.arange(len(ids)), p[ids], lw=1, color=TEAL, label='Predicted')
    axs[1].fill_between(np.arange(len(ids)), lo[ids], hi[ids], alpha=0.23, color=BLUE, label='90% interval')
    axs[1].set(xlabel='Test samples sorted by observed angle', ylabel='Contact angle (°)')
    axs[1].set_title('Prediction interval fan')
    axs[1].legend(frameon=False, fontsize=8)
    label(axs[1], 'B')
    axs[2].scatter(w, np.abs(p - y), alpha=0.42, s=9, color=ORANGE, rasterized=True)
    axs[2].set_xlabel('90% interval half-width (°)')
    axs[2].set_ylabel('Absolute error (°)')
    axs[2].set_title('Error versus predicted uncertainty')
    label(axs[2], 'C')
    fig.tight_layout()
    save(fig, 'Fig09_Conformal_Uncertainty_and_Calibration', root)

def domain_fig(domain, parts, Xs, screen_stats, root):
    tr = domain['eval'](Xs['train'])
    test = domain['eval'](Xs['test'])
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4))
    axs[0].hist(tr.pca_reconstruction_error, bins=45, alpha=0.7, color=BLUE, density=True, label='Train')
    axs[0].hist(test.pca_reconstruction_error, bins=45, alpha=0.5, color=ORANGE, density=True, label='Test')
    axs[0].axvline(domain['cut_recon'], color=RED, ls='--', lw=1.7, label='Validation gate')
    axs[0].set_xlabel('PCA reconstruction error')
    axs[0].set_title('Manifold deviation')
    axs[0].legend(frameon=False, fontsize=8)
    label(axs[0], 'A')
    axs[1].hist(tr.knn5_distance, bins=45, alpha=0.7, color=BLUE, density=True, label='Train')
    axs[1].hist(test.knn5_distance, bins=45, alpha=0.55, color=ORANGE, density=True, label='Test')
    axs[1].axvline(domain['cut_knn'], color=RED, ls='--', lw=1.7, label='Validation gate')
    axs[1].set_xlabel('kNN distance (scaled features)')
    axs[1].set_title('Local neighborhood support')
    label(axs[1], 'B')
    vals = [float(test.in_applicability_domain.mean()), float(screen_stats['domain_accept_rate_interpolated']), float(screen_stats['domain_accept_rate_naive_independent'])]
    axs[2].bar(['Held-out\ntest', 'Local\ninterpolation', 'Naive independent\nsampling'], vals, color=[BLUE, TEAL, ORANGE])
    axs[2].set_ylim(0, 1)
    axs[2].set_ylabel('Fraction within domain')
    axs[2].set_title('Acceptance by candidate strategy')
    label(axs[2], 'C')
    for i, v in enumerate(vals):
        axs[2].text(i, min(v + 0.02, 0.98), f'{100 * v:.1f}%', ha='center', size=9)
    fig.tight_layout()
    save(fig, 'Fig10_Applicability_Domain_and_OOD', root)

def candidate_fig(candidates, top, root):
    valid = candidates[candidates.eligible_for_screening == 1]
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.5))
    if len(valid) > 0:
        axs[0].scatter(valid.operating_distance_scaled, valid.predicted_angle_deg, c=valid.half_width90_deg, cmap='viridis', s=13, alpha=0.6, rasterized=True)
        if len(top) > 0:
            axs[0].scatter(top.operating_distance_scaled, top.predicted_angle_deg, marker='*', s=105, edgecolor=NAVY, linewidth=0.6, color=ORANGE, label='Top-ranked designs')
        axs[0].set_xlabel('Operating condition distance (scaled)')
        axs[0].set_ylabel('Predicted angle (°)')
        axs[0].set_title('Eligible inverse-screening designs')
        axs[0].legend(frameon=False, fontsize=8)
    label(axs[0], 'A')
    if len(top) > 0:
        show = top.head(12).copy()
        xx = np.arange(len(show))
        axs[1].errorbar(xx, show.predicted_angle_deg, yerr=show.half_width90_deg, fmt='o', capsize=3, color=TEAL, ecolor=BLUE, ms=5)
        axs[1].set_xticks(xx, show.candidate_id.str[-3:], rotation=30)
        axs[1].set_xlabel('Candidate ID suffix')
        axs[1].set_ylabel('Contact angle (°)')
        axs[1].set_title('Ranked shortlist with 90% interval')
    label(axs[1], 'B')
    fig.tight_layout()
    save(fig, 'Fig11_Inverse_Screening_and_Candidates', root)
    if len(top) > 0:
        f, ax = plt.subplots(figsize=(10.4, 4.2))
        dat = top.head(10)[SALT].to_numpy()
        mins = candidates[SALT].min().to_numpy()
        ranges = (candidates[SALT].max() - candidates[SALT].min()).to_numpy()
        z = (dat - mins) / (ranges + 1e-10)
        im = ax.imshow(z, aspect='auto', cmap='Blues', vmin=0, vmax=1)
        ax.set_yticks(range(len(top.head(10))), top.head(10).candidate_id)
        ax.set_xticks(range(len(SALT)), [x.replace('_ppm', '') for x in SALT], rotation=30, ha='right')
        ax.set_title('Top candidate ionic composition (column-wise 0–1 scale)')
        f.colorbar(im, ax=ax, label='Normalized relative concentration')
        f.tight_layout()
        save(f, 'Fig12_Candidate_Brine_Compositions', root)

def subgroup_fig(parts, Xs, rel, root):
    d = parts['test'].copy()
    d['abs_error_deg'] = np.abs(d.contact_angle.to_numpy() - rel.predict(Xs['test']))
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.85))
    for j, c in enumerate(['Temperature', 'NaCl_ppm']):
        try:
            d['quartile'] = pd.qcut(d[c], q=4, duplicates='drop')
        except Exception:
            continue
        gp = d.groupby('quartile', observed=True).agg(MAE=('abs_error_deg', 'mean'), count=('abs_error_deg', 'size'))
        axs[j].bar(np.arange(len(gp)), gp.MAE, color=[TEAL, BLUE, ORANGE, PURPLE][:len(gp)])
        axs[j].set_xticks(np.arange(len(gp)), [f'Q{k + 1}\n(n={n})' for k, n in enumerate(gp['count'])])
        axs[j].set_ylabel('MAE (°)')
        axs[j].set_title(f'Test error by {c} quartile')
        label(axs[j], 'AB'[j])
    fig.tight_layout()
    save(fig, 'Fig13_Subgroup_Error_Analysis', root)

def explain(models, winner, Xs, parts, root, out):
    try:
        import shap
        treename = winner if winner in ['XGBoost', 'CatBoost', 'RandomForest'] else 'XGBoost'
        model = models[treename]
        x = Xs['validation']
        ids = np.random.default_rng(SEED).choice(len(x), size=min(180, len(x)), replace=False)
        sampled = x[ids]
        explainer = shap.TreeExplainer(model)
        values = explainer(sampled)
        data_range = float(out['scaler_y'].data_range_[0])
        y_min = float(out['scaler_y'].data_min_[0])
        shap_values = np.asarray(values.values) * data_range
        base = np.asarray(values.base_values) * data_range + y_min
        ordered = np.argsort(np.mean(abs(shap_values), axis=0))[::-1]
        meanabs = np.mean(abs(shap_values), axis=0)
        f, ax = plt.subplots(figsize=(8.5, 4.6))
        ax.barh([FEATURES[i] for i in ordered][::-1], meanabs[ordered][::-1], color=TEAL)
        ax.set_xlabel('Mean |SHAP| contribution (°)')
        ax.set_title(f'{treename} global SHAP attributions (correlated features)')
        f.tight_layout()
        save(f, 'Fig14_SHAP_Global_Importance', root)
        f, ax = plt.subplots(figsize=(9.4, 5.6))
        rng = np.random.default_rng(SEED)
        for k, idx in enumerate(ordered[::-1]):
            jitter = rng.normal(0, 0.12, size=len(sampled))
            xx = shap_values[:, idx]
            sc = ax.scatter(xx, np.ones(len(xx)) * k + jitter, c=sampled[:, idx], vmin=0, vmax=1, cmap='coolwarm', s=12, alpha=0.67, rasterized=True)
        ax.set_yticks(np.arange(len(FEATURES)), [FEATURES[i] for i in ordered[::-1]])
        ax.axvline(0, c=RED, ls='--', lw=1)
        ax.set_xlabel('SHAP contribution to angle (°)')
        ax.set_title(f'{treename} SHAP beeswarm (association, not causation)')
        f.colorbar(sc, ax=ax, label='Scaled feature value', shrink=0.75)
        f.tight_layout()
        save(f, 'Fig15_SHAP_Beeswarm', root)
        f, ax = plt.subplots(figsize=(8.9, 4.8))
        ii = int(np.argmax(np.abs(shap_values).sum(axis=1)))
        ordered_one = np.argsort(np.abs(shap_values[ii]))[::-1]
        top = ordered_one[:7]
        baseline = float(base[ii] if base.ndim else base)
        running = baseline
        for k, j in enumerate(top):
            val = shap_values[ii, j]
            nextval = running + val
            ax.barh(k, abs(val), left=min(running, nextval), color=TEAL if val >= 0 else ORANGE, height=0.68)
            ax.text(max(running, nextval) + 0.13, k, f'{val:+.2f}°', va='center', fontsize=8)
            running = nextval
        ax.set_yticks(range(len(top)), [FEATURES[i] for i in top])
        ax.invert_yaxis()
        ax.axvline(baseline, ls='--', color=RED, label='Expected prediction')
        ax.set_xlabel('Cumulative predicted contact angle (°)')
        ax.set_title(f'{treename} SHAP waterfall (7 largest effects)')
        ax.legend(frameon=False)
        f.tight_layout()
        save(f, 'Fig16_SHAP_Waterfall', root)
        return {'explanation_model': treename, 'n_explained': len(ids), 'status': 'SHAP success'}
    except Exception as e:
        return {'status': f'SHAP unavailable: {e}', 'explanation_model': None}
