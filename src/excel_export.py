from pathlib import Path
import json
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
NAVY = '#16324A'
TEAL = '#087E83'
WHITE = '#FFFFFF'
LIGHT = '#E9F3F4'

def make_sheet(wb, name, df, title):
    sheet = wb.create_sheet(name)
    columns = max(1, len(df.columns))
    sheet.merge_cells(start_row=1, start_column=1, end_row=1, end_column=columns)
    sheet.cell(1, 1, title)
    sheet.cell(1, 1).fill = PatternFill('solid', fgColor=NAVY.lstrip('#'))
    sheet.cell(1, 1).font = Font(bold=True, color='FFFFFF', size=15)
    sheet.row_dimensions[1].height = 33
    for col, label in enumerate(df.columns, 1):
        cell = sheet.cell(3, col, str(label))
        cell.fill = PatternFill('solid', fgColor=TEAL.lstrip('#'))
        cell.font = Font(bold=True, color='FFFFFF', size=10)
        cell.alignment = Alignment(wrap_text=True)
        sheet.column_dimensions[get_column_letter(col)].width = min(30, max(13, len(str(label)) * 0.82))
    for row in df.itertuples(index=False, name=None):
        sheet.append([format_value(value) for value in row])
    for row in sheet.iter_rows(min_row=4):
        for cell in row:
            if isinstance(cell.value, (int, float)):
                cell.number_format = '0.00000'
    sheet.freeze_panes = 'A4'
    return sheet

def letter(i):
    s = ''
    while i > 0:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s

def format_value(v):
    if v is None or pd.isna(v):
        return None
    if isinstance(v, bool):
        return bool(v)
    if isinstance(v, (int, float)):
        x = float(v)
        return int(v) if isinstance(v, int) else x
    return str(v)[:32000]

def export_all(results: Path, root: Path):
    wb = Workbook()
    wb.remove(wb.active)
    tables = [('Benchmark', 'model_metrics.csv', 'Regression benchmarks – degrees and normalized errors'), ('Coverage', 'conformal_coverage.csv', 'Empirical interval coverage – independent calibration/test'), ('Top_Designs', 'top_30_candidate_designs.csv', 'Computational inverse-screened candidates (not lab validated)')]
    for name, file, title in tables:
        df = pd.read_csv(results / file).fillna('')
        make_sheet(wb, name, df, title)
    audit = json.loads((results / 'data_audit.json').read_text())
    report = json.loads((results / 'RUN_SUMMARY.json').read_text())
    auditrows = [['Input row count', audit['original_rows']], ['Distinct rows', audit['unique_rows']], ['Exact duplicates removed', audit['duplicate_rows']], ['NaCl grouping width ppm', audit['group_width_NaCl_ppm']], ['Unique grouped bins', audit['groups']], ['Min pairwise input correlation', audit['correlation_feature_pair_min']], ['Selected model', report['winner']], ['Test 90% interval coverage', report['uncertainty_test_coverage90']], ['Test average 90% interval width (deg)', report['uncertainty_test_mean_width90_deg']], ['Screened candidates', report['screening']['total_candidates']], ['Eligible candidates', report['screening']['eligible']], ['Source provenance', 'Augmented/mixed; original experiment IDs not provided']]
    make_sheet(wb, 'Readme_QC', pd.DataFrame(auditrows, columns=['Audit item', 'Value']), 'Dataset provenance and quality cautions')
    pp = []
    for name, d in report['split_info'].items():
        pp.append({'split': name, **d})
    make_sheet(wb, 'Partitions', pd.DataFrame(pp), 'Group-disjoint partition sizes (not study-level splits)')
    ad = pd.read_csv(results / 'applicability_domain_scores.csv')
    adagg = ad.groupby('split', sort=False).agg(n=('in_applicability_domain', 'size'), accept_rate=('in_applicability_domain', 'mean'), median_reconstruction_error=('pca_reconstruction_error', 'median'), median_knn5_distance=('knn5_distance', 'median')).reset_index()
    make_sheet(wb, 'Domain', adagg, 'Applicability domain – split comparison')
    make_sheet(wb, 'Limitations', pd.DataFrame({'Scientific interpretation safeguards': report['scientific_limitations']}), 'Scientific interpretation safeguards')
    wb.save(results / 'SWAF_MIND_Numerical_Results.xlsx')
    pred = pd.read_csv(results / 'predictions_all_models.csv')
    best = pd.read_csv(results / 'best_model_calibrated_predictions.csv')
    wide = pred.pivot_table(index=['row_id', 'split', 'group_id', 'observed_deg'], columns='model', values='predicted_deg', aggfunc='first').reset_index()
    wide.columns = [str(x) if x not in pred['model'].unique() else 'pred_' + str(x) for x in wide.columns]
    best2 = best[['source_row', 'low90_deg', 'high90_deg', 'half_width90_deg', 'covered90']]
    wide = wide.merge(best2, left_on='row_id', right_on='source_row', how='left').drop(columns=['source_row'])
    wide = wide.sort_values('row_id')
    w = Workbook()
    w.remove(w.active)
    make_sheet(w, 'All_Predictions', wide, 'One row per unique observation – all five model predictions and calibrated intervals')
    w.save(results / 'SWAF_MIND_All_Predictions.xlsx')
    print(f'   Exported 2 XLSX books with {len(wide):,} unique row predictions.', flush=True)
if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    export_all(root / 'results', root)
