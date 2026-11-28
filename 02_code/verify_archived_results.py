"""Read-only checks of archived predictions, metrics, parameter selection and replay."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import poisson
import dynamic_tweedie_state_space as model


def main():
    package = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path)
    args = parser.parse_args()
    run = package / '04_results'
    config = json.loads((run / 'run_config.json').read_text(encoding='utf-8'))
    checks = []
    for path, key in ((package / '03_data/Beijing_area_risk_corrected.xlsx', 'data_sha256'),
                      (package / '03_data/street_adjacency_edges.csv', 'edges_sha256'),
                      (package / '02_code/dynamic_tweedie_state_space.py', 'code_sha256'),
                      (package / '02_code/tgb_parameter_search.py', 'search_code_sha256')):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == config[key]
        checks.append('source_hash:' + path.name)
    pred = pd.read_csv(run / 'development_predictions.csv')
    assert len(pred) == 12240 and not pred.duplicated(['model_name', 'street_id', 'week']).any()
    assert pred.groupby('model_name').size().eq(4080).all()
    assert pred.groupby(['model_name', 'week']).size().eq(170).all()
    expected_mean = np.exp(np.log(pred.calibrated_base_risk) + pred.prior_m + pred.prior_P / 2)
    np.testing.assert_allclose(pred.risk_pred, expected_mean, rtol=1e-12, atol=1e-12)
    s0 = pred.loc[pred.model_name == 'A-S0']
    np.testing.assert_allclose(s0.log_score, poisson.logpmf(s0.count_true, s0.count_pred), rtol=1e-12, atol=1e-12)
    checks.extend(['complete_panel', 'forecast_mean_formula', 'S0_exact_Poisson_score'])
    recomputed = model.Evaluator.weekly(pred).sort_values(['model_name', 'week']).reset_index(drop=True)
    saved = pd.read_csv(run / 'weekly_metrics.csv').sort_values(['model_name', 'week']).reset_index(drop=True)
    assert list(recomputed.columns) == list(saved.columns)
    metric_error = 0.0
    for column in recomputed.select_dtypes(include='number').columns:
        np.testing.assert_allclose(recomputed[column], saved[column], rtol=1e-11, atol=1e-11, equal_nan=True)
        difference = np.abs(recomputed[column].to_numpy() - saved[column].to_numpy())
        if np.isfinite(difference).any():
            metric_error = max(metric_error, float(np.nanmax(difference)))
    summary = recomputed.groupby('model_name', as_index=False).mean(numeric_only=True).drop(columns='week')
    archived_summary = pd.read_csv(run / 'mean_weekly_metrics.csv').sort_values('model_name').reset_index(drop=True)
    for column in summary.select_dtypes(include='number').columns:
        np.testing.assert_allclose(summary[column], archived_summary[column], rtol=1e-11, atol=1e-11, equal_nan=True)
    checks.append('all_weekly_and_mean_metrics_recomputed')
    params = pd.read_csv(run / 'development_parameters.csv')
    assert len(params) == 72 and params.groupby('origin').size().eq(3).all()
    s2 = params.loc[params.model_name == 'A-S2']
    assert s2.rho.eq(.95).all() and s2.q.eq(.02).all()
    grid = pd.read_csv(run / 'development_calibration_grid.csv')
    for origin, part in grid.groupby('origin'):
        best = part.sort_values(['training_log_score', 'rho', 'q'], ascending=[False, True, True]).iloc[0]
        recorded = s2.loc[s2.origin == origin].iloc[0]
        np.testing.assert_allclose(best[['a', 'rho', 'q']].astype(float), recorded[['a', 'rho', 'q']].astype(float), atol=1e-10, rtol=1e-10)
    checks.append('S2_parameters_selected_from_each_origin_grid')
    counts = recomputed.groupby('model_name')[['selected_count', 'true_positive_count', 'false_positive_count', 'false_negative_count']].sum().astype(int)
    assert counts.loc['A-S2', 'true_positive_count'] == 333
    assert counts.loc['A-S1', 'true_positive_count'] == 312
    assert counts.selected_count.eq(408).all()
    pivot = recomputed.pivot(index='week', columns='model_name', values='mean_log_score')
    assert int((pivot['A-S2'] > pivot['A-S1']).sum()) == 23
    checks.append('screening_counts_and_23_of_24_weeks')
    report = dict(passed=True, checks=checks, prediction_rows=len(pred),
                  metric_max_abs_error=metric_error, screening_counts=counts.to_dict(orient='index'),
                  state_pairs_per_origin=grid.groupby('origin').size().to_dict(),
                  archive_status='Existing completed results recomputed; no new TPE search')
    if args.replay:
        replay = pd.read_csv(args.replay / 'development_predictions.csv')
        keys = ['model_name', 'street_id', 'week']
        original = pred.merge(replay[keys], on=keys, how='inner').sort_values(keys).reset_index(drop=True)
        replay = replay.sort_values(keys).reset_index(drop=True)
        assert len(original) == len(replay) and len(original) > 0
        max_difference = 0.0
        columns = ['risk_pred', 'count_pred', 'risk_var', 'zero_probability', 'high_risk_probability',
                   'interval_low_count', 'interval_high_count', 'prior_m', 'prior_P', 'log_score']
        for column in columns:
            np.testing.assert_allclose(original[column], replay[column], atol=1e-9, rtol=1e-9)
            max_difference = max(max_difference, float(np.max(np.abs(original[column] - replay[column]))))
        report['replay'] = dict(weeks=sorted(replay.week.unique().tolist()), rows=len(replay),
                                max_abs_error=max_difference, tree_refit=True,
                                calibration='Archived candidate search reused after baseline hash checks')
    output = package / '05_audit/archive_verification.json'
    model.write_json(output, report)
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
