"""Exploratory diagnostic of history direction consistency and count volume.

No forecasting model is refitted. Groups use information dated before the target
week. Existing history diagnostics use the current-origin refitted baseline, not
historically issued out-of-sample forecasts. Outputs are descriptive, not causal.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    package, output = args.package.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    evidence_path = package / '04_results/region_state_evidence_by_week.csv'
    data_path = package / '03_data/Beijing_area_risk_corrected.xlsx'
    evidence = pd.read_csv(evidence_path)
    raw = pd.read_excel(data_path)
    periods = sorted(raw['日期区间'].unique())
    initial = raw.loc[raw['日期区间'].isin(periods[:24])]
    cutoff = float(initial.groupby(['Name_1', 'Name']).accident_count.mean().median())
    evidence['consistent_history'] = evidence.history4_direction_consistency.eq(1)
    evidence['higher_count_history'] = evidence.history4_count_mean.ge(cutoff)
    evidence['history_direction'] = np.select(
        [evidence.history4_above_share.eq(1), evidence.history4_above_share.eq(0)],
        ['four_above_baseline', 'four_not_above_baseline'],
        default='mixed')
    evidence['absolute_error_S1'] = abs(evidence.risk_true_S1 - evidence.risk_pred_S1)
    evidence['absolute_error_S2'] = abs(evidence.risk_true_S2 - evidence.risk_pred_S2)
    assert len(evidence) == 4080 and not evidence.duplicated(['street_id', 'week']).any()

    def summarize(frame, split_columns):
        rows = []
        for keys, part in frame.groupby(split_columns, observed=True):
            keys = keys if isinstance(keys, tuple) else (keys,)
            mae1, mae2 = part.absolute_error_S1.mean(), part.absolute_error_S2.mean()
            rows.append(dict(zip(split_columns, keys)) | dict(
                n_street_weeks=len(part), n_streets=int(part.street_id.nunique()),
                mean_log_score_gain=float(part.G_state_A.mean()),
                mean_MAE_S1=float(mae1), mean_MAE_S2=float(mae2),
                MAE_reduction_percent=float(100 * (1 - mae2 / mae1)),
                mean_predicted_density_S1=float(part.risk_pred_S1.mean()),
                mean_observed_density=float(part.risk_true_S1.mean()),
                log_score_win_share=float(part.G_state_A.gt(0).mean())))
        return pd.DataFrame(rows)

    columns = ['consistent_history', 'higher_count_history']
    main_table = summarize(evidence, columns)
    main_table.to_csv(output / 'history_consistency_count_groups.csv', index=False, encoding='utf-8-sig')
    direction_table = summarize(evidence, ['history_direction', 'higher_count_history'])
    direction_table.to_csv(output / 'history_direction_count_groups.csv', index=False, encoding='utf-8-sig')
    first_origin = evidence.loc[evidence.week == 25, 'risk_pred_S1']
    cutpoints = first_origin.quantile([.25, .5, .75]).to_numpy()
    evidence['baseline_risk_bin'] = np.searchsorted(cutpoints, evidence.risk_pred_S1.to_numpy(), side='right') + 1
    stratified = summarize(evidence, ['baseline_risk_bin'] + columns)
    stratified.to_csv(output / 'history_groups_within_baseline_risk_bins.csv', index=False, encoding='utf-8-sig')
    sensitivity = []
    for multiplier in (.5, 1., 2.):
        frame = evidence.copy()
        frame['higher_count_history'] = frame.history4_count_mean.ge(cutoff * multiplier)
        table = summarize(frame, columns)
        table['count_cutoff'] = cutoff * multiplier
        table['threshold_multiplier'] = multiplier
        sensitivity.append(table)
    pd.concat(sensitivity, ignore_index=True).to_csv(output / 'history_count_cutoff_sensitivity.csv', index=False, encoding='utf-8-sig')
    prediction = pd.read_csv(package / '04_results/development_predictions.csv')
    s2 = prediction.loc[prediction.model_name == 'A-S2'].copy()
    lambda_at_prior_mean = s2.area * s2.plugin_prediction
    s2['curvature_response_proxy'] = s2.prior_P * lambda_at_prior_mean / (1 + s2.prior_P * lambda_at_prior_mean)
    proxy = s2.curvature_response_proxy.quantile([0, .25, .5, .75, 1]).to_dict()
    config = dict(status='Exploratory descriptive analysis; no new forecasting experiment',
        history_window_weeks=4, consistency_rule='All four previous deviations have the same positive/non-positive classification',
        direction_rule={'four_above_baseline': 'All four previous observed densities exceed the current-origin fitted S1 marginal mean',
                        'four_not_above_baseline': 'All four previous observed densities are at or below that S1 marginal mean',
                        'mixed': 'Previous four weeks include both classifications'},
        direction_limitations='Direction uses four fitted historical residuals, not previously issued one-step forecast residuals. The all-above, higher-count group differs substantially in observed risk level; its larger model gain cannot be attributed causally to consistency or count volume. The all-above, lower-count group has only 15 street-weeks.',
        count_proxy='Previous four-week mean count; proxy for event volume, not complete information or data quality',
        count_cutoff=cutoff, cutoff_estimation='Median across streets of mean count in initial weeks 1..24',
        baseline_bin_cutpoints=cutpoints.tolist(), baseline_bins_from='Week-25 S1 predictions; fixed for all target weeks',
        history_baseline='Current-origin tree, S1 intercept and q/2; fitted historical expectations, not previously issued forecasts',
        aggregation='Pooled street-weeks within each descriptive group',
        remaining_confounding='Groups differ in risk, exposure, area and possibly omitted features; coarse risk bins do not eliminate this',
        inference='No causal claim, no significance test; groups are region-week conditions, not permanent regional classes',
        response_proxy='Local-curvature diagnostic only; actual posterior uses adaptive GH moment integration',
        response_proxy_quantiles=proxy,
        sources={str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in (evidence_path, data_path)})
    (output / 'analysis_rules.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    print(main_table.to_string(index=False))
    print('History direction by count volume:')
    print(direction_table.to_string(index=False))
    print('Count cutoff:', cutoff)
    print('Local-curvature response proxy quantiles:', proxy)
    print('Baseline-risk stratification:')
    print(stratified[['baseline_risk_bin', *columns, 'n_street_weeks', 'mean_log_score_gain', 'MAE_reduction_percent']].to_string(index=False))


if __name__ == '__main__':
    main()
