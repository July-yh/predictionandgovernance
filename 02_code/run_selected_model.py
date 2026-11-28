"""Replay the selected tree configuration with the archived per-origin state search.

Default: origins 25..48 with hash-verified calibration caches. --recalibrate
reruns the 36-point state calibration per origin; rho/q are never hard-coded.
All outputs go to a new directory; original results are read-only inputs.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd
import dynamic_tweedie_state_space as model


def main():
    package = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--origins', type=int, nargs='+', default=list(range(25, 49)))
    parser.add_argument('--recalibrate', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.origins or len(set(args.origins)) != len(args.origins) or not all(25 <= t <= 48 for t in args.origins):
        raise ValueError('Choose unique archived origins in 25..48')
    original = package / '04_results'
    selected = json.loads((original / 'selected_tree.json').read_text(encoding='utf-8'))
    state = json.loads((original / 'selected_state_study.json').read_text(encoding='utf-8'))
    for name in ('powers', 'trees', 'rhos', 'qs'):
        state[name] = tuple(state[name])
    state['extra_state_pairs'] = tuple(tuple(pair) for pair in state['extra_state_pairs'])
    study = model.Study(**state)
    study.validate()
    raw, audit = model.DataAudit.load(package / '03_data/Beijing_area_risk_corrected.xlsx', study)
    streets = sorted(raw.street_id.unique())
    weights = model.DataAudit.weights(package / '03_data/street_adjacency_edges.csv', streets)
    builder = model.FeatureBuilder(streets, weights)
    panel = builder.build(raw)
    threshold = float(raw.loc[raw.week < study.first_origin, model.RISK].quantile(.9))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = (args.output or package / ('reproduced_' + stamp)).resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = dict(mode='selected_configuration_replay', origins=args.origins,
                  calibration='re-estimated from history' if args.recalibrate else 'archived per-origin search; baseline hash verified',
                  selected_tree=selected, study=asdict(study), high_risk_threshold=threshold)
    model.write_json(output / 'replay_config.json', config)
    model.write_json(output / 'data_audit.json', audit)
    forecaster = model.DynamicForecaster(panel, builder, study, output, threshold)
    cache = None if args.recalibrate else original / 'selection_cache/trial_12_fine'
    results = []
    for origin in sorted(args.origins):
        print(f'Replay origin {origin}: refit tree, refilter history, forecast S0/S1/S2', flush=True)
        result = forecaster.origin(origin, selected['power'], selected['trees'],
                                   calibration_cache=cache, tree_params=selected['tree_params'])
        results.append(result)
    combined = {key: pd.concat([result[key] for result in results], ignore_index=True) for key in results[0]}
    model.export_result(output, combined, 'development')
    weekly = model.Evaluator.weekly(combined['predictions'])
    summary = weekly.groupby('model_name', as_index=False).mean(numeric_only=True).drop(columns='week')
    weekly.to_csv(output / 'weekly_metrics.csv', index=False, encoding='utf-8-sig')
    summary.to_csv(output / 'mean_weekly_metrics.csv', index=False, encoding='utf-8-sig')
    model.write_json(output / 'completion.json', dict(complete=True, origins=sorted(args.origins),
                                                      rows=len(combined['predictions']),
                                                      reran_tree_search=False, recalibrated=args.recalibrate))
    print(summary[['model_name', 'MAE_density', 'RMSE_density', 'mean_log_score', 'Precision_Top10']].to_string(index=False))
    print('Saved:', output, flush=True)


if __name__ == '__main__':
    main()
