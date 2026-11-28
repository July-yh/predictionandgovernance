"""Budgeted TPE tree search followed by a local rho/q grid on the best two trees.

All scores are computed with the same development origins and current features.
Previous experiments provide starting configurations, never reusable scores.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from datetime import datetime

import optuna
import pandas as pd

import dynamic_tweedie_state_space as model


STRUCTURES = ("3_7", "4_11", "4_15", "5_15", "5_23", "5_31")
SEARCH_SPACE = dict(power=[1.70,1.98],learning_rate=[.025,.08],trees=[60,240,20],
                    tree_structure=list(STRUCTURES),min_child_samples=[15,60,5],reg_lambda=[.1,5.])


def refined_study(study):
    """Add the local 5x4 grid and matching rho=0 controls; preserve old anchors."""
    local = set(product((.8,.85,.9,.925,.95),(.005,.01,.02,.03)))
    local.update(product((0.,),(.005,.01,.02)))
    return replace(study,extra_state_pairs=tuple(sorted(set(study.extra_state_pairs)|local)))


def initial_configurations():
    """Re-evaluate the incumbent and five previous configurations on new features."""
    order = ((1.9,100),(1.7,100),(1.9,60),(1.7,60),(1.9,180),(1.7,180))
    return [dict(power=p,trees=n,learning_rate=.05,tree_structure="4_15",min_child_samples=25,reg_lambda=1.) for p,n in order]


def suggest_config(trial):
    """Sample compatible structure and boosting settings within the agreed bounds."""
    power=trial.suggest_float("power",1.70,1.98)
    trees=trial.suggest_int("trees",60,240,step=20)
    learning=trial.suggest_float("learning_rate",.025,.08,log=True)
    structure=trial.suggest_categorical("tree_structure",STRUCTURES)
    minimum=trial.suggest_int("min_child_samples",15,60,step=5)
    penalty=trial.suggest_float("reg_lambda",.1,5.,log=True)
    depth,leaves=map(int,structure.split("_"))
    return dict(power=power,trees=trees,tree_params=dict(learning_rate=learning,
        max_depth=depth,num_leaves=leaves,min_child_samples=minimum,reg_lambda=penalty))


def score_record(trial_id, stage, config, cache, rows):
    """Record one full rolling evaluation and its exact calibration cache."""
    return dict(trial_id=trial_id,stage=stage,**config,
                mean_log_score=float(pd.DataFrame(rows).mean_log_score.mean()),cache_dir=str(cache))


def export_search(output, records, scores):
    """Checkpoint every completed evaluation in JSON and readable long tables."""
    model.write_json(output/"search_records.json",records)
    means=pd.DataFrame([{k:v for k,v in r.items() if k!="tree_params"}|r["tree_params"] for r in records])
    means.to_csv(output/"candidate_mean_scores.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(scores).to_csv(output/"candidate_scores.csv",index=False,encoding="utf-8-sig")


def run_search(panel,builder,study,output,n_trials=24):
    """Use fixed batches for reproducible TPE; refine states without new time splits."""
    if n_trials<2:
        raise ValueError("At least two tree trials are needed for the two-finalist search")
    output=Path(output)
    fine=refined_study(study)
    fine.validate()
    model.write_json(output/"search_plan.json",dict(method="TPE then local state grid",trials=n_trials,
        search_space=SEARCH_SPACE,coarse_state_pairs=study.state_pairs,fine_state_pairs=fine.state_pairs,
        previous_scores_reused=False,warm_configurations_recomputed=min(6,n_trials),
        seed=model.SEED,batch_size=study.workers,tell_order="trial number",startup_trials=8,
        weather="User-confirmed target-period forecasts available before prediction"))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler=optuna.samplers.TPESampler(seed=model.SEED,n_startup_trials=8)
    database = output/"optuna.sqlite3"
    if database.exists():
        # Replay the same ask/tell sequence from the same seed and cached scores.
        # Keep the interrupted database as evidence; do not reuse its RUNNING trials.
        database.rename(output/f"optuna_interrupted_{datetime.now():%Y%m%dT%H%M%S}.sqlite3")
    # Optuna formats storage URLs to expand its schema-version placeholder.
    database_path = database.resolve().as_posix().replace("{", "{{").replace("}", "}}")
    experiment=optuna.create_study(direction="maximize",sampler=sampler,
        storage="sqlite:///"+database_path,study_name="A_S2_tree_search")
    for params in initial_configurations()[:n_trials]:
        experiment.enqueue_trial(params)
    records,scores=[],[]
    with ProcessPoolExecutor(max_workers=study.workers) as pool:
        for start in range(0,n_trials,study.workers):
            batch=[]
            for _ in range(min(study.workers,n_trials-start)):
                trial=experiment.ask()
                config=suggest_config(trial)
                cache=output/"selection_cache"/f"trial_{trial.number:02d}_coarse"
                job=pool.submit(model.score_tree_candidate,panel,builder,study,output,
                    config["power"],config["trees"],config["tree_params"],cache)
                batch.append((trial,config,cache,job))
            # Ordered tell() makes completion timing irrelevant to subsequent proposals.
            for trial,config,cache,job in batch:
                rows=job.result()
                record=score_record(trial.number,"coarse",config,cache,rows)
                experiment.tell(trial,record["mean_log_score"])
                records.append(record)
                scores.extend(dict(**row,trial_id=trial.number,stage="coarse") for row in rows)
                export_search(output,records,scores)
                experiment.trials_dataframe().to_csv(output/"optuna_trials.csv",index=False,encoding="utf-8-sig")
                print(f"TPE trial {trial.number+1}/{n_trials}: score={record['mean_log_score']:.6f}",flush=True)
        finalists=sorted(records,key=lambda r:(-r["mean_log_score"],r["trees"],r["trial_id"]))[:2]
        model.write_json(output/"coarse_finalists.json",finalists)
        jobs=[]
        for record in finalists:
            cache=output/"selection_cache"/f"trial_{record['trial_id']:02d}_fine"
            job=pool.submit(model.score_tree_candidate,panel,builder,fine,output,
                record["power"],record["trees"],record["tree_params"],cache,record["cache_dir"])
            jobs.append((record,cache,job))
        for previous,cache,job in jobs:
            rows=job.result()
            config={k:previous[k] for k in ("power","trees","tree_params")}
            record=score_record(previous["trial_id"],"fine",config,cache,rows)
            records.append(record)
            scores.extend(dict(**row,trial_id=record["trial_id"],stage="fine") for row in rows)
            export_search(output,records,scores)
            print(f"State refinement trial {record['trial_id']}: score={record['mean_log_score']:.6f}",flush=True)
    # A larger grid is retained only if its rolling score actually wins.
    best=sorted(records,key=lambda r:(-r["mean_log_score"],r["trees"],r["trial_id"],r["stage"]))[0]
    model.write_json(output/"search_selection.json",best)
    return best,(fine if best["stage"]=="fine" else study)
