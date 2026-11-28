"""TGB-SSM: structural tree -> prior count forecast -> observed-state update.

python dynamic_tweedie_state_space.py --smoke  # one origin, first tree config
python dynamic_tweedie_state_space.py          # rolling 25:48, export week 48
python dynamic_tweedie_state_space.py --forecast-next  # additionally forecast 49

Tweedie is the density working loss; Poisson is the count likelihood.
Each origin refits the tree, estimates shared a/rho/q and refilters history.
Historical refilter likelihood is a two-stage training objective, NOT OOF evidence.
See TGB_SSM_CODE_GUIDE.md for equations and the source-field decisions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, logsumexp
from scipy.stats import poisson
from sklearn.metrics import average_precision_score, mean_tweedie_deviance, r2_score


# 1. 时间、字段和调参预算 -------------------------------------------------

COUNT, AREA, RISK = "accident_count", "Area(Square Km)", "risk_density"
SOURCE_STATIC = ("人口密度（万人/平方千米）", "路网密度（Km/平方千米）", "均衡度",
    "办公设施密度", "休闲娱乐密度", "医疗设施密度", "居民区密度", "公交站点密度",
    "汽车服务密度", "充电站密度")
STATIC = SOURCE_STATIC[:-2] + ("汽车服务",)
DYNAMIC = ("拥堵指数", "月均出车率分布", "日均出行次数", "日均行驶里程")
WEATHER = ("平均风速", "平均气温", "平均空气指数", "平均降雨量", "恶劣天气")
BASE_TREE = dict(learning_rate=.05,num_leaves=15,max_depth=4,min_child_samples=25,reg_lambda=1.)
ACCIDENT_DERIVED = ("高峰小时事故率", "节假日是否发生事故", "碰撞比例", "非机动车事故率")
SEED = 20260928


@dataclass(frozen=True)
class Study:
    """Keep time boundaries, search budget and numerical settings in one place."""

    first_origin: int = 25
    development_end: int = 48
    powers: tuple = (1.3, 1.5, 1.7, 1.9)
    trees: tuple = (60, 100, 180)
    rhos: tuple = (0.0, 0.5, 0.8, 0.95)
    qs: tuple = (0.003, 0.03, 0.3)
    extra_state_pairs: tuple = ((0.9, 0.01), (0.95, 0.001), (0.98, 0.001), (0.98, 0.003))
    nodes: int = 64
    threads: int = 2
    workers: int = 3

    @property
    def state_pairs(self):
        """Preserve the original grid and add only targeted boundary neighbours."""
        return tuple(sorted(set(product(self.rhos, self.qs)) | set(self.extra_state_pairs)))

    def validate(self):
        """Reject invalid expanding windows and nonstationary state grids."""
        if not (6 < self.first_origin <= self.development_end):
            raise ValueError("Invalid expanding-window boundaries")
        if not self.powers or not all(1 < p < 2 for p in self.powers):
            raise ValueError("Tweedie powers must lie in (1, 2)")
        if not self.rhos or 0 not in self.rhos or not all(0 <= r < 1 for r in self.rhos):
            raise ValueError("rho grid must include 0 and remain below 1")
        if not self.qs or not all(q > 0 for q in self.qs):
            raise ValueError("q grid must be positive (log-spaced by default)")
        if self.nodes < 16 or not self.trees or min(self.trees) < 1:
            raise ValueError("Invalid quadrature/tree budget")
        if self.workers < 1 or any(not (0 <= r < 1 and q > 0) for r,q in self.state_pairs):
            raise ValueError("Invalid parallel budget or extra state candidates")


def write_json(path, value):
    """Write readable UTF-8 metadata with support for NumPy scalars."""
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
        default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")


class DataAudit:
    """Validate counts, fixed area, static fields, weeks and panel identifiers."""

    @staticmethod
    def load(path, study):
        """Use development history only; derive count/area without editing input."""
        data = pd.read_excel(path)
        required = {"Name", "Name_1", "日期区间", COUNT, AREA, *SOURCE_STATIC, *DYNAMIC, *WEATHER}
        if missing := required - set(data):
            raise KeyError(f"Missing declared source fields: {sorted(missing)}")
        if data[["Name", "Name_1"]].isna().any().any():
            raise ValueError("Missing district/street identifiers")
        data["street_id"] = data.Name_1.astype(str).str.strip() + "@" + data.Name.astype(str).str.strip()
        dates = pd.to_datetime(data["日期区间"].astype(str).str.extract(
            r"(\d{4}[-/]\d{1,2}[-/]\d{1,2})")[0], errors="raise")
        if dates.isna().any():
            raise ValueError("Unparseable week date")
        calendar = pd.Index(sorted(dates.unique()))
        data["week"] = dates.map({d: i + 1 for i, d in enumerate(calendar)})
        excluded = int((data.week > study.development_end).sum())
        data = data.loc[data.week <= study.development_end].copy()
        calendar = calendar[:study.development_end]
        if len(calendar) != study.development_end or not (pd.Series(calendar).diff().dropna() == pd.Timedelta(days=7)).all():
            raise ValueError("Require consecutive development weeks")
        n = data.street_id.nunique()
        if data.duplicated(["street_id", "week"]).any() or len(data) != n * study.development_end:
            raise ValueError("Require a complete street x development-week panel")
        for name in (COUNT, AREA, *SOURCE_STATIC, *DYNAMIC, *WEATHER):
            data[name] = pd.to_numeric(data[name], errors="raise")
            if np.isinf(data[name].to_numpy(float)).any():
                raise ValueError(f"Infinite values in {name}")
        count, area = data[COUNT].to_numpy(float), data[AREA].to_numpy(float)
        if not np.isfinite(count).all() or (count < 0).any() or not np.allclose(count, np.rint(count), rtol=0, atol=1e-8):
            raise ValueError("Count must be a finite nonnegative integer")
        if not np.isfinite(area).all() or (area <= 0).any():
            raise ValueError("Area must be finite and positive")
        data["汽车服务"] = data["汽车服务密度"] + data["充电站密度"]
        for name in (AREA,*SOURCE_STATIC):
            if data.groupby("street_id")[name].nunique(dropna=False).gt(1).any():
                raise ValueError(f"Declared static field varies within street: {name}")
        data[COUNT] = count.astype(int)
        data[RISK] = count / area
        mismatch = None
        if "Area_risk" in data:
            old = pd.to_numeric(data.Area_risk, errors="coerce").to_numpy(float)
            mismatch = int((~np.isclose(old, data[RISK], atol=1e-10, rtol=0)).sum())
        data["Area_risk"] = data[RISK]
        audit = {"streets": n, "weeks": len(calendar), "rows": len(data),
            "excluded_post_development_rows": excluded, "density_recomputed_mismatch_rows": mismatch,
            "zero_count_share": float((count == 0).mean()), "area_is_traffic_exposure": False,
            "time_semantics": "User-confirmed 2026-09-29: contemporaneous weather forecasts known before issue; traffic lag1; static known at start",
            "weather_provenance": "User-confirmed forecasts; no independent forecast-archive verification",
            "missing_predictors": data[list(STATIC + DYNAMIC + WEATHER)].isna().sum().to_dict()}
        return data.sort_values(["week", "street_id"]).reset_index(drop=True), audit

    @staticmethod
    def weights(path, streets):
        """Align district/street edges and normalize off-diagonal spatial weights."""
        edges = pd.read_csv(path, encoding="utf-8-sig")
        fields = {"district_a", "street_a", "district_b", "street_b", "shared_boundary_length_m"}
        if not fields.issubset(edges):
            raise ValueError("Incompatible adjacency schema")
        length = edges.shared_boundary_length_m.to_numpy(float)
        if not np.isfinite(length).all() or (length <= 0).any():
            raise ValueError("Invalid edge length")
        index = {s: i for i, s in enumerate(streets)}
        weights = np.zeros((len(streets), len(streets)))
        for edge in edges.itertuples(index=False):
            a, b = f"{edge.district_a}@{edge.street_a}", f"{edge.district_b}@{edge.street_b}"
            if a in index and b in index and a != b:
                weights[index[a], index[b]] += edge.shared_boundary_length_m
                weights[index[b], index[a]] += edge.shared_boundary_length_m
        if (weights.sum(axis=1) <= 0).any():
            raise ValueError("Some streets have no matched neighbors")
        weights /= weights.sum(axis=1, keepdims=True)
        assert np.allclose(weights.sum(axis=1), 1) and np.allclose(np.diag(weights), 0)
        return weights


class FeatureBuilder:
    """Construct formal A inputs; local history columns are diagnostic only."""

    def __init__(self, streets, weights):
        """Store spatial alignment and exclude direct local accident predictors."""
        self.streets, self.weights = streets, weights
        self.feature_sets = {"A": list(STATIC) + [f"{c}__lag1" for c in DYNAMIC] + list(WEATHER) + ["neighbor_risk_lag1"]}
        assert not {AREA,"longitude","latitude","公交线密度（千米/平方千米）","汽车服务密度","充电站密度"} & set(self.feature_sets["A"])

    def build(self, raw, include_future=True):
        """Append unlabeled next period, then shift before rolling; never backfill."""
        data = raw.copy()
        data["汽车服务"] = data["汽车服务密度"] + data["充电站密度"]
        if include_future:
            future = raw.loc[raw.week == raw.week.max()].copy()
            future["week"] = int(raw.week.max()) + 1
            future[[COUNT, RISK, "Area_risk", *DYNAMIC, *WEATHER]] = np.nan
            data = pd.concat([data, future], ignore_index=True)
        data = data.sort_values(["street_id", "week"])
        group = data.groupby("street_id", sort=False)
        for name in DYNAMIC:
            data[f"{name}__lag1"] = group[name].shift(1)
        data["local_risk_lag1"] = group[RISK].shift(1)
        data["local_risk_roll4"] = group[RISK].transform(lambda s: s.shift(1).rolling(4, min_periods=4).mean())
        matrix = data.pivot(index="week", columns="street_id", values=RISK).reindex(columns=self.streets)
        neighbors = pd.DataFrame(matrix.shift(1).to_numpy() @ self.weights.T,
                                 index=matrix.index, columns=self.streets)
        data = data.join(neighbors.stack().rename("neighbor_risk_lag1"), on=["week", "street_id"])
        return data.sort_values(["week", "street_id"]).reset_index(drop=True)

    def schema(self, raw):
        """Export source-field inclusion decisions and generated-feature availability."""
        rows = []
        for name in raw.columns:
            if name in STATIC:
                group, lag, used, notes = "static", 0, True, "Known at study start; numeric"
            elif name in DYNAMIC:
                group, lag, used, notes = "dynamic", 1, True, "Use previous completed period; numeric/binary"
            elif name in WEATHER:
                group, lag, used, notes = "known_weather_forecast", 0, True, "User confirms target-period forecast available before prediction"
            elif name in ("汽车服务密度","充电站密度"):
                group, lag, used, notes = "merge_source", 0, False, "Sum into 汽车服务; not separate tree inputs"
            elif name in ACCIDENT_DERIVED:
                group, lag, used, notes = "local_accident_derived", 1, False, "Formal A excludes direct local accident predictors"
            else:
                group, lag, used, notes = "excluded", None, False, "Identifier, target, or unclassified; never auto-select"
                if name == "老年人比例":
                    notes = "Population versus accident-participant definition unresolved; excluded"
                if name == AREA:
                    notes = "Density denominator and count offset only; excluded from tree"
                if name in ("longitude","latitude","公交线密度（千米/平方千米）"):
                    notes = "Excluded by study definition"
            rows.append(dict(feature=name, feature_group=group, lag=lag, used=used,
                model_feature=f"{name}__lag1" if name in DYNAMIC else name if used else "",
                available_at_prediction_time=group in ("static","known_weather_forecast","merge_source"), potential_leakage=group in ("dynamic","local_accident_derived"),
                notes=notes))
        for name in DYNAMIC:
            rows.append(dict(feature=f"{name}__lag1", feature_group="lagged_dynamic", lag=1, used=True,
                model_feature=f"{name}__lag1", available_at_prediction_time=True,
                potential_leakage=False, notes="Actual model input; previous completed period"))
        for name in ("local_risk_lag1", "local_risk_roll4", "neighbor_risk_lag1"):
            used = name == "neighbor_risk_lag1"
            rows.append(dict(feature=name, feature_group="derived_history", lag=1, used=used,
                model_feature=name if used else "", available_at_prediction_time=True, potential_leakage=False,
                notes="Completed periods only" if used else "Diagnostic only; excluded from structural tree"))
        return pd.DataFrame(rows)


class RollingSplitter:
    """Split on whole periods with the same four-period warmup for all models."""

    @staticmethod
    def split(panel, origin):
        """Return expanding history and exactly one next-period target."""
        train = panel.loc[(panel.week >= 5) & (panel.week < origin)]
        target = panel.loc[panel.week == origin]
        assert len(train) and len(target) and train.week.max() == origin - 1
        assert train[COUNT].notna().all()
        return train, target


class TweedieGBM:
    """Learn density with Tweedie loss and expose its raw log-link prediction."""

    def __init__(self, features, power, trees, threads=2, tree_params=None):
        """Use a small declared tree budget with deterministic fitting."""
        self.features = features
        params = {**BASE_TREE, **(tree_params or {})}
        if set(params)!=set(BASE_TREE):
            raise ValueError("Unrecognized tree hyperparameter")
        self.model = lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=power,
            n_estimators=trees, **params, n_jobs=threads, random_state=SEED,
            deterministic=True, force_col_wise=True, verbosity=-1)

    def fit(self, train):
        """Fit historical density; leave feature NaNs to LightGBM's native handling."""
        if train[RISK].sum() <= 0:
            raise ValueError("All-zero labels: no finite Tweedie log-link intercept")
        self.model.fit(train[self.features], train[RISK])
        return self

    def blocks(self, frame, streets):
        """Predict rows once and organize arrays in the same street order each week."""
        frame = frame.copy()
        frame["f"] = self.model.predict(frame[self.features], raw_score=True)
        blocks = []
        for week, part in frame.groupby("week", sort=True):
            part = part.set_index("street_id").loc[streets]
            blocks.append({"week": int(week), "street_id": np.asarray(streets),
                "count": part[COUNT].to_numpy(float), "area": part[AREA].to_numpy(float),
                "f": part.f.to_numpy(float)})
        return blocks


# 2. Poisson–lognormal 概率预测与 GH 矩匹配 -------------------------------

def safe_exp(value):
    """Fail on overflow/nonfinite inputs instead of silently changing the mean."""
    value = np.asarray(value)
    if not np.isfinite(value).all() or np.any(value > 700):
        raise FloatingPointError("Exponential exceeds supported finite range")
    return np.exp(value)


@lru_cache(maxsize=8)
def hermite_rule(nodes):
    """Return standard-normal quadrature nodes and normalized weights."""
    x, w = np.polynomial.hermite.hermgauss(nodes)
    return np.sqrt(2) * x, w / np.sqrt(np.pi)


def count_threshold(area, threshold):
    """Convert R >= threshold to the exact integer-count event."""
    return np.ceil(np.asarray(area) * threshold).astype(np.int64)


class LatentStateFilter:
    """Integrate Poisson likelihoods, then match Gaussian posterior moments."""

    def __init__(self, nodes=64):
        """Set numerical accuracy independently of predictive model selection."""
        self.nodes = nodes

    def observe(self, count, log_base_count, mean, variance):
        """Return log probability and posterior moments via adaptive GH.

        Mode/curvature locate nodes only. An importance correction retains the
        original prior; posterior moments are integrated, NOT Laplace estimates.
        This resolves narrow count posteriors that prior-centered nodes can miss.
        """
        count, b, m, v = map(lambda x: np.asarray(x, dtype=float), (count, log_base_count, mean, variance))
        if np.any(v < 0) or not all(np.isfinite(x).all() for x in (count, b, m, v)):
            raise ValueError("Invalid filtering inputs")
        if (count < 0).any() or not np.allclose(count, np.rint(count), atol=1e-8, rtol=0):
            raise ValueError("Poisson observations must be nonnegative integers")
        if np.all(v == 0):
            return poisson.logpmf(count, safe_exp(b + m)), m.copy(), v.copy()
        if np.any(v == 0):
            raise ValueError("Mixed degenerate/nondegenerate variances are unsupported")
        low = m - 1.
        for _ in range(80):
            bad = count - safe_exp(b + low) - (low - m) / v < 0
            if not bad.any():
                break
            low[bad] = m[bad] - 2 * (m[bad] - low[bad])
        else:
            raise ArithmeticError("Could not bracket posterior mode")
        high = np.maximum(m, np.log(np.maximum(count, 1)) - b) + 1.
        x = np.clip(m, low, high)
        for _ in range(80):
            rate = safe_exp(b + x)
            grad, curvature = count - rate - (x - m) / v, rate + 1 / v
            converged = np.abs(grad / curvature) < 1e-10
            if converged.all():
                break
            low, high = np.where(grad > 0, x, low), np.where(grad <= 0, x, high)
            newton = x + grad / curvature
            candidate = np.where((newton > low) & (newton < high), newton, (low + high) / 2)
            # Keep solved streets fixed while the remaining streets converge.
            x = np.where(converged, x, candidate)
        else:
            raise ArithmeticError("Posterior mode solver did not converge")
        scale = 1 / (safe_exp(b + x) + 1 / v)
        nodes, weights = hermite_rule(self.nodes)
        grid = x[:, None] + np.sqrt(scale[:, None]) * nodes
        eta = b[:, None] + grid
        log_likelihood = count[:, None] * eta - safe_exp(eta) - gammaln(count + 1)[:, None]
        log_prior = -.5 * (np.log(2 * np.pi * v)[:, None] + (grid - m[:, None])**2 / v[:, None])
        log_proposal = -.5 * (np.log(2 * np.pi * scale)[:, None] + nodes[None, :]**2)
        terms = np.log(weights)[None, :] + log_likelihood + log_prior - log_proposal
        score = logsumexp(terms, axis=1)
        w = np.exp(terms - score[:, None])
        posterior_m = (w * grid).sum(axis=1)
        posterior_v = (w * (grid - posterior_m[:, None])**2).sum(axis=1)
        if not np.isfinite(score).all() or not np.isfinite(posterior_v).all() or (posterior_v <= 0).any():
            raise ArithmeticError("Invalid integrated probability/posterior variance")
        return score, posterior_m, posterior_v

    def forecast(self, area, b, mean, variance, threshold):
        """Publish moments, probabilities and intervals without accepting a target y."""
        nodes, weights = hermite_rule(self.nodes)
        rate = safe_exp(np.log(area)[:, None] + b[:, None] + mean[:, None] + np.sqrt(variance[:, None]) * nodes)
        risk = safe_exp(b + mean + variance / 2)
        var_risk = risk / area + risk**2 * np.expm1(variance)
        if not np.isfinite(var_risk).all():
            raise FloatingPointError("Predictive variance overflow")
        cutoff = count_threshold(area, threshold)
        return {"risk_pred": risk, "plugin_prediction": safe_exp(b + mean),
            "risk_var": var_risk, "count_pred": area * risk,
            "zero_probability": (weights * np.exp(-rate)).sum(axis=1),
            "high_risk_probability": (weights * poisson.sf(cutoff[:, None]-1, rate)).sum(axis=1),
            "interval_low_count": mixture_quantile(rate, weights, .025),
            "interval_high_count": mixture_quantile(rate, weights, .975)}

    def filter_history(self, blocks, a, rho, q, save=False):
        """Initialize afresh; refilter all usable history relative to the current tree."""
        if not (0 <= rho < 1 and q >= 0):
            raise ValueError("Invalid AR(1) parameters")
        m = np.zeros(len(blocks[0]["area"]))
        v = np.full_like(m, q / (1 - rho*rho))
        score, trajectory = 0., []
        for block in blocks:
            prior_m, prior_v = rho*m, rho*rho*v + q
            logp, m, v = self.observe(block["count"], np.log(block["area"]) + block["f"] + a, prior_m, prior_v)
            score += logp.sum()
            if save:
                trajectory.append(pd.DataFrame({"street_id":block["street_id"], "history_week":block["week"],
                    "prior_m":prior_m, "prior_P":prior_v, "posterior_m":m, "posterior_P":v}))
        return float(score), (m,v), pd.concat(trajectory,ignore_index=True) if save else None


def mixture_quantile(rate, weights, probability):
    """Find the smallest integer with mixture CDF >= probability by bisection."""
    low = np.zeros(len(rate),dtype=np.int64)
    mean = rate @ weights
    if np.max(mean) > 1e12:
        raise ArithmeticError("Count mean too large for interval search")
    high = np.maximum(1,np.ceil(mean + 10*np.sqrt(mean+1)).astype(np.int64))
    for _ in range(40):
        bad = poisson.cdf(high[:,None],rate) @ weights < probability
        if not bad.any():
            break
        high[bad] *= 2
    else:
        raise ArithmeticError("Could not bracket mixture interval")
    while np.any(low < high):
        middle = (low+high)//2
        reached = poisson.cdf(middle[:,None],rate) @ weights >= probability
        high, low = np.where(reached,middle,high), np.where(reached,low,middle+1)
    return low


# 3. 每个预测起点：估参、重滤、发布 prior、事后更新 -----------------------

def static_intercept(blocks):
    """Compute the exact Poisson intercept for a fixed structural log density."""
    count = sum(b["count"].sum() for b in blocks)
    expected = sum((b["area"]*safe_exp(b["f"])).sum() for b in blocks)
    if count <= 0 or expected <= 0:
        raise ValueError("No finite intercept MLE with zero total training counts")
    return float(np.log(count/expected))


def calibrate_states(blocks, study, existing_grid=None):
    """Optimize a on each shared rho/q grid point; retain nested S0/S1/S2 fits."""
    filt, centre = LatentStateFilter(study.nodes), static_intercept(blocks)
    selected = {"S0":dict(a=centre,rho=0.,q=0.)}
    rows = [] if existing_grid is None else existing_grid.to_dict("records")
    known = {(float(r["rho"]),float(r["q"])) for r in rows}
    if not known.issubset(set(study.state_pairs)):
        raise ValueError("Cached state grid is not a subset of the requested grid")
    for rho,q in study.state_pairs:
        if (rho,q) in known:
            continue
        def loss(a):
            """Evaluate conditional training fit, never a target-period score."""
            return -filt.filter_history(blocks,a,rho,q)[0]
        fit = minimize_scalar(loss,bounds=(centre-3,centre+3),method="bounded",
                              options={"xatol":1e-3,"maxiter":60})
        if not fit.success or not np.isfinite(fit.fun):
            raise ArithmeticError("Calibration failed; partial grids are not silently accepted")
        rows.append(dict(a=float(fit.x),rho=rho,q=q,training_log_score=-float(fit.fun),
                         a_near_bound=abs(fit.x-centre)>2.95))
    grid = pd.DataFrame(rows)
    for kind,candidates in (("S1",grid.loc[grid.rho==0]),("S2",grid)):
        best = candidates.sort_values(["training_log_score","rho","q"],ascending=[False,True,True]).iloc[0]
        selected[kind] = best.to_dict()
    return selected,grid


class DynamicForecaster:
    """Fit A once per origin and share its tree across S0/S1/S2."""

    def __init__(self,panel,builder,study,output,threshold):
        """Retain data and export paths; do not carry states across model refits."""
        self.panel,self.builder,self.study = panel,builder,study
        self.output,self.threshold = Path(output),threshold

    def origin(self,origin,power,trees,calibration_cache=None,tree_params=None):
        """Forecast without target labels, then score/update when labels exist."""
        train,target = RollingSplitter.split(self.panel,origin)
        if target[COUNT].isna().all() and target[list(WEATHER)].isna().any().any():
            raise ValueError("Next-period prediction requires target-period weather forecasts; do not carry forward realized weather")
        predictions,parameters,grids,histories,explanations,convergence = [],[],[],[],[],[]
        filt = LatentStateFilter(self.study.nodes)
        for feature_set,features in self.builder.feature_sets.items():
            tree = TweedieGBM(features,power,trees,self.study.threads,tree_params).fit(train)
            history = tree.blocks(train,self.builder.streets)
            block = tree.blocks(target,self.builder.streets)[0]
            if calibration_cache is None:
                fits,grid = calibrate_states(history,self.study)
            else:
                cache = Path(calibration_cache)/f"origin_{origin}"
                metadata = json.loads(cache.with_suffix(".json").read_text(encoding="utf-8"))
                assert metadata["power"] == power and metadata["trees"] == trees
                assert metadata["origin"] == origin
                assert metadata.get("tree_params",BASE_TREE) == {**BASE_TREE,**(tree_params or {})}
                # Exact reuse from this run: same deterministic tree and historical inputs.
                assert metadata["baseline_sha256"] == baseline_hash(history)
                fits = metadata["fits"]
                grid = pd.read_csv(cache.with_suffix(".csv"))
            grids.append(grid.assign(origin=origin,feature_set=feature_set))
            model_dir = self.output/"models"
            model_dir.mkdir(exist_ok=True)
            model_path = model_dir/f"origin_{origin}_{feature_set}.txt"
            # Python handles Windows Unicode paths; LightGBM's native writer may not.
            model_path.write_text(tree.model.booster_.model_to_string(),encoding="utf-8")
            aligned = target.set_index("street_id").loc[self.builder.streets]
            contributions = tree.model.predict(aligned[features],pred_contrib=True)
            assert np.allclose(contributions.sum(axis=1),block["f"],atol=1e-7)
            explain = pd.DataFrame(contributions,columns=features+["tree_expected_log_density"])
            explanations.append(explain.assign(street_id=self.builder.streets,origin=origin,feature_set=feature_set))
            for kind,fit in fits.items():
                a,rho,q = (float(fit[k]) for k in ("a","rho","q"))
                score,(m,v),trajectory = filt.filter_history(history,a,rho,q,save=True)
                prior_m,prior_v = rho*m,rho*rho*v+q
                b = block["f"]+a
                # 先产生所有预测；forecast 接口根本不接收本期事故。
                prior = filt.forecast(block["area"],b,prior_m,prior_v,self.threshold)
                row = pd.DataFrame(prior).assign(street_id=block["street_id"],week=origin,
                    model_name=f"{feature_set}-{kind}",area=block["area"],
                    count_true=block["count"],risk_true=block["count"]/block["area"],
                    base_prediction=safe_exp(block["f"]),calibrated_base_risk=safe_exp(b),
                    prior_m=prior_m,prior_P=prior_v,high_risk_threshold=self.threshold)
                if np.isfinite(block["count"]).all():
                    logp,post_m,post_v = filt.observe(block["count"],np.log(block["area"])+b,prior_m,prior_v)
                    row["log_score"],row["posterior_m"],row["posterior_P"] = logp,post_m,post_v
                else:
                    if not np.isnan(block["count"]).all():
                        raise ValueError("Partial target observations are unsupported")
                    row[["log_score","posterior_m","posterior_P"]] = np.nan
                row["standardized_innovation"] = (row.count_true-row.count_pred)/(row.area*np.sqrt(row.risk_var))
                row["tweedie_working_power"] = power
                for quantile in (.75,.90,.95):
                    row[f"training_Q{int(quantile*100)}"] = float(train[RISK].quantile(quantile))
                predictions.append(row)
                eligible_q = grid.loc[grid.rho==0,"q"] if kind=="S1" else grid.q
                parameters.append(dict(origin=origin,model_name=f"{feature_set}-{kind}",a=a,rho=rho,q=q,
                    training_log_score=score,training_start=int(train.week.min()),training_end=origin-1,
                    rho_at_upper=kind=="S2" and rho==max(r for r,_ in self.study.state_pairs),
                    q_at_boundary=q>0 and q in (eligible_q.min(),eligible_q.max()),
                    a_near_bound=fit.get("a_near_bound",False),tree_file=model_path.name))
                histories.append(trajectory.assign(origin=origin,model_name=f"{feature_set}-{kind}"))
                if kind!="S0":
                    for nodes in (32,96):
                        other = LatentStateFilter(nodes)
                        oscore,(om,ov),_ = other.filter_history(history,a,rho,q)
                        prob = other.forecast(block["area"],b,rho*om,rho*rho*ov+q,self.threshold)
                        convergence.append(dict(origin=origin,model_name=f"{feature_set}-{kind}",nodes=nodes,
                            mean_training_log_score_change=(oscore-score)/(len(history)*len(m)),
                            max_terminal_mean_change=float(np.max(abs(om-m))),
                            max_terminal_variance_change=float(np.max(abs(ov-v))),
                            max_zero_probability_change=float(np.max(abs(prob["zero_probability"]-prior["zero_probability"]))),
                            max_high_risk_probability_change=float(np.max(abs(prob["high_risk_probability"]-prior["high_risk_probability"])))))
        return {"predictions":pd.concat(predictions,ignore_index=True),"parameters":pd.DataFrame(parameters),
            "calibration_grid":pd.concat(grids,ignore_index=True),"refilter_states":pd.concat(histories,ignore_index=True),
            "tree_contributions_log_scale":pd.concat(explanations,ignore_index=True),"gh_convergence":pd.DataFrame(convergence)}


# 4. 只评价 prior：整体、区域历史增益与剩余依赖 ---------------------------

class Evaluator:
    """Evaluate prior predictions; posterior fields never enter any performance score."""

    @staticmethod
    def weekly(predictions):
        """Score count probabilities, density errors, intervals and high-risk ranks."""
        rows = []
        for (name,week),part in predictions.groupby(["model_name","week"]):
            if part.count_true.isna().any():
                continue
            y,pred = part.risk_true.to_numpy(),part.risk_pred.to_numpy()
            event = part.count_true.to_numpy()>=count_threshold(part.area.to_numpy(),part.high_risk_threshold.to_numpy())
            top_n = int(np.ceil(.1*len(part)))
            probability = part.high_risk_probability.to_numpy()
            top = np.argsort(-probability,kind="stable")[:top_n]
            result = dict(model_name=name,week=week,mean_log_score=part.log_score.mean(),
                MAE_density=float(np.mean(abs(y-pred))),RMSE_density=float(np.sqrt(np.mean((y-pred)**2))),
                R2_density=r2_score(y,pred),zero_brier=float(np.mean((part.count_true.eq(0)-part.zero_probability)**2)),
                tweedie_mean_deviance=mean_tweedie_deviance(y,pred,power=float(part.tweedie_working_power.iloc[0])),
                zero_MAE=float(np.mean(pred[part.count_true.to_numpy()==0])) if part.count_true.eq(0).any() else np.nan,
                high_risk_brier=float(np.mean((event-probability)**2)),
                AP_high_risk=average_precision_score(event,probability) if event.any() else np.nan,
                actual_positive_count=int(event.sum()),selected_count=top_n,
                true_positive_count=int(event[top].sum()),false_positive_count=int(top_n-event[top].sum()),
                false_negative_count=int(event.sum()-event[top].sum()),
                Precision_Top10=float(event[top].mean()),Recall_Top10=float(event[top].sum()/event.sum()) if event.any() else np.nan,
                interval_coverage=float(((part.count_true>=part.interval_low_count)&(part.count_true<=part.interval_high_count)).mean()),
                interval_width_density=float(((part.interval_high_count-part.interval_low_count)/part.area).mean()))
            for column,label in (("risk_pred","mean"),("plugin_prediction","plugin")):
                ranked = np.argsort(-part[column].to_numpy(),kind="stable")[:top_n]
                result[f"Precision_Top10_{label}"] = float(event[ranked].mean())
            mean_top = set(np.argsort(-pred,kind="stable")[:top_n])
            plugin_top = set(np.argsort(-part.plugin_prediction.to_numpy(),kind="stable")[:top_n])
            result["mean_plugin_top_overlap"] = len(mean_top & plugin_top)/top_n
            for quantile in (75,90,95):
                mask = y >= part[f"training_Q{quantile}"].to_numpy()
                result[f"MAE_above_training_Q{quantile}"] = float(np.mean(abs(y[mask]-pred[mask]))) if mask.any() else np.nan
            rows.append(result)
        return pd.DataFrame(rows)

    @staticmethod
    def regional(predictions):
        """Report paired continuous gains; do not assign unvalidated regional classes."""
        scored = predictions.loc[predictions.count_true.notna()].copy()
        scored["absolute_error"] = abs(scored.risk_true-scored.risk_pred)
        keys = ["street_id","week"]
        scores = scored.pivot(index=keys,columns="model_name",values="log_score")
        errors = scored.pivot(index=keys,columns="model_name",values="absolute_error")
        comparisons = {"state_A":("A-S2","A-S1"),"dispersion_A":("A-S1","A-S0"),
                       "total_A":("A-S2","A-S0")}
        deltas = pd.DataFrame(index=scores.index)
        for label,(with_info,without) in comparisons.items():
            deltas[f"G_{label}"] = scores[with_info]-scores[without]
            deltas[f"MAE_gain_{label}"] = errors[without]-errors[with_info]
        if deltas.isna().any().any():
            raise ValueError("Regional comparisons require matched model rows")
        region = deltas.groupby(level="street_id").mean()
        region["periods"] = deltas.groupby(level="street_id").size()
        region["mean_observed_count"] = scored.loc[scored.model_name=="A-S0"].groupby("street_id").count_true.mean()
        for name in ("G_state_A","G_dispersion_A","G_total_A"):
            region[f"{name}_win_share"] = deltas[name].gt(0).groupby(level="street_id").mean()
            region[f"{name}_time_sd"] = deltas[name].groupby(level="street_id").std()
        region["evidence_status"] = "Exploratory gain; no certified regional dependence class"
        return region.reset_index(),deltas.reset_index()

    @staticmethod
    def diagnostics(predictions,weights,streets):
        """Compute within-street centered lag correlations and weekly residual Moran I."""
        acf_rows,moran_rows = [],[]
        for name,part in predictions.groupby("model_name"):
            if part.count_true.isna().any():
                continue
            matrix = part.pivot(index="week",columns="street_id",values="standardized_innovation").reindex(columns=streets)
            centered = matrix-matrix.mean(axis=0)
            for lag in (1,2,3):
                x,y = centered.iloc[:-lag].to_numpy().ravel(),centered.iloc[lag:].to_numpy().ravel()
                value = float(np.corrcoef(x,y)[0,1]) if len(x)>1 and np.std(x)>0 and np.std(y)>0 else np.nan
                acf_rows.append(dict(model_name=name,lag=lag,residual_correlation=value,pairs=len(x)))
            for week,row in matrix.iterrows():
                z = row.to_numpy()-row.mean()
                value = float(len(z)/weights.sum()*(z@weights@z)/(z@z)) if z@z>0 else np.nan
                moran_rows.append(dict(model_name=name,week=week,residual_moran_I=value))
        return pd.DataFrame(acf_rows),pd.DataFrame(moran_rows)


# 5. A-S2公共树选择 → A组三模型滚动比较 → 可选的下一期预测 --------------

def baseline_hash(blocks):
    """Verify that cached calibration uses exactly the same history and tree output."""
    digest = hashlib.sha256()
    for block in blocks:
        for key in ("area","count","f"):
            digest.update(np.asarray(block[key],dtype=np.float64).tobytes())
    return digest.hexdigest()


def candidate_directory(output,power,trees):
    """Return the independent checkpoint directory for one tree candidate."""
    return Path(output)/"selection_cache"/f"p{power:g}_trees{trees}"


def score_tree_candidate(panel,builder,study,output,power,trees,tree_params=None,directory=None,reuse_grid_from=None):
    """Score full A-S2 forecasts; all state calibration uses origin history only."""
    rows,filt = [],LatentStateFilter(study.nodes)
    directory = Path(directory) if directory is not None else candidate_directory(output,power,trees)
    directory.mkdir(parents=True,exist_ok=True)
    saved = pd.read_csv(directory/"scores.csv") if (directory/"scores.csv").exists() else pd.DataFrame()
    for origin in range(study.first_origin,study.development_end+1):
        if not saved.empty and origin in saved.origin.values:
            meta = json.loads((directory/f"origin_{origin}.json").read_text(encoding="utf-8"))
            assert meta["power"]==power and meta["trees"]==trees
            assert meta.get("tree_params",BASE_TREE)=={**BASE_TREE,**(tree_params or {})}
            grid = pd.read_csv(directory/f"origin_{origin}.csv")
            assert set(zip(grid.loc[grid.q>0,"rho"],grid.loc[grid.q>0,"q"]))==set(study.state_pairs)
            rows.append(saved.loc[saved.origin==origin].iloc[0].to_dict())
            continue
        train,target = RollingSplitter.split(panel,origin)
        tree = TweedieGBM(builder.feature_sets["A"],power,trees,study.threads,tree_params).fit(train)
        history = tree.blocks(train,builder.streets)
        prior_grid = None
        if reuse_grid_from is not None:
            source = Path(reuse_grid_from)/f"origin_{origin}"
            meta = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
            assert meta["baseline_sha256"] == baseline_hash(history)
            assert meta.get("tree_params",BASE_TREE)=={**BASE_TREE,**(tree_params or {})}
            prior_grid = pd.read_csv(source.with_suffix(".csv"))
        fits,grid = calibrate_states(history,study,prior_grid)
        a,rho,q = (float(fits["S2"][k]) for k in ("a","rho","q"))
        _,(m,v),_ = filt.filter_history(history,a,rho,q)
        block = tree.blocks(target,builder.streets)[0]
        score = filt.observe(block["count"],np.log(block["area"])+block["f"]+a,
                             rho*m,rho*rho*v+q)[0].mean()
        rows.append(dict(power=power,trees=trees,origin=origin,mean_log_score=float(score),
                         selection_model="A-S2",a=a,rho=rho,q=q))
        grid.to_csv(directory/f"origin_{origin}.csv",index=False,encoding="utf-8-sig")
        write_json(directory/f"origin_{origin}.json",dict(power=power,trees=trees,origin=origin,
                    fits=fits,baseline_sha256=baseline_hash(history),tree_params={**BASE_TREE,**(tree_params or {})}))
        pd.DataFrame(rows).to_csv(directory/"scores.csv",index=False,encoding="utf-8-sig")
        if origin==study.first_origin or origin%4==0 or origin==study.development_end:
            print(f"{directory.name}: p={power:.5f}, trees={trees}, completed origin {origin}",flush=True)
    return rows


def select_tree(panel,builder,study,output):
    """Select a shared tree by A-S2 mean rolling log score, within a fixed grid."""
    rows = []
    candidates = list(product(study.powers,study.trees))
    if study.workers==1:
        for power,trees in candidates:
            rows.extend(score_tree_candidate(panel,builder,study,output,power,trees))
    else:
        with ProcessPoolExecutor(max_workers=study.workers) as pool:
            jobs = [pool.submit(score_tree_candidate,panel,builder,study,output,p,t) for p,t in candidates]
            for job in as_completed(jobs):
                rows.extend(job.result())
                pd.DataFrame(rows).to_csv(output/"candidate_scores.csv",index=False,encoding="utf-8-sig")
    scores = pd.DataFrame(rows).sort_values(["power","trees","origin"])
    scores.to_csv(output/"candidate_scores.csv",index=False,encoding="utf-8-sig")
    means = scores.groupby(["power","trees"],as_index=False).mean(numeric_only=True)
    means.to_csv(output/"candidate_mean_scores.csv",index=False,encoding="utf-8-sig")
    best = means.sort_values(["mean_log_score","trees","power"],ascending=[False,True,True]).iloc[0]
    return float(best.power),int(best.trees)


def export_result(output,result,prefix):
    """Save completed origins independently to preserve progress if interrupted."""
    for name,frame in result.items():
        if len(frame):
            frame.to_csv(output/f"{prefix}_{name}.csv",index=False,encoding="utf-8-sig")


def audit_summary(output,summary,parameters,smoke,numerical_review):
    """Record unsupported conclusions and parameter boundaries alongside model scores."""
    score = summary.set_index("model_name").mean_log_score
    differences = {"无记忆波动 A-S1−A-S0":score["A-S1"]-score["A-S0"],
                   "状态记忆 A-S2−A-S1":score["A-S2"]-score["A-S1"],
                   "完整动态 A-S2−A-S0":score["A-S2"]-score["A-S0"]}
    lines = ["# 本轮实现与方法审计", "", "状态：" + ("单起点代码验证，不能作为模型优劣结论。" if smoke else
        "开发期滚动比较；公共树配置由同一开发期选出，有选择乐观性。"), "",
        "Tweedie只作为密度树工作损失；Poisson为计数似然。每个起点重训树、重估共享a/rho/q并重滤。",
        "历史重滤似然是两阶段条件训练目标，不是历史样本外成绩；参数不解释为真实因果风险因素。",
        "同期指标仅由prior计算；新事故只进入评分和事后状态更新。", "",
        "## 配对平均对数评分差（正值表示前者更好）", ""]
    lines.extend(f"- {name}：{value:.6f}" for name,value in differences.items())
    lines.extend(["", "## 必须保留的限制", "",
        f"- rho触及上界：{int(parameters.rho_at_upper.sum())}条；q触及网格边界：{int(parameters.q_at_boundary.sum())}条。",
        "- 网格只有有限候选；每期估计允许变化，不代表已识别真实时变rho。",
        "- 正式候选仅A-S0/S1/S2；公共树按A-S2滚动评分选择。S2保留rho=0退化情形。",
        "- 区域表是探索性连续增益；短序列不据此确定区域固有记忆长度。",
        "- Tweedie deviance是共同均值评分，不是Poisson–lognormal混合的负对数似然。",
        "- 树贡献解释的是log结构密度；不能将其当作全部动态预测的因果解释。",
        "- 数值积分需复核："+str(numerical_review),
        "- 第49期及后续新期的真实结果未在本程序中评分。", "",
        "结论：本轮提供开发期预测及机制比较，具体增益以配对评分与高风险命中结果为准。"])
    (output/"Methodological_Audit_Summary.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    """Run a versioned study; smoke mode never claims selection or final performance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path(__file__).with_name("Beijing_area_risk_corrected.xlsx"))
    parser.add_argument("--edges",type=Path,default=Path(__file__).with_name("street_adjacency_edges.csv"))
    parser.add_argument("--output",type=Path)
    parser.add_argument("--smoke",action="store_true",help="First tree configuration, one origin, no future claim")
    parser.add_argument("--forecast-next",action="store_true",help="Also refit and forecast the unlabeled period after development")
    parser.add_argument("--first-origin",type=int,default=25)
    parser.add_argument("--development-end",type=int,default=48)
    parser.add_argument("--powers",type=float,nargs="+",default=Study.powers)
    parser.add_argument("--trees",type=int,nargs="+",default=Study.trees)
    parser.add_argument("--rhos",type=float,nargs="+",default=Study.rhos)
    parser.add_argument("--qs",type=float,nargs="+",default=Study.qs)
    parser.add_argument("--workers",type=int,default=Study.workers)
    parser.add_argument("--no-state-extra",action="store_true",help="Use only the specified rectangular state grid")
    parser.add_argument("--search",choices=("tpe","grid"),default="tpe")
    parser.add_argument("--trials",type=int,default=24,help="Total TPE trials, including six re-evaluated starting configurations")
    parser.add_argument("--resume",action="store_true",help="Resume the same search from verified origin checkpoints")
    args = parser.parse_args()
    study = Study(first_origin=args.first_origin,development_end=args.development_end,
                  powers=tuple(args.powers),trees=tuple(args.trees),rhos=tuple(args.rhos),qs=tuple(args.qs),
                  workers=args.workers,extra_state_pairs=() if args.no_state_extra else Study.extra_state_pairs)
    study.validate()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or Path(__file__).with_name("tgb_rolling_runs")/(stamp+("_smoke" if args.smoke else "_full"))
    previous_config = None
    if args.resume:
        if not args.output or (output/"completion.json").exists():
            raise ValueError("Resume requires an explicit incomplete output directory")
        previous_config = json.loads((output/"run_config.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True,exist_ok=args.resume)
    source = output/"source"
    source.mkdir(exist_ok=args.resume)
    for filename in (Path(__file__).name,"test_dynamic_tweedie_state_space.py","TGB_SSM_CODE_GUIDE.md",
                     "下一轮A组实验设计与参数优化.md","requirements_tgb_ssm.txt","tgb_parameter_search.py",
                     "TPE寻优与特征修订_20260929.md"):
        path = Path(__file__).with_name(filename)
        if path.exists():
            shutil.copy2(path,source/filename)
    raw,audit = DataAudit.load(args.data,study)
    streets = sorted(raw.street_id.unique())
    weights = DataAudit.weights(args.edges,streets)
    builder = FeatureBuilder(streets,weights)
    panel = builder.build(raw)
    if args.forecast_next and panel.loc[panel.week==study.development_end+1,list(WEATHER)].isna().any().any():
        raise ValueError("Supply next-period weather forecasts before requesting --forecast-next; this workbook provides development periods only")
    builder.schema(raw).to_csv(output/"feature_schema.csv",index=False,encoding="utf-8-sig")
    threshold = float(raw.loc[raw.week<study.first_origin,RISK].quantile(.9))
    if threshold<=0:
        raise ValueError("Q90 is zero; predefine a meaningful high-risk threshold")
    config = {"study":asdict(study),"search":args.search,"trials":args.trials,"feature_version":"19_inputs_current_weather_20260929",
        "mode":"smoke" if args.smoke else "development_and_prospective" if args.forecast_next else "development_only",
        "started_utc":stamp,"seed":SEED,"data":str(args.data.resolve()),"data_sha256":hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "edges":str(args.edges.resolve()),
        "edges_sha256":hashlib.sha256(args.edges.read_bytes()).hexdigest(),
        "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "search_code_sha256":hashlib.sha256(Path(__file__).with_name("tgb_parameter_search.py").read_bytes()).hexdigest(),
        "high_risk_threshold":threshold,"threshold_rule":"Initial training Q90 fixed through prospective origin",
        "versions":dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                        scipy=scipy.__version__,lightgbm=lgb.__version__),"features":builder.feature_sets,
        "score_status":"Development selection scores are not an independent final test",
        "estimation":"Two-stage plug-in conditional training likelihood; adaptive GH moment matching"}
    if previous_config is not None:
        for key in ("study","search","trials","feature_version","seed","data_sha256","edges_sha256","features","high_risk_threshold"):
            assert json.loads(json.dumps(config[key]))==previous_config[key], f"Resume configuration mismatch: {key}"
        config["started_utc"] = previous_config["started_utc"]
        config["resumed_utc"] = stamp
        config["resume_note"] = "Preserve converged mode components; reuse completed origin checkpoints; deterministic TPE replay"
    write_json(output/"run_config.json",config)
    write_json(output/"data_audit.json",audit)
    tree_params = dict(BASE_TREE)
    cache = None
    selection = {}
    if args.smoke:
        power,trees,origins = study.powers[0],study.trees[0],[study.first_origin]
    elif args.search=="tpe":
        from tgb_parameter_search import run_search
        selection,study = run_search(panel,builder,study,output,args.trials)
        power,trees,tree_params = (selection[k] for k in ("power","trees","tree_params"))
        cache = Path(selection["cache_dir"])
        origins = range(study.first_origin,study.development_end+1)
        write_json(output/"selected_state_study.json",asdict(study))
    else:
        power,trees = select_tree(panel,builder,study,output)
        cache = candidate_directory(output,power,trees)
        origins = range(study.first_origin,study.development_end+1)
    write_json(output/"selected_tree.json",{"power":power,"trees":trees,"selected":not args.smoke,
        "tree_params":tree_params,"search":args.search,"state_stage":selection.get("stage","coarse"),
        "trial_id":selection.get("trial_id"),
        "selection_model":"A-S2","criterion":"Mean one-step Poisson-lognormal log score over development origins"})
    forecaster = DynamicForecaster(panel,builder,study,output,threshold)
    results = []
    for origin in origins:
        print(f"Origin {origin}: train 5:{origin-1}, refit A, refilter S0/S1/S2",flush=True)
        result = forecaster.origin(origin,power,trees,calibration_cache=cache,tree_params=tree_params)
        export_result(output,result,f"origin_{origin}")
        results.append(result)
    all_results = {key:pd.concat([r[key] for r in results],ignore_index=True) for key in results[0]}
    export_result(output,all_results,"development")
    predictions = all_results["predictions"]
    last_week = int(predictions.week.max())
    predictions.loc[predictions.week==last_week].to_csv(output/f"week_{last_week}_predictions.csv",index=False,encoding="utf-8-sig")
    weekly = Evaluator.weekly(predictions)
    region,differences = Evaluator.regional(predictions)
    acf,moran = Evaluator.diagnostics(predictions,weights,streets)
    summary = weekly.groupby("model_name",as_index=False).mean(numeric_only=True).drop(columns="week")
    for name,frame in (("weekly_metrics",weekly),("mean_weekly_metrics",summary),
                      ("region_history_dependence",region),("region_paired_differences",differences),
                      ("innovation_acf",acf),("residual_moran",moran)):
        frame.to_csv(output/f"{name}.csv",index=False,encoding="utf-8-sig")
    convergence = all_results["gh_convergence"]
    if not args.smoke and args.forecast_next:
        origin = study.development_end+1
        print(f"Prospective origin {origin}: no observed target is loaded",flush=True)
        future = forecaster.origin(origin,power,trees,tree_params=tree_params)
        export_result(output,future,f"prospective_{origin}")
        convergence = pd.concat([convergence,future["gh_convergence"]],ignore_index=True)
        assert future["predictions"][["count_true","log_score","posterior_m"]].isna().all().all()
    large = convergence.query("nodes == 96")
    numerical_review = bool((large.max_high_risk_probability_change>.001).any()
        or (large.max_zero_probability_change>.001).any() or (large.max_terminal_variance_change>.001).any()
        or (large.max_terminal_mean_change>.001).any() or (large.mean_training_log_score_change.abs()>.001).any())
    audit_summary(output,summary,all_results["parameters"],args.smoke,numerical_review)
    write_json(output/"completion.json",{"complete":True,"smoke":args.smoke,"development_origins":list(origins),
        "forecast_next":bool(args.forecast_next and not args.smoke),
        "numerical_review_required":numerical_review,
        "interpretation":"Smoke validates code only" if args.smoke else "Development comparison; prospective labels unavailable",
        "regional_groups":"Not assigned: continuous exploratory gains only",
        "parameter_boundary_rows":int((all_results["parameters"].rho_at_upper|all_results["parameters"].q_at_boundary).sum())})
    print(summary.to_string(index=False),flush=True)
    if numerical_review:
        print("GH convergence exceeds tolerance: inspect gh_convergence before scientific interpretation.",flush=True)
    print(f"Saved: {output.resolve()}",flush=True)


if __name__=="__main__":
    main()
