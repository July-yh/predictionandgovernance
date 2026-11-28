"""Meaningful numerical, temporal-boundary and paired-evaluation checks.

Run: python -m unittest -v test_dynamic_tweedie_state_space
"""

import tempfile
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import poisson

import dynamic_tweedie_state_space as model


def synthetic_panel():
    """Make a small complete panel with explicitly typed static/dynamic fields."""
    rows = []
    for week in range(1, 11):
        for i in range(3):
            row = dict(street_id=f"s{i}", week=week, accident_count=(week+i)%5)
            row.update({c:float(i+1) for c in (model.AREA,*model.SOURCE_STATIC)})
            row.update({c:float(week+i) for c in model.DYNAMIC})
            row.update({c:float(week+i) for c in model.WEATHER})
            row[model.RISK] = row[model.COUNT]/row[model.AREA]
            row["Area_risk"] = row[model.RISK]
            rows.append(row)
    return pd.DataFrame(rows)


class ProbabilityTests(unittest.TestCase):
    """Verify probability identities and independent numerical integration."""

    def test_batch_convergence_keeps_solved_components_fixed(self):
        """Regression: a real six-street subset previously cycled for 80 iterations."""
        count = np.array([3.,5.,2.,2.,2.,8.])
        b = np.array([1.1429741074728197,1.902200463134831,-1.1758925602429215,
                      1.0899065437419386,.9607854664245633,2.087982450546033])
        mean = np.zeros(6)
        variance = np.full(6,3.0769230769230758)
        filt = model.LatentStateFilter()
        batch = filt.observe(count,b,mean,variance)
        individual = [filt.observe(*[a[j:j+1] for a in (count,b,mean,variance)]) for j in range(6)]
        for k in range(3):
            np.testing.assert_allclose(batch[k],[value[k][0] for value in individual],atol=1e-12)

    def test_exact_poisson_limit(self):
        """The deterministic S0 path must exactly recover Poisson probabilities."""
        filt = model.LatentStateFilter()
        area,b,m,v = np.array([2.]),np.array([-.5]),np.array([0.]),np.array([0.])
        prior = filt.forecast(area,b,m,v,1.)
        score,post_m,post_v = filt.observe(np.array([5]),np.log(area)+b,m,v)
        rate = area*np.exp(b)
        np.testing.assert_allclose(score,poisson.logpmf(5,rate))
        np.testing.assert_allclose(prior["zero_probability"],np.exp(-rate))
        np.testing.assert_allclose(prior["interval_high_count"],poisson.ppf(.975,rate))
        np.testing.assert_array_equal(post_m,m)
        np.testing.assert_array_equal(post_v,v)

    def test_gh_against_independent_integration(self):
        """Cover zero, high counts and very small/large state variances."""
        cases = [(0,-1.,0.,.2),(5,.3,.2,.1),(200,2.,0.,3.),
                 (0,2.,0.,3.),(2,.2,.1,1e-6),(1,-4.,-1.,5.)]
        for count,b,m,v in cases:
            with self.subTest(count=count, variance=v):
                def log_kernel(x):
                    """Evaluate the full normalized likelihood times Gaussian prior."""
                    return count*(b+x)-np.exp(b+x)-gammaln(count+1)-.5*((x-m)**2/v+np.log(2*np.pi*v))
                optimum = minimize_scalar(lambda x:-log_kernel(x),bounds=(-30,30),method="bounded").x
                scale = np.sqrt(1/(np.exp(b+optimum)+1/v))
                height = log_kernel(optimum)
                def integrand(z,order):
                    """Integrate in a centered/scaled coordinate to resolve narrow peaks."""
                    x = optimum+scale*z
                    return np.exp(log_kernel(x)-height)*z**order
                moments = [quad(integrand,-40,40,args=(k,),epsabs=1e-10,epsrel=1e-10)[0] for k in (0,1,2)]
                expected_m = optimum+scale*moments[1]/moments[0]
                expected_v = scale**2*(moments[2]/moments[0]-(moments[1]/moments[0])**2)
                expected_score = height+np.log(scale*moments[0])
                for nodes in (32,64,96):
                    score,pm,pv = model.LatentStateFilter(nodes).observe(
                        np.array([count]),np.array([b]),np.array([m]),np.array([v]))
                    np.testing.assert_allclose([score[0],pm[0],pv[0]],
                        [expected_score,expected_m,expected_v],atol=2e-5,rtol=2e-5)

    def test_prior_independence_and_update_direction(self):
        """Target changes update the posterior but cannot change published predictions."""
        filt = model.LatentStateFilter()
        area,b,m,v = np.array([2.]),np.array([-.5]),np.array([.2]),np.array([.1])
        before = filt.forecast(area,b,m,v,1.)
        _,small,_ = filt.observe(np.array([0]),np.log(area)+b,m,v)
        _,large,_ = filt.observe(np.array([9]),np.log(area)+b,m,v)
        after = filt.forecast(area,b,m,v,1.)
        for name in before:
            np.testing.assert_array_equal(before[name],after[name])
        self.assertGreater(large[0],small[0])
        np.testing.assert_allclose(before["risk_pred"],np.exp(b+m+v/2))

    def test_no_memory_and_state_propagation(self):
        """rho=0 removes historical carry; positive rho preserves changed history."""
        blocks = [dict(week=k,street_id=np.array(["a"]),area=np.array([1.]),
                       f=np.array([0.]),count=np.array([float(c)])) for k,c in enumerate([1,2,1],1)]
        changed = [{**b,"count":b["count"].copy()} for b in blocks]
        changed[0]["count"][:] = 20
        filt = model.LatentStateFilter()
        for rho in (0.,.8):
            _,(m,v),states = filt.filter_history(blocks,0.,rho,.1,save=True)
            _,(other,_),_ = filt.filter_history(changed,0.,rho,.1)
            np.testing.assert_allclose(states.prior_m.iloc[1:].to_numpy(),rho*states.posterior_m.iloc[:-1].to_numpy())
            if rho==0:
                np.testing.assert_allclose(m,other)
            else:
                self.assertGreater(abs(m[0]-other[0]),1e-3)


class TemporalTests(unittest.TestCase):
    """Verify shift semantics, future labels and complete-pipeline leakage boundaries."""

    def setUp(self):
        """Initialize deterministic synthetic panel and non-self spatial weights."""
        self.raw = synthetic_panel()
        self.builder = model.FeatureBuilder(["s0","s1","s2"],(np.ones((3,3))-np.eye(3))/2)

    def test_future_mutation_does_not_change_current_features(self):
        """Changing target/future events and traffic cannot alter any earlier input."""
        original = self.builder.build(self.raw)
        changed = self.raw.copy()
        cols = [model.COUNT,model.RISK,"Area_risk",*model.DYNAMIC]
        changed.loc[changed.week>=8,cols] += 100
        mutated = self.builder.build(changed)
        features = self.builder.feature_sets["A"]
        self.assertEqual(set(self.builder.feature_sets),{"A"})
        pd.testing.assert_frame_equal(original.loc[original.week<=8,features],mutated.loc[mutated.week<=8,features])
        row = original.query("week==5 and street_id=='s0'").iloc[0]
        self.assertEqual(row.local_risk_roll4,self.raw.query("week<=4 and street_id=='s0'")[model.RISK].mean())
        self.assertFalse(set(model.ACCIDENT_DERIVED)&set(self.builder.feature_sets["A"]))

    def test_unobserved_next_period(self):
        """The synthesized next period takes week-10 dynamics, never week-11 labels."""
        panel = self.builder.build(self.raw)
        future = panel.query("week==11").set_index("street_id")
        self.assertTrue(future[model.COUNT].isna().all())
        np.testing.assert_allclose(future["拥堵指数__lag1"],self.raw.query("week==10")["拥堵指数"])
        train,target = model.RollingSplitter.split(panel,11)
        self.assertEqual(train.week.min(),5)
        self.assertEqual(train.week.max(),10)
        self.assertEqual(len(target),3)

    def test_feature_contract_and_current_weather(self):
        """Use known target weather, sum car services, and exclude the four dropped inputs."""
        panel=self.builder.build(self.raw)
        features=self.builder.feature_sets["A"]
        self.assertEqual(len(features),19)
        self.assertFalse({model.AREA,"longitude","latitude","公交线密度（千米/平方千米）",
                          "汽车服务密度","充电站密度"}&set(features))
        rows=panel.query("week==8")
        source=self.raw.query("week==8")
        np.testing.assert_array_equal(rows[list(model.WEATHER)],source[list(model.WEATHER)])
        np.testing.assert_allclose(rows["汽车服务"],source["汽车服务密度"]+source["充电站密度"])
        missing=self.raw.copy()
        missing.loc[0,"充电站密度"]=np.nan
        self.assertTrue(pd.isna(self.builder.build(missing).query("week==1 and street_id=='s0'")["汽车服务"].iloc[0]))
        self.assertTrue(panel.query("week==11")[list(model.WEATHER)].isna().all().all())

    def test_refined_grid_contains_anchors_and_controls(self):
        """The 36-point refinement preserves old states and adds rho=0 controls."""
        from tgb_parameter_search import refined_study
        old=model.Study()
        new=refined_study(old)
        self.assertEqual(len(old.state_pairs),16)
        self.assertEqual(len(new.state_pairs),36)
        self.assertTrue(set(old.state_pairs).issubset(set(new.state_pairs)))
        for q in (.005,.01,.02,.03):
            self.assertIn((0.,q),new.state_pairs)

    def test_end_to_end_target_invariance_and_future_export(self):
        """Refitting/calibration use only past; both labeled and unlabeled paths work."""
        study = model.Study(first_origin=8,development_end=10,trees=(5,),powers=(1.3,),
                            rhos=(0.,.5),qs=(.03,),nodes=32,extra_state_pairs=(),workers=1)
        with tempfile.TemporaryDirectory() as path:
            output = Path(path)/"中文模型路径"
            output.mkdir()
            runner = model.DynamicForecaster(self.builder.build(self.raw),self.builder,study,output,1.)
            first = runner.origin(8,1.3,5)
            changed = self.raw.copy()
            changed.loc[changed.week>=8,[model.COUNT,model.RISK,"Area_risk",*model.DYNAMIC]] += 50
            runner2 = model.DynamicForecaster(self.builder.build(changed),self.builder,study,output,1.)
            second = runner2.origin(8,1.3,5)
            pd.testing.assert_frame_equal(first["parameters"],second["parameters"])
            cols = ["risk_pred","plugin_prediction","prior_m","prior_P","zero_probability","high_risk_probability"]
            pd.testing.assert_frame_equal(first["predictions"][cols],second["predictions"][cols])
            with self.assertRaisesRegex(ValueError,"weather forecasts"):
                runner.origin(11,1.3,5)
            runner.panel.loc[runner.panel.week==11,list(model.WEATHER)]=15.
            future = runner.origin(11,1.3,5)["predictions"]
            self.assertEqual(future.model_name.nunique(),3)
            self.assertTrue(future[["count_true","log_score","posterior_m"]].isna().all().all())
            weekly = model.Evaluator.weekly(first["predictions"])
            corrupted = first["predictions"].copy()
            corrupted[["posterior_m","posterior_P"]] = 99999
            pd.testing.assert_frame_equal(weekly,model.Evaluator.weekly(corrupted))
            region,_ = model.Evaluator.regional(first["predictions"])
            self.assertEqual(len(region),3)
            restored = model.lgb.Booster(model_str=(output/"models"/"origin_11_A.txt").read_text(encoding="utf-8"))
            self.assertEqual(restored.num_feature(),len(self.builder.feature_sets["A"]))

    def test_full_command_on_synthetic_data(self):
        """Exercise tree selection, multiple origins, exports and unknown future labels."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = self.raw.copy()
            raw["Name"] = raw.street_id
            raw["Name_1"] = "district"
            raw["日期区间"] = (pd.Timestamp("2020-01-01")+pd.to_timedelta((raw.week-1)*7,unit="D")).dt.strftime("%Y-%m-%d")
            data_path,edge_path = root/"synthetic.xlsx",root/"edges.csv"
            raw.to_excel(data_path,index=False)
            pd.DataFrame([dict(district_a="district",street_a=f"s{i}",district_b="district",
                               street_b=f"s{j}",shared_boundary_length_m=1.)
                          for i,j in ((0,1),(1,2),(0,2))]).to_csv(edge_path,index=False)
            completed = subprocess.run([sys.executable,str(Path(model.__file__)),"--data",str(data_path),
                "--edges",str(edge_path),"--output",str(root/"run"),"--first-origin","8",
                "--development-end","10","--search","grid","--powers","1.3","1.7",
                "--trees","5","--rhos","0","0.5","--qs","0.03","--no-state-extra",
                "--workers","2"],capture_output=True,text=True,timeout=120)
            self.assertEqual(completed.returncode,0,completed.stdout+completed.stderr)
            predictions = pd.read_csv(root/"run"/"development_predictions.csv")
            scores = pd.read_csv(root/"run"/"candidate_scores.csv")
            self.assertEqual(len(scores),2*3)
            self.assertEqual(set(scores.selection_model),{"A-S2"})
            self.assertEqual(len(predictions),3*3*3)
            self.assertTrue(predictions.count_true.notna().all())
            self.assertTrue((root/"run"/"Methodological_Audit_Summary.md").exists())
            tpe=subprocess.run([sys.executable,str(Path(model.__file__)),"--data",str(data_path),
                "--edges",str(edge_path),"--output",str(root/"tpe"),"--first-origin","8",
                "--development-end","10","--search","tpe","--trials","2","--workers","2"],
                capture_output=True,text=True,timeout=180)
            self.assertEqual(tpe.returncode,0,tpe.stdout+tpe.stderr)
            scores=pd.read_csv(root/"tpe"/"candidate_scores.csv")
            self.assertEqual(set(scores.stage),{"coarse","fine"})
            self.assertEqual(len(scores),2*2*3)
            self.assertTrue((root/"tpe"/"optuna.sqlite3").exists())


if __name__=="__main__":
    unittest.main()
