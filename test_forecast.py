import unittest
from unittest.mock import patch
from forecast import *
from score import scores, validate


class CalendarTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range("2017-01-01","2024-12-31").delete([100,501,1580])
        self.s = pd.Series(np.exp(np.random.default_rng(26).normal(0,.01,len(self.dates)).cumsum()),
                           index=self.dates,name="KSE100")

    def test_session_targets(self):
        x,y,o = samples(self.s)
        for i in (0,80,479,-1):
            np.testing.assert_allclose(x[i],10000*np.diff(np.log(self.s.values[o[i]-W:o[i]+1])))
            for j,h in enumerate(H):
                if o[i]+h>=len(self.s):
                    self.assertTrue(np.isnan(y[i,j]))
                else:
                    self.assertAlmostEqual(y[i,j],10000*np.log(self.s.iloc[o[i]+h]/self.s.iloc[o[i]]))

    def test_validation_gap_and_future_shock(self):
        x,y,o = samples(self.s)
        cut = len(self.s)-80
        ids = np.flatnonzero((o>=cut)&(o<cut+5))
        def one(z):
            a,b,c = samples(z)
            with patch("forecast.SEEDS",(7,)), patch("forecast.NETS",[]):
                return fit_fold(a,b,c,cut,ids)
        normal,_,train,valid = one(self.s)
        changed = self.s.copy()
        changed.iloc[cut+1:] *= 5
        shock,*_ = one(changed)
        self.assertLess(max(o[train])+20,min(o[valid]))
        self.assertLess(max(o[valid])+20,cut)
        for k in normal:
            np.testing.assert_allclose(normal[k][0],shock[k][0])

    def test_blend_uses_only_settled_errors(self):
        days = pd.bdate_range("2023-01-01",periods=150)
        d = pd.DataFrame(dict(index="A",origin=days[:-20],target=days[20:],h=20,
                              fold=days[:-20].to_period("Q").astype(str),actual=1.))
        for j,k in enumerate(POOL):
            d[k] = j+1.
        before = combine(d)
        first = d.loc[d.fold=="2023Q2","origin"].min()
        d.loc[d.target>=first,"actual"] = 2000.
        after = combine(d)
        for g in [before,after]:
            np.testing.assert_allclose(g.loc[g.fold=="2023Q1","Adaptive blend"],5.)
        np.testing.assert_allclose(before.loc[before.fold=="2023Q2","Adaptive blend"],
                                   after.loc[after.fold=="2023Q2","Adaptive blend"])
        self.assertLess(before.loc[before.fold=="2023Q2","Adaptive blend"].mean(),5)

    def test_reject_bad_dates(self):
        with self.assertRaises(ValueError):
            samples(self.s.iloc[::-1])

    def test_networks(self):
        torch.set_num_threads(1)
        for net in NETS:
            m = Network(net)
            self.assertEqual(m(torch.ones(5,W)).shape,(5,4))

    def test_tied_bootstrap(self):
        d = pd.DataFrame(dict(index="A",fold="Q",h=5,origin=self.dates[:50],actual=1.))
        for k in MODELS:
            d[k] = 0.
        rows = scores(d,draws=50)
        assert (rows[["low","high","skill","improvement"]]==0).all().all()
        assert rows.direction.isna().all()

