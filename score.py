"""Paired forecast scoring on session dates, never calendar-day shifts."""
import numpy as np
import pandas as pd
from forecast import H, MODELS


def validate(levels, pred, folds):
    assert len(folds)==16 and (folds.train_end<folds.val_start).all()
    assert (folds.val_end<folds["first"]).all()
    assert not pred.duplicated(["index","origin","h"]).any()
    assert np.isfinite(pred[MODELS+["actual"]]).all().all()
    for name,series in levels.items():
        for h in H:
            g = pred[(pred["index"]==name)&(pred.h==h)].sort_values("origin")
            starts = np.flatnonzero(series.index.year>=2023)[:-h]
            assert np.array_equal(series.index[starts],g.origin)
            assert np.array_equal(series.index[starts+h],g.target)
            np.testing.assert_allclose(g.base,series.values[starts])
            np.testing.assert_allclose(np.exp(g.actual/10000)*g.base,series.values[starts+h])
            assert g["Random walk"].eq(0).all()


def scores(pred,draws=2000):
    rows = []
    for (code,h),g in pred.groupby(["index","h"]):
        g = g.sort_values("origin")
        actual = g.actual.to_numpy()[:,None]
        f = g[MODELS].to_numpy()
        loss = np.abs(f-actual)
        mae = loss.mean(axis=0)
        zeros = np.abs(actual)
        delta = zeros-loss
        # Paired circular blocks keep contemporaneous forecasts together.
        rng = np.random.default_rng(290+h)
        n = len(g)
        block = max(20,2*h)
        begins = rng.integers(n,size=(draws,(n+block-1)//block))
        ids = ((begins[:,:,None]+np.arange(block))%n).reshape(draws,-1)[:,:n]
        lo,hi = np.percentile(delta[ids].mean(axis=1),[2.5,97.5],axis=0)
        wins = pd.DataFrame(delta).groupby(g.fold.to_numpy()).mean().gt(0).sum()
        for i,model in enumerate(MODELS):
            calls = (f[:,i]!=0)&(actual[:,0]!=0)
            hit = (np.sign(f[calls,i])==np.sign(actual[calls,0])).mean() if calls.any() else np.nan
            rows.append(dict(index=code,h=h,model=model,N=n,MAE=mae[i],
                RMSE=np.sqrt(np.mean(loss[:,i]**2)),median=np.median(loss[:,i]),
                direction=100*hit,calls=calls.sum(),skill=100*(1-mae[i]/zeros.mean()),
                improvement=delta[:,i].mean(),low=lo[i],high=hi[i],quarters=wins.iloc[i]))
    return pd.DataFrame(rows)

