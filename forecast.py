"""Direct cumulative log-return forecasts. All model fits are CPU-only."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor

H = np.array([1,5,10,20])
W = 20
SEEDS = (7,29,61)
NETS = ["MLP","CNN","GRU","LSTM"]
POOL = ["Ridge","SVR","Random forest","Extra trees","Boosting"]+NETS
MODELS = ["Random walk","Drift","Last return","Mean 20","AR(1)","AR(5)"]+POOL+[
    "Neural mean","Equal mean","Median","Adaptive blend"]


def samples(series):
    if not (series.index.is_monotonic_increasing and series.index.is_unique and
            np.isfinite(series).all() and (series>0).all()):
        raise ValueError("Need unique ordered dates and finite positive levels")
    logp = 10000*np.log(series.to_numpy())
    origin = np.arange(W,len(series)-1)
    x = np.lib.stride_tricks.sliding_window_view(np.diff(logp),W)[:-1].copy()
    end = origin[:,None]+H
    y = np.full(end.shape,np.nan)
    ok = end<len(logp)
    y[ok] = (logp[end.clip(max=len(logp)-1)]-logp[origin,None])[ok]
    return x,y,origin


class Network(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.name = name
        if name=="MLP":
            self.body = nn.Sequential(nn.Linear(W,24),nn.ReLU(),nn.Linear(24,12),nn.ReLU())
        elif name=="CNN":
            self.body = nn.Sequential(nn.Conv1d(1,8,3),nn.ReLU(),nn.Conv1d(8,12,3),
                                      nn.ReLU(),nn.AdaptiveAvgPool1d(1),nn.Flatten())
        else:
            self.body = getattr(nn,name)(1,12,batch_first=True)
        self.head = nn.Linear(12,len(H))

    def forward(self,x):
        if self.name=="MLP":
            z = self.body(x)
        elif self.name=="CNN":
            z = self.body(x[:,None,:])
        else:
            z = self.body(x[:,:,None])[0][:,-1]
        return self.head(z)


def fit_net(name,seed,x,y,v,t,z,epochs=12):
    torch.manual_seed(seed)
    model = Network(name)
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    x,y,v,t,z = [torch.tensor(a,dtype=torch.float32) for a in (x,y,v,t,z)]
    best, curve = np.inf,[]
    for epoch in range(1,epochs+1):
        model.train()
        for i in torch.randperm(len(x)).split(128):
            opt.zero_grad()
            loss = (model(x[i])-y[i]).square().mean()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = float((model(v)-t).square().mean())
            curve.append((epoch,float((model(x)-y).square().mean()),val))
            if val<best:
                best,selected = val,epoch
                prediction = model(z).numpy().copy()
    return prediction,selected,curve


def fit_fold(x,y,origin,cut,ids):
    # Cut is the first test origin. No response observed on or after it is used.
    valid = np.flatnonzero(origin+H.max()<cut)[-126:]
    train = np.flatnonzero(origin+H.max()<origin[valid[0]])
    if len(train)<500 or len(valid)!=126:
        raise ValueError("Insufficient development history")
    mu,s = x[train].mean(),x[train].std()
    loc,scale = y[train].mean(0),y[train].std(0)
    a,b = (x-mu)/s,(y-loc)/scale
    u,z = a[train],a[ids]
    estimates = {}
    classical = {
        "AR(1)":LinearRegression(), "AR(5)":LinearRegression(),
        "Ridge":Ridge(alpha=100),
        "SVR":MultiOutputRegressor(SVR(C=.1,epsilon=.1)),
        "Random forest":RandomForestRegressor(n_estimators=64,min_samples_leaf=20,random_state=7,n_jobs=1),
        "Extra trees":ExtraTreesRegressor(n_estimators=64,min_samples_leaf=20,random_state=7,n_jobs=1),
        "Boosting":MultiOutputRegressor(GradientBoostingRegressor(n_estimators=40,max_depth=2,
                                         learning_rate=.04,min_samples_leaf=20,random_state=7))}
    for name,model in classical.items():
        width = {"AR(1)":1,"AR(5)":5}.get(name,W)
        model.fit(u[:,-width:],b[train])
        estimates[name] = model.predict(z[:,-width:])*scale+loc
    curves = []
    for name in NETS:
        runs = []
        for seed in SEEDS:
            pred,best,loss = fit_net(name,seed,u,b[train],a[valid],b[valid],z)
            runs.append(pred*scale+loc)
            curves.extend((name,seed,best,*r) for r in loss)
        estimates[name] = np.mean(runs,axis=0)
    return estimates,curves,train,valid


def combine(df):
    # Only scores already settled before the current quarter can set weights.
    blocks = []
    for (_,h),part in df.groupby(["index","h"]):
        part = part.sort_values("origin")
        for q,g in part.groupby("fold"):
            g = g.copy()
            past = part[part.target<g.origin.min()].tail(126)
            w = np.ones(len(POOL))
            if len(past)>=40:
                w = 1/np.maximum(1,past[POOL].sub(past.actual,axis=0).abs().mean().values)
            g["Neural mean"] = g[NETS].mean(axis=1)
            g["Equal mean"] = g[POOL].mean(axis=1)
            g["Median"] = g[POOL].median(axis=1)
            g["Adaptive blend"] = g[POOL].values@(w/w.sum())
            blocks.append(g)
    return pd.concat(blocks,ignore_index=True)


def run(levels):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    outputs,losses,dates = [],[],[]
    for code,series in levels.items():
        x,y,o = samples(series)
        idx = series.index
        for q in pd.period_range("2023Q1","2024Q4",freq="Q"):
            ids = np.flatnonzero(idx[o].to_period("Q")==q)
            cut = o[ids[0]]
            pred,curves,tr,va = fit_fold(x,y,o,cut,ids)
            losses.extend((code,str(q),*row) for row in curves)
            dates.append((code,str(q),len(tr),idx[o[tr[-1]]+20],idx[o[va[0]]],
                          idx[o[va[-1]]+20],idx[cut],idx[o[ids[-1]]]))
            pred["Random walk"] = np.zeros((len(ids),len(H)))
            pred["Drift"] = (10000*np.log(series.iloc[o[ids]].values/series.iloc[0])/o[ids])[:,None]*H
            pred["Last return"] = x[ids,-1,None]*H
            pred["Mean 20"] = x[ids].mean(axis=1)[:,None]*H
            for j,h in enumerate(H):
                ok = o[ids]+h<len(idx)
                i = ids[ok]
                outputs.append(pd.DataFrame(dict(index=code,fold=str(q),origin=idx[o[i]],
                    target=idx[o[i]+h],h=h,base=series.iloc[o[i]].values,actual=y[i,j],
                    **{k:v[ok,j] for k,v in pred.items()})))
    return (combine(pd.concat(outputs,ignore_index=True)),
            pd.DataFrame(losses,columns="index fold model seed best epoch train val".split()),
            pd.DataFrame(dates,columns="index fold n train_end val_start val_end first last".split()))

