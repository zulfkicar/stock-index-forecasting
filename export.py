"""Export only aggregate statistics and plots from a completed market notebook."""
from pathlib import Path
import base64
import nbformat
import pandas as pd

def write_tables(results,forecasts,curves,folds):
    results.to_csv("scores.csv",index=False,float_format="%.6f")
    folds.to_csv("folds.csv",index=False)
    curves.to_csv("training.csv",index=False,float_format="%.7f")
    pieces=[]
    from forecast import MODELS
    for (code,h,q),g in forecasts.groupby(["index","h","fold"]):
        mae=g[MODELS].sub(g.actual,axis=0).abs().mean()
        for key in MODELS:
            pieces.append([code,h,q,key,len(g),mae[key],mae["Random walk"]-mae[key]])
    pd.DataFrame(pieces,columns=["index","h","quarter","model","n","MAE","saved_bp"]).to_csv(
        "quarters.csv",index=False,float_format="%.6f")

def figures(book):
    for n,name in [(3,"learning"),(7,"comparison"),(11,"predictions"),(13,"cumulative")]:
        cell=next(c for c in book.cells if c.id=="compare-"+str(n))
        plot,=[o.data["image/png"] for o in cell.outputs if "image/png" in o.get("data",{})]
        Path(name+".png").write_bytes(base64.b64decode(plot))

if __name__=="__main__":
    import os
    from forecast import run
    from history import history
    from score import scores,validate
    levels=history(os.environ["INDEX_FORECAST_DATA"])
    f,c,t=run(levels)
    validate(levels,f,t)
    write_tables(scores(f),f,c,t)
    figures(nbformat.read("study.ipynb",as_version=4))

