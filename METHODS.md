# Index forecasts

## Run the notebook

Use Python 3.13 from this directory. To check historical inputs without fitting models:

```sh
python -m pip install numpy "pandas>=2.1"
python verify.py --inputs-only --dataset /path/to/exports
```

Keep exports outside the repository. Supply one file per index, named KSE100.csv and KMI30.csv, or use the corresponding .json extension for a KHistocks historical table response (`data` rows with `fdate`, `sIndex`, `sClose`). For CSV, select just Date,Close and optionally Index from each daily export. Use UTF-8, YYYY-MM-DD dates, decimal points and quotes around values containing thousands commas. Index must match the filename stem. Use Close, not Adjusted Close. Do not apply dividends, splits or constituent adjustments again.

Install the dependencies and run the tests. One test fits classical models on simulated data.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.0
python -m pip install -r requirements.txt
python -B -m unittest test_forecast
```

To train the models, run `python verify.py` for simulated weekday data or `python verify.py --dataset /path/to/exports` for the historical study.

In Jupyter, start the kernel in this directory with `INDEX_FORECAST_DATA` set to the export folder. Unset it for simulated data. Only the historical verifier accepts `--save` to refresh [study.ipynb](study.ipynb). Saved figures, scores and commentary describe the original historical run, not a new fit.

## Data and credits

I used KSE100 and KMI30, not KSE100PR or KMIALLSHR. [Data credits](CREDITS.md). The loader parses dates, keeps January 2017 through December 2024 inclusive, sorts, collapses identical closes and rejects conflicts or nonpositive/nonfinite levels. It never fills gaps or drops unpaired sessions. SHA-256 checks cover the sorted 1,980 ISO session dates and each ordered series of little-endian float64 closes. Even shared omissions or revised prices fail: this reproduces a fixed study, not a current market feed.

The original single-step experiment fits through 2022, chooses checkpoints on 2023 and scores 246 sessions in 2024. The second experiment below refits every quarter. Both average neural forecasts over seeds 7, 29 and 61.

## Walk-forward protocol

[Model code](forecast.py) · [Evaluation](score.py) · [Training records](training.csv)

Each index is modeled separately. The origin is the close of session t. Targets are 10,000 × log(P[t+h] / P[t]) for h = 1, 5, 10, 20 exchange sessions. I score origins from January 2023 through the last origin whose target exists in 2024. Within a horizon every model sees the same test dates. The old experiment groups by target year, so its rows are not interchangeable with these.

For each quarterly refit I take the last 126 origins whose longest target ends strictly before the first forecast. These form the validation block. Training expands from 2017 and its longest target must end before the first validation origin. Feature mean and variance and four target scales come only from training. All fitted models use that same training set. The validation block selects neural checkpoints, without refitting. Drift and trailing averages update directly at each close.

| Family | Settings |
|---|---|
| Naive | Zero log return, expanding mean, last move, trailing 20-session mean. Multiply daily rates by h. |
| Linear | Direct AR(1) and AR(5) regressions; ridge on 20 lags with penalty 100. |
| Nonlinear | RBF SVR with C=0.1 and epsilon=0.1; 64-tree random forest and Extra Trees with 20 observations per leaf; 40 depth-two gradient boosting stages. |
| Neural | MLP 20→24→12, CNN with two width-three convolutions (8 and 12 channels) and global pooling, single-layer GRU and LSTM with 12 units. Four outputs. AdamW, learning rate .003, 12 epochs, batches of 128. Lowest joint validation MSE per seed. |
| Ensembles | Neural mean, nine-model mean and median, plus reciprocal MAE weights over the latest 126 settled errors per horizon. Only targets before the quarter's first origin qualify. Equal weights until 40 settle; 1 bp error floor. The nine are ridge, SVR, three tree models and four networks. |

Skill is 100 × (1 − MAE / random-walk MAE). Direction excludes zero forecasts and zero outcomes. The paired circular bootstrap samples 2,000 sets of blocks of max(20, 2h) trading sessions per index and horizon. The resulting 95% intervals are pointwise differences in absolute error in bp, not simultaneous intervals across the model search. The best row can change with the evaluation period.

To regenerate the CSVs from the same inputs, set INDEX_FORECAST_DATA and run `python -B export.py` after saving the notebook. This fits the quarterly models again. The four PNGs come from the saved notebook.

## Research behind the comparisons

- [Mahboob et al. on stacked LSTMs for KSE-100](https://www.vfast.org/journals/index.php/VTSE/article/view/1571) motivated testing the local indices at several horizons.
- [Stock Price Forecasting with Deep Learning](https://www.mdpi.com/2227-7390/8/9/1441) compares LSTM and GRU under common conditions. I use returns only, without news.
- [Fischer and Krauss](https://www.sciencedirect.com/science/article/pii/S0377221717310652) compare LSTMs with other stock classifiers. Here the target is a continuous index return.
- [Rapach, Strauss and Zhou](https://ideas.repec.org/a/oup/rfinst/v23y2010i2p821-862.html) study forecast combinations for the equity premium. My averages and weights are separate experiments.
- [Hyndman and Athanasopoulos](https://otexts.com/fpp3/tscv.html) describe rolling-origin multi-step evaluation.
