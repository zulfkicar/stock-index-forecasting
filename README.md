# Forecasting KSE-100 and KMI-30 Returns with Recurrent Neural Networks

**Semester Project · AI-341 Deep Neural Networks**

Suppose an index closes at 100,000 today and 100,200 tomorrow. A forecast of 100,000 will look close on a chart, even though it missed the entire rise. I therefore measured how well the models predicted **returns**, rather than how closely two price curves followed each other.

I wanted to see whether a recurrent network could learn anything about the *change* in an index from its recent returns. I started with an LSTM that predicts the next trading day, then compared 19 methods over four forecast horizons. The LSTM had the lowest average error in one of the eight index and horizon combinations.

[Open the notebook](study.ipynb) · [Model implementations](forecast.py) · [Full results](scores.csv)

## Predicting the next trading day

I used 1,980 daily closing values for each index from January 2017 to December 2024. For each example, the input was a sequence of 20 daily log returns. The target was the return on the next trading day. I trained the model on data through 2022, selected a checkpoint using 2023 and evaluated it on 246 trading days in 2024.

![The next-day LSTM has eight hidden units and one output. The second network has twelve hidden units and four outputs.](lstm.svg)

An [LSTM](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) updates its memory as it reads each return. I used the final hidden state to make the prediction. In the notebook I also worked through the gate calculations and checked them against [PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html).

Compared with predicting zero return, the LSTM reduced mean absolute error by **1.93 basis points on the KSE-100** and **1.03 on the KMI-30**. A feedforward network using the same history came within 0.14 basis points of the LSTM on both indices. One basis point is 0.01 percentage points.

![Actual and predicted closing levels over the first 20 trading sessions of 2024](first-20-sessions.png)

## Comparing forecast horizons

For the second experiment I predicted returns over 1, 5, 10 and 20 trading days. The four-output LSTM predicts each horizon directly. It does not have to use its prediction for tomorrow to estimate the return over the next month.

I evaluated the models one quarter at a time during 2023 and 2024. Before each quarter I updated the fitted models using earlier observations. Every method was scored on the same dates for a given horizon. This experiment includes 2023, so its one-day scores cover a different period from the first experiment.

The table shows the lowest mean absolute error for each index alongside the random walk (RW), which predicts zero return. All errors are in basis points.

| Days ahead | KSE-100 model | MAE | RW | KMI-30 model | MAE | RW |
|---:|:---|---:|---:|:---|---:|---:|
| 1 | Extra Trees | 77.46 | 79.56 | Gradient boosting | 91.84 | 92.94 |
| 5 | Random forest | 219.62 | 224.75 | Feedforward network | 241.61 | 244.76 |
| 10 | LSTM | 340.85 | 352.98 | Historical mean | 355.15 | 358.89 |
| 20 | GRU | 546.79 | 565.73 | Feedforward network | 518.61 | 535.62 |

![Forecast errors relative to the random walk for all 19 methods on both indices](comparison.png)

For the KSE-100 ten days ahead, the LSTM reduced error by **3.44%** relative to the random walk. It did better in five of the eight quarters. The 95% interval for the improvement ran from −1.62 to +27.32 basis points, so the advantage was uncertain.

The most consistent improvement came from a much simpler forecast: using the historical mean daily return beat the random walk in all eight comparisons. An ensemble that gave more weight to models with smaller recent errors beat it in seven. Giving every model the same weight worked about as well.

## Running the comparison

The notebook shows the historical results. The default example uses simulated data. [Data preparation and historical run](METHODS.md#run-the-notebook) · [Quarterly scores](quarters.csv) · [Training records](training.csv) · [Data sources](CREDITS.md)
