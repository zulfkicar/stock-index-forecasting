# Can an LSTM beat yesterday’s close?

**Semester Project · AI-341 Deep Neural Networks**

Yesterday’s close can track today’s index level closely while predicting no movement at all. I tested whether the previous 20 daily returns helped predict the direction and size of the next move in the KSE-100 and KMI-30, from one to twenty trading sessions ahead.

In 2024, predicting the next session’s log return with an LSTM reduced mean absolute error by **1.93 basis points on KSE-100 and 1.03 on KMI-30** compared with predicting no change. A simpler feedforward network came within 0.14 basis points of the LSTM on both indices.

![Actual closes, previous closes and LSTM forecasts over the first 20 trading sessions of 2024](first-20-sessions.png)

## Does the advantage hold over longer horizons?

I compared 19 methods over eight quarterly refits in 2023–24. The LSTM had the lowest error in just one of eight comparisons: KSE-100 ten sessions ahead. Its error was 340.85 basis points versus 352.98 for the random walk, a **3.44% reduction**. It beat the random walk in five of eight quarters. The 95% block bootstrap interval for the gain included zero (−1.62 to +27.32 basis points).

![Percentage reduction in mean absolute error versus a random walk by index and forecast horizon](comparison.png)

[All scores](scores.csv) · [Quarterly results](quarters.csv) · [Split dates](folds.csv) · [Methods](METHODS.md)

## Quick start

[Open the saved notebook](study.ipynb) to see both experiments without installing anything. To run the simulated example locally, use Python 3.13 in a fresh environment from this directory. This trains models on the CPU.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.0
python -m pip install -r requirements.txt
python verify.py
```

For the historical run, [prepare and check your own exports](METHODS.md#run-the-notebook). The published results use Pakistan Stock Exchange index closes from KHistocks / Business Recorder. SCS Trade was a cross-check only. [Data credits](CREDITS.md).
