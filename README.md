# Can an LSTM beat yesterday’s close?

**Semester Project · AI-341 Deep Neural Networks**

Suppose an index closes at 100,000 points today and 101,000 tomorrow. A forecast that simply repeats today’s close will look almost perfect on a chart spanning years. Yet it missed the entire 1,000-point move. That makes **predicting the change** a more useful test than matching the shape of the price chart.

I used daily closes from 2017–2024 for two Pakistan Stock Exchange indices, the KSE-100 and KMI-30. The first question was whether an LSTM, a neural network that reads observations in sequence, could use the last 20 daily returns to beat a forecast of no change. The second was whether it did any better than simpler models given the same information.

[Read the notebook](study.ipynb) · [Compare all 19 methods](scores.csv)

## Predicting the next trading session

In 2024 the LSTM reduced the average absolute error in daily log returns by **1.93 basis points on KSE-100 and 1.03 on KMI-30** compared with no change. One basis point is 0.01 percentage points. A simpler feedforward network came within 0.14 basis points of the LSTM on both indices.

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
