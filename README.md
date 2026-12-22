# Multi-Horizon Forecasting of KSE-100 and KMI-30 Index Returns

**Semester Project · AI-341 Deep Neural Networks**

## Introduction

Stock index levels often change by a small fraction of their value from one trading session to the next. A forecast that simply repeats the latest closing level can therefore follow the observed price series closely without anticipating any change. Evaluating forecasts of returns makes it possible to measure how much a model improves on this no-change baseline.

This study examines the predictive value of recent daily returns for two Pakistan Stock Exchange indices, the KSE-100 and KMI-30. Using closing levels from 2017 through 2024, I first evaluated a long short-term memory (LSTM) network that uses the previous 20 daily returns to forecast the next session’s return.

I then compared 19 forecasting methods, including statistical baselines, machine learning models, neural networks and ensembles. The comparison covers 1, 5, 10 and 20 trading sessions ahead. I refitted the models before each quarter of 2023 and 2024 and evaluated all methods on the same forecast dates within each horizon.

[Read the notebook](study.ipynb) · [Compare all 19 methods](scores.csv)

## Predicting the next trading session

In 2024 the LSTM reduced the average absolute error in daily log returns by **1.93 basis points on KSE-100 and 1.03 on KMI-30** compared with no change. One basis point is 0.01 percentage points. A simpler feedforward network came within 0.14 basis points of the LSTM on both indices.

![Actual closes, previous closes and LSTM forecasts over the first 20 trading sessions of 2024](first-20-sessions.png)

## Comparison across forecast horizons

The LSTM had the lowest error in just one of eight comparisons: KSE-100 ten sessions ahead. Its error was 340.85 basis points versus 352.98 for the random walk, a **3.44% reduction**. It beat the random walk in five of eight quarters. The 95% block bootstrap interval for the gain included zero (−1.62 to +27.32 basis points).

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
