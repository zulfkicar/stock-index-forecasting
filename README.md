# Multi-Horizon Forecasting of KSE-100 and KMI-30 Index Returns

**Semester Project · AI-341 Deep Neural Networks**

Repeating yesterday’s closing value can produce a convincing stock market chart. It also predicts no change at all. I tested whether a neural network could do better by forecasting returns instead of index levels.

I used daily KSE-100 and KMI-30 closes from 2017 through 2024. I measured the average size of each forecast error in basis points. One basis point is 0.01 percentage points.

## Predicting the next day

I trained a long short-term memory network (LSTM) to read 20 daily returns in sequence and predict the next one. I trained it on data through 2022, chose its settings using 2023 and tested it in 2024.

![Two LSTMs read 20 returns. The first maps eight hidden units to one forecast. The quarterly model maps twelve units to four forecasts.](lstm.svg)

At each step, the [LSTM](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) decides how much past information to keep and what to add from the new return. Its output gate controls how much of that memory passes into the hidden state. I checked this calculation step by step against [PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html).

Only the final hidden state goes to the output layer. The [next-day model](study.ipynb) uses eight hidden units. The [quarterly model](forecast.py) uses twelve and predicts four cumulative returns directly. Its 20-day forecast does not depend on its one-day prediction.

Compared with predicting no change, the LSTM cut the average error by **1.93 basis points on KSE-100 and 1.03 on KMI-30**. A simpler feedforward network came within 0.14 basis points on both indices.

![Actual and predicted closing levels in the first 20 sessions of 2024](first-20-sessions.png)

## Forecasting further ahead

I compared 19 methods at 1, 5, 10 and 20 trading days ahead. I updated the models before each quarter in 2023 and 2024. Each method used the same test dates for a given horizon. The random walk, our simplest comparison, predicts that the closing value will stay where it is.

The LSTM had the lowest average error in **one of eight comparisons**: the KSE-100 ten days ahead. Its error was 3.44% lower than the random walk’s, but it beat that baseline in only five of eight quarters. The 95% interval for the improvement ran from −1.62 to +27.32 basis points, so the lead was uncertain.

![Forecast errors compared with a random walk for both indices and all four horizons](comparison.png)

A forecast based on the average daily return so far beat the random walk in all eight comparisons. Giving more weight to models with smaller recent errors beat the random walk in seven comparisons. Simply averaging the same forecasts worked about as well.

The saved results use historical prices. The default local run uses simulated data. [Historical input instructions](METHODS.md#run-the-notebook)

[Notebook](study.ipynb) · [All scores](scores.csv) · [Quarterly results](quarters.csv) · [Methods and setup](METHODS.md) · [Data sources](CREDITS.md)
