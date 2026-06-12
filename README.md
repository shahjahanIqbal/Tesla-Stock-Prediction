# Tesla Stock Price Prediction

Deep learning project to forecast Tesla (TSLA) adjusted closing price using
SimpleRNN and LSTM models trained on daily OHLCV data from 2010 to 2020.

## Problem Statement

Stock prices are inherently sequential. The task is to train recurrent neural
networks that can predict 1-day, 5-day, and 10-day closing prices for Tesla
from historical market data, then compare the two model types on those horizons.

---

## Dataset

**File:** TSLA.csv  
**Source:** Yahoo Finance  
**Period:** June 2010 to February 2020  
**Rows:** 2,416 trading days  
**Columns:** Date, Open, High, Low, Close, Adj Close, Volume

The target variable throughout is `Adj Close` (adjusted for splits and dividends),
which is the most accurate representation of realized price.

---

## Project Structure

```
Tesla_Stock_Price_Prediction.ipynb   main notebook with all code and output
README.md                            this file
outputs/
    01_eda.png                       EDA visualizations
    02_training_loss.png             train vs validation loss curves
    03_actual_vs_predicted.png       prediction plots for all models and horizons
    04_rmse_comparison.png           bar chart comparing RMSE across configurations
    05_residuals.png                 residual histograms
    06_gridsearch_results.png        GridSearchCV cross-validation results
    model_comparison.csv             numeric metrics table (MSE, RMSE, MAE, R2)
```

---

## Workflow

### 1. Data Loading

The CSV is read with `pandas.read_csv`. The `Date` column is parsed as
`datetime64` and set as the DataFrame index. Rows are sorted chronologically
to preserve temporal ordering.

### 2. Data Cleaning

Missing value check is run with `df.isnull().sum()`. No missing values exist
in this dataset, but the strategy for time-series data is forward-fill (`ffill`)
rather than mean/median imputation. The reason: a missing day's price is best
approximated by the last known price, not a global average that ignores where
in time the gap occurs. Backward-fill (`bfill`) is applied as a secondary pass
to handle any leading NaNs. Duplicate dates are also detected and dropped.

### 3. Exploratory Data Analysis

The EDA section produces six panels:

- Adjusted close price over the full period
- Daily trading volume as a bar chart
- Distribution of daily returns (pct_change)
- 30-day and 90-day simple moving averages overlaid on price
- 30-day rolling annualized volatility (std * sqrt(252))
- Pearson correlation matrix for all OHLCV columns

Key observations: OHLC columns are nearly perfectly correlated (>0.99) because
they move together. Volume has weak correlation with price. Daily returns are
approximately normally distributed with slight negative skew and fat tails,
consistent with real equity return distributions.

### 4. Feature Engineering

Four technical indicators are derived and appended as columns:

**RSI14 (Relative Strength Index)**  
RSI = 100 - 100 / (1 + avg_gain / avg_loss) over a 14-day exponential window.
Values above 70 signal overbought conditions; below 30 signal oversold.
Computed using `ewm(com=13, min_periods=14)` on the gain and loss series.

**BB_Width (Bollinger Band Width)**  
Width = upper_band - lower_band = 4 * 20-day rolling standard deviation.
A widening band indicates increasing volatility; narrowing indicates consolidation.

**MACD (Moving Average Convergence Divergence)**  
MACD = EMA(12) - EMA(26) of the adjusted close. Positive values indicate
upward momentum; negative values indicate downward momentum.

**Log_Volume**  
`log1p(Volume)` reduces the right skew caused by spikes in daily volume
during high-activity events, making the distribution more symmetric.

After adding these columns, `dropna()` removes the warm-up rows needed by the
longest rolling window (26 bars for MACD), leaving 2,327 usable rows.

### 5. Data Preprocessing

**Scaling:** `MinMaxScaler(feature_range=(0, 1))` is fit on `Adj Close` values
and used to transform the target series. Normalizing inputs to [0, 1] stabilizes
gradient descent and prevents large absolute price values from dominating weight
updates. The scaler is fit only on training data to avoid data leakage.

**Train/test split:** 80% of rows are assigned to training, 20% to testing.
The split is made on the raw scaled array before sequence construction.
When building test sequences, the last `WINDOW_SIZE` rows from training are
prepended to the test array so the first test window has a full 60-day lookback.

**Sequence construction:** For lookback window W and forecast horizon H, each
sample is:
- X: scaled prices at positions [t-W, t-W+1, ..., t-1], shape (W, 1)
- y: scaled price at position t+H-1 (scalar)

Three sets of sequences are built: 1-day, 5-day, and 10-day ahead.

### 6. Hyperparameter Tuning with GridSearchCV

`scikeras.wrappers.KerasRegressor` wraps the LSTM factory function so it
is compatible with scikit-learn's `GridSearchCV` API. A 2-fold cross-validation
is run over the following parameter grid on the 1-day training sequences:

| Parameter | Values |
|---|---|
| units | 32, 64 |
| dropout_rate | 0.2, 0.3 |
| learning_rate | 0.001 |

The combination minimizing mean cross-validation MSE is used for all subsequent
full training runs. Using `neg_mean_squared_error` as the scoring metric is
standard practice since scikit-learn optimizes by maximizing the score.

Note: For production time-series use, `TimeSeriesSplit` should replace standard
K-fold to preserve temporal order during cross-validation.

### 7. Model Architectures

**SimpleRNN**

```
SimpleRNN(units, activation='tanh')  ->  Dropout  ->  Dense(32, relu)  ->  Dense(1)
```

SimpleRNN computes a single hidden state `h_t = tanh(W_x * x_t + W_h * h_{t-1} + b)`.
It is computationally lightweight but suffers from vanishing gradients on long
sequences, meaning it forgets early timesteps as sequence length grows.

**LSTM (Stacked)**

```
LSTM(units, return_sequences=True)  ->  Dropout
->  LSTM(units//2, return_sequences=False)  ->  Dropout
->  Dense(32, relu)  ->  Dense(1)
```

LSTMs introduce three gates (forget, input, output) and a cell state that allows
the network to selectively remember or discard information across long time spans.
The stacked design (two LSTM layers) lets the second layer learn higher-order
temporal abstractions from the sequence representations produced by the first.

Both models use:
- Loss: mean squared error (MSE)
- Optimizer: Adam
- `EarlyStopping(patience=8, restore_best_weights=True)` on validation loss
- `ModelCheckpoint` saves the best 1-day LSTM to disk

### 8. Evaluation Metrics

After prediction, the scaled outputs are inverse-transformed back to USD before
computing metrics:

| Metric | Formula | Interpretation |
|---|---|---|
| MSE | mean((y_true - y_pred)^2) | Average squared error in USD^2 |
| RMSE | sqrt(MSE) | Average error in USD; same unit as price |
| MAE | mean(|y_true - y_pred|) | Average absolute error in USD |
| R2 | 1 - SS_res/SS_tot | Fraction of variance explained; 1.0 is perfect |

---

## Results

| Model | Horizon | RMSE (USD) | MAE (USD) | R2 |
|---|---|---|---|---|
| SimpleRNN | 1-Day | 17.14 | 10.73 | 0.9449 |
| SimpleRNN | 5-Day | 38.01 | 25.32 | 0.7307 |
| SimpleRNN | 10-Day | 46.98 | 31.68 | 0.5931 |
| LSTM | 1-Day | 29.09 | 19.91 | 0.8414 |
| LSTM | 5-Day | 40.19 | 28.78 | 0.6990 |
| LSTM | 10-Day | 52.93 | 35.12 | 0.4834 |

SimpleRNN outperformed LSTM on this dataset across all three horizons. For a 60-day
lookback window, vanishing gradients are less critical, and the additional gating
parameters in LSTM introduce enough complexity to slightly overfit the training data.

Performance degrades predictably as the forecast horizon extends, which is expected:
uncertainty compounds over time and the model has less direct information about
prices further in the future.

---

## Key Design Decisions

**Why forward-fill for missing values?**  
In a time-series context, a missing value at day t means we have no observation
for that day. The best estimate is the price from day t-1, not the global mean.
Using the global mean would introduce values that are "out of place" in the sequence.

**Why MinMaxScaler instead of StandardScaler?**  
RNN activations (tanh, sigmoid) are defined on bounded ranges. Inputs normalized
to [0, 1] prevent activation saturation and keep gradient magnitudes stable.
StandardScaler does not guarantee a bounded range.

**Why not use all OHLCV features as inputs?**  
The problem statement specifies analysis on the closing price. OHLC columns are
nearly perfectly correlated (r > 0.99) so including all four would not add
meaningful signal and would increase the input dimensionality unnecessarily.

**Why EarlyStopping instead of a fixed epoch count?**  
Stock data is noisy. A fixed epoch count risks overfitting once the model has
learned the underlying trend. EarlyStopping with `restore_best_weights=True`
ensures the saved model corresponds to the epoch with the lowest validation loss.

---

## Requirements

```
python >= 3.10
tensorflow >= 2.15
scikit-learn >= 1.3
scikeras >= 0.13
pandas >= 2.0
numpy >= 1.24
matplotlib >= 3.7
```

Install with:

```bash
pip install tensorflow scikit-learn scikeras pandas numpy matplotlib
```

---

## Running the Notebook

1. Place `TSLA.csv` in the same directory as the notebook.
2. Install the requirements listed above.
3. Open `Tesla_Stock_Price_Prediction.ipynb` in Jupyter Lab or Jupyter Notebook.
4. Run all cells from top to bottom (Kernel > Restart and Run All).
5. Output plots and the comparison CSV are written to the `outputs/` folder.
