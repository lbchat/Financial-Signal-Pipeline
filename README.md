# Quantum Finance — Trading Signal Prediction with Deep Learning

Project developed for **Case Study 2** of a **Deep Learning** course, focused on building a pipeline for generating trading signals from financial data in **OHLCV** format (`Open`, `High`, `Low`, `Close`, `Volume`). The notebook was designed as a **didactic proof of concept**, prioritizing methodological clarity, temporal validation, and fair comparison between simple models and neural architectures.

## Objective

Build a solution capable of:

1. Preparing and enriching the asset’s historical data  
2. Generating decision labels that are more realistic than simple price prediction  
3. Training models to predict **buy** and **sell** signals from temporal windows  
4. Comparing classical and Deep Learning architectures from both a statistical and simplified financial perspective  

## Dataset

The project uses the file **`ATIVO-SECRETO.csv`**, containing **500 rows** and **7 main columns**:

- `DATA`
- `ABERTURA`
- `FECHAMENTO`
- `VARIAÇÃO`
- `MÍNIMO`
- `MÁXIMO`
- `VOLUME`

During the initial inspection, the following issues were identified:

- numeric columns loaded as text
- volume values with suffixes such as `M` and `B`
- dates in descending chronological order
- no missing values or duplicates in the raw file

## Approach

The solution was organized as a financial time series modeling pipeline, combining:

- **data cleaning and standardization**
- **temporal and statistical exploratory analysis**
- **technical feature engineering**
- **Triple-Barrier labeling**
- **temporal windowing**
- **chronological train/validation/test split**
- **leakage-free normalization**
- comparison between **tabular baselines** and **Deep Learning architectures**

## Main Notebook Stages

### 1. Data Cleaning and Standardization

This stage included:

- converting dates to `datetime`
- converting numeric columns from Brazilian formatting
- handling volume suffixes such as `M` and `B`
- sorting data in ascending chronological order
- standardizing column names

### 2. Exploratory Analysis

The EDA included:

- closing price and volume series
- daily returns and log returns
- rolling volatility
- intraday range
- stationarity tests (ADF)
- autocorrelation, PACF, and Ljung-Box tests
- yearly regime comparison
- correlation matrix across variables

### 3. Feature Engineering

A **compact** feature set was adopted, prioritizing informative variables while avoiding excessive redundancy in a small dataset. Final variables include:

- `retorno_diario`
- `log_retorno`
- `corpo_candle`
- `range_relativo`
- `dist_sma_5`
- `dist_sma_20`
- `volatilidade_21d`
- `rsi_14`
- `macd`
- `macd_hist`
- `atr_rel_14`
- `volume_rel_20d`
- `volume_zscore_20d`

### 4. Triple-Barrier Labeling

The target variable was built using **Triple-Barrier labeling**, with:

- an initial **5-day horizon**
- recent volatility used to scale the barriers
- classes `sell = -1`, `hold = 0`, `buy = 1`

Throughout the project, the labeling logic was refined to detect barrier touches using candle **high** and **low**, making the labels more consistent with real price dynamics.

### 5. Modeling

The following were compared:

#### Baselines

- naive baseline
- multinomial logistic regression
- tabular MLP

#### Deep Learning Models

- simple LSTM
- lightweight VLSTM
- causal TCN / Conv1D
- exploratory variants with scaler changes, window-size changes, and binary reformulation

## Main Findings

The results showed that:

- **problem formulation** and the **pipeline** had more impact than simply changing the architecture
- under much of the original ternary formulation, **tabular models** remained highly competitive
- improvements such as Triple-Barrier correction, scaler replacement, window-size tuning, and binary reformulation produced meaningful gains
- the extra experiments suggested that the **binary version** (`sell` vs `buy`) was one of the most promising directions for improving Deep Learning performance
- across the exploratory tests, **TCN / causal Conv1D** emerged as one of the strongest candidates when combined with a more favorable problem formulation

## Expected Repository Structure

```bash
.
├── DL_QUANTUM_FINANCE.ipynb
├── dl_quantum_finance.py
├── ATIVO-SECRETO.csv
├── README.md
└── /outputs (optional)