# Project 7: Portfolio Risk Analyser

An easy-to-understand educational web app built with Python and Streamlit. It shows how risky a mix of stocks is, and proves why spreading your money across different stocks (**diversification**) lowers risk.

> **Note:** This tool is strictly for learning portfolio mathematics and statistics. It is not financial or investment advice.

---

## 1. What This Project Does (In Simple Words)

If you buy 5 different stocks, you might think your total risk is just the **average risk** of those 5 stocks. In reality, **your total risk is lower** because stocks do not all go up and down together at the exact same time. When one stock drops, another may hold steady or rise.

This app takes real daily stock prices, lets you pick how much money (%) to put into each stock, and walks through the math step by step across **5 clean tabs**:

1. **Data & Returns:** Loads daily closing prices for 4 to 6 stocks and calculates how much each stock changed every day.
2. **Covariance & Correlation:** Shows which stocks move together and which move independently, using a color-coded heatmap.
3. **Portfolio Math:** Uses matrix math to calculate your portfolio's expected return and risk, and checks whether daily returns follow a normal bell curve.
4. **Monte Carlo:** Simulates **10,000+ possible 1-year futures** for your portfolio to estimate your chances of losing money.
5. **Diversification:** Compares *"unmixed average risk"* vs. *"actual portfolio risk"* to prove how much risk you saved by mixing stocks.

---

## 2. Files Inside This Folder

```text
.
├── app.py                         # Main Streamlit web app and all math functions
├── requirements.txt               # Python libraries needed to run the app
├── sample_prices.csv              # Backup demo stock prices (used if needed)
├── README.md                      # This guide
├── .streamlit/
│   └── config.toml                # Light white theme and server settings
├── data/
│   ├── real_nse_stock_prices.csv  # Default real NSE stock prices (6 stocks, 247 days)
│   └── raw/                       # Individual raw CSV files for the 6 NSE stocks
└── report/
    └── REPORT_STRUCTURE.md        # Academic report outline
```

---

## 3. How to Run the App

### Step 1: Open this folder in your terminal
Make sure your terminal is inside this project folder.

### Step 2: Create and activate a virtual environment
- **macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```
- **Windows (Command Prompt):**
  ```cmd
  python -m venv .venv
  .venv\Scripts\activate.bat
  ```

### Step 3: Install required libraries
```bash
pip install -r requirements.txt
```

### Step 4: Start the dashboard
```bash
streamlit run app.py
```
Your browser will open automatically at `http://localhost:8501`.

---

## 4. How the Implementation Works (`app.py`)

Everything is written in [app.py](app.py) using simple, modular functions:

### A. Loading & Checking the Data (`load_price_data`, `validate_and_process_dataset`)
- By default, the app loads **real daily closing prices** from `data/real_nse_stock_prices.csv` for 6 NSE stocks: `RELIANCE`, `HDFCBANK`, `TCS`, `INFY`, `ITC`, and `LT` (247 trading days).
- You can also upload your own CSV file (must have a `Date` column and 4 to 6 numeric price columns) or switch to `sample_prices.csv`.
- Before doing any math, the app checks that dates are sorted in order, removes duplicate dates, and verifies all prices are positive numbers.

### B. Daily Returns & Stock Stats (`calculate_daily_returns`, `calculate_asset_statistics`)
- Each stock's daily percentage change is calculated as:
  $$\text{Daily Return}_t = \frac{\text{Price}_t - \text{Price}_{t-1}}{\text{Price}_{t-1}}$$
- From these daily returns, the app finds each stock's **average daily return** ($\mu_i$) and **daily risk / standard deviation** ($\sigma_i$), then scales them to a 1-year view using **252 trading days**:
  - Annual Return = $\text{Daily Mean} \times 252$
  - Annual Risk = $\text{Daily Std Dev} \times \sqrt{252}$

### C. Covariance & Correlation (`calculate_covariance_and_correlation`)
- **Covariance ($\boldsymbol{\Sigma}$):** Measures how two stocks move together.
- **Correlation ($\mathbf{P}$):** Scales covariance to a clean number between **$-1$** and **$+1$**:
  - **$+1.0$:** Stocks move in lockstep (no risk reduction).
  - **$0.0$:** Stocks move independently.
  - **$-1.0$:** Stocks move in opposite directions (strongest risk reduction).
- Tab 2 displays both tables and a **Correlation Heatmap** so you can spot which stocks balance each other out.

### D. Portfolio Math Using Matrix Operations (`compute_portfolio_metrics`)
- Your sidebar weights (%) are normalized so they always add up to $100\%$ (vector $\mathbf{w}$).
- **Portfolio Expected Return:**
  $$\mathbb{E}[R_p] = \mathbf{w}^T \boldsymbol{\mu}$$
- **Portfolio Variance & Risk:**
  $$\sigma_p^2 = \mathbf{w}^T \boldsymbol{\Sigma} \mathbf{w}, \qquad \sigma_p = \sqrt{\sigma_p^2}$$
- **Normality Check (`check_normality`):** Uses the **Shapiro-Wilk test** ($\alpha = 0.05$) along with a histogram and **Q-Q plot** to check if returns match a normal bell curve. Real stock returns often fail this check because markets have sudden spikes and crashes (**fat tails**).

### E. 1-Year Monte Carlo Simulation (`run_monte_carlo_simulation`)
- Simulates **10,000 to 50,000** possible 1-year futures (252 trading days each).
- Uses **Cholesky decomposition** ($\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^T$) so simulated stocks still move together realistically:
  $$\mathbf{R}_t = \boldsymbol{\mu} + \mathbf{L}\mathbf{Z}_t$$
- Compounds daily portfolio returns across all 252 days and reports:
  - **Mean & Median 1-Year Return**
  - **Chance of Any Loss** ($< 0\%$)
  - **Chance of Loss Above Your Threshold** (adjustable slider in the sidebar)
  - **95% Value at Risk (VaR):** The 5th percentile worst-case outcome.

### F. Proof of Diversification (Tab 5)
- Compares the **Unmixed Average Risk** ($\sum w_i \sigma_i$) against the **Actual Portfolio Risk** ($\sigma_p$).
- Because real stocks have correlations less than $+1$, the actual portfolio risk is always lower than the simple average — proving mathematically why mixing assets reduces risk.

---

## 5. Libraries Used (`requirements.txt`)

| Library | What It Does |
|---|---|
| **Streamlit** | Builds the interactive web dashboard |
| **Pandas** | Reads CSV files and handles price/return tables |
| **NumPy** | Performs matrix math, Cholesky decomposition, and simulations |
| **Matplotlib** | Draws the correlation heatmap, Q-Q plot, and simulation histogram |
| **SciPy** | Runs the Shapiro-Wilk normality test and normal distribution fit |
