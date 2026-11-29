"""
Portfolio Risk Analyser - Academic Mini Project
-----------------------------------------------
Tech Stack: Python, Pandas, NumPy, Matplotlib, SciPy, Streamlit.
Designed for college viva demonstrations with clean, modular, and beginner-friendly code.
"""

import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import streamlit as st

TRADING_DAYS = 252

# Set Streamlit page configuration
st.set_page_config(
    page_title="Portfolio Risk Analyser",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# 1. HELPER & CALCULATION FUNCTIONS
# -----------------------------------------------------------------------------

def generate_sample_dataset(n_days: int = TRADING_DAYS, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic daily closing prices for 6 sample stocks."""
    rng = np.random.default_rng(seed)
    assets = ["Stock_A", "Stock_B", "Stock_C", "Stock_D", "Stock_E", "Stock_F"]
    dates = pd.bdate_range(start="2025-01-01", periods=n_days).strftime("%Y-%m-%d")

    # Realistic sector correlations (tech, defensive, growth, hedge, staples)
    corr_matrix = np.array([
        [1.00,  0.72,  0.25,  0.65, -0.22,  0.45],
        [0.72,  1.00,  0.30,  0.58, -0.18,  0.40],
        [0.25,  0.30,  1.00,  0.15,  0.10,  0.55],
        [0.65,  0.58,  0.15,  1.00, -0.30,  0.35],
        [-0.22, -0.18, 0.10, -0.30,  1.00,  0.05],
        [0.45,  0.40,  0.55,  0.35,  0.05,  1.00],
    ])

    daily_vols = np.array([0.20, 0.22, 0.12, 0.28, 0.08, 0.16]) / np.sqrt(TRADING_DAYS)
    daily_means = np.array([0.11, 0.13, 0.05, 0.15, 0.03, 0.08]) / TRADING_DAYS
    cov_matrix = np.outer(daily_vols, daily_vols) * corr_matrix

    cholesky_l = np.linalg.cholesky(cov_matrix)
    raw_shocks = rng.normal(0, 1, size=(n_days, len(assets)))
    shocks = (raw_shocks - raw_shocks.mean(axis=0)) / raw_shocks.std(axis=0)
    simulated_returns = daily_means + (shocks @ cholesky_l.T)

    base_prices = np.array([100.0, 105.0, 98.0, 120.0, 110.0, 95.0])
    growth_factors = np.vstack([np.ones((1, len(assets))), 1.0 + simulated_returns[1:]])
    prices = base_prices * np.cumprod(growth_factors, axis=0)

    df = pd.DataFrame(np.round(prices, 2), columns=assets)
    df.insert(0, "Date", dates)
    return df


def calculate_daily_returns(price_df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily percentage returns: (Price_t - Price_{t-1}) / Price_{t-1}."""
    return price_df.select_dtypes(include=[np.number]).pct_change().dropna()


def calculate_asset_statistics(returns_df: pd.DataFrame):
    """Compute daily and annualised mean return & volatility for each asset."""
    mean_returns = returns_df.mean()
    std_returns = returns_df.std()
    summary = pd.DataFrame({
        "Mean Daily Return": mean_returns,
        "Daily Std Dev (Risk)": std_returns,
        "Annualised Return (252d)": mean_returns * TRADING_DAYS,
        "Annualised Volatility (252d)": std_returns * np.sqrt(TRADING_DAYS),
    })
    return summary, mean_returns, std_returns


def calculate_covariance_and_correlation(returns_df: pd.DataFrame):
    """Compute the Covariance Matrix (Sigma) and Correlation Matrix (P)."""
    return returns_df.cov(), returns_df.corr()


def compute_portfolio_metrics(weights: np.ndarray, mu: np.ndarray, sigma: np.ndarray):
    """Compute portfolio return (w^T mu) and variance (w^T Sigma w) via matrix algebra."""
    w = np.asarray(weights, dtype=float)
    mu_vec = np.asarray(mu, dtype=float)
    cov_mat = np.asarray(sigma, dtype=float)

    expected_daily_return = float(w.T @ mu_vec)
    daily_variance = float(w.T @ cov_mat @ w)
    daily_std = math.sqrt(max(0.0, daily_variance))

    return {
        "expected_daily_return": expected_daily_return,
        "daily_variance": daily_variance,
        "daily_std": daily_std,
        "annualised_return": expected_daily_return * TRADING_DAYS,
        "annualised_volatility": daily_std * math.sqrt(TRADING_DAYS),
    }


@st.cache_data(show_spinner=False)
def run_monte_carlo_simulation(
    mu: np.ndarray,
    sigma: np.ndarray,
    weights: np.ndarray,
    num_simulations: int = 10000,
    trading_days: int = TRADING_DAYS,
    seed: int = 42,
) -> np.ndarray:
    """Simulate 1-year correlated portfolio returns using Cholesky decomposition."""
    rng = np.random.default_rng(seed)
    w = np.asarray(weights, dtype=float).ravel()
    mu_vec = np.asarray(mu, dtype=float).ravel()
    cov_mat = np.asarray(sigma, dtype=float)

    try:
        cholesky_l = np.linalg.cholesky(cov_mat)
    except np.linalg.LinAlgError:
        cholesky_l = np.linalg.cholesky(cov_mat + 1e-8 * np.eye(len(w)))

    shocks = rng.normal(0.0, 1.0, size=(num_simulations, trading_days, len(w)))
    correlated_returns = mu_vec + (shocks @ cholesky_l.T)
    portfolio_daily_returns = correlated_returns @ w

    return np.prod(1.0 + portfolio_daily_returns, axis=1) - 1.0


def check_normality(data_series: np.ndarray):
    """Run Shapiro-Wilk normality test (capped at 5,000 samples per SciPy)."""
    sample = data_series[:5000] if len(data_series) > 5000 else data_series
    return stats.shapiro(sample)


def validate_and_process_dataset(df: pd.DataFrame):
    """Validate Date column, chronological order, 4-6 numeric assets, and positive prices."""
    date_col = next(
        (c for c in df.columns if "date" in c.lower() or "time" in c.lower()),
        None,
    )
    if not date_col:
        return False, "Dataset must contain a 'Date' column.", None, None, {}

    try:
        df[date_col] = pd.to_datetime(df[date_col])
    except Exception as e:
        return False, f"Failed to parse Date column: {e}", None, None, {}

    dupes = int(df[date_col].duplicated().sum())
    if dupes > 0:
        df = df.drop_duplicates(subset=[date_col])

    df = df.sort_values(by=date_col).reset_index(drop=True)
    numeric_cols = [
        c for c in df.columns if c != date_col and pd.api.types.is_numeric_dtype(df[c])
    ]

    if len(numeric_cols) < 4:
        return False, f"Dataset must contain at least 4 numeric asset columns. Found: {len(numeric_cols)}", None, None, {}
    numeric_cols = numeric_cols[:6]

    if int((df[numeric_cols] <= 0).sum().sum()) > 0:
        return False, "Dataset contains non-positive price values.", None, None, {}

    missing_count = int(df[numeric_cols].isna().sum().sum())
    if missing_count > 0:
        df = df.dropna(subset=numeric_cols).reset_index(drop=True)

    validation_info = {
        "date_col": date_col,
        "start_date": df[date_col].min().strftime("%Y-%m-%d"),
        "end_date": df[date_col].max().strftime("%Y-%m-%d"),
        "trading_days": len(df),
        "num_assets": len(numeric_cols),
        "asset_names": numeric_cols,
        "missing_values": missing_count,
        "duplicates_dropped": dupes,
    }
    return True, "Dataset validated successfully.", df, numeric_cols, validation_info


def load_price_data(data_option: str, uploaded_file=None):
    """Load price DataFrame from Real NSE CSV, user upload, or fallback sample."""
    real_csv_path = "data/real_nse_stock_prices.csv"

    if data_option == "Upload Custom CSV" and uploaded_file is not None:
        return pd.read_csv(uploaded_file), False

    if data_option == "Load sample_prices.csv (Fallback)":
        try:
            return pd.read_csv("sample_prices.csv"), False
        except Exception:
            return generate_sample_dataset(), False

    try:
        return pd.read_csv(real_csv_path), True
    except Exception:
        return generate_sample_dataset(), False


# -----------------------------------------------------------------------------
# 2. STREAMLIT APPLICATION USER INTERFACE
# -----------------------------------------------------------------------------

def inject_clean_styles():
    """Apply a fresh white, airy, card-separated visual style."""
    st.markdown(
        """
        <style>
        /* Fresh white canvas & generous breathing room */
        .stApp {
            background-color: #FFFFFF;
            color: #0F172A;
        }
        .block-container {
            padding-top: 2.5rem;
            padding-bottom: 3rem;
            padding-left: 2.5rem;
            padding-right: 2.5rem;
            max-width: 1200px;
        }

        /* Clean, airy sidebar */
        section[data-testid="stSidebar"] {
            background-color: #F8FAFC;
            border-right: 1px solid #E2E8F0;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 2rem;
            padding-left: 1.25rem;
            padding-right: 1.25rem;
        }

        /* Separated card containers */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 14px !important;
            padding: 1.25rem 1.4rem !important;
            margin-bottom: 1.15rem !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }

        /* Metric cards */
        div[data-testid="stMetric"] {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.9rem 1.1rem;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.85rem;
            color: #475569;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.5rem;
            font-weight: 600;
            color: #0F172A;
        }

        /* Airy tabs */
        div[data-baseweb="tab-list"] {
            gap: 0.75rem;
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 0.35rem;
            margin-bottom: 1.5rem;
        }
        button[data-baseweb="tab"] {
            border-radius: 8px !important;
            padding: 0.55rem 1rem !important;
            font-weight: 500 !important;
            color: #475569 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            background-color: #EFF6FF !important;
            color: #1D4ED8 !important;
        }

        /* Clean headings */
        h1 {
            font-weight: 700 !important;
            letter-spacing: -0.02em;
            margin-bottom: 0.25rem !important;
        }
        h2, h3 {
            font-weight: 600 !important;
            color: #0F172A !important;
            margin-top: 0.25rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_clean_axes(ax):
    """Apply clean white background and subtle spines to Matplotlib axes."""
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155")


def main():
    inject_clean_styles()

    # Minimal Header
    st.title("Portfolio Risk Analyser")
    st.caption(
        "Project 7 · Educational tool for portfolio mathematics & risk analysis (not investment advice)"
    )
    st.write("")

    # --- SIDEBAR CONFIGURATION ---
    st.sidebar.header("Configuration")

    with st.sidebar.container(border=True):
        st.markdown("**1. Data Source**")
        data_option = st.radio(
            "Data Source",
            ("Real NSE Market Data (Default)", "Upload Custom CSV", "Load sample_prices.csv (Fallback)"),
            index=0,
            label_visibility="collapsed"
        )
        uploaded_file = (
            st.file_uploader(
                "Upload Closing Prices (CSV)",
                type=["csv"],
                help="Needs a Date column and 4–6 numeric asset columns.",
            )
            if data_option == "Upload Custom CSV"
            else None
        )

    try:
        price_df, is_real_data = load_price_data(data_option, uploaded_file)
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        st.stop()

    # Dataset Validation and Processing
    valid, val_msg, clean_df, numeric_cols, val_info = validate_and_process_dataset(price_df)
    if not valid:
        st.error(f"Data Validation Error: {val_msg}")
        st.stop()

    price_df = clean_df
    date_col = val_info["date_col"]

    # Portfolio Weights Selection in Sidebar
    with st.sidebar.container(border=True):
        st.markdown("**2. Portfolio Weights (%)**")
        st.caption("Automatically normalized to 100%.")

        raw_weights = []
        default_equal_weight = 100.0 / len(numeric_cols)

        for asset in numeric_cols:
            w_val = st.number_input(
                asset,
                min_value=0.0,
                max_value=100.0,
                value=float(round(default_equal_weight, 2)),
                step=1.0,
                key=f"weight_{asset}"
            )
            raw_weights.append(w_val)

        total_raw_weight = sum(raw_weights)
        if total_raw_weight == 0:
            st.error("Total weight cannot be zero. Using equal weights.")
            normalized_weights = np.ones(len(numeric_cols)) / len(numeric_cols)
        else:
            normalized_weights = np.array(raw_weights) / total_raw_weight

        st.caption(f"Entered: {total_raw_weight:.1f}% → Normalized: 100.0%")

    # Monte Carlo Settings in Sidebar
    with st.sidebar.container(border=True):
        st.markdown("**3. Monte Carlo Settings**")
        mc_simulations = st.selectbox(
            "Simulations",
            [10000, 20000, 50000],
            index=0
        )
        loss_threshold_pct = st.slider(
            "Loss Threshold (%)",
            min_value=1.0,
            max_value=40.0,
            value=10.0,
            step=1.0
        )
        random_seed = st.number_input(
            "Random Seed",
            min_value=1,
            max_value=99999,
            value=42,
            step=1
        )

    # Compact Dataset Strip
    with st.container(border=True):
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Source", "Real NSE" if is_real_data else "Custom / Sample")
        b2.metric("Date Range", f"{val_info['start_date']} → {val_info['end_date']}")
        b3.metric("Trading Days", f"{val_info['trading_days']}")
        b4.metric("Assets", f"{val_info['num_assets']} stocks")

    st.write("")

    # -------------------------------------------------------------------------
    # CORE CALCULATIONS (From Real / Validated Dataset)
    # -------------------------------------------------------------------------
    returns_df = calculate_daily_returns(price_df[numeric_cols])
    stats_summary, mu_series, std_series = calculate_asset_statistics(returns_df)
    cov_matrix, corr_matrix = calculate_covariance_and_correlation(returns_df)

    mu_vector = mu_series.values
    cov_array = cov_matrix.values
    port_metrics = compute_portfolio_metrics(normalized_weights, mu_vector, cov_array)

    # -------------------------------------------------------------------------
    # TABBED INTERFACE
    # -------------------------------------------------------------------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. Data & Returns",
        "2. Covariance & Correlation",
        "3. Portfolio Math",
        "4. Monte Carlo",
        "5. Diversification"
    ])

    # =========================================================================
    # TAB 1: DATA & RETURNS
    # =========================================================================
    with tab1:
        if val_info.get("missing_values", 0) > 0:
            st.warning(f"{val_info.get('missing_values')} missing rows were removed during validation.")

        with st.container(border=True):
            st.subheader("Closing Prices (First 8 Days)")
            st.dataframe(price_df.head(8), use_container_width=True)

        with st.container(border=True):
            st.subheader("Daily Returns (First 8 Days)")
            st.latex(r"\text{daily\_return}_t = \frac{\text{Price}_t - \text{Price}_{t-1}}{\text{Price}_{t-1}}")
            st.dataframe(returns_df.head(8).style.format("{:.4%}"), use_container_width=True)

        with st.container(border=True):
            st.subheader("Individual Asset Summary")
            format_dict = {
                "Mean Daily Return": "{:.4%}",
                "Daily Std Dev (Risk)": "{:.4%}",
                "Annualised Return (252d)": "{:.2%}",
                "Annualised Volatility (252d)": "{:.2%}"
            }
            st.dataframe(stats_summary.style.format(format_dict), use_container_width=True)

        with st.container(border=True):
            st.subheader("Normalized Price Trajectory (Base = 100)")
            norm_prices = (price_df[numeric_cols] / price_df[numeric_cols].iloc[0]) * 100.0
            if date_col and date_col in price_df.columns:
                norm_prices.index = pd.to_datetime(price_df[date_col])
            st.line_chart(norm_prices)

    # =========================================================================
    # TAB 2: COVARIANCE & CORRELATION
    # =========================================================================
    with tab2:
        col_cov, col_corr = st.columns(2, gap="medium")

        with col_cov:
            with st.container(border=True):
                st.subheader("Covariance Matrix (Σ)")
                st.dataframe(cov_matrix.style.format("{:.6f}"), use_container_width=True)

        with col_corr:
            with st.container(border=True):
                st.subheader("Correlation Matrix (P)")
                st.dataframe(corr_matrix.style.format("{:.3f}"), use_container_width=True)

        with st.container(border=True):
            st.subheader("Correlation Heatmap")
            fig, ax = plt.subplots(figsize=(7, 4.6), facecolor="#FFFFFF")
            cax = ax.imshow(corr_matrix.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
            cbar = fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label("Correlation", fontsize=9)

            ax.set_xticks(range(len(numeric_cols)))
            ax.set_yticks(range(len(numeric_cols)))
            ax.set_xticklabels(numeric_cols, rotation=45, ha="right", fontsize=9)
            ax.set_yticklabels(numeric_cols, fontsize=9)

            for i in range(len(numeric_cols)):
                for j in range(len(numeric_cols)):
                    val = corr_matrix.iloc[i, j]
                    text_color = "white" if abs(val) > 0.55 else "#0F172A"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontweight="bold", fontsize=9)

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    # =========================================================================
    # TAB 3: PORTFOLIO MATHEMATICS
    # =========================================================================
    with tab3:
        with st.container(border=True):
            st.subheader("Portfolio Results")
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            m_col1.metric("Daily Return", f"{port_metrics['expected_daily_return']:.4%}")
            m_col2.metric("Daily Risk (Std Dev)", f"{port_metrics['daily_std']:.4%}")
            m_col3.metric("Annual Return (252d)", f"{port_metrics['annualised_return']:.2%}")
            m_col4.metric("Annual Risk (252d)", f"{port_metrics['annualised_volatility']:.2%}")
            st.caption(f"Daily Variance (wᵀ Σ w): {port_metrics['daily_variance']:.8f}")

        col_w, col_f = st.columns([1, 1.2], gap="medium")

        with col_w:
            with st.container(border=True):
                st.subheader("Portfolio Weights")
                weights_display = pd.DataFrame({
                    "Asset": numeric_cols,
                    "Raw (%)": raw_weights,
                    "Normalized": [f"{w * 100:.2f}%" for w in normalized_weights]
                })
                st.dataframe(weights_display, use_container_width=True, hide_index=True)

        with col_f:
            with st.container(border=True):
                st.subheader("Matrix Formulas")
                st.latex(r"\mathbb{E}[R_p] = \mathbf{w}^T \boldsymbol{\mu} \qquad \sigma_p^2 = \mathbf{w}^T \boldsymbol{\Sigma} \mathbf{w}")
                st.latex(r"\text{Annual Return} = \mathbb{E}[R_p] \times 252 \qquad \text{Annual Risk} = \sigma_p \times \sqrt{252}")

        with st.container(border=True):
            st.subheader("Normality Check (Shapiro-Wilk Test)")
            hist_portfolio_returns = (returns_df[numeric_cols].values @ normalized_weights)
            shapiro_stat, shapiro_p = check_normality(hist_portfolio_returns)

            norm_col1, norm_col2 = st.columns(2)
            norm_col1.metric("Shapiro-Wilk Statistic (W)", f"{shapiro_stat:.5f}")
            norm_col2.metric("p-value", f"{shapiro_p:.5e}")

            alpha = 0.05
            if shapiro_p < alpha:
                st.error(
                    f"p-value ({shapiro_p:.4e}) < {alpha} → Reject normality. "
                    "Historical returns show real-world fat tails / skewness."
                )
            else:
                st.success(
                    f"p-value ({shapiro_p:.4e}) ≥ {alpha} → Cannot reject normality at α = 0.05."
                )

            fig_norm, (ax_hist, ax_qq) = plt.subplots(1, 2, figsize=(10, 3.8), facecolor="#FFFFFF")

            ax_hist.hist(hist_portfolio_returns, bins=30, density=True, alpha=0.65, color="#3B82F6", edgecolor="white")
            fit_mu, fit_std = stats.norm.fit(hist_portfolio_returns)
            xmin, xmax = ax_hist.get_xlim()
            x_axis = np.linspace(xmin, xmax, 100)
            ax_hist.plot(x_axis, stats.norm.pdf(x_axis, fit_mu, fit_std), "#EF4444", linewidth=2, label="Normal Fit")
            ax_hist.set_title("Historical Daily Returns", fontsize=10)
            ax_hist.set_xlabel("Daily Return")
            ax_hist.set_ylabel("Density")
            ax_hist.legend(fontsize=8)
            style_clean_axes(ax_hist)

            stats.probplot(hist_portfolio_returns, dist="norm", plot=ax_qq)
            ax_qq.set_title("Normal Q-Q Plot", fontsize=10)
            ax_qq.get_lines()[0].set_markersize(3.5)
            ax_qq.get_lines()[0].set_color("#2563EB")
            ax_qq.get_lines()[1].set_color("#EF4444")
            style_clean_axes(ax_qq)

            fig_norm.tight_layout()
            st.pyplot(fig_norm)
            plt.close(fig_norm)

    # =========================================================================
    # TAB 4: MONTE CARLO SIMULATION
    # =========================================================================
    with tab4:
        with st.spinner(f"Running {mc_simulations:,} simulations..."):
            sim_annual_returns = run_monte_carlo_simulation(
                mu=mu_vector,
                sigma=cov_array,
                weights=normalized_weights,
                num_simulations=mc_simulations,
                trading_days=252,
                seed=random_seed
            )

        mean_sim_return = float(np.mean(sim_annual_returns))
        median_sim_return = float(np.median(sim_annual_returns))
        prob_any_loss = float(np.mean(sim_annual_returns < 0.0))
        prob_threshold_loss = float(np.mean(sim_annual_returns <= -(loss_threshold_pct / 100.0)))
        var_95 = float(np.percentile(sim_annual_returns, 5.0))

        with st.container(border=True):
            st.subheader(f"1-Year Simulation Summary ({mc_simulations:,} Runs)")
            mc_col1, mc_col2, mc_col3, mc_col4 = st.columns(4)
            mc_col1.metric("Mean Return", f"{mean_sim_return:.2%}")
            mc_col2.metric("Median Return", f"{median_sim_return:.2%}")
            mc_col3.metric("Chance of Any Loss", f"{prob_any_loss:.2%}")
            mc_col4.metric(f"Chance of Loss > {loss_threshold_pct:.0f}%", f"{prob_threshold_loss:.2%}")
            st.caption(f"95% Value at Risk (VaR): {var_95:.2%} (5th percentile outcome)")

        with st.container(border=True):
            st.subheader("Simulated 1-Year Return Distribution")
            fig_mc, ax_mc = plt.subplots(figsize=(9, 4.2), facecolor="#FFFFFF")
            _, _, patches = ax_mc.hist(
                sim_annual_returns * 100.0,
                bins=50,
                density=True,
                color="#3B82F6",
                alpha=0.75,
                edgecolor="white",
                linewidth=0.6
            )

            for patch in patches:
                if patch.get_x() + patch.get_width() <= -loss_threshold_pct:
                    patch.set_facecolor("#EF4444")
                elif patch.get_x() + patch.get_width() <= 0:
                    patch.set_facecolor("#F59E0B")

            ax_mc.axvline(mean_sim_return * 100.0, color="#10B981", linestyle="-", linewidth=2, label=f"Mean: {mean_sim_return:.1%}")
            ax_mc.axvline(0.0, color="#F59E0B", linestyle="--", linewidth=1.6, label="Break-Even (0%)")
            ax_mc.axvline(-loss_threshold_pct, color="#EF4444", linestyle=":", linewidth=2, label=f"Threshold: -{loss_threshold_pct:.0f}%")

            ax_mc.set_xlabel("1-Year Portfolio Return (%)", fontsize=10)
            ax_mc.set_ylabel("Density", fontsize=10)
            ax_mc.grid(axis="y", linestyle=":", alpha=0.4)
            ax_mc.legend(loc="upper right", fontsize=9, frameon=False)
            style_clean_axes(ax_mc)

            fig_mc.tight_layout()
            st.pyplot(fig_mc)
            plt.close(fig_mc)

        with st.container(border=True):
            st.subheader("Cholesky Simulation Method")
            st.markdown(
                "1. Factor covariance matrix: $\\boldsymbol{\\Sigma} = \\mathbf{L} \\mathbf{L}^T$\n"
                "2. Generate uncorrelated normal shocks $\\mathbf{Z}_t \\sim \\mathcal{N}(\\mathbf{0}, \\mathbf{I})$\n"
                "3. Correlated asset returns: $\\mathbf{R}_t = \\boldsymbol{\\mu} + \\mathbf{L} \\mathbf{Z}_t$\n"
                "4. Daily portfolio return: $r_{p,t} = \\mathbf{w}^T \\mathbf{R}_t$ compounded over 252 days"
            )

    # =========================================================================
    # TAB 5: CONCLUSION & DIVERSIFICATION
    # =========================================================================
    with tab5:
        weighted_avg_vol = float(np.sum(normalized_weights * (std_series.values * math.sqrt(252))))
        actual_port_vol = port_metrics["annualised_volatility"]
        diversification_reduction = weighted_avg_vol - actual_port_vol

        with st.container(border=True):
            st.subheader("Diversification Proof")
            col_div1, col_div2, col_div3 = st.columns(3)
            col_div1.metric("Unmixed Average Risk", f"{weighted_avg_vol:.2%}")
            col_div2.metric("Actual Portfolio Risk", f"{actual_port_vol:.2%}")
            col_div3.metric(
                "Risk Saved by Mixing",
                f"{diversification_reduction:.2%}",
                delta=f"-{diversification_reduction:.2%}",
                delta_color="inverse"
            )
            st.latex(r"\text{Var}(R_p) = \sum_{i=1}^n w_i^2 \sigma_i^2 + 2 \sum_{i < j} w_i w_j \rho_{ij} \sigma_i \sigma_j")
            st.markdown(
                f"Because assets are not perfectly correlated ($\\rho_{{ij}} < 1$), "
                f"actual portfolio risk (**{actual_port_vol:.2%}**) is **{diversification_reduction:.2%} lower** "
                f"than the weighted average risk (**{weighted_avg_vol:.2%}**)."
            )

        with st.container(border=True):
            st.subheader("Viva Q&A Reference")

            with st.expander("Q1: What does w.T @ Sigma @ w compute?"):
                st.markdown(
                    "It computes total portfolio variance $\\sigma_p^2$ by combining all individual variances "
                    "and pairwise asset covariances into a single scalar."
                )

            with st.expander("Q2: Why use Cholesky decomposition in Monte Carlo?"):
                st.markdown(
                    "Random generators produce independent numbers $\\mathbf{Z}$. Factoring "
                    "$\\boldsymbol{\\Sigma} = \\mathbf{L} \\mathbf{L}^T$ lets us compute $\\mathbf{L}\\mathbf{Z}$ "
                    "so simulated stocks move together with the true historical covariance."
                )

            with st.expander("Q3: What does Shapiro-Wilk p-value < 0.05 mean?"):
                st.markdown(
                    "We reject the null hypothesis that returns are normally distributed, showing that "
                    "real markets have fat tails or skewness."
                )

            with st.expander("Q4: Why scale daily return by 252 and volatility by sqrt(252)?"):
                st.markdown(
                    "A trading year has ~252 days. Mean and variance scale linearly with time ($252$), "
                    "so standard deviation (the square root of variance) scales by $\\sqrt{252}$."
                )


if __name__ == "__main__":
    main()
