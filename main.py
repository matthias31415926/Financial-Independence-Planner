import sys
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit import runtime
from streamlit.web import cli as stcli

HISTORICAL_RETURNS = [
    -1.98, 19.56, 23.55, -14.51, -24.48, 34.50, 14.71, 5.00, 18.22, 12.67,
    27.72, -3.30, 11.27, 23.28, 5.77, 41.77, 42.80, 16.76, 23.95, 17.19,
    -16.52, 18.97, -4.66, 23.13, 5.58, 21.32, 14.00, 16.23, 24.80, 25.34,
    -12.92, -16.52, -19.54, 33.76, 15.25, 10.02, 20.65, 9.57, -40.33, 30.79,
    12.34, -5.02, 16.54, 27.37, 5.50, -0.32, 8.15, 23.07, -8.20, 28.40,
    16.50, 22.35, -17.73, 24.42, 19.19, 21.60
]

DEFAULT_ETF_CAPITAL = 500000


def format_sig3(val, unit="€"):
    """Formats numbers to 3 significant figures with k/M suffixes (e.g., 22.3 k € or 1.21 M €)."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    if val == 0:
        return f"0 {unit}".strip()

    sign = "-" if val < 0 else ""
    abs_val = abs(val)

    if abs_val >= 1e6:
        scaled = abs_val / 1e6
        suffix = "M"
    elif abs_val >= 1e3:
        scaled = abs_val / 1e3
        suffix = "k"
    else:
        scaled = abs_val
        suffix = ""

    mag = math.floor(math.log10(scaled)) if scaled > 0 else 0
    decimals = max(0, 2 - mag)
    formatted = f"{scaled:.{decimals}f}"

    if float(formatted) >= 1000 and suffix == "k":
        scaled = abs_val / 1e6
        suffix = "M"
        mag = math.floor(math.log10(scaled)) if scaled > 0 else 0
        decimals = max(0, 2 - mag)
        formatted = f"{scaled:.{decimals}f}"

    res = f"{sign}{formatted} {suffix}".strip()
    if unit:
        res = f"{res} {unit}".strip()
    return res


def sample_returns(rng, hist_arr, n_sims, n_years, method, block_len):
    """Generates (n_sims, n_years) annual return matrix via IID or circular Block Bootstrap."""
    if method == "Single Years (IID)":
        idx = rng.integers(0, len(hist_arr), size=(n_sims, n_years))
        return hist_arr[idx]

    b = max(1, min(int(block_len), n_years))
    n_blocks = int(math.ceil(n_years / b))
    starts = rng.integers(0, len(hist_arr), size=(n_sims, n_blocks))
    offsets = np.arange(b)[None, None, :]
    block_idx = (starts[:, :, None] + offsets) % len(hist_arr)
    return hist_arr[block_idx].reshape(n_sims, n_blocks * b)[:, :n_years]


def run_withdrawal_simulation(
    initial_capital,
    monthly_withdrawal,
    inflation_pct,
    n_years,
    n_sims,
    method,
    block_len,
    use_cash_buffer=False,
    buffer_years=3,
    down_threshold_pct=0.0,
    seed=42
):
    """Simulates multi-year portfolio trajectories with down-threshold buffer & ATH catch-up."""
    rng = np.random.default_rng(seed)
    hist_arr = np.array(HISTORICAL_RETURNS, dtype=float) / 100.0
    sim_returns = sample_returns(rng, hist_arr, n_sims, n_years, method, block_len)

    infl = float(inflation_pct) / 100.0
    base_annual_wd = float(monthly_withdrawal) * 12.0
    threshold_ret = -abs(float(down_threshold_pct)) / 100.0
    max_buf_yrs = max(1, int(buffer_years))

    trajectories = np.zeros((n_sims, n_years + 1), dtype=float)
    trajectories[:, 0] = float(initial_capital)

    balances = np.full(n_sims, float(initial_capital), dtype=float)
    peak_balance = np.full(n_sims, float(initial_capital), dtype=float)
    deferred_wd = np.zeros(n_sims, dtype=float)
    buffer_active = np.zeros(n_sims, dtype=bool)
    buffer_yrs_used = np.zeros(n_sims, dtype=int)

    for y in range(n_years):
        annual_wd_y = base_annual_wd * ((1.0 + infl) ** y)
        r_y = sim_returns[:, y]

        if use_cash_buffer:
            # Skip regular withdrawal when buffer is active and buffer years remain
            skip_now = buffer_active & (buffer_yrs_used < max_buf_yrs)
            deferred_wd = np.where(skip_now, deferred_wd + annual_wd_y, deferred_wd)
            buffer_yrs_used = np.where(skip_now, buffer_yrs_used + 1, buffer_yrs_used)
            wd_this_year = np.where(skip_now, 0.0, annual_wd_y)

            # Funds stay invested during the year
            balances = np.maximum(0.0, balances * (1.0 + r_y) - wd_this_year)

            # Check if portfolio reached a new all-time high after this year's return & withdrawal
            hit_ath = balances > peak_balance
            peak_balance = np.maximum(peak_balance, balances)

            # Catch up all deferred withdrawals at next ATH or when buffer years run out
            buffer_expired = buffer_active & (buffer_yrs_used >= max_buf_yrs)
            catchup_event = buffer_active & (hit_ath | buffer_expired) & (deferred_wd > 0.0)
            catchup_amt = np.where(catchup_event, np.minimum(balances, deferred_wd), 0.0)
            balances = np.maximum(0.0, balances - catchup_amt)
            deferred_wd = np.where(catchup_event, 0.0, deferred_wd)

            # Deactivate buffer upon hitting a new ATH or exhausting buffer years
            buffer_active = np.where(hit_ath | buffer_expired, False, buffer_active)

            # Activate buffer if this year's return is worse than -down_threshold_pct
            triggered = r_y < threshold_ret
            newly_triggered = triggered & (~buffer_active)
            buffer_active = np.where(newly_triggered, True, buffer_active)
            buffer_yrs_used = np.where(newly_triggered, 0, buffer_yrs_used)
        else:
            balances = np.maximum(0.0, (balances - annual_wd_y) * (1.0 + r_y))

        trajectories[:, y + 1] = balances

    success_rate = float(np.mean(trajectories[:, -1] > 0.0) * 100.0)
    pct_trajectories = {
        5: np.percentile(trajectories, 5, axis=0),
        25: np.percentile(trajectories, 25, axis=0),
        50: np.percentile(trajectories, 50, axis=0),
        75: np.percentile(trajectories, 75, axis=0),
        95: np.percentile(trajectories, 95, axis=0),
    }
    ending_values = trajectories[:, -1]

    return success_rate, pct_trajectories, ending_values


def main():
    st.set_page_config(
        page_title="FI Planner",
        page_icon="🚀",
        layout="wide"
    )

    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 2.25rem;
                padding-bottom: 0.75rem;
            }
            div[data-testid="stVerticalBlock"] {
                gap: 0.45rem;
            }
            h1 {
                padding-top: 0.25rem;
                margin-bottom: 0.15rem;
                line-height: 1.2;
            }
            div.stButton > button {
                background-color: #16a34a;
                color: #ffffff;
                font-weight: 700;
                border: none;
                border-radius: 0.5rem;
                padding: 0.55rem 0.9rem;
            }
            div.stButton > button:hover {
                background-color: #15803d;
                color: #ffffff;
            }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.title("🚀 Financial Independence Planner")
    st.caption(
        "Plan your financial future with this simple tool:  \n"
        "1. Estimate monthly expenses → 2. Test long-term portfolio survival across historical scenarios."
    )

    if "mc_monthly_wd" not in st.session_state:
        st.session_state["mc_monthly_wd"] = 2000

    tab_cf, tab_mc = st.tabs([
        "💳 1. Cashflow",
        "🎲 2. Monte Carlo Simulation"
    ])

    with tab_cf:
        default_expenses_fi = pd.DataFrame({
            "Category": [
                "Rent",
                "Food",
                "Health Insurance",
                "Car-sharing",
                "Sport",
                "Other",
                "Phone",
                "GEZ",
                "Streaming",
                "Liability Insurance"
            ],
            "Amount (€)": [950, 300, 300, 50, 50, 50, 20, 19, 15, 3]
        })

        c_table, c_pie = st.columns([1, 1])

        with c_table:
            st.write("#### 📤 Monthly Expenses")
            table_height = (len(default_expenses_fi) + 4) * 35
            edited_expenses = st.data_editor(
                default_expenses_fi,
                key="editor_expenses_fi",
                num_rows="dynamic",
                hide_index=True,
                height=table_height
            )
            total_monthly_expenses = float(edited_expenses["Amount (€)"].fillna(0).sum())

        with c_pie:
            fig_exp_pie = go.Figure(data=[go.Pie(
                labels=edited_expenses["Category"],
                values=edited_expenses["Amount (€)"].fillna(0),
                hole=0.48,
                marker=dict(colors=[
                    "#3186ff", "#0ebc5f", "#ff9900", "#969dff", "#ff5a59",
                    "#ffdb0f", "#ff88d3", "#a0a0a0", "#727676", "#4cc9f0"
                ])
            )])
            fig_exp_pie.update_layout(
                height=500,
                margin=dict(l=10, r=10, t=15, b=10),
                annotations=[
                    dict(
                        text=f"<b>{format_sig3(total_monthly_expenses)}</b><br><span style='font-size:11px'>/ month</span>",
                        x=0.5,
                        y=0.5,
                        font_size=15,
                        showarrow=False
                    )
                ]
            )
            st.plotly_chart(fig_exp_pie, width="stretch")

            _, btn_right = st.columns([1, 1])
            with btn_right:
                if st.button(
                    f"Use Expenses ({int(round(total_monthly_expenses))} €/mo) for Simulation",
                    use_container_width=True
                ):
                    st.session_state["mc_monthly_wd"] = int(round(total_monthly_expenses))
                    st.success(f"Withdrawal set to {int(round(total_monthly_expenses))} €/mo.")

    with tab_mc:
        panel_left, view_right = st.columns([1, 2.3], gap="medium")

        with panel_left:
            st.markdown("#### ⚙️ Parameters")
            mc_start_2029 = st.number_input(
                "Portfolio value (€)",
                min_value=0,
                max_value=10000000,
                value=DEFAULT_ETF_CAPITAL,
                step=10000,
                key="mc_start_2029"
            )
            mc_monthly_wd = st.number_input(
                "Monthly withdrawal (€/mo, inflation-adjusted)",
                min_value=0,
                max_value=50000,
                step=100,
                key="mc_monthly_wd"
            )
            p_sub1, p_sub2 = st.columns(2)
            with p_sub1:
                mc_inflation = st.number_input(
                    "Inflation (% p.a.)",
                    min_value=0.0,
                    max_value=15.0,
                    value=2.0,
                    step=0.25,
                    key="mc_inflation"
                )
            with p_sub2:
                mc_years = st.number_input(
                    "Years",
                    min_value=5,
                    max_value=90,
                    value=70,
                    step=1,
                    key="mc_years"
                )

            mc_method = st.selectbox(
                "Sampling method",
                options=["Block Bootstrap", "Single Years (IID)"],
                index=0,
                key="mc_method"
            )
            mc_block_len = st.slider(
                "Block length (years)",
                min_value=2,
                max_value=20,
                value=10,
                step=1,
                disabled=(mc_method != "Block Bootstrap"),
                key="mc_block_len"
            )
            mc_sims = st.selectbox(
                "Simulations",
                options=[5000, 10000, 25000, 50000],
                index=1,
                key="mc_sims"
            )

            st.markdown("#### 🛡️ Cash Buffer Rule")
            mc_use_buffer = st.checkbox(
                "Enable buffer after down year (catch up at ATH or buffer end)",
                value=False,
                key="mc_use_buffer"
            )
            b_sub1, b_sub2 = st.columns(2)
            with b_sub1:
                mc_buffer_years = st.number_input(
                    "Buffer years",
                    min_value=1,
                    max_value=10,
                    value=3,
                    step=1,
                    disabled=not mc_use_buffer,
                    key="mc_buffer_years"
                )
            with b_sub2:
                mc_down_threshold = st.number_input(
                    "Down threshold (%)",
                    min_value=0.0,
                    max_value=60.0,
                    value=0.0,
                    step=5.0,
                    disabled=not mc_use_buffer,
                    key="mc_down_threshold"
                )

        success_rate, pct_trajectories, ending_vals = run_withdrawal_simulation(
            initial_capital=mc_start_2029,
            monthly_withdrawal=mc_monthly_wd,
            inflation_pct=mc_inflation,
            n_years=int(mc_years),
            n_sims=int(mc_sims),
            method=mc_method,
            block_len=int(mc_block_len),
            use_cash_buffer=bool(mc_use_buffer),
            buffer_years=int(mc_buffer_years),
            down_threshold_pct=float(mc_down_threshold),
            seed=42
        )

        median_ending = float(pct_trajectories[50][-1])
        end_year = 2029 + int(mc_years)
        sim_years = [str(2029 + i) for i in range(int(mc_years) + 1)]

        with view_right:
            sub_traj, sub_hist = st.tabs([
                "📈 Trajectories",
                "📊 Histogram"
            ])

            with sub_traj:
                fig_traj = go.Figure()
                traj_styles = [
                    (95, "95th Percentile", "#969dff", "dot", 2.0),
                    (75, "75th Percentile", "#0ebc5f", "solid", 2.5),
                    (50, "Median (50th)", "#3186ff", "solid", 3.0),
                    (25, "25th Percentile", "#ff9900", "solid", 2.2),
                    (5, "5th Percentile", "#de2d29", "dash", 2.5),
                ]
                for p_key, label, color, dash, width in traj_styles:
                    fig_traj.add_trace(go.Scatter(
                        x=sim_years,
                        y=pct_trajectories[p_key],
                        name=label,
                        mode="lines",
                        line=dict(color=color, width=width, dash=dash)
                    ))

                buffer_tag = (
                    f" | Buffer: {int(mc_buffer_years)}y < -{mc_down_threshold:g}%"
                    if mc_use_buffer else ""
                )
                fig_traj.update_layout(
                    title=(
                        f"Portfolio Trajectories"
                        + (f" ({mc_block_len}y blocks)" if mc_method == "Block Bootstrap" else "")
                        + buffer_tag
                    ),
                    xaxis_title="Year",
                    yaxis_title="Value (€)",
                    height=450,
                    separators=".,",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                    margin=dict(l=15, r=15, t=75, b=15)
                )
                fig_traj.update_traces(hovertemplate="%{y:,.0f} €<extra>%{fullData.name}</extra>")
                st.plotly_chart(fig_traj, width="stretch")

                o1, o2 = st.columns(2)
                o1.metric("Success Probability (> 0 €)", f"{success_rate:.1f}%")
                o2.metric("Median Ending Value", format_sig3(median_ending))

            with sub_hist:
                min_bin_count = 0.01 * int(mc_sims)
                counts, bin_edges = np.histogram(ending_vals, bins=100)
                qualifying_bins = np.where(counts >= min_bin_count)[0]

                if len(qualifying_bins) > 0:
                    last_q_idx = int(qualifying_bins[-1])
                    bin_start = float(bin_edges[0])
                    bin_end = float(bin_edges[last_q_idx + 1])
                    bin_size = float(bin_edges[1] - bin_edges[0])
                    filtered_end = ending_vals[ending_vals <= bin_end]
                else:
                    bin_start = float(np.min(ending_vals))
                    bin_end = float(np.max(ending_vals))
                    bin_size = float((bin_end - bin_start) / 30.0) if bin_end > bin_start else 1.0
                    filtered_end = ending_vals

                fig_end = go.Figure()
                fig_end.add_trace(go.Histogram(
                    x=filtered_end,
                    xbins=dict(start=bin_start, end=bin_end, size=bin_size),
                    name="Frequency",
                    marker=dict(color="#3186ff", line=dict(color="#1f1f1f", width=0.5)),
                    opacity=0.82
                ))

                if median_ending <= bin_end:
                    fig_end.add_vline(
                        x=median_ending,
                        line_width=2,
                        line_dash="dash",
                        line_color="#0ebc5f",
                        annotation_text=f"Median: {format_sig3(median_ending)}",
                        annotation_position="top right",
                        annotation_font_size=11
                    )

                fig_end.update_layout(
                    title=f"Ending Portfolio Distribution in {end_year} (Bins < 1% of Runs Excluded)",
                    xaxis_title="Ending Value (€)",
                    xaxis_range=[bin_start, bin_end],
                    yaxis_title="Scenarios",
                    height=450,
                    separators=".,",
                    margin=dict(l=15, r=15, t=48, b=15),
                    showlegend=False
                )
                st.plotly_chart(fig_end, width="stretch")

                h1, h2 = st.columns(2)
                h1.metric("Success Probability (> 0 €)", f"{success_rate:.1f}%")
                h2.metric("Median Ending Value", format_sig3(median_ending))


if __name__ == "__main__":
    if not runtime.exists():
        sys.argv = ["streamlit", "run", __file__]
        sys.exit(stcli.main())
    else:
        main()
else:
    main()
