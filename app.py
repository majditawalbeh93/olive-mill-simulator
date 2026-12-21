import streamlit as st
import pandas as pd
import plotly.express as px
from olive_mill_simpy import run_simulation

st.set_page_config(page_title="Olive Mill DES Simulator (G04)", layout="wide")

st.title("🫒 Olive Mill Discrete-Event Simulation (DES) Dashboard")
st.caption("Ajloun National University | Modeling and Simulation (315330) — Group 4")

# Sidebar controls
st.sidebar.header("Simulation Parameters")
policy = st.sidebar.selectbox("Scheduling Policy", ["FIFO", "SPT", "APPOINTMENTS", "HYBRID"], index=3)
n_lines = st.sidebar.slider("Pressing Lines (c)", min_value=1, max_value=4, value=2)
rate_mult = st.sidebar.slider("Demand Multiplier (Arrival Rate)", 0.70, 1.30, 1.00, 0.05)
n_reps = st.sidebar.slider("Number of Replications (CRN)", 5, 30, 10)

if st.sidebar.button("Run Simulation", type="primary"):
    with st.spinner("Running SimPy discrete-event simulation..."):
        fifo_runs, pol_runs = [], []
        last_df = None
        for s in range(300, 300 + n_reps):
            f_sum, _ = run_simulation(seed=s, policy="FIFO", n_press_lines=2, rate_multiplier=rate_mult)
            p_sum, df_det = run_simulation(seed=s, policy=policy, n_press_lines=n_lines, rate_multiplier=rate_mult)
            fifo_runs.append(f_sum)
            pol_runs.append(p_sum)
            last_df = df_det

        df_f = pd.DataFrame(fifo_runs)
        df_p = pd.DataFrame(pol_runs)

        base_wait = df_f["avg_wait_min"].mean()
        curr_wait = df_p["avg_wait_min"].mean()
        reduction = ((base_wait - curr_wait) / base_wait) * 100.0
        util = df_p["press_util_pct"].mean()
        risk60 = df_p["pct_over_60m"].mean()

        # KPI Cards
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Avg Waiting Time", f"{curr_wait:.2f} min", f"{-reduction:+.1f}% vs FIFO")
        c2.metric("Pressing Utilization", f"{util:.1f}%", "Target >= 85%")
        c3.metric("Fermentation Risk (>60m)", f"{risk60:.1f}%")
        c4.metric("Target Status (-35% Wait)", "PASS" if reduction >= 35 else "BELOW TARGET")

        # Charts
        col1, col2 = st.columns(2)
        with col1:
            fig_hist = px.histogram(
                last_df, x="total_wait", nbins=20,
                title=f"Waiting Time Distribution (Last Seed, {policy})",
                labels={"total_wait": "Total Waiting Time (min)"}
            )
            fig_hist.add_vline(x=60, line_dash="dash", line_color="red", annotation_text="60m Risk")
            st.plotly_chart(fig_hist, use_container_width=True)

        with col2:
            comp_df = pd.DataFrame({
                "Policy": ["FIFO Baseline (2 Lines)", f"{policy} ({n_lines} Lines)"],
                "Avg Wait (min)": [base_wait, curr_wait],
                "Utilization (%)": [df_f["press_util_pct"].mean(), util]
            })
            fig_bar = px.bar(comp_df, x="Policy", y="Avg Wait (min)", color="Policy",
                             title="Baseline vs. Selected Scenario")
            st.plotly_chart(fig_bar, use_container_width=True)

        st.subheader("Detailed Replication Results")
        st.dataframe(df_p, use_container_width=True)
        st.download_button(
            "Download Replication Results (CSV)",
            df_p.to_csv(index=False).encode("utf-8"),
            file_name=f"olive_mill_{policy}_results.csv",
            mime="text/csv"
        )
else:
    st.info("Adjust parameters in the sidebar and click **Run Simulation** to execute the SimPy model.")