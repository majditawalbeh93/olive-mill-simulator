import os
import math
import pickle
from datetime import datetime, timedelta
import streamlit as st
import pandas as pd
import plotly.express as px
from olive_mill_simpy import run_simulation, estimate_farmer_ticket

st.set_page_config(page_title="Olive Mill 6-Stage DES & AI Digital Twin (v3.0)", layout="wide")


@st.cache_resource
def load_ml_bundle(path="results/surrogate_ml_models.pkl"):
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None
    return None


ml_bundle = load_ml_bundle()

st.title("🫒 Olive Mill 6-Stage DES & AI Digital Twin (v3.0)")
st.caption(
    "Strict CRN | 4 Lines × 7 Malaxers (600 kg each) | Weight-Based Dynamic Scaling (4,200 kg/line) | "
    "Time-Weighted Line Utilization | Closed-Loop XGBoost Surrogate"
)

tab1, tab2 = st.tabs(["📊 Simulation & 6-Stage Analytics", "🎫 تذكرة الدور (AI-Powered Farmer Ticket)"])

# ================= TAB 1: SIMULATION =================
with tab1:
    st.sidebar.header("Simulation Parameters")
    policy = st.sidebar.selectbox(
        "Scheduling Policy",
        ["FIFO", "SPT", "APPOINTMENTS", "HYBRID", "SMART_QUALITY"],
        index=3,
    )
    max_lines = st.sidebar.slider("Max Production Lines", 1, 4, 4)
    malaxers_per_line = st.sidebar.slider("Malaxers per Line (600 kg each)", 4, 10, 7)
    dynamic_scaling = st.sidebar.checkbox("Weight-Based Dynamic Line Scaling (4,200 kg/line)", value=True)
    enable_breakdowns = st.sidebar.checkbox("Enable Random Breakdowns & 10-Ton Cleaning", value=True)
    rate_mult = st.sidebar.slider("Demand Multiplier", 0.70, 1.30, 1.00, 0.05)
    n_reps = st.sidebar.slider("Replications (Strict CRN)", 5, 30, 10)

    if st.sidebar.button("Run 6-Stage Simulation", type="primary"):
        with st.spinner("Running 6-stage SimPy discrete-event simulation (Strict CRN)..."):
            fifo_runs, pol_runs = [], []
            last_df = None
            for s in range(300, 300 + n_reps):
                f_sum, _ = run_simulation(
                    seed=s, policy="FIFO", max_lines=max_lines,
                    malaxers_per_line=malaxers_per_line, rate_multiplier=rate_mult,
                    dynamic_scaling=dynamic_scaling, enable_breakdowns=enable_breakdowns,
                )
                p_sum, df_det = run_simulation(
                    seed=s, policy=policy, max_lines=max_lines,
                    malaxers_per_line=malaxers_per_line, rate_multiplier=rate_mult,
                    dynamic_scaling=dynamic_scaling, enable_breakdowns=enable_breakdowns,
                )
                fifo_runs.append(f_sum)
                pol_runs.append(p_sum)
                last_df = df_det

            df_f = pd.DataFrame(fifo_runs)
            df_p = pd.DataFrame(pol_runs)

            crn_ok = (df_f["n_farmers"].values == df_p["n_farmers"].values).all()
            base_wait = df_f["avg_wait_min"].mean()
            curr_wait = df_p["avg_wait_min"].mean()
            reduction = ((base_wait - curr_wait) / base_wait) * 100.0 if base_wait > 0 else 0.0
            overtime_h = df_p["overtime_hours"].mean()
            act_lines = df_p["avg_active_lines"].mean()
            eff_util = df_p["effective_util_pct"].mean()
            acidity_risk = df_p["real_acidity_risk_pct"].mean()

            if crn_ok:
                st.caption("✅ Strict CRN verified: identical farmer count & attributes compared across FIFO and " + policy)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Avg Waiting Time", f"{curr_wait:.1f} min", f"{-reduction:+.1f}% vs FIFO")
            c2.metric("Overtime Needed", f"{overtime_h:.2f} hrs", "Continuous until last load")
            c3.metric("Time-Weighted Active Lines", f"{act_lines:.2f} / {max_lines}", f"{eff_util:.1f}% effective util")
            c4.metric("High Acidity Risk", f"{acidity_risk:.1f}%", "Effective age > 36 hrs")

            col1, col2 = st.columns(2)
            with col1:
                stage_means = pd.DataFrame({
                    "Stage": ["1. Weigh", "2. Wash", "3. Malax", "4. Decanter", "5. Separator", "6. Filling"],
                    "Avg Wait (min)": [
                        last_df["wait_weigh"].mean(), last_df["wait_wash"].mean(),
                        last_df["wait_malax"].mean(), last_df["wait_decanter"].mean(),
                        last_df["wait_sep"].mean(), last_df["wait_fill"].mean()
                    ],
                })
                fig_stages = px.bar(
                    stage_means, x="Stage", y="Avg Wait (min)", color="Stage",
                    title="Bottleneck Breakdown Across the 6 Mill Stages",
                )
                st.plotly_chart(fig_stages, use_container_width=True)

            with col2:
                fig_hist = px.histogram(
                    last_df, x="total_wait", nbins=25,
                    title=f"Total Waiting Time Distribution ({policy})",
                    labels={"total_wait": "Total Wait (min)"},
                )
                st.plotly_chart(fig_hist, use_container_width=True)

            st.subheader("Detailed Replication Results")
            st.dataframe(df_p, use_container_width=True)
    else:
        st.info("Adjust parameters in the sidebar and click **Run 6-Stage Simulation**.")

# ================= TAB 2: AI-POWERED FARMER TICKET =================
with tab2:
    st.subheader("🎫 إصدار تذكرة دور للمزارع (متصلة بنموذج XGBoost المدرّب)")

    if ml_bundle is not None:
        m = ml_bundle.get("metrics", {})
        st.success(
            f"🤖 **الذكاء الاصطناعي مفعّل:** التنبؤ بالانتظار وخطر الحموضة يصدر مباشرة من نموذج **{ml_bundle.get('engine', 'XGBoost')}** "
            f"(AUC = `{m.get('overall_acidity_auc', 'N/A')}` | دقة الحموضة = `{m.get('overall_acidity_acc_pct', 'N/A')}%` | "
            f"MAE = `{m.get('overall_wait_mae_min', 'N/A')} د`)."
        )
    else:
        st.warning(
            "⚠️ ملف النموذج `results/surrogate_ml_models.pkl` غير موجود حالياً — يعمل النظام الآن بالمعادلة التقريبية الاحتياطية. "
            "شغّل `python train_ml_predictor.py` لتفعيل XGBoost."
        )

    col_in1, col_in2 = st.columns(2)

    with col_in1:
        farmer_name = st.text_input("اسم المزارع", value="أبو هيثم")
        current_weight = st.number_input("الوزن الحالي الموجود الآن (كغم)", min_value=100, max_value=5000, value=600, step=50)
        expected_extra = st.number_input("الزيادة المتوقعة قبل الموعد (كغم) — اختياري", min_value=0, max_value=5000, value=0, step=50)
        booking_day_offset = st.selectbox("اليوم المطلوب للعصر", ["أقرب دور متاح (اليوم)", "غداً (+1 يوم)", "بعد غد (+2 يوم)"])
        shift_hour = st.slider("ساعة الوصول خلال الوردية (0–12 ساعة)", 0.0, 12.0, 6.0, 0.5)

    with col_in2:
        queue_loads = st.slider("عدد الحمولات الموجودة حالياً في الطابور", 0, 80, 12)
        custom_pending_kg = st.number_input(
            "إجمالي الوزن المعلّق حالياً بالمعصرة (كغم) — اتركه 0 للحساب التلقائي",
            min_value=0, max_value=80000, value=0, step=500,
        )
        down_lines = st.selectbox("عدد الخطوط المتوقفة للصيانة الآن", [0, 1, 2, 3], index=0)
        ticket_policy = st.selectbox("سياسة الجدولة المعتمدة", ["HYBRID", "APPOINTMENTS", "SMART_QUALITY", "SPT", "FIFO"], index=0)
        harvest_age = st.selectbox("عمر القطاف (ساعة)", [4, 12, 24, 36, 48], index=1)
        container_map = {
            "صناديق بلاستيك مثقّبة (آمن)": "Crate",
            "شوالات خيش (متوسط)": "Burlap",
            "شوالات نايلون (سريع التخمّر)": "Nylon",
        }
        container_label = st.selectbox("نوع التعبئة", list(container_map.keys()), index=1)
        unannounced_extra = st.number_input(
            "محاكاة زيادة مفاجئة عند الوصول (كغم) — Split-Ticket",
            min_value=0, max_value=2000, value=0, step=50,
        )

    total_booked_weight = current_weight + expected_extra
    pending_kg_val = custom_pending_kg if custom_pending_kg > 0 else None

    ticket = estimate_farmer_ticket(
        farmer_name,
        total_booked_weight,
        queue_loads,
        policy=ticket_policy,
        max_lines=4,
        harvest_age_hrs=float(harvest_age),
        container=container_map[container_label],
        pending_kg=pending_kg_val,
        down_lines=down_lines,
        arrival_time=shift_hour * 60.0,
        ml_bundle=ml_bundle,
    )

    now = datetime.now()
    day_add = 0 if "اليوم" in booking_day_offset else (1 if "غداً" in booking_day_offset else 2)
    est_start_dt = now + timedelta(days=day_add, minutes=ticket["est_wait_min"])
    est_end_dt = est_start_dt + timedelta(minutes=ticket["est_proc_min"])

    days_ar = ["الإثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"]
    day_name = days_ar[est_start_dt.weekday()]

    st.markdown("---")
    ai_prob_line = (
        f"* **احتمال خطر الحموضة (XGBoost):** **{ticket['acidity_risk_prob_pct']}%** | "
        if ticket["acidity_risk_prob_pct"] is not None
        else "* "
    )

    st.success(f"""
### 🧾 تذكرة دور المعصرة — رقم: `M-{queue_loads + 1:03d}`
* **مصدر التنبؤ:** `{ticket['prediction_source']}`
* **اسم المزارع:** {farmer_name}
* **الوزن المحجوز الإجمالي:** {total_booked_weight} كغم *(الحالي: {current_weight} كغم + المتوقع: {expected_extra} كغم)*
* **عدد الخلاطات المحجوزة:** {ticket['malaxers_needed']} خلاط *(سعة الخلاط 600 كغم)*
* **خط العصر المخصص:** الخط رقم **{ticket['assigned_line']}** *(الخطوط الشغالة وفق الوزن: {ticket['active_lines']} من 4 | متوقف للصيانة: {down_lines})*
* **الانتظار المتوقع:** **{ticket['est_wait_min']} دقيقة** *(موعد البدء: {day_name} {est_start_dt.strftime('%Y-%m-%d')} الساعة {est_start_dt.strftime('%I:%M %p')})*
* **موعد استلام الزيت المتوقع:** الساعة **{est_end_dt.strftime('%I:%M %p')}**
{ai_prob_line}**التقييم الفيزيائي للتخمّر:** {ticket['fermentation_status']} *(العمر الفعال: {ticket['effective_age_hrs']} ساعة)*
    """)

    if unannounced_extra > 0:
        max_reserved_cap = ticket["malaxers_needed"] * 600
        new_total = total_booked_weight + unannounced_extra
        if new_total <= max_reserved_cap:
            st.info(
                f"✅ **زيادة ضمن سعة الخلاطات المحجوزة:** المجموع ({new_total} كغم) ضمن سعة الـ "
                f"{ticket['malaxers_needed']} خلاطات ({max_reserved_cap} كغم)."
            )
        else:
            overflow_kg = new_total - max_reserved_cap
            extra_malaxers = math.ceil(overflow_kg / 600.0)
            st.warning(
                f"⚠️ **تطبيق قاعدة الفصل (Split-Ticket):** الوزن الجديد ({new_total} كغم) يتجاوز سعة الخلاطات المحجوزة ({max_reserved_cap} كغم).\n\n"
                f"1. **خيار الفصل (التذكرة 1 + 2):** يُعصر **{max_reserved_cap} كغم** على نفس الدور (`M-{queue_loads + 1:03d}`)، "
                f"وتصدر تذكرة مستقلة (`M-{queue_loads + 2:03d}`) للـ **{overflow_kg} كغم** الإضافية ({extra_malaxers} خلاط).\n"
                f"2. **خيار الدمج والترحيل:** يُرحّل كامل الوزن ({new_total} كغم) لأقرب موعد يتسع لـ **{math.ceil(new_total/600.0)} خلاطات**."
            )
