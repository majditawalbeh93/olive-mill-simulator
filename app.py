import html
import json
import math
import os
import pickle
import urllib.parse
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from olive_mill_simpy import estimate_farmer_ticket, run_simulation

# =====================================================================
# PAGE CONFIG & CONSTANTS
# =====================================================================
st.set_page_config(
    page_title="Olive Mill Digital Twin v3.2 | التوأم الرقمي لمعصرة الزيتون",
    page_icon="🫒",
    layout="wide",
    initial_sidebar_state="expanded",
)

REPO_URL = "https://github.com/majditawalbeh93/olive-mill-simulator"
LIVE_URL = "https://majditawalbeh93.github.io/olive-mill-simulator/"
POLICY_ORDER = ["FIFO", "SPT", "APPOINTMENTS", "HYBRID", "SMART_QUALITY"]
POLICY_COLORS = {
    "FIFO": "#1b365d",
    "SPT": "#2a7b88",
    "APPOINTMENTS": "#d9822b",
    "HYBRID": "#2e7d32",
    "SMART_QUALITY": "#7b1fa2",
}

# Verified v3.0 fallback snapshots (used only if results/ files are missing)
FALLBACK_RUN_META = {
    "version": "v3.0",
    "crn_verified": True,
    "total_rows": 25385,
    "best_policy": "HYBRID",
    "fifo_wait_min": 203.49,
    "best_wait_min": 138.41,
    "wait_reduction_pct": 31.98,
    "best_p_value": 2.601650e-12,
    "fifo_overtime_hrs": 9.62,
    "best_overtime_hrs": 8.05,
    "overtime_saved_hrs": 1.57,
    "breakdown_wait_delta_min": 18.99,
    "breakdown_ot_delta_hrs": 0.83,
}

FALLBACK_ML_META = {
    "version": "v3.0",
    "engine": "XGBoost",
    "train_rows": 20470,
    "test_rows": 4915,
    "overall_wait_mae_min": 86.43,
    "overall_wait_r2": 0.3343,
    "overall_acidity_acc_pct": 99.31,
    "overall_acidity_f1": 0.9874,
    "overall_acidity_auc": 0.9990,
}

FALLBACK_SUMMARY = pd.DataFrame([
    {"Policy": "FIFO", "Avg_Wait_Min": 203.49, "Wait_CI95": 16.35, "Wait_Reduction_Pct": 0.00, "Overtime_Hrs": 9.62, "Acidity_Risk_Pct": 27.47, "Avg_Active_Lines": 3.34, "Effective_Util_Pct": 77.82, "Paired_t_pvalue": np.nan},
    {"Policy": "SPT", "Avg_Wait_Min": 197.26, "Wait_CI95": 15.25, "Wait_Reduction_Pct": 3.06, "Overtime_Hrs": 9.42, "Acidity_Risk_Pct": 27.46, "Avg_Active_Lines": 3.37, "Effective_Util_Pct": 77.82, "Paired_t_pvalue": 1.305083e-01},
    {"Policy": "APPOINTMENTS", "Avg_Wait_Min": 152.07, "Wait_CI95": 15.64, "Wait_Reduction_Pct": 25.27, "Overtime_Hrs": 8.98, "Acidity_Risk_Pct": 27.00, "Avg_Active_Lines": 3.41, "Effective_Util_Pct": 78.69, "Paired_t_pvalue": 2.218978e-10},
    {"Policy": "HYBRID", "Avg_Wait_Min": 138.41, "Wait_CI95": 14.44, "Wait_Reduction_Pct": 31.98, "Overtime_Hrs": 8.05, "Acidity_Risk_Pct": 26.94, "Avg_Active_Lines": 3.45, "Effective_Util_Pct": 81.13, "Paired_t_pvalue": 2.601650e-12},
    {"Policy": "SMART_QUALITY", "Avg_Wait_Min": 146.25, "Wait_CI95": 13.50, "Wait_Reduction_Pct": 28.13, "Overtime_Hrs": 8.05, "Acidity_Risk_Pct": 26.82, "Avg_Active_Lines": 3.42, "Effective_Util_Pct": 81.24, "Paired_t_pvalue": 8.113674e-12},
])

FALLBACK_SENSITIVITY = pd.DataFrame([
    {"Scenario": "FIFO (-15% Demand)", "Avg_Wait_Min": 145.06, "Wait_CI95": 13.12, "Overtime_Hrs": 6.60, "Acidity_Risk_Pct": 25.88, "Avg_Active_Lines": 3.28, "Effective_Util_Pct": 78.65},
    {"Scenario": "FIFO (Base + Breakdowns)", "Avg_Wait_Min": 203.49, "Wait_CI95": 16.35, "Overtime_Hrs": 9.62, "Acidity_Risk_Pct": 27.47, "Avg_Active_Lines": 3.34, "Effective_Util_Pct": 77.82},
    {"Scenario": "FIFO (+15% Demand)", "Avg_Wait_Min": 275.05, "Wait_CI95": 16.45, "Overtime_Hrs": 13.43, "Acidity_Risk_Pct": 28.47, "Avg_Active_Lines": 3.45, "Effective_Util_Pct": 73.32},
    {"Scenario": "HYBRID (-15% Demand)", "Avg_Wait_Min": 86.55, "Wait_CI95": 10.23, "Overtime_Hrs": 5.21, "Acidity_Risk_Pct": 25.49, "Avg_Active_Lines": 3.44, "Effective_Util_Pct": 80.87},
    {"Scenario": "HYBRID (Base + Breakdowns)", "Avg_Wait_Min": 138.41, "Wait_CI95": 14.44, "Overtime_Hrs": 8.05, "Acidity_Risk_Pct": 26.94, "Avg_Active_Lines": 3.45, "Effective_Util_Pct": 81.13},
    {"Scenario": "HYBRID (+15% Demand)", "Avg_Wait_Min": 206.82, "Wait_CI95": 16.72, "Overtime_Hrs": 12.08, "Acidity_Risk_Pct": 27.67, "Avg_Active_Lines": 3.47, "Effective_Util_Pct": 76.82},
    {"Scenario": "HYBRID (No Breakdowns)", "Avg_Wait_Min": 119.42, "Wait_CI95": 12.83, "Overtime_Hrs": 7.22, "Acidity_Risk_Pct": 26.93, "Avg_Active_Lines": 3.44, "Effective_Util_Pct": 84.79},
])

FALLBACK_ML_POLICY = pd.DataFrame([
    {"Policy": "FIFO", "Test_Rows": 983, "Wait_MAE_Min": 118.68, "Wait_R2": 0.2768, "Acidity_Acc_Pct": 98.98, "Acidity_AUC": 0.9965},
    {"Policy": "SPT", "Test_Rows": 983, "Wait_MAE_Min": 109.85, "Wait_R2": 0.2762, "Acidity_Acc_Pct": 99.69, "Acidity_AUC": 0.9999},
    {"Policy": "APPOINTMENTS", "Test_Rows": 983, "Wait_MAE_Min": 67.68, "Wait_R2": 0.3759, "Acidity_Acc_Pct": 99.59, "Acidity_AUC": 0.9994},
    {"Policy": "HYBRID", "Test_Rows": 983, "Wait_MAE_Min": 68.80, "Wait_R2": 0.1627, "Acidity_Acc_Pct": 99.29, "Acidity_AUC": 0.9990},
    {"Policy": "SMART_QUALITY", "Test_Rows": 983, "Wait_MAE_Min": 75.27, "Wait_R2": 0.2484, "Acidity_Acc_Pct": 99.29, "Acidity_AUC": 0.9979},
])

# =====================================================================
# BILINGUAL DICTIONARY (100% SYMMETRIC AR / EN)
# =====================================================================
TEXT = {
    "ar": {
        "dir": "rtl",
        "align": "right",
        "opp_align": "left",
        "lang_label": "🌐 اللغة / Language",
        "sidebar_title": "🫒 التوأم الرقمي لمعصرة الزيتون",
        "sidebar_course": "النمذجة والمحاكاة (315330) — جامعة عجلون الوطنية",
        "sidebar_specs_title": "مواصفات النموذج (v3.0)",
        "sidebar_specs": [
            "6 مراحل صناعية بدون خلط (600 كغم/خلاط)",
            "4 خطوط إنتاج × 7 خلاطات (28 خلاطاً)",
            "30 تكراراً بنظام Strict CRN",
            "تشغيل ديناميكي بالوزن (كل 4,200 كغم)",
            "استغلال خطوط موزون بالزمن الفعلي",
            "تنبؤ ذكي مغلق عبر XGBoost",
        ],
        "sidebar_links_title": "روابط سريعة",
        "link_live": "🏭 غرفة التحكم الحية (GitHub Pages)",
        "link_repo": "💻 مستودع الكود (GitHub)",
        "badge_course": "🫒 النمذجة والمحاكاة (315330) — جامعة عجلون الوطنية",
        "badge_ver": "⚡ SimPy v3.0 Strict CRN + XGBoost",
        "hero_title": "التوأم الرقمي ومحاكاة معصرة الزيتون",
        "hero_sub": "منصة تحليلية وتفاعلية موحّدة: مقارنة السياسات التشغيلية، محاكاة فورية بـ SimPy، تذكرة دور مدعومة بـ XGBoost، وتحليل حساسية الأعطال والطلب.",
        "tabs": [
            "📊 النتائج المعتمدة (v3.0)",
            "⚡ المحاكي التفاعلي المباشر",
            "🎫 تذكرة الدور الذكية (AI)",
            "🤖 أداء نموذج XGBoost",
        ],
        "data_live": "✅ البيانات محمّلة مباشرة من أحدث ملفات مجلد results/.",
        "data_fallback": "ℹ️ تم عرض اللقطة المرجعية لنتائج v3.0 (شغّل run_experiments.py و train_ml_predictor.py لقراءة أحدث ملفات results/).",
        "kpi_wait_lbl": "أفضل تقليل للانتظار",
        "kpi_wait_sub": "من {fifo:.2f} إلى {best:.2f} دقيقة",
        "kpi_ot_lbl": "توفير ساعات الإضافي",
        "kpi_ot_sub": "من {fifo:.2f} إلى {best:.2f} ساعة/يوم",
        "kpi_util_lbl": "الاستغلال الفعلي (موزون بالزمن)",
        "kpi_util_sub": "يصل إلى {nobrk:.2f}% بدون أعطال",
        "kpi_brk_lbl": "أثر الأعطال والتنظيف (10 طن)",
        "kpi_brk_sub": "يزيد الإضافي +{ot:.2f} ساعة/يوم",
        "kpi_ml_lbl": "دقة XGBoost (خطر الحموضة)",
        "kpi_ml_sub": "<span dir='ltr'>AUC = {auc:.4f} | MAE = {mae:.1f} min</span>",
        "sec_policy_charts": "مقارنة أداء السياسات الخمس (30 تكراراً — Strict CRN)",
        "chart_wait_title": "متوسط وقت الانتظار بالدقيقة — هامش الخطأ (95% CI)",
        "chart_wait_y": "متوسط الانتظار (دقيقة)",
        "chart_util_title": "ساعات العمل الإضافي والاستغلال الفعلي للخطوط",
        "chart_util_y1": "ساعات الإضافي/يوم",
        "chart_util_y2": "الاستغلال الفعلي %",
        "sec_summary_tbl": "جدول مقارنة الكفاءة التشغيلية للسياسات الخمس",
        "sum_cols": {
            "Policy": "السياسة",
            "Avg_Wait_Min": "متوسط الانتظار (د)",
            "Wait_CI95": "±95% CI",
            "Wait_Reduction_Pct": "التحسن (%)",
            "Overtime_Hrs": "الإضافي (س/يوم)",
            "Acidity_Risk_Pct": "خطر الحموضة (%)",
            "Avg_Active_Lines": "متوسط الخطوط (زمني)",
            "Effective_Util_Pct": "الاستغلال (%)",
            "Paired_t_pvalue": "قيمة p (Paired t)",
        },
        "sec_sens": "تحليل الحساسية (تغيّر الطلب ±15% وأثر الأعطال)",
        "chart_sens_title": "متوسط الانتظار عبر سيناريوهات الطلب والأعطال",
        "sens_cols": {
            "Scenario": "السيناريو",
            "Avg_Wait_Min": "متوسط الانتظار (د)",
            "Wait_CI95": "±95% CI",
            "Overtime_Hrs": "الإضافي (س)",
            "Acidity_Risk_Pct": "خطر الحموضة (%)",
            "Avg_Active_Lines": "الخطوط (زمني)",
            "Effective_Util_Pct": "الاستغلال (%)",
        },
        "insights_title": "📌 أبرز الاستنتاجات العلمية للعرض والمناقشة",
        "insights": [
            "<b>المقارنة العادلة الصارمة (Strict CRN):</b> حققت سياسة <b>HYBRID</b> أكبر خفض للانتظار (<b>31.98%</b>، <code>p = 2.60e-12</code>) وتوفير <b>1.57 ساعة إضافي/يوم</b>، بينما لم يكن تحسن <b>SPT</b> وحده دالاً إحصائياً (<code>3.06%</code>، <code>p = 0.1305</code>)، مما يثبت أن تنظيم ذروة الوصول هو العامل الحاسم.",
            "<b>أعلى جودة واستغلال:</b> حققت سياسة <b>SMART_QUALITY</b> أقل نسبة خطر حموضة (<b>26.82%</b>) وأعلى استغلال فعلي موزون بالزمن (<b>81.24%</b>).",
            "<b>حدود التحكم بالحموضة:</b> بقاء خطر الحموضة متقارباً بين السياسات (حوالي 27%) يعود إلى وصول شحنات بعمر قطاف متقدم (24–48 ساعة) وفي شوالات نايلون؛ لذا يتطلب خفضه توعية المزارعين وتقليل زمن التخزين قبل الوصول مع استخدام الصناديق المثقّبة.",
        ],
        "sim_title": "إعداد وتشغيل تجربة محاكاة جديدة (SimPy — 6 مراحل)",
        "sim_policy": "سياسة الجدولة",
        "sim_lines": "الحد الأقصى للخطوط",
        "sim_malax": "الخلاطات لكل خط (600 كغم/خلاط)",
        "sim_mult": "مضاعف الطلب اليومي",
        "sim_reps": "عدد التكرارات (Strict CRN)",
        "sim_dyn": "تشغيل ديناميكي بالوزن (كل 4,200 كغم)",
        "sim_brk": "تفعيل الأعطال والتنظيف كل 10 طن",
        "sim_run": "🚀 تشغيل المحاكاة الآن ومقارنتها مع FIFO",
        "sim_spinner": "جاري تشغيل المحاكاة ذات الـ 6 مراحل بنظام Strict CRN...",
        "sim_idle_title": "جاهز لتشغيل المحاكاة التفاعلية",
        "sim_idle_desc": "عدّل المعاملات في اللوحة أعلاه ثم اضغط زر التشغيل لمقارنة السياسة المختارة مباشرة مع خط الأساس (FIFO) بنفس أعداد وصفات المزارعين.",
        "sim_crn_ok": "✅ تحقق Strict CRN: تمت مقارنة نفس عدد المزارعين وصفاتهم تماماً بين FIFO و",
        "sim_m_wait": "متوسط الانتظار",
        "sim_m_ot": "ساعات الإضافي",
        "sim_m_lines": "الخطوط النشطة (موزون بالزمن)",
        "sim_m_acid": "خطر الحموضة (>36س فعالة)",
        "sim_stage_title": "توزيع عنق الزجاجة عبر المراحل الست (متوسط الانتظار بالدقيقة)",
        "sim_hist_title": "توزيع أوقات الانتظار الكلية للحمولات",
        "sim_stages": ["1. التوزين", "2. الغسيل", "3. الخلاط", "4. الديكانتر", "5. الفرازة", "6. التعبئة"],
        "sim_hist_x": "إجمالي الانتظار (دقيقة)",
        "sim_hist_y": "عدد المزارعين",
        "sim_tbl_title": "تفاصيل التكرارات التشغيلية",
        "sim_dl_btn": "📥 تنزيل نتائج المحاكاة (CSV)",
        "tk_title": "إصدار تذكرة دور مدعومة بنموذج XGBoost",
        "tk_ai_on": "🤖 <b>التنبؤ بالذكاء الاصطناعي مفعّل:</b> الأرقام تصدر مباشرة من نموذج <b>{engine}</b> (دقة الحموضة: <b>{acc}%</b> | ROC-AUC: <b>{auc}</b> | MAE: <b>{mae} د</b>).",
        "tk_ai_off": "⚠️ ملف <code>results/surrogate_ml_models.pkl</code> غير موجود — يعمل النظام حالياً بالمعادلة الاحتياطية.",
        "tk_name": "اسم المزارع",
        "tk_default_name": "أبو هيثم",
        "tk_phone": "رقم الهاتف (للواتساب — اختياري)",
        "tk_curr_kg": "الوزن الحالي (كغم)",
        "tk_extra_kg": "زيادة متوقعة قبل الموعد (كغم)",
        "tk_age": "عمر القطاف (ساعة)",
        "tk_cont": "نوع التعبئة",
        "tk_cont_opts": {
            "صناديق بلاستيك مثقّبة (آمن — 0.6×)": "Crate",
            "شوالات خيش (متوسط — 1.0×)": "Burlap",
            "شوالات نايلون (سريع التخمّر — 1.5×)": "Nylon",
        },
        "tk_day": "اليوم المطلوب",
        "tk_day_opts": ["أقرب دور متاح (اليوم)", "غداً (+1 يوم)", "بعد غد (+2 يوم)"],
        "tk_hour": "ساعة الوصول خلال الوردية (0–12 س)",
        "tk_q": "الحمولات الحالية في الطابور",
        "tk_pend": "إجمالي الوزن المعلّق (0 = تلقائي)",
        "tk_down": "الخطوط المتوقفة للصيانة الآن",
        "tk_pol": "سياسة الجدولة",
        "tk_unann": "زيادة مفاجئة عند الوصول (Split-Ticket)",
        "tk_split_lbl": "طريقة التعامل مع الفائض ({ov} كغم)",
        "tk_split_opts": ["فصل فعلي إلى تذكرتين", "دمج كامل الوزن في تذكرة واحدة"],
        "tk_card_title": "🫒 تذكرة دور عصر الزيتون",
        "tk_card_sub": "نظام الجدولة الذكي — 4 خطوط × 7 خلاطات",
        "tk_r_name": "اسم المزارع",
        "tk_r_src": "مصدر التنبؤ",
        "tk_r_wt": "الوزن المعتمد",
        "tk_r_mal": "الخلاطات المحجوزة",
        "tk_r_line": "خط العصر المخصص",
        "tk_r_wait": "الانتظار المتوقع",
        "tk_r_start": "موعد بدء العصر",
        "tk_r_end": "موعد استلام الزيت",
        "tk_r_age": "العمر الفعال للتخمّر",
        "tk_r_risk": "التقييم الفيزيائي",
        "tk_r_prob": "احتمال خطر الحموضة (AI)",
        "tk_qr_note": "امسح الرمز لمتابعة التذكرة",
        "tk_wa_btn": "📲 إرسال عبر واتساب",
        "tk_unit_kg": "كغم",
        "tk_unit_min": "دقيقة",
        "tk_unit_hr": "ساعة",
        "tk_unit_mal": "خلاط",
        "tk_cap": "سعة",
        "tk_line_word": "الخط",
        "tk_split_ok": "✅ <b>ضمن السعة المحجوزة:</b> الوزن الجديد ({tot} كغم) يتّسع ضمن الـ {m} خلاطات ({cap} كغم).",
        "tk_split_card_hdr": "⚠️ تذكرة ثانية تلقائية (Split-Ticket)",
        "tk_split_card_body": "فائض الوزن: <b>{ov} كغم</b> • خلاطات إضافية: <b>{em} خلاط</b> • تُعصر التذكرة الأولى ({cap} كغم) في موعدها.",
        "tk_days": ["الإثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"],
        "ml_k_acc": "دقة تصنيف الحموضة",
        "ml_k_auc": "منحنى ROC-AUC",
        "ml_k_f1": "معامل F1-Score",
        "ml_k_mae": "خطأ التنبؤ بالانتظار (إجمالي)",
        "ml_c1_title": "خطأ التنبؤ بالانتظار MAE (دقيقة) لكل سياسة",
        "ml_c2_title": "أهم 10 عوامل مؤثرة في وقت الانتظار (XGBoost)",
        "ml_c2_fallback": "دقة تصنيف خطر الحموضة (%) لكل سياسة",
        "ml_tbl_title": "مقارنة أداء XGBoost عبر السياسات الخمس (بيانات اختبار غير مرئية: Seeds 324–329)",
        "ml_cols": {
            "Policy": "السياسة",
            "Test_Rows": "صفوف الاختبار",
            "Wait_MAE_Min": "MAE (دقيقة)",
            "Wait_R2": "معامل R²",
            "Acidity_Acc_Pct": "دقة الحموضة (%)",
            "Acidity_AUC": "ROC-AUC",
        },
        "ml_note_title": "💡 كيف تشرح انخفاض R² في سياسات الأولوية؟",
        "ml_note_body": "يُقاس نموذج الذكاء الاصطناعي لحظة وصول المزارع فقط (Zero Data Leakage) بدون معرفة الأعطال المستقبلية أو عدد الحمولات ذات الأولوية الأعلى التي ستصل لاحقاً وتتجاوز دوره؛ لذلك فإن انخفاض R² وتراجع خطأ MAE إلى <b>67.7–68.8 دقيقة</b> في سياسات المواعيد يعكس <b>حدود التنبؤ الفيزيائية</b> في طوابير الأولويات العشوائية.",
        "best_badge": "الأفضل",
        "risk_high": "🔴 مرتفع جداً (أولوية قصوى)",
        "risk_med": "🟡 متوسط (يُنصح بالعصر قريباً)",
        "risk_ok": "✅ آمن (حموضة طبيعية)",
    },
    "en": {
        "dir": "ltr",
        "align": "left",
        "opp_align": "right",
        "lang_label": "🌐 Language / اللغة",
        "sidebar_title": "🫒 Olive Mill Digital Twin",
        "sidebar_course": "Modeling & Simulation (315330) — Ajloun National University",
        "sidebar_specs_title": "Model Specifications (v3.0)",
        "sidebar_specs": [
            "6 industrial stages, no mixing (600 kg/malaxer)",
            "4 production lines × 7 malaxers (28 total)",
            "30 replications with Strict CRN",
            "Weight-based dynamic scaling (4,200 kg/line)",
            "Time-weighted active line utilization",
            "Closed-loop XGBoost surrogate model",
        ],
        "sidebar_links_title": "Quick Links",
        "link_live": "🏭 Live Control Room (GitHub Pages)",
        "link_repo": "💻 GitHub Repository",
        "badge_course": "🫒 Modeling & Simulation (315330) — Ajloun National University",
        "badge_ver": "⚡ SimPy v3.0 Strict CRN + XGBoost",
        "hero_title": "Olive Mill Digital Twin & DES Platform",
        "hero_sub": "Unified bilingual analytics & operations cockpit: 5-policy CRN benchmark, live SimPy simulator, XGBoost-powered farmer ticket, and sensitivity insights.",
        "tabs": [
            "📊 Benchmark Results (v3.0)",
            "⚡ Live SimPy Simulator",
            "🎫 AI Farmer Ticket",
            "🤖 XGBoost Surrogate",
        ],
        "data_live": "✅ Live results loaded directly from the results/ directory.",
        "data_fallback": "ℹ️ Showing verified v3.0 snapshot (run run_experiments.py & train_ml_predictor.py to refresh results/).",
        "kpi_wait_lbl": "Best Wait Reduction",
        "kpi_wait_sub": "From {fifo:.2f} to {best:.2f} min",
        "kpi_ot_lbl": "Overtime Saved",
        "kpi_ot_sub": "From {fifo:.2f} to {best:.2f} hrs/day",
        "kpi_util_lbl": "Effective Line Utilization",
        "kpi_util_sub": "Up to {nobrk:.2f}% w/o breakdowns",
        "kpi_brk_lbl": "Breakdown & 10t Clean Impact",
        "kpi_brk_sub": "Adds +{ot:.2f} hrs/day overtime",
        "kpi_ml_lbl": "XGBoost Acidity Accuracy",
        "kpi_ml_sub": "<span dir='ltr'>AUC = {auc:.4f} | MAE = {mae:.1f} min</span>",
        "sec_policy_charts": "5-Policy Operational Performance (30 Replications — Strict CRN)",
        "chart_wait_title": "Average Waiting Time (min) with ±95% CI",
        "chart_wait_y": "Average Wait (min)",
        "chart_util_title": "Overtime Hours & Time-Weighted Effective Utilization",
        "chart_util_y1": "Overtime (hrs/day)",
        "chart_util_y2": "Effective Util (%)",
        "sec_summary_tbl": "Operational Efficiency Summary Table (All 5 Policies)",
        "sum_cols": {
            "Policy": "Policy",
            "Avg_Wait_Min": "Avg Wait (min)",
            "Wait_CI95": "±95% CI",
            "Wait_Reduction_Pct": "Reduction (%)",
            "Overtime_Hrs": "Overtime (hrs)",
            "Acidity_Risk_Pct": "Acidity Risk (%)",
            "Avg_Active_Lines": "Active Lines (TW)",
            "Effective_Util_Pct": "Util (%)",
            "Paired_t_pvalue": "p-value (Paired t)",
        },
        "sec_sens": "Sensitivity Analysis (±15% Demand & Breakdown Impact)",
        "chart_sens_title": "Average Waiting Time Across Demand & Breakdown Scenarios",
        "sens_cols": {
            "Scenario": "Scenario",
            "Avg_Wait_Min": "Avg Wait (min)",
            "Wait_CI95": "±95% CI",
            "Overtime_Hrs": "Overtime (hrs)",
            "Acidity_Risk_Pct": "Acidity Risk (%)",
            "Avg_Active_Lines": "Active Lines (TW)",
            "Effective_Util_Pct": "Util (%)",
        },
        "insights_title": "📌 Key Scientific Takeaways for Presentation",
        "insights": [
            "<b>Strict CRN Fairness:</b> <b>HYBRID</b> delivered the largest wait reduction (<b>31.98%</b>, <code>p = 2.60e-12</code>) and saved <b>1.57 overtime hrs/day</b>, while <b>SPT</b> alone was not statistically significant (<code>3.06%</code>, <code>p = 0.1305</code>)—confirming that arrival smoothing is the primary driver.",
            "<b>Top Quality & Utilization:</b> <b>SMART_QUALITY</b> achieved the lowest acidity risk (<b>26.82%</b>) and highest time-weighted effective utilization (<b>81.24%</b>).",
            "<b>Why Acidity Risk Stays Near ~27%:</b> Many simulated loads arrive already aged (24–48 hrs) inside nylon sacks, crossing the 36-hour fermentation threshold before waiting begins. Solving acidity requires upstream harvest discipline and ventilated crates alongside mill scheduling.",
        ],
        "sim_title": "Configure & Run Live 6-Stage Simulation (SimPy)",
        "sim_policy": "Scheduling Policy",
        "sim_lines": "Max Production Lines",
        "sim_malax": "Malaxers per Line (600 kg each)",
        "sim_mult": "Daily Demand Multiplier",
        "sim_reps": "Replications (Strict CRN)",
        "sim_dyn": "Weight-Based Dynamic Scaling (4,200 kg/line)",
        "sim_brk": "Enable Random Breakdowns & 10-Ton Cleaning",
        "sim_run": "🚀 Run Simulation & Compare Against FIFO",
        "sim_spinner": "Running 6-stage SimPy discrete-event simulation with Strict CRN...",
        "sim_idle_title": "Ready to Run Live Simulation",
        "sim_idle_desc": "Adjust the parameters above and click Run to compare your selected policy head-to-head against the FIFO baseline using identical farmer populations.",
        "sim_crn_ok": "✅ Strict CRN verified: identical farmer counts & attributes compared between FIFO and",
        "sim_m_wait": "Avg Waiting Time",
        "sim_m_ot": "Overtime Needed",
        "sim_m_lines": "Active Lines (Time-Weighted)",
        "sim_m_acid": "High Acidity Risk (>36h eff.)",
        "sim_stage_title": "6-Stage Bottleneck Breakdown (Avg Wait in Minutes)",
        "sim_hist_title": "Total Waiting Time Distribution",
        "sim_stages": ["1. Weigh", "2. Wash", "3. Malax", "4. Decanter", "5. Separator", "6. Filling"],
        "sim_hist_x": "Total Wait (min)",
        "sim_hist_y": "Farmers",
        "sim_tbl_title": "Detailed Replication Results",
        "sim_dl_btn": "📥 Download Simulation CSV",
        "tk_title": "AI-Powered Farmer Queue Ticket (XGBoost)",
        "tk_ai_on": "🤖 <b>AI Inference Active:</b> Predictions come live from the trained <b>{engine}</b> model (Acidity Acc: <b>{acc}%</b> | ROC-AUC: <b>{auc}</b> | MAE: <b>{mae} min</b>).",
        "tk_ai_off": "⚠️ <code>results/surrogate_ml_models.pkl</code> not found — running heuristic fallback.",
        "tk_name": "Farmer Name",
        "tk_default_name": "Abu Haitham",
        "tk_phone": "Phone Number (WhatsApp — optional)",
        "tk_curr_kg": "Current Weight (kg)",
        "tk_extra_kg": "Expected Extra Before Slot (kg)",
        "tk_age": "Harvest Age (hours)",
        "tk_cont": "Container Type",
        "tk_cont_opts": {
            "Ventilated Plastic Crates (Safe — 0.6×)": "Crate",
            "Burlap Sacks (Medium — 1.0×)": "Burlap",
            "Nylon Sacks (High Risk — 1.5×)": "Nylon",
        },
        "tk_day": "Preferred Day",
        "tk_day_opts": ["Next Available (Today)", "Tomorrow (+1 day)", "In 2 Days (+2 days)"],
        "tk_hour": "Arrival Hour in Shift (0–12 h)",
        "tk_q": "Current Loads in Queue",
        "tk_pend": "Total Pending Weight (0 = Auto)",
        "tk_down": "Lines Down for Maintenance",
        "tk_pol": "Scheduling Policy",
        "tk_unann": "Unannounced Extra at Arrival (Split-Ticket)",
        "tk_split_lbl": "Overflow Handling ({ov} kg excess)",
        "tk_split_opts": ["Split into 2 separate tickets", "Merge full weight into 1 ticket"],
        "tk_card_title": "🫒 Olive Mill Pressing Ticket",
        "tk_card_sub": "Smart Scheduling System — 4 Lines × 7 Malaxers",
        "tk_r_name": "Farmer Name",
        "tk_r_src": "Prediction Engine",
        "tk_r_wt": "Approved Weight",
        "tk_r_mal": "Reserved Malaxers",
        "tk_r_line": "Assigned Line",
        "tk_r_wait": "Predicted Wait",
        "tk_r_start": "Estimated Start",
        "tk_r_end": "Estimated Pickup",
        "tk_r_age": "Effective Age",
        "tk_r_risk": "Physical Risk Rating",
        "tk_r_prob": "AI Acidity Risk Prob.",
        "tk_qr_note": "Scan QR code to track your turn",
        "tk_wa_btn": "📲 Send via WhatsApp",
        "tk_unit_kg": "kg",
        "tk_unit_min": "min",
        "tk_unit_hr": "hrs",
        "tk_unit_mal": "malaxer(s)",
        "tk_cap": "cap",
        "tk_line_word": "Line",
        "tk_split_ok": "✅ <b>Within Reserved Capacity:</b> New total ({tot} kg) fits inside {m} malaxer(s) ({cap} kg).",
        "tk_split_card_hdr": "⚠️ Auto Secondary Ticket (Split-Ticket)",
        "tk_split_card_body": "Overflow Weight: <b>{ov} kg</b> • Extra Malaxers: <b>{em}</b> • Primary ticket ({cap} kg) keeps its slot.",
        "tk_days": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        "ml_k_acc": "Acidity Classification Acc.",
        "ml_k_auc": "ROC-AUC Score",
        "ml_k_f1": "F1-Score",
        "ml_k_mae": "Overall Wait MAE",
        "ml_c1_title": "Wait-Time Prediction Error MAE (min) by Policy",
        "ml_c2_title": "Top 10 Features Driving Waiting Time (XGBoost)",
        "ml_c2_fallback": "Acidity Risk Classification Accuracy (%) by Policy",
        "ml_tbl_title": "Per-Policy XGBoost Evaluation (Unseen Test Days: Seeds 324–329)",
        "ml_cols": {
            "Policy": "Policy",
            "Test_Rows": "Test Rows",
            "Wait_MAE_Min": "MAE (min)",
            "Wait_R2": "R² Score",
            "Acidity_Acc_Pct": "Acidity Acc (%)",
            "Acidity_AUC": "ROC-AUC",
        },
        "ml_note_title": "💡 Why Is R² Lower Under Priority Policies?",
        "ml_note_body": "The surrogate model snapshots mill state strictly at arrival (Zero Data Leakage) without observing future breakdowns or later high-priority loads that jump ahead in queue. Even with moderate R², MAE drops sharply to <b>67.7–68.8 min</b> under appointment smoothing versus <b>118.7 min</b> in FIFO.",
        "best_badge": "Best",
        "risk_high": "🔴 Very High (Urgent Priority)",
        "risk_med": "🟡 Medium (Process Soon)",
        "risk_ok": "✅ Safe (Normal Acidity)",
    },
}


# =====================================================================
# CACHED DATA & MODEL LOADERS
# =====================================================================
@st.cache_resource
def load_ml_bundle(path="results/surrogate_ml_models.pkl"):
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None
    return None


@st.cache_data(ttl=120)
def load_artifacts():
    live_hits = 0

    def read_json(path, fallback):
        nonlocal live_hits
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    live_hits += 1
                    return json.load(f)
            except Exception:
                return fallback.copy()
        return fallback.copy()

    def read_csv(path, fallback):
        nonlocal live_hits
        if os.path.exists(path):
            try:
                live_hits += 1
                return pd.read_csv(path)
            except Exception:
                return fallback.copy()
        return fallback.copy()

    run_meta = read_json("results/run_metadata.json", FALLBACK_RUN_META)
    ml_meta = read_json("results/ml_metadata.json", FALLBACK_ML_META)
    df_sum = read_csv("results/summary_comparison.csv", FALLBACK_SUMMARY)
    df_sens = read_csv("results/sensitivity_analysis.csv", FALLBACK_SENSITIVITY)
    df_ml = read_csv("results/ml_policy_comparison.csv", FALLBACK_ML_POLICY)
    return run_meta, ml_meta, df_sum, df_sens, df_ml, live_hits


# =====================================================================
# HTML / CSS HELPERS
# =====================================================================
def raw_html(markup: str) -> str:
    """Strip leading indentation on every line so Markdown never wraps HTML in <pre>."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def inject_css(is_rtl: bool):
    d = "rtl" if is_rtl else "ltr"
    al = "right" if is_rtl else "left"
    border_side = "border-right" if is_rtl else "border-left"
    st.markdown(
        raw_html(f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800;900&display=swap');

        html, body, .stApp {{
            font-family: "Cairo", "Segoe UI", Tahoma, Arial, sans-serif !important;
            background-color: #f4f6f3;
            color: #1c241d;
        }}
        .block-container {{
            padding-top: 3.9rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1380px;
        }}

        /* Directional control: RTL/LTR text while keeping sliders, plots & numeric widgets LTR-safe */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #e8efe8 0%, #f1f5f1 100%) !important;
            border-right: 1px solid #d4dfd4;
            border-left: 1px solid #d4dfd4;
        }}
        @media (min-width: 769px) {{
            section[data-testid="stSidebar"] {{
                min-width: 280px !important;
                max-width: 310px !important;
            }}
        }}
        code {{
            direction: ltr !important;
            unicode-bidi: isolate !important;
            display: inline-block;
        }}
        section[data-testid="stSidebar"] > div {{
            direction: {d};
            text-align: {al};
        }}
        div[data-testid="stMarkdownContainer"],
        div[data-testid="stTabs"] button,
        label[data-testid="stWidgetLabel"],
        div[data-testid="stRadio"] > div,
        div[data-testid="stCheckbox"] label {{
            direction: {d};
            text-align: {al};
        }}
        div[data-testid="stPlotlyChart"],
        div[data-testid="stSlider"],
        div[data-testid="stNumberInput"] input {{
            direction: ltr !important;
        }}

        /* Hero Banner matching index.html */
        .hero-banner {{
            background: linear-gradient(135deg, #182b1b 0%, #2a4d2f 100%);
            color: #ffffff;
            padding: 22px 26px;
            border-radius: 16px;
            border-bottom: 5px solid #c89d3c;
            box-shadow: 0 8px 24px rgba(24,43,27,0.16);
            margin-bottom: 16px;
            direction: {d};
            text-align: {al};
        }}
        .hero-badges {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
        }}
        .hero-badge {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: rgba(255,255,255,0.12);
            border: 1px solid rgba(200,157,60,0.65);
            color: #f9e8be;
            padding: 4px 13px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
            text-decoration: none !important;
        }}
        .hero-banner h1 {{
            margin: 4px 0 6px 0 !important;
            font-size: 1.75rem !important;
            font-weight: 800 !important;
            color: #ffffff !important;
            line-height: 1.3;
        }}
        .hero-banner p {{
            margin: 0 !important;
            color: #d9e7db;
            font-size: 0.94rem;
        }}

        /* Styled Tabs */
        div[data-testid="stTabs"] [role="tablist"] {{
            gap: 8px;
            background: #ffffff;
            padding: 6px;
            border-radius: 12px;
            border: 1px solid #dce3dc;
            margin-bottom: 14px;
            direction: {d};
        }}
        div[data-testid="stTabs"] button[role="tab"] {{
            border-radius: 9px !important;
            padding: 9px 16px !important;
            font-weight: 700 !important;
            font-size: 0.92rem !important;
            color: #182b1b !important;
            border: none !important;
            background: transparent !important;
        }}
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
            background: #2a4d2f !important;
            color: #ffffff !important;
            box-shadow: 0 3px 10px rgba(42,77,47,0.22);
        }}
        div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
            display: none !important;
        }}

        /* Executive KPI Cards */
        .kpi-row {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
            gap: 12px;
            margin: 10px 0 18px 0;
            direction: {d};
        }}
        .kpi-card {{
            background: #ffffff;
            border: 1px solid #dce3dc;
            border-top: 4px solid #2a4d2f;
            border-radius: 13px;
            padding: 14px 15px;
            box-shadow: 0 3px 10px rgba(0,0,0,0.035);
            text-align: {al};
        }}
        .kpi-card.gold {{ border-top-color: #c89d3c; }}
        .kpi-card.ok {{ border-top-color: #1e7e34; }}
        .kpi-card.blue {{ border-top-color: #1d4ed8; }}
        .kpi-card.warn {{ border-top-color: #d97706; }}
        .kpi-lbl {{ font-size: 0.80rem; color: #5a665c; font-weight: 700; margin-bottom: 4px; }}
        .kpi-val {{ font-size: 1.52rem; font-weight: 900; color: #182b1b; line-height: 1.25; direction: ltr; display: inline-block; }}
        .kpi-sub {{ font-size: 0.78rem; color: #2a4d2f; font-weight: 600; margin-top: 5px; line-height: 1.45; }}

        /* Section Cards & Insights */
        .sec-title {{
            font-size: 1.12rem;
            font-weight: 800;
            color: #182b1b;
            margin: 12px 0 10px 0;
            padding-bottom: 5px;
            border-bottom: 2px solid #dce3dc;
            direction: {d};
            text-align: {al};
        }}
        .insight-card {{
            background: #ffffff;
            border: 1px solid #d4dfd4;
            {border_side}: 5px solid #c89d3c;
            border-radius: 12px;
            padding: 15px 18px;
            margin-top: 14px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.03);
            direction: {d};
            text-align: {al};
        }}
        .insight-card h4 {{ margin: 0 0 8px 0; color: #182b1b; font-size: 1rem; }}
        .insight-card ul {{ margin: 0; padding-{al}: 18px; font-size: 0.89rem; line-height: 1.7; }}

        .status-strip {{
            font-size: 0.82rem;
            color: #4b5c4e;
            background: #eaf2eb;
            border: 1px solid #cce0cf;
            padding: 7px 13px;
            border-radius: 9px;
            margin-bottom: 10px;
            direction: {d};
            text-align: {al};
        }}
        .idle-card {{
            background: #ffffff;
            border: 2px dashed #b9ccb9;
            border-radius: 14px;
            padding: 28px 24px;
            text-align: center;
            margin-top: 12px;
            direction: {d};
        }}
        .idle-card h3 {{ margin: 0 0 6px 0; color: #182b1b; }}
        .idle-card p {{ margin: 0; color: #5a665c; font-size: 0.92rem; }}

        /* Clean Executive HTML Tables */
        .tbl-wrap {{
            overflow-x: auto;
            background: #ffffff;
            border: 1px solid #dce3dc;
            border-radius: 12px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.025);
            direction: {d};
        }}
        table.exec-tbl {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.86rem;
        }}
        table.exec-tbl th {{
            background: #e8f2e9;
            color: #182b1b;
            font-weight: 800;
            padding: 10px 8px;
            border-bottom: 2px solid #c9dacb;
            text-align: center;
            white-space: nowrap;
        }}
        table.exec-tbl td {{
            padding: 9px 8px;
            border-bottom: 1px solid #eef2ee;
            text-align: center;
            color: #1c241d;
            white-space: nowrap;
        }}
        table.exec-tbl tr.best-row td {{
            background: #e6f4ea;
            font-weight: 800;
            color: #144d24;
        }}
        table.exec-tbl tr:hover td {{ background: #f6faf6; }}
        .best-pill {{
            display: inline-block;
            background: #2e7d32;
            color: #fff;
            font-size: 0.70rem;
            padding: 1px 7px;
            border-radius: 999px;
            margin-inline-start: 5px;
            font-weight: 700;
        }}

        /* Bank-Style Farmer Ticket Card */
        .bank-ticket {{
            background: #ffffff;
            border: 2px dashed #182b1b;
            border-radius: 16px;
            padding: 20px 22px;
            max-width: 440px;
            margin: 0 auto;
            box-shadow: 0 10px 28px rgba(24,43,27,0.10);
            direction: {d};
        }}
        .tk-head {{
            text-align: center;
            border-bottom: 1px dashed #c7d1c8;
            padding-bottom: 10px;
            margin-bottom: 10px;
        }}
        .tk-head h3 {{ margin: 0; color: #182b1b; font-size: 1.2rem; font-weight: 800; }}
        .tk-head span {{ font-size: 0.80rem; color: #5a665c; }}
        .tk-num {{
            text-align: center;
            font-size: 2.55rem;
            font-weight: 900;
            color: #2a4d2f;
            letter-spacing: 1px;
            margin: 4px 0 8px 0;
            direction: ltr;
        }}
        .tk-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 10px;
            padding: 6px 2px;
            border-bottom: 1px solid #f0f3f0;
            font-size: 0.87rem;
        }}
        .tk-row .tk-k {{ color: #5a665c; font-weight: 600; }}
        .tk-row .tk-v {{ color: #182b1b; font-weight: 800; text-align: {"left" if is_rtl else "right"}; }}
        .prob-bar-wrap {{
            background: #e9eeea;
            border-radius: 999px;
            height: 9px;
            width: 100%;
            overflow: hidden;
            margin-top: 6px;
        }}
        .prob-bar-fill {{
            height: 100%;
            border-radius: 999px;
            transition: width 0.3s ease;
        }}
        .tk-qr {{ text-align: center; margin-top: 12px; }}
        .tk-qr img {{
            width: 96px;
            height: 96px;
            border: 1px solid #dce3dc;
            border-radius: 10px;
            padding: 4px;
            background: #fff;
        }}
        .tk-wa-link {{
            display: block;
            text-align: center;
            background: #16a34a;
            color: #ffffff !important;
            text-decoration: none !important;
            font-weight: 800;
            padding: 10px 14px;
            border-radius: 10px;
            margin: 12px auto 0 auto;
            max-width: 440px;
            font-size: 0.92rem;
        }}
        .tk-wa-link:hover {{ background: #15803d; }}
        .split-mini {{
            max-width: 440px;
            margin: 12px auto 0 auto;
            background: #fffbeb;
            border: 1.5px dashed #d97706;
            border-radius: 12px;
            padding: 12px 15px;
            font-size: 0.85rem;
            color: #78350f;
            direction: {d};
            text-align: {al};
        }}

        /* Sidebar link buttons */
        .sb-link {{
            display: block;
            background: #ffffff;
            border: 1px solid #cdd9ce;
            color: #182b1b !important;
            text-decoration: none !important;
            font-weight: 700;
            font-size: 0.84rem;
            padding: 8px 12px;
            border-radius: 9px;
            margin-bottom: 7px;
            text-align: {al};
        }}
        .sb-link:hover {{ background: #e1eee2; border-color: #2a4d2f; }}
        .sb-box {{
            background: #ffffff;
            border: 1px solid #d4dfd4;
            border-radius: 11px;
            padding: 11px 13px;
            margin: 10px 0;
            font-size: 0.82rem;
            direction: {d};
            text-align: {al};
        }}
        .sb-box ul {{ margin: 6px 0 0 0; padding-{al}: 17px; line-height: 1.65; }}

        /* Primary Button */
        button[kind="primary"] {{
            background-color: #2a4d2f !important;
            border-color: #182b1b !important;
            color: #ffffff !important;
            font-weight: 800 !important;
            border-radius: 10px !important;
        }}
        button[kind="primary"]:hover {{
            background-color: #182b1b !important;
        }}
        </style>
        """),
        unsafe_allow_html=True,
    )


def render_exec_table(df: pd.DataFrame, col_labels: dict, highlight_col=None, highlight_val=None, best_badge="Best"):
    cols = [c for c in col_labels.keys() if c in df.columns]
    ths = "".join(f"<th>{html.escape(col_labels[c])}</th>" for c in cols)
    rows_html = []
    for _, row in df.iterrows():
        is_best = highlight_col is not None and str(row.get(highlight_col, "")) == str(highlight_val)
        cls = ' class="best-row"' if is_best else ""
        tds = []
        for c in cols:
            val = row[c]
            if c == "Paired_t_pvalue":
                if pd.isna(val):
                    txt = "—"
                elif float(val) < 0.0001:
                    txt = f"{float(val):.2e}"
                else:
                    txt = f"{float(val):.4f}"
            elif isinstance(val, (float, np.floating)):
                if c in ("Wait_R2", "Acidity_AUC"):
                    txt = f"{val:.4f}"
                else:
                    txt = f"{val:.2f}"
            else:
                txt = html.escape(str(val))
            if is_best and c == highlight_col:
                txt = f'{txt}<span class="best-pill">{html.escape(best_badge)}</span>'
            tds.append(f'<td dir="ltr">{txt}</td>' if c != "Scenario" else f"<td>{txt}</td>")
        rows_html.append(f"<tr{cls}>{''.join(tds)}</tr>")
    return raw_html(f"""
    <div class="tbl-wrap">
      <table class="exec-tbl">
        <thead><tr>{ths}</tr></thead>
        <tbody>{''.join(rows_html)}</tbody>
      </table>
    </div>
    """)


def style_plotly(fig: go.Figure, title: str = "", height: int = 365):
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#182b1b", family="Cairo, Segoe UI, Arial, sans-serif"), x=0.5, xanchor="center"),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#fafcfa",
        font=dict(family="Cairo, Segoe UI, Arial, sans-serif", color="#1c241d", size=12),
        height=height,
        margin=dict(l=46, r=24, t=52, b=52),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
    )
    fig.update_xaxes(showgrid=False, linecolor="#cbd5cd")
    fig.update_yaxes(gridcolor="#e4ebe4", gridwidth=1, griddash="dot", linecolor="#cbd5cd")
    return fig


def translate_risk(status_text: str, lang: str, t: dict) -> str:
    if lang == "ar":
        return status_text
    if "🔴" in status_text:
        return t["risk_high"]
    if "🟡" in status_text:
        return t["risk_med"]
    return t["risk_ok"]


# =====================================================================
# SIDEBAR (CLEAN BRANDING + LANGUAGE SWITCHER + LINKS)
# =====================================================================
with st.sidebar:
    lang_choice = st.radio(
        "🌐 اللغة / Language",
        ["العربية (RTL)", "English (LTR)"],
        index=0,
        horizontal=True,
        key="ui_lang_selector",
    )
    lang = "ar" if lang_choice.startswith("العربية") else "en"
    t = TEXT[lang]
    is_rtl = lang == "ar"

    inject_css(is_rtl)

    st.markdown(
        raw_html(f"""
        <div style="margin-top:8px;">
          <div style="font-size:1.15rem; font-weight:900; color:#182b1b;">{t['sidebar_title']}</div>
          <div style="font-size:0.80rem; color:#4b5c4e; margin-top:2px;">{t['sidebar_course']}</div>
        </div>
        <div class="sb-box">
          <strong>{t['sidebar_specs_title']}</strong>
          <ul>{''.join(f'<li>{s}</li>' for s in t['sidebar_specs'])}</ul>
        </div>
        <div style="font-size:0.82rem; font-weight:800; color:#182b1b; margin:12px 0 6px 0;">{t['sidebar_links_title']}</div>
        <a class="sb-link" href="{LIVE_URL}" target="_blank">{t['link_live']}</a>
        <a class="sb-link" href="{REPO_URL}" target="_blank">{t['link_repo']}</a>
        """),
        unsafe_allow_html=True,
    )

# =====================================================================
# LOAD ARTIFACTS & ML MODEL
# =====================================================================
ml_bundle = load_ml_bundle()
run_meta, ml_meta, df_sum, df_sens, df_ml, live_hits = load_artifacts()

# =====================================================================
# HERO HEADER
# =====================================================================
st.markdown(
    raw_html(f"""
    <div class="hero-banner">
      <div class="hero-badges">
        <span class="hero-badge">{t['badge_course']}</span>
        <a class="hero-badge" href="{REPO_URL}" target="_blank">{t['badge_ver']} ↗</a>
      </div>
      <h1>{t['hero_title']}</h1>
      <p>{t['hero_sub']}</p>
    </div>
    """),
    unsafe_allow_html=True,
)

# =====================================================================
# MAIN TABS
# =====================================================================
tab1, tab2, tab3, tab4 = st.tabs(t["tabs"])

# ---------------------------------------------------------------------
# TAB 1: BENCHMARK RESULTS (INSTANT EXECUTIVE OVERVIEW)
# ---------------------------------------------------------------------
with tab1:
    sync_msg = t["data_live"] if live_hits >= 3 else t["data_fallback"]
    st.markdown(f'<div class="status-strip">{sync_msg}</div>', unsafe_allow_html=True)

    best_pol = str(run_meta.get("best_policy", "HYBRID"))
    best_row = df_sum[df_sum["Policy"] == best_pol]
    best_util = float(best_row["Effective_Util_Pct"].iloc[0]) if not best_row.empty else 81.13
    nobrk_row = df_sens[df_sens["Scenario"].astype(str).str.contains("No Breakdowns", case=False, na=False)]
    nobrk_util = float(nobrk_row["Effective_Util_Pct"].iloc[0]) if not nobrk_row.empty else 84.79
    p_best = float(run_meta.get("best_p_value", 2.6e-12))
    p_txt = "p < 0.0001" if p_best < 0.0001 else f"p = {p_best:.4f}"

    st.markdown(
        raw_html(f"""
        <div class="kpi-row">
          <div class="kpi-card ok">
            <div class="kpi-lbl">{t['kpi_wait_lbl']} ({best_pol})</div>
            <div class="kpi-val">{run_meta.get('wait_reduction_pct', 31.98):.2f}%</div>
            <div class="kpi-sub">{t['kpi_wait_sub'].format(fifo=run_meta.get('fifo_wait_min', 203.49), best=run_meta.get('best_wait_min', 138.41))} • <span dir="ltr">{p_txt}</span></div>
          </div>
          <div class="kpi-card gold">
            <div class="kpi-lbl">{t['kpi_ot_lbl']}</div>
            <div class="kpi-val">-{run_meta.get('overtime_saved_hrs', 1.57):.2f} h</div>
            <div class="kpi-sub">{t['kpi_ot_sub'].format(fifo=run_meta.get('fifo_overtime_hrs', 9.62), best=run_meta.get('best_overtime_hrs', 8.05))}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-lbl">{t['kpi_util_lbl']}</div>
            <div class="kpi-val">{best_util:.2f}%</div>
            <div class="kpi-sub">{t['kpi_util_sub'].format(nobrk=nobrk_util)}</div>
          </div>
          <div class="kpi-card warn">
            <div class="kpi-lbl">{t['kpi_brk_lbl']}</div>
            <div class="kpi-val">+{run_meta.get('breakdown_wait_delta_min', 18.99):.2f} m</div>
            <div class="kpi-sub">{t['kpi_brk_sub'].format(ot=run_meta.get('breakdown_ot_delta_hrs', 0.83))}</div>
          </div>
          <div class="kpi-card blue">
            <div class="kpi-lbl">{t['kpi_ml_lbl']}</div>
            <div class="kpi-val">{ml_meta.get('overall_acidity_acc_pct', 99.31):.2f}%</div>
            <div class="kpi-sub">{t['kpi_ml_sub'].format(auc=ml_meta.get('overall_acidity_auc', 0.9990), mae=ml_meta.get('overall_wait_mae_min', 86.43))}</div>
          </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    st.markdown(f'<div class="sec-title">{t["sec_policy_charts"]}</div>', unsafe_allow_html=True)
    ch1, ch2 = st.columns(2)

    with ch1:
        df_plot = df_sum.copy()
        bar_colors = [POLICY_COLORS.get(p, "#2a4d2f") for p in df_plot["Policy"]]
        y_top = df_plot["Avg_Wait_Min"] + df_plot["Wait_CI95"]
        y_pad = max(8.0, float(y_top.max()) * 0.03)
        fig_wait = go.Figure(
            data=[
                go.Bar(
                    x=df_plot["Policy"],
                    y=df_plot["Avg_Wait_Min"],
                    error_y=dict(type="data", array=df_plot["Wait_CI95"], visible=True, color="#182b1b", thickness=1.8, width=6),
                    marker_color=bar_colors,
                    marker_line_color="#182b1b",
                    marker_line_width=0.9,
                    showlegend=False,
                    hovertemplate="<b>%{x}</b><br>%{y:.2f} min<extra></extra>",
                ),
                go.Scatter(
                    x=df_plot["Policy"],
                    y=y_top + y_pad,
                    mode="text",
                    text=[f"<b>{v:.1f}</b>" for v in df_plot["Avg_Wait_Min"]],
                    textposition="top center",
                    textfont=dict(size=12, color="#182b1b"),
                    showlegend=False,
                    hoverinfo="skip",
                ),
            ]
        )
        fig_wait.update_yaxes(title_text=t["chart_wait_y"], range=[0, float(y_top.max()) * 1.24])
        style_plotly(fig_wait, t["chart_wait_title"], height=375)
        st.plotly_chart(fig_wait, use_container_width=True)

    with ch2:
        ot_max = float(df_sum["Overtime_Hrs"].max())
        u_min = float(df_sum["Effective_Util_Pct"].min())
        u_max = float(df_sum["Effective_Util_Pct"].max())
        u_span = max(u_max - u_min, 4.0)
        y1_max = max(ot_max * 2.25, 1.0)
        y2_bot = max(0.0, u_min - u_span * 2.9)
        y2_top = min(100.0, u_max + u_span * 0.95)

        fig_dual = go.Figure()
        fig_dual.add_trace(
            go.Bar(
                name=t["chart_util_y1"],
                x=df_sum["Policy"],
                y=df_sum["Overtime_Hrs"],
                marker_color="#c89d3c",
                marker_line_color="#7c5c12",
                marker_line_width=0.8,
                yaxis="y",
                text=[f"<b>{v:.2f}</b>" for v in df_sum["Overtime_Hrs"]],
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#1c1917", size=12),
            )
        )
        fig_dual.add_trace(
            go.Scatter(
                name=t["chart_util_y2"],
                x=df_sum["Policy"],
                y=df_sum["Effective_Util_Pct"],
                mode="lines+markers+text",
                line=dict(color="#182b1b", width=3),
                marker=dict(size=10, color="#2e7d32", line=dict(color="#ffffff", width=1.8)),
                text=[f"<b>{v:.1f}%</b>" for v in df_sum["Effective_Util_Pct"]],
                textposition="top center",
                textfont=dict(color="#14532d", size=11),
                yaxis="y2",
            )
        )
        fig_dual.update_layout(
            yaxis=dict(title=t["chart_util_y1"], range=[0, y1_max]),
            yaxis2=dict(
                title=t["chart_util_y2"],
                overlaying="y",
                side="right",
                range=[y2_bot, y2_top],
                showgrid=False,
            ),
        )
        style_plotly(fig_dual, t["chart_util_title"], height=375)
        fig_dual.update_layout(margin=dict(l=54, r=66, t=52, b=68))
        fig_dual.update_layout(yaxis2_showgrid=False)
        st.plotly_chart(fig_dual, use_container_width=True)

    st.markdown(f'<div class="sec-title">{t["sec_summary_tbl"]}</div>', unsafe_allow_html=True)
    st.markdown(
        render_exec_table(df_sum, t["sum_cols"], highlight_col="Policy", highlight_val=best_pol, best_badge=t["best_badge"]),
        unsafe_allow_html=True,
    )

    st.markdown(f'<div class="sec-title">{t["sec_sens"]}</div>', unsafe_allow_html=True)
    sc1, sc2 = st.columns([1.05, 1.0])
    with sc1:
        sens_colors = [
            "#2e7d32" if "No Breakdowns" in str(s) else ("#1e7e34" if "HYBRID" in str(s) else "#1b365d")
            for s in df_sens["Scenario"]
        ]
        x_end = df_sens["Avg_Wait_Min"] + df_sens["Wait_CI95"]
        x_pad = max(6.0, float(x_end.max()) * 0.025)
        fig_sens = go.Figure(
            data=[
                go.Bar(
                    x=df_sens["Avg_Wait_Min"],
                    y=df_sens["Scenario"],
                    orientation="h",
                    error_x=dict(type="data", array=df_sens["Wait_CI95"], visible=True, color="#182b1b", thickness=1.6, width=5),
                    marker_color=sens_colors,
                    showlegend=False,
                    hovertemplate="<b>%{y}</b><br>%{x:.2f} min<extra></extra>",
                ),
                go.Scatter(
                    x=x_end + x_pad,
                    y=df_sens["Scenario"],
                    mode="text",
                    text=[f"<b>{v:.1f} min</b>" for v in df_sens["Avg_Wait_Min"]],
                    textposition="middle right",
                    textfont=dict(size=11, color="#182b1b"),
                    showlegend=False,
                    hoverinfo="skip",
                ),
            ]
        )
        fig_sens.update_yaxes(autorange="reversed", showgrid=False)
        fig_sens.update_xaxes(title_text=t["chart_wait_y"], range=[0, float(x_end.max()) * 1.26], showgrid=True)
        style_plotly(fig_sens, t["chart_sens_title"], height=355)
        fig_sens.update_layout(margin=dict(l=185, r=46, t=52, b=46))
        st.plotly_chart(fig_sens, use_container_width=True)

    with sc2:
        st.markdown(
            render_exec_table(
                df_sens,
                t["sens_cols"],
                highlight_col="Scenario",
                highlight_val="HYBRID (Base + Breakdowns)",
                best_badge=t["best_badge"],
            ),
            unsafe_allow_html=True,
        )

    st.markdown(
        raw_html(f"""
        <div class="insight-card">
          <h4>{t['insights_title']}</h4>
          <ul>{''.join(f'<li>{item}</li>' for item in t['insights'])}</ul>
        </div>
        """),
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------
# TAB 2: LIVE INTERACTIVE SIMULATOR (WIDE CLEAN CONTROLS — NO CRAMPING)
# ---------------------------------------------------------------------
with tab2:
    st.markdown(f'<div class="sec-title">{t["sim_title"]}</div>', unsafe_allow_html=True)

    with st.container(border=True):
        c_p1, c_p2, c_p3, c_p4 = st.columns(4)
        with c_p1:
            policy = st.selectbox(t["sim_policy"], POLICY_ORDER, index=3, key="sim_policy")
        with c_p2:
            max_lines = st.slider(t["sim_lines"], 1, 4, 4, key="sim_max_lines")
        with c_p3:
            malaxers_per_line = st.slider(t["sim_malax"], 4, 10, 7, key="sim_malaxers")
        with c_p4:
            n_reps = st.slider(t["sim_reps"], 5, 30, 10, key="sim_reps")

        c_p5, c_p6, c_p7, c_p8 = st.columns([1.2, 1.1, 1.1, 1.0])
        with c_p5:
            rate_mult = st.slider(t["sim_mult"], 0.70, 1.30, 1.00, 0.05, key="sim_rate_mult")
        with c_p6:
            dynamic_scaling = st.checkbox(t["sim_dyn"], value=True, key="sim_dynamic_scaling")
        with c_p7:
            enable_breakdowns = st.checkbox(t["sim_brk"], value=True, key="sim_breakdowns")
        with c_p8:
            run_btn = st.button(t["sim_run"], type="primary", use_container_width=True, key="sim_run_btn")

    if run_btn:
        with st.spinner(t["sim_spinner"]):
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
            st.session_state["live_sim"] = {
                "df_f": df_f, "df_p": df_p, "last_df": last_df,
                "policy": policy, "max_lines": max_lines,
            }

    if "live_sim" in st.session_state:
        sim = st.session_state["live_sim"]
        df_f, df_p, last_df = sim["df_f"], sim["df_p"], sim["last_df"]
        sim_pol, sim_max = sim["policy"], sim["max_lines"]

        crn_ok = bool((df_f["n_farmers"].values == df_p["n_farmers"].values).all())
        base_wait = float(df_f["avg_wait_min"].mean())
        curr_wait = float(df_p["avg_wait_min"].mean())
        red_pct = ((base_wait - curr_wait) / base_wait) * 100.0 if base_wait > 0 else 0.0
        ot_h = float(df_p["overtime_hours"].mean())
        act_l = float(df_p["avg_active_lines"].mean())
        eff_u = float(df_p["effective_util_pct"].mean())
        acid_r = float(df_p["real_acidity_risk_pct"].mean())

        if crn_ok:
            st.markdown(
                f'<div class="status-strip">{t["sim_crn_ok"]} <strong>{sim_pol}</strong></div>',
                unsafe_allow_html=True,
            )

        st.markdown(
            raw_html(f"""
            <div class="kpi-row">
              <div class="kpi-card ok">
                <div class="kpi-lbl">{t['sim_m_wait']} ({sim_pol})</div>
                <div class="kpi-val">{curr_wait:.1f} min</div>
                <div class="kpi-sub">{-red_pct:+.1f}% vs FIFO ({base_wait:.1f})</div>
              </div>
              <div class="kpi-card gold">
                <div class="kpi-lbl">{t['sim_m_ot']}</div>
                <div class="kpi-val">{ot_h:.2f} hrs</div>
                <div class="kpi-sub">FIFO: {df_f['overtime_hours'].mean():.2f} hrs</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-lbl">{t['sim_m_lines']}</div>
                <div class="kpi-val">{act_l:.2f} / {sim_max}</div>
                <div class="kpi-sub">{eff_u:.1f}% util</div>
              </div>
              <div class="kpi-card warn">
                <div class="kpi-lbl">{t['sim_m_acid']}</div>
                <div class="kpi-val">{acid_r:.1f}%</div>
                <div class="kpi-sub">FIFO: {df_f['real_acidity_risk_pct'].mean():.1f}%</div>
              </div>
            </div>
            """),
            unsafe_allow_html=True,
        )

        scol1, scol2 = st.columns(2)
        with scol1:
            stage_df = pd.DataFrame({
                "Stage": t["sim_stages"],
                "Wait": [
                    last_df["wait_weigh"].mean(), last_df["wait_wash"].mean(),
                    last_df["wait_malax"].mean(), last_df["wait_decanter"].mean(),
                    last_df["wait_sep"].mean(), last_df["wait_fill"].mean(),
                ],
            })
            fig_st = px.bar(
                stage_df, x="Stage", y="Wait", color="Stage",
                color_discrete_sequence=["#182b1b", "#2a4d2f", "#c89d3c", "#d97706", "#2a7b88", "#1d4ed8"],
                text_auto=".1f",
            )
            fig_st.update_layout(showlegend=False)
            fig_st.update_yaxes(title_text=t["chart_wait_y"])
            fig_st.update_xaxes(title_text="")
            style_plotly(fig_st, t["sim_stage_title"], height=360)
            st.plotly_chart(fig_st, use_container_width=True)

        with scol2:
            fig_h = px.histogram(
                last_df, x="total_wait", nbins=24,
                color_discrete_sequence=[POLICY_COLORS.get(sim_pol, "#2e7d32")],
            )
            fig_h.add_vline(
                x=float(last_df["total_wait"].mean()),
                line_dash="dash", line_color="#c81e1e",
                annotation_text=f"Mean: {last_df['total_wait'].mean():.1f}m",
            )
            fig_h.update_xaxes(title_text=t["sim_hist_x"])
            fig_h.update_yaxes(title_text=t["sim_hist_y"])
            style_plotly(fig_h, f"{t['sim_hist_title']} ({sim_pol})", height=360)
            st.plotly_chart(fig_h, use_container_width=True)

        st.markdown(f'<div class="sec-title">{t["sim_tbl_title"]}</div>', unsafe_allow_html=True)
        st.dataframe(df_p, use_container_width=True, hide_index=True)
        st.download_button(
            t["sim_dl_btn"],
            data=df_p.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"olive_mill_sim_{sim_pol}_{n_reps}runs.csv",
            mime="text/csv",
            key="sim_download_csv",
        )
    else:
        st.markdown(
            raw_html(f"""
            <div class="idle-card">
              <h3>{t['sim_idle_title']}</h3>
              <p>{t['sim_idle_desc']}</p>
            </div>
            """),
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------
# TAB 3: BANK-STYLE AI FARMER TICKET (XGBOOST CLOSED LOOP)
# ---------------------------------------------------------------------
with tab3:
    st.markdown(f'<div class="sec-title">{t["tk_title"]}</div>', unsafe_allow_html=True)

    if ml_bundle is not None:
        m = ml_bundle.get("metrics", {})
        st.markdown(
            f'<div class="status-strip">{t["tk_ai_on"].format(engine=ml_bundle.get("engine", "XGBoost"), acc=m.get("overall_acidity_acc_pct", "—"), auc=m.get("overall_acidity_auc", "—"), mae=m.get("overall_wait_mae_min", "—"))}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(f'<div class="status-strip">{t["tk_ai_off"]}</div>', unsafe_allow_html=True)

    col_form, col_card = st.columns([1.15, 0.85], gap="large")

    with col_form:
        with st.container(border=True):
            fc1, fc2 = st.columns(2)
            with fc1:
                farmer_name = st.text_input(t["tk_name"], value=t["tk_default_name"], key="tk_farmer_name")
                current_weight = st.number_input(t["tk_curr_kg"], min_value=100, max_value=5000, value=600, step=50, key="tk_curr_kg")
                harvest_age = st.selectbox(t["tk_age"], [4, 12, 24, 36, 48], index=1, key="tk_harvest_age")
                booking_day = st.selectbox(t["tk_day"], t["tk_day_opts"], index=0, key=f"tk_booking_day_{lang}")
                ticket_policy = st.selectbox(t["tk_pol"], POLICY_ORDER, index=3, key="tk_policy")
                down_lines = st.selectbox(t["tk_down"], [0, 1, 2, 3], index=0, key="tk_down_lines")

            with fc2:
                farmer_phone = st.text_input(t["tk_phone"], placeholder="079xxxxxxx", key="tk_phone")
                expected_extra = st.number_input(t["tk_extra_kg"], min_value=0, max_value=5000, value=0, step=50, key="tk_extra_kg")
                container_label = st.selectbox(t["tk_cont"], list(t["tk_cont_opts"].keys()), index=1, key=f"tk_container_{lang}")
                queue_loads = st.slider(t["tk_q"], 0, 80, 12, key="tk_queue_loads")
                custom_pending_kg = st.number_input(t["tk_pend"], min_value=0, max_value=80000, value=0, step=500, key="tk_pending_kg")
                shift_hour = st.slider(t["tk_hour"], 0.0, 12.0, 6.0, 0.5, key="tk_shift_hour")

            unann_extra = st.number_input(t["tk_unann"], min_value=0, max_value=2000, value=0, step=50, key="tk_unann_extra")

            booked_kg = current_weight + expected_extra
            booked_malax = max(1, math.ceil(booked_kg / 600))
            max_cap = booked_malax * 600
            has_overflow = unann_extra > 0 and (booked_kg + unann_extra) > max_cap
            overflow_kg = (booked_kg + unann_extra - max_cap) if has_overflow else 0
            split_mode = 0

            if unann_extra > 0 and not has_overflow:
                st.markdown(
                    f'<div class="status-strip">{t["tk_split_ok"].format(tot=booked_kg + unann_extra, m=booked_malax, cap=max_cap)}</div>',
                    unsafe_allow_html=True,
                )
            elif has_overflow:
                chosen_split = st.radio(
                    t["tk_split_lbl"].format(ov=overflow_kg),
                    t["tk_split_opts"],
                    horizontal=True,
                    key=f"tk_split_mode_{lang}",
                )
                split_mode = 0 if chosen_split == t["tk_split_opts"][0] else 1

    effective_kg = (max_cap if (has_overflow and split_mode == 0) else (booked_kg + unann_extra))
    pending_kg_val = custom_pending_kg if custom_pending_kg > 0 else None

    ticket = estimate_farmer_ticket(
        farmer_name or t["tk_default_name"],
        effective_kg,
        queue_loads,
        policy=ticket_policy,
        max_lines=4,
        harvest_age_hrs=float(harvest_age),
        container=t["tk_cont_opts"][container_label],
        pending_kg=pending_kg_val,
        down_lines=down_lines,
        arrival_time=shift_hour * 60.0,
        ml_bundle=ml_bundle,
    )

    day_add = t["tk_day_opts"].index(booking_day)
    now = datetime.now()
    est_start = now + timedelta(days=day_add, minutes=ticket["est_wait_min"])
    est_end = est_start + timedelta(minutes=ticket["est_proc_min"])
    day_str = t["tk_days"][est_start.weekday()]
    t_code = f"M-{queue_loads + 1:03d}"
    t_code2 = f"M-{queue_loads + 2:03d}"
    risk_txt = translate_risk(ticket["fermentation_status"], lang, t)

    qr_payload = urllib.parse.quote(
        f"Ticket:{t_code}|Farmer:{farmer_name}|Policy:{ticket_policy}|Line:{ticket['assigned_line']}|Kg:{effective_kg}"
    )
    qr_url = f"https://api.qrserver.com/v1/create-qr-code/?size=110x110&data={qr_payload}"

    prob = ticket["acidity_risk_prob_pct"]
    if prob is not None:
        bar_color = "#dc2626" if prob >= 60 else ("#d97706" if prob >= 30 else "#16a34a")
        ai_prob_html = f"""
        <div class="tk-row" style="display:block; border-bottom:none; padding-top:8px;">
          <div style="display:flex; justify-content:space-between; align-items:center;">
            <span class="tk-k">{t['tk_r_prob']}</span>
            <span class="tk-v" dir="ltr" style="color:{bar_color};">{prob:.1f}%</span>
          </div>
          <div class="prob-bar-wrap">
            <div class="prob-bar-fill" style="width:{min(max(prob, 2), 100):.1f}%; background:{bar_color};"></div>
          </div>
        </div>
        """
    else:
        ai_prob_html = ""

    with col_card:
        st.markdown(
            raw_html(f"""
            <div class="bank-ticket">
              <div class="tk-head">
                <h3>{t['tk_card_title']}</h3>
                <span>{t['tk_card_sub']}</span>
              </div>
              <div class="tk-num">{t_code}</div>
              <div class="tk-row"><span class="tk-k">{t['tk_r_name']}</span><span class="tk-v">{html.escape(farmer_name or '—')}</span></div>
              <div class="tk-row"><span class="tk-k">{t['tk_r_src']}</span><span class="tk-v" dir="ltr" style="font-size:0.80rem; color:#2a4d2f;">{html.escape(ticket['prediction_source'])}</span></div>
              <div class="tk-row"><span class="tk-k">{t['tk_r_wt']}</span><span class="tk-v" dir="ltr">{effective_kg:,} {t['tk_unit_kg']}</span></div>
              <div class="tk-row"><span class="tk-k">{t['tk_r_mal']}</span><span class="tk-v">{ticket['malaxers_needed']} {t['tk_unit_mal']} ({t['tk_cap']} {ticket['malaxers_needed']*600:,})</span></div>
              <div class="tk-row"><span class="tk-k">{t['tk_r_line']}</span><span class="tk-v">{t['tk_line_word']} #{ticket['assigned_line']} ({ticket['active_lines']}/4)</span></div>
              <div class="tk-row"><span class="tk-k">{t['tk_r_wait']}</span><span class="tk-v" dir="ltr">{ticket['est_wait_min']} {t['tk_unit_min']}</span></div>
              <div class="tk-row"><span class="tk-k">{t['tk_r_start']}</span><span class="tk-v">{day_str} — <span dir="ltr">{est_start.strftime('%I:%M %p')}</span></span></div>
              <div class="tk-row"><span class="tk-k">{t['tk_r_end']}</span><span class="tk-v" dir="ltr">{est_end.strftime('%I:%M %p')}</span></div>
              <div class="tk-row"><span class="tk-k">{t['tk_r_age']}</span><span class="tk-v" dir="ltr">{ticket['effective_age_hrs']} {t['tk_unit_hr']}</span></div>
              <div class="tk-row"><span class="tk-k">{t['tk_r_risk']}</span><span class="tk-v">{risk_txt}</span></div>
              {ai_prob_html}
              <div class="tk-qr">
                <img src="{qr_url}" alt="QR Code" />
                <div style="font-size:0.75rem; color:#5a665c; margin-top:4px;">{t['tk_qr_note']}</div>
              </div>
            </div>
            """),
            unsafe_allow_html=True,
        )

        if has_overflow and split_mode == 0:
            extra_m = math.ceil(overflow_kg / 600)
            st.markdown(
                raw_html(f"""
                <div class="split-mini">
                  <strong>{t['tk_split_card_hdr']} — {t_code2}</strong><br/>
                  {t['tk_split_card_body'].format(ov=overflow_kg, em=extra_m, cap=max_cap)}
                </div>
                """),
                unsafe_allow_html=True,
            )

        clean_phone = "".join(ch for ch in farmer_phone if ch.isdigit())
        if clean_phone.startswith("0"):
            clean_phone = "962" + clean_phone[1:]
        if lang == "ar":
            wa_msg = f"مرحباً {farmer_name}، تذكرة دورك في معصرة الزيتون هي ({t_code}). الخط #{ticket['assigned_line']} | الوزن: {effective_kg} كغم | الانتظار المتوقع: {ticket['est_wait_min']} دقيقة | البدء: {est_start.strftime('%I:%M %p')}."
        else:
            wa_msg = f"Hello {farmer_name}, your olive mill ticket is {t_code}. Line #{ticket['assigned_line']} | Weight: {effective_kg} kg | Est. wait: {ticket['est_wait_min']} min | Start: {est_start.strftime('%I:%M %p')}."
        wa_url = f"https://wa.me/{clean_phone}?text={urllib.parse.quote(wa_msg)}"
        st.markdown(f'<a class="tk-wa-link" href="{wa_url}" target="_blank">{t["tk_wa_btn"]}</a>', unsafe_allow_html=True)

# ---------------------------------------------------------------------
# TAB 4: XGBOOST SURROGATE MODEL ANALYTICS
# ---------------------------------------------------------------------
with tab4:
    st.markdown(
        raw_html(f"""
        <div class="kpi-row">
          <div class="kpi-card ok">
            <div class="kpi-lbl">{t['ml_k_acc']}</div>
            <div class="kpi-val">{ml_meta.get('overall_acidity_acc_pct', 99.31):.2f}%</div>
            <div class="kpi-sub">{ml_meta.get('engine', 'XGBoost')} • Test: {ml_meta.get('test_rows', 4915):,} rows</div>
          </div>
          <div class="kpi-card blue">
            <div class="kpi-lbl">{t['ml_k_auc']}</div>
            <div class="kpi-val">{ml_meta.get('overall_acidity_auc', 0.9990):.4f}</div>
            <div class="kpi-sub">Seeds 324–329 (Unseen Days)</div>
          </div>
          <div class="kpi-card gold">
            <div class="kpi-lbl">{t['ml_k_f1']}</div>
            <div class="kpi-val">{ml_meta.get('overall_acidity_f1', 0.9874):.4f}</div>
            <div class="kpi-sub">Zero Data Leakage Split</div>
          </div>
          <div class="kpi-card warn">
            <div class="kpi-lbl">{t['ml_k_mae']}</div>
            <div class="kpi-val">{ml_meta.get('overall_wait_mae_min', 86.43):.2f} m</div>
            <div class="kpi-sub">Overall R² = {ml_meta.get('overall_wait_r2', 0.3343):.4f}</div>
          </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    mc1, mc2 = st.columns(2)
    with mc1:
        m_colors = [POLICY_COLORS.get(p, "#2a4d2f") for p in df_ml["Policy"]]
        fig_mae = go.Figure(
            data=[
                go.Bar(
                    x=df_ml["Policy"],
                    y=df_ml["Wait_MAE_Min"],
                    marker_color=m_colors,
                    marker_line_color="#182b1b",
                    marker_line_width=0.9,
                    text=[f"{m:.1f}m<br>(R²={r:.2f})" for m, r in zip(df_ml["Wait_MAE_Min"], df_ml["Wait_R2"])],
                    textposition="outside",
                )
            ]
        )
        fig_mae.update_yaxes(title_text="MAE (min)", range=[0, float(df_ml["Wait_MAE_Min"].max()) * 1.28])
        style_plotly(fig_mae, t["ml_c1_title"], height=375)
        st.plotly_chart(fig_mae, use_container_width=True)

    with mc2:
        has_imp = (
            ml_bundle is not None
            and hasattr(ml_bundle.get("reg"), "feature_importances_")
            and "columns" in ml_bundle
        )
        if has_imp:
            imp = (
                pd.Series(ml_bundle["reg"].feature_importances_, index=ml_bundle["columns"])
                .sort_values(ascending=True)
                .tail(10)
            )
            fig_imp = go.Figure(
                data=[
                    go.Bar(
                        x=imp.values,
                        y=imp.index,
                        orientation="h",
                        marker_color="#c89d3c",
                        marker_line_color="#7c5c12",
                        marker_line_width=0.7,
                        text=[f"{v:.3f}" for v in imp.values],
                        textposition="outside",
                    )
                ]
            )
            fig_imp.update_xaxes(range=[0, float(imp.max()) * 1.25], title_text="Feature Importance")
            fig_imp.update_yaxes(showgrid=False)
            style_plotly(fig_imp, t["ml_c2_title"], height=375)
            fig_imp.update_layout(margin=dict(l=185, r=42, t=52, b=46))
        else:
            fig_imp = go.Figure(
                data=[
                    go.Bar(
                        x=df_ml["Policy"],
                        y=df_ml["Acidity_Acc_Pct"],
                        marker_color="#2a4d2f",
                        text=[f"{v:.2f}%" for v in df_ml["Acidity_Acc_Pct"]],
                        textposition="outside",
                    )
                ]
            )
            fig_imp.update_yaxes(range=[97.5, 100.3], title_text="Accuracy (%)")
            style_plotly(fig_imp, t["ml_c2_fallback"], height=375)
        st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown(f'<div class="sec-title">{t["ml_tbl_title"]}</div>', unsafe_allow_html=True)
    st.markdown(
        render_exec_table(df_ml, t["ml_cols"], highlight_col="Policy", highlight_val=best_pol, best_badge=t["best_badge"]),
        unsafe_allow_html=True,
    )

    st.markdown(
        raw_html(f"""
        <div class="insight-card">
          <h4>{t['ml_note_title']}</h4>
          <p style="margin:0; font-size:0.90rem; line-height:1.7;">{t['ml_note_body']}</p>
        </div>
        """),
        unsafe_allow_html=True,
    )
