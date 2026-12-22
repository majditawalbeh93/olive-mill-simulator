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

from olive_mill_simpy import compute_batch_timeline, estimate_farmer_ticket, run_simulation

# =====================================================================
# PAGE CONFIG & CONSTANTS
# =====================================================================
st.set_page_config(
    page_title="Olive Mill Digital Twin | نظام إدارة معصرة الزيتون",
    page_icon="🫒",
    layout="wide",
    initial_sidebar_state="expanded",
)

REPO_URL = "https://github.com/majditawalbeh93/olive-mill-simulator"
LIVE_URL = "https://majditawalbeh93.github.io/olive-mill-simulator/"
LIVE_STATE_PATH = "results/live_mill_state.json"
MALAX_MINUTES = 45
RESET_PASSWORD = "0000"
MALAXER_CAP_KG = 600
LINE_FULL_THRESHOLD_KG = 4200
LINE_CAPACITY_KG_PER_HR = 1800
CHANGEOVER_MINUTES = 5
TIN_WEIGHT_KG = 16
PLOT_CFG = {"displayModeBar": False, "responsive": True}

POLICY_ORDER = ["FIFO", "SPT", "APPOINTMENTS", "HYBRID", "SMART_QUALITY"]
POLICY_COLORS = {
    "FIFO": "#1b365d",
    "SPT": "#2a7b88",
    "APPOINTMENTS": "#d9822b",
    "HYBRID": "#2e7d32",
    "SMART_QUALITY": "#7b1fa2",
}

FALLBACK_RUN_META = {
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
# BILINGUAL PRODUCT TEXT (AR / EN — CLEAN, ZERO ACADEMIC FLUFF)
# =====================================================================
TEXT = {
    "ar": {
        "sidebar_title": "🫒 نظام إدارة معصرة الزيتون",
        "sidebar_sub": "4 خطوط × 7 خلاطات • 1,800 كغم/ساعة • عجن 45د",
        "sidebar_stats_title": "حالة التشغيل الآن",
        "sb_loads": "الأدوار النشطة",
        "sb_weight": "الوزن في المعصرة",
        "sb_lines": "الخطوط المفتوحة",
        "sb_yield": "متوسط التصافي اليوم",
        "sidebar_links_title": "الوصول السريع",
        "link_live": "🏭 غرفة التحكم وشاشة الصالة",
        "link_repo": "💻 الكود المصدري (GitHub)",
        "badge_left": "🫒 نظام التشغيل الذكي لمعصرة الزيتون",
        "badge_right": "4 خطوط × 7 خلاطات • 28 خلاطاً",
        "hero_title": "إدارة وتشغيل معصرة الزيتون",
        "hero_sub": "استقبال المزارعين وإصدار التذاكر، تعديل الأوزان وفصل الفائض، توثيق نسبة التصافي، ومقارنة خطط التشغيل.",
        "tabs": [
            "🎫 الاستقبال والطابور الحي",
            "📊 أداء المعصرة والسياسات",
            "⚡ المحاكي التشغيلي",
            "📈 دقة التنبؤ",
        ],
        "sub_tabs": [
            "🆕 إصدار تذكرة جديدة",
            "➕ إضافة زيتون لتذكرة قائمة",
            "📋 الطابور الحي وسجل التصافي",
        ],
        # Sub-tab 1: New Ticket
        "tk_name": "اسم المزارع",
        "tk_name_ph": "أدخل اسم المزارع...",
        "tk_phone": "رقم الهاتف (واتساب)",
        "tk_kg": "وزن الزيتون (كغم)",
        "tk_age": "عمر القطاف (ساعة)",
        "tk_cont": "نوع التعبئة",
        "tk_cont_opts": {
            "صناديق بلاستيك مثقّبة (آمن)": "Crate",
            "شوالات خيش (متوسط)": "Burlap",
            "شوالات نايلون (سريع التخمّر)": "Nylon",
        },
        "tk_day": "اليوم المطلوب",
        "tk_day_opts": ["اليوم (أقرب دور متاح)", "غداً (+1 يوم)", "بعد غد (+2 يوم)"],
        "tk_adv": "إعدادات التشغيل المتقدمة",
        "tk_pol": "نظام الجدولة",
        "tk_down": "خطوط متوقفة للصيانة الآن",
        "tk_hour": "ساعة الوصول بالوردية",
        "tk_issue_btn": "✅ اعتماد وإصدار التذكرة وإضافتها للطابور",
        "tk_err_name": "يرجى إدخال اسم المزارع أولاً.",
        "tk_issued_ok": "تم إصدار التذكرة {code} للمزارع {name} ({kg} كغم) على الخط #{line}.",
        "tk_card_title": "🫒 تذكرة دور عصر الزيتون",
        "tk_card_sub": "4 خطوط إنتاج × 7 خلاطات (سعة الخلاط 600 كغم)",
        "tk_r_name": "اسم المزارع",
        "tk_r_wt": "وزن الزيتون",
        "tk_r_mal": "الخلاطات المحجوزة",
        "tk_r_line": "خط العصر",
        "tk_r_wait": "مدة الحمولة الكلية",
        "tk_r_start": "بدء خروج الزيت",
        "tk_r_breakdown": "تفصيل الزمن",
        "tk_r_end": "موعد الاستلام المتوقع",
        "tk_r_risk": "حالة جودة الزيتون",
        "tk_qr_note": "امسح الرمز لمتابعة دورك",
        "tk_wa_btn": "📲 إرسال التذكرة عبر واتساب",
        "tk_unit_kg": "كغم",
        "tk_unit_min": "دقيقة",
        "tk_unit_mal": "خلاط",
        "tk_cap": "سعة",
        "tk_line_word": "الخط",
        "tk_days": ["الإثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"],
        "risk_high": "🔴 مرتفع (أولوية قصوى)",
        "risk_med": "🟡 متوسط (يُفضّل العصر قريباً)",
        "risk_ok": "✅ آمن (حموضة طبيعية)",
        # Sub-tab 2: Add Olives to Existing Ticket
        "add_empty_title": "لا توجد تذاكر نشطة في الطابور حالياً",
        "add_empty_desc": "أصدر تذكرة دور جديدة أولاً، وبعدها يمكنك إضافة أي كمية زيتون إضافية لنفس المزارع وتطبيق فصل التذكرة تلقائياً عند تجاوز سعة الخلاط.",
        "add_select": "اختر التذكرة القائمة (برقم الدور أو اسم المزارع)",
        "add_extra_kg": "الكمية الإضافية الجديدة (كغم)",
        "add_cur_wt": "الوزن المسجّل حالياً",
        "add_res_mal": "الخلاطات المحجوزة",
        "add_res_cap": "السعة المحجوزة",
        "add_new_tot": "الإجمالي الجديد",
        "add_fit_ok": "✅ الكمية الجديدة ({tot} كغم) ضمن سعة الخلاطات المحجوزة ({cap} كغم) — غسيل: {wash:.0f}د • ديكانتر: {dec:.0f}د • إجمالي: {dur}.",
        "add_overflow_warn": "⚠️ الوزن الإجمالي ({tot} كغم) يتجاوز السعة المحجوزة ({cap} كغم) بفائض {ov} كغم ({em} خلاط إضافي).",
        "add_mode_lbl": "طريقة المعالجة",
        "add_mode_opts": ["فصل الفائض بتذكرة جديدة (Split-Ticket)", "دمج كامل الوزن بنفس التذكرة"],
        "add_apply_btn": "✅ تنفيذ التحديث وتعديل أوقات الطابور",
        "add_done_fit": "تم تحديث التذكرة {code} إلى {tot} كغم ضمن نفس الخلاطات المحجوزة.",
        "add_done_split": "تم فصل الفائض: بقيت {c1} بوزن {w1} كغم، وصدرت تذكرة مستقلة {c2} بوزن {w2} كغم على الخط #{ln}.",
        "add_done_merge": "تم دمج الوزن: أصبحت التذكرة {code} بوزن {tot} كغم ({m} خلاط) وتحدّثت أوقات الانتظار.",
        # Sub-tab 3: Live Queue & Yield Log
        "q_kpi_kg": "إجمالي الزيتون الآن",
        "q_kpi_cnt": "الأدوار النشطة",
        "q_kpi_yield": "متوسط نسبة التصافي",
        "q_kpi_oil": "إجمالي الزيت الموثّق",
        "q_search": "🔍 ابحث برقم الدور أو اسم المزارع",
        "q_empty": "الطابور فارغ حالياً — المعصرة بانتظار تسجيل أول دور.",
        "q_cols": {
            "ticket": "رقم الدور",
            "name": "المزارع",
            "kg": "الوزن (كغم)",
            "malax": "الخلاطات",
            "line_lbl": "الخط",
            "oil_start_lbl": "بدء الزيت",
            "dur_lbl": "المدة",
            "pickup_lbl": "الاستلام",
            "risk": "حالة الجودة",
            "stage_lbl": "المرحلة الحالية",
        },
        "stage_names": {
            "weighing": "⚖️ توزين وتفريغ",
            "washing": "🚿 غسيل وجرش",
            "malaxing": "🟡 عجن بالخلاط (45د)",
            "pressing": "🛢️ الزيت خارج (ديكانتر)",
            "bottling": "🫙 فرازة وتعبئة",
        },
        "q_act_title": "التحكم بدور محدّد",
        "q_act_pick": "اختر دوراً للإجراء",
        "q_btn_next": "⏭️ تقديم للمرحلة التالية",
        "q_btn_move": "⇄ نقل للخط",
        "q_btn_cancel": "🗑️ إلغاء الدور",
        "q_btn_wa": "📲 واتساب",
        "q_yield_title": "🛢️ إنهاء العصر وتوثيق كمية الزيت ونسبة التصافي",
        "q_yield_kg": "كمية الزيت الناتج (كغم)",
        "q_yield_tins": "أو عدد التنك (1 تنكة = 16 كغم)",
        "q_yield_calc": "نسبة التصافي المحسوبة",
        "q_btn_finish_save": "✅ حفظ التصافي وإنهاء العصر",
        "q_btn_finish_skip": "⏭️ إنهاء بدون تسجيل زيت",
        "q_log_title": "السجل اليومي الكامل",
        "q_dl_csv": "📥 تحميل السجل اليومي (Excel/CSV)",
        "q_reset_exp": "🔒 تصفير المعصرة والسجل بالكامل",
        "q_reset_pw": "كلمة المرور",
        "q_reset_btn": "مسح جميع البيانات",
        "q_reset_err": "كلمة المرور غير صحيحة.",
        "q_reset_ok": "تم تصفير المعصرة والسجل بالكامل.",
        "log_cols": {
            "ticket": "رقم الدور",
            "name": "المزارع",
            "kg": "الزيتون (كغم)",
            "malax": "الخلاطات",
            "line": "الخط",
            "registered_at": "وقت التسجيل",
            "finished_at": "وقت الانتهاء",
            "oil_kg": "الزيت (كغم)",
            "oil_tins": "التنك",
            "yield_pct": "التصافي (%)",
            "status": "الحالة",
        },
        # Tab 2: Performance
        "kpi_wait_lbl": "تحسّن وقت الانتظار",
        "kpi_wait_sub": "من {fifo:.1f} إلى {best:.1f} دقيقة",
        "kpi_ot_lbl": "توفير ساعات الإضافي",
        "kpi_ot_sub": "من {fifo:.2f} إلى {best:.2f} ساعة/يوم",
        "kpi_util_lbl": "الاستغلال الفعلي للخطوط",
        "kpi_util_sub": "يصل إلى {nobrk:.1f}% بدون أعطال",
        "kpi_brk_lbl": "أثر الأعطال والتنظيف",
        "kpi_brk_sub": "+{ot:.2f} ساعة إضافي/يوم عند التوقف",
        "sec_policy_charts": "مقارنة أنظمة الجدولة التشغيلية",
        "chart_wait_title": "متوسط وقت الانتظار بالدقيقة (مع هامش خطأ 95%)",
        "chart_wait_y": "متوسط الانتظار (دقيقة)",
        "chart_util_title": "ساعات العمل الإضافي والاستغلال الفعلي للخطوط",
        "chart_util_y1": "ساعات الإضافي/يوم",
        "chart_util_y2": "الاستغلال الفعلي %",
        "sec_summary_tbl": "ملخص مؤشرات الكفاءة التشغيلية",
        "sum_cols": {
            "Policy": "النظام",
            "Avg_Wait_Min": "متوسط الانتظار (د)",
            "Wait_CI95": "±95% CI",
            "Wait_Reduction_Pct": "التحسن (%)",
            "Overtime_Hrs": "الإضافي (س/يوم)",
            "Acidity_Risk_Pct": "خطر الحموضة (%)",
            "Avg_Active_Lines": "متوسط الخطوط",
            "Effective_Util_Pct": "الاستغلال (%)",
            "Paired_t_pvalue": "الدلالة الإحصائية",
        },
        "best_badge": "الأفضل",
        # Tab 3: Simulator
        "sim_title": "اختبار سيناريوهات التشغيل (What-If)",
        "sim_policy": "نظام الجدولة",
        "sim_lines": "الحد الأقصى للخطوط",
        "sim_malax": "الخلاطات لكل خط",
        "sim_mult": "مضاعف ضغط الموسم",
        "sim_reps": "عدد أيام الاختبار",
        "sim_dyn": "تشغيل ديناميكي بالوزن (كل 4,200 كغم)",
        "sim_brk": "تضمين الأعطال والتنظيف كل 10 طن",
        "sim_run": "🚀 تشغيل الاختبار والمقارنة مع FIFO",
        "sim_spinner": "جاري محاكاة أيام التشغيل...",
        "sim_idle_title": "جاهز لاختبار السيناريو",
        "sim_idle_desc": "عدّل الإعدادات أعلاه ثم اضغط تشغيل لمقارنة النظام المختار مباشرة مع التشغيل العشوائي (FIFO).",
        "sim_m_wait": "متوسط الانتظار",
        "sim_m_ot": "ساعات الإضافي",
        "sim_m_lines": "الخطوط النشطة",
        "sim_m_acid": "خطر الحموضة",
        "sim_stage_title": "أوقات الانتظار عبر مراحل العصر الست",
        "sim_hist_title": "توزيع أوقات انتظار المزارعين",
        "sim_stages": ["1. التوزين", "2. الغسيل", "3. الخلاط", "4. الديكانتر", "5. الفرازة", "6. التعبئة"],
        "sim_hist_x": "إجمالي الانتظار (دقيقة)",
        "sim_hist_y": "عدد المزارعين",
        "sim_tbl_title": "نتائج أيام المحاكاة",
        "sim_dl_btn": "📥 تنزيل النتائج (CSV)",
        "sim_rep_cols": {
            "seed": "اليوم (Seed)",
            "policy": "النظام",
            "n_farmers": "عدد المزارعين",
            "avg_wait_min": "متوسط الانتظار (د)",
            "overtime_hours": "الإضافي (س)",
            "avg_active_lines": "الخطوط النشطة",
            "effective_util_pct": "الاستغلال (%)",
            "real_acidity_risk_pct": "خطر الحموضة (%)",
            "total_downtime_min": "التوقف (د)",
        },
        "sens_exp": "تحليل ضغط الموسم (±15%) وتأثير الأعطال",
        "chart_sens_title": "متوسط وقت الانتظار عبر سيناريوهات الضغط والأعطال",
        "sens_cols": {
            "Scenario": "السيناريو",
            "Avg_Wait_Min": "متوسط الانتظار (د)",
            "Wait_CI95": "±95% CI",
            "Overtime_Hrs": "الإضافي (س/يوم)",
            "Acidity_Risk_Pct": "خطر الحموضة (%)",
            "Avg_Active_Lines": "متوسط الخطوط",
            "Effective_Util_Pct": "الاستغلال (%)",
        },
        # Tab 4: Forecast Diagnostics
        "ml_k_acc": "دقة تصنيف خطر الحموضة",
        "ml_k_auc": "منحنى ROC-AUC",
        "ml_k_f1": "معامل F1-Score",
        "ml_k_mae": "متوسط خطأ الانتظار (MAE)",
        "ml_c1_title": "متوسط خطأ التنبؤ بالانتظار (دقيقة) لكل نظام",
        "ml_c2_title": "أهم 10 عوامل مؤثرة في وقت الانتظار",
        "ml_c2_fallback": "دقة تصنيف خطر الحموضة (%) لكل نظام",
        "ml_tbl_title": "دقة التنبؤ حسب نظام الجدولة",
        "ml_cols": {
            "Policy": "النظام",
            "Test_Rows": "حجم الاختبار",
            "Wait_MAE_Min": "MAE (دقيقة)",
            "Wait_R2": "معامل R²",
            "Acidity_Acc_Pct": "دقة الحموضة (%)",
            "Acidity_AUC": "ROC-AUC",
        },
    },
    "en": {
        "sidebar_title": "🫒 Olive Mill Manager",
        "sidebar_sub": "4 Lines × 7 Malaxers • 1,800 kg/hr • 45m Malax",
        "sidebar_stats_title": "Live Mill Status",
        "sb_loads": "Active Tickets",
        "sb_weight": "Olives in Mill",
        "sb_lines": "Active Lines",
        "sb_yield": "Avg Yield Today",
        "sidebar_links_title": "Quick Links",
        "link_live": "🏭 Live Control Room & TV",
        "link_repo": "💻 Source Code (GitHub)",
        "badge_left": "🫒 Smart Olive Mill Operating System",
        "badge_right": "4 Lines × 7 Malaxers • 28 Units",
        "hero_title": "Olive Mill Operations & Management",
        "hero_sub": "Farmer intake & ticketing, extra-olive updates with automatic ticket splitting, oil yield logging, and operational planning.",
        "tabs": [
            "🎫 Reception & Live Queue",
            "📊 Mill Performance",
            "⚡ What-If Simulator",
            "📈 Forecast Diagnostics",
        ],
        "sub_tabs": [
            "🆕 Issue New Ticket",
            "➕ Add Olives to Existing Ticket",
            "📋 Live Queue & Oil Yield Log",
        ],
        "tk_name": "Farmer Name",
        "tk_name_ph": "Enter farmer name...",
        "tk_phone": "Phone Number (WhatsApp)",
        "tk_kg": "Olive Weight (kg)",
        "tk_age": "Harvest Age (hours)",
        "tk_cont": "Container Type",
        "tk_cont_opts": {
            "Ventilated Plastic Crates (Safe)": "Crate",
            "Burlap Sacks (Medium)": "Burlap",
            "Nylon Sacks (Fast Fermentation)": "Nylon",
        },
        "tk_day": "Preferred Day",
        "tk_day_opts": ["Today (Next Available)", "Tomorrow (+1 day)", "In 2 Days (+2 days)"],
        "tk_adv": "Advanced Operational Settings",
        "tk_pol": "Scheduling Mode",
        "tk_down": "Lines Down for Maintenance",
        "tk_hour": "Shift Arrival Hour",
        "tk_issue_btn": "✅ Approve & Issue Ticket to Queue",
        "tk_err_name": "Please enter the farmer's name first.",
        "tk_issued_ok": "Issued ticket {code} for {name} ({kg} kg) on Line #{line}.",
        "tk_card_title": "🫒 Olive Mill Pressing Ticket",
        "tk_card_sub": "4 Production Lines × 7 Malaxers (600 kg each)",
        "tk_r_name": "Farmer Name",
        "tk_r_wt": "Olive Weight",
        "tk_r_mal": "Reserved Malaxers",
        "tk_r_line": "Assigned Line",
        "tk_r_wait": "Total Batch Time",
        "tk_r_start": "Oil Flow Start",
        "tk_r_breakdown": "Stage Breakdown",
        "tk_r_end": "Estimated Pickup",
        "tk_r_risk": "Quality Status",
        "tk_qr_note": "Scan QR code to track your turn",
        "tk_wa_btn": "📲 Send Ticket via WhatsApp",
        "tk_unit_kg": "kg",
        "tk_unit_min": "min",
        "tk_unit_mal": "malaxer(s)",
        "tk_cap": "cap",
        "tk_line_word": "Line",
        "tk_days": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        "risk_high": "🔴 High (Urgent Priority)",
        "risk_med": "🟡 Medium (Press Soon)",
        "risk_ok": "✅ Safe (Normal Acidity)",
        "add_empty_title": "No Active Tickets in the Queue",
        "add_empty_desc": "Issue a ticket first, then you can add extra olives for that farmer anytime and automatically split overflow above malaxer capacity.",
        "add_select": "Select Existing Ticket (Code or Farmer Name)",
        "add_extra_kg": "Additional Olives Brought (kg)",
        "add_cur_wt": "Current Weight",
        "add_res_mal": "Reserved Malaxers",
        "add_res_cap": "Reserved Capacity",
        "add_new_tot": "New Total Weight",
        "add_fit_ok": "✅ New total ({tot} kg) fits inside reserved capacity ({cap} kg) — Wash: {wash:.0f}m • Decanter: {dec:.0f}m • Total: {dur}.",
        "add_overflow_warn": "⚠️ Total weight ({tot} kg) exceeds reserved capacity ({cap} kg) by {ov} kg ({em} extra malaxer(s)).",
        "add_mode_lbl": "How to handle overflow",
        "add_mode_opts": ["Split overflow into a new ticket (Split-Ticket)", "Merge full weight into same ticket"],
        "add_apply_btn": "✅ Apply Update & Refresh Queue Times",
        "add_done_fit": "Updated {code} to {tot} kg within reserved malaxer capacity.",
        "add_done_split": "Split applied: {c1} keeps {w1} kg, and new ticket {c2} issued for {w2} kg on Line #{ln}.",
        "add_done_merge": "Merged: {code} updated to {tot} kg ({m} malaxer(s)) and wait times refreshed.",
        "q_kpi_kg": "Total Olives in Mill",
        "q_kpi_cnt": "Active Tickets",
        "q_kpi_yield": "Avg Extraction Yield",
        "q_kpi_oil": "Documented Oil Output",
        "q_search": "🔍 Search by ticket code or farmer name",
        "q_empty": "Queue is currently empty — waiting for the first load.",
        "q_cols": {
            "ticket": "Ticket",
            "name": "Farmer",
            "kg": "Weight (kg)",
            "malax": "Malaxers",
            "line_lbl": "Line",
            "oil_start_lbl": "Oil Start",
            "dur_lbl": "Duration",
            "pickup_lbl": "Pickup",
            "risk": "Quality",
            "stage_lbl": "Current Stage",
        },
        "stage_names": {
            "weighing": "⚖️ Weighing",
            "washing": "🚿 Wash & Crush",
            "malaxing": "🟡 Malaxing (45m)",
            "pressing": "🛢️ Oil Pressing",
            "bottling": "🫙 Separator & Fill",
        },
        "q_act_title": "Manage Selected Ticket",
        "q_act_pick": "Select a ticket",
        "q_btn_next": "⏭️ Advance Stage",
        "q_btn_move": "⇄ Move to Line",
        "q_btn_cancel": "🗑️ Cancel Ticket",
        "q_btn_wa": "📲 WhatsApp",
        "q_yield_title": "🛢️ Finish Pressing & Record Oil Yield",
        "q_yield_kg": "Oil Produced (kg)",
        "q_yield_tins": "Or Tins (1 tin = 16 kg)",
        "q_yield_calc": "Calculated Yield Ratio",
        "q_btn_finish_save": "✅ Save Yield & Finish",
        "q_btn_finish_skip": "⏭️ Finish w/o Oil Entry",
        "q_log_title": "Daily Operations Log",
        "q_dl_csv": "📥 Export Daily Log (Excel/CSV)",
        "q_reset_exp": "🔒 Full Mill & Log Reset",
        "q_reset_pw": "Password",
        "q_reset_btn": "Clear All Data",
        "q_reset_err": "Incorrect password.",
        "q_reset_ok": "All live tickets and logs have been reset.",
        "log_cols": {
            "ticket": "Ticket",
            "name": "Farmer",
            "kg": "Olives (kg)",
            "malax": "Malaxers",
            "line": "Line",
            "registered_at": "Check-In",
            "finished_at": "Finished",
            "oil_kg": "Oil (kg)",
            "oil_tins": "Tins",
            "yield_pct": "Yield (%)",
            "status": "Status",
        },
        "kpi_wait_lbl": "Wait Time Reduction",
        "kpi_wait_sub": "From {fifo:.1f} to {best:.1f} min",
        "kpi_ot_lbl": "Overtime Saved",
        "kpi_ot_sub": "From {fifo:.2f} to {best:.2f} hrs/day",
        "kpi_util_lbl": "Effective Line Utilization",
        "kpi_util_sub": "Up to {nobrk:.1f}% w/o breakdowns",
        "kpi_brk_lbl": "Breakdown & Clean Impact",
        "kpi_brk_sub": "+{ot:.2f} hrs/day overtime",
        "sec_policy_charts": "Operational Scheduling Comparison",
        "chart_wait_title": "Average Waiting Time (min) with 95% CI",
        "chart_wait_y": "Average Wait (min)",
        "chart_util_title": "Overtime Hours & Effective Line Utilization",
        "chart_util_y1": "Overtime (hrs/day)",
        "chart_util_y2": "Effective Util %",
        "sec_summary_tbl": "Operational Efficiency Summary",
        "sum_cols": {
            "Policy": "Policy",
            "Avg_Wait_Min": "Avg Wait (min)",
            "Wait_CI95": "±95% CI",
            "Wait_Reduction_Pct": "Improvement (%)",
            "Overtime_Hrs": "Overtime (hrs)",
            "Acidity_Risk_Pct": "Acidity Risk (%)",
            "Avg_Active_Lines": "Active Lines",
            "Effective_Util_Pct": "Utilization (%)",
            "Paired_t_pvalue": "p-value",
        },
        "best_badge": "Best",
        "sim_title": "Operational What-If Simulator",
        "sim_policy": "Scheduling Policy",
        "sim_lines": "Max Production Lines",
        "sim_malax": "Malaxers per Line",
        "sim_mult": "Season Demand Multiplier",
        "sim_reps": "Simulated Days",
        "sim_dyn": "Weight-based dynamic scaling (4,200 kg/line)",
        "sim_brk": "Include breakdowns & 10t cleaning",
        "sim_run": "🚀 Run Scenario vs FIFO",
        "sim_spinner": "Running operational simulation...",
        "sim_idle_title": "Ready to Run Scenario",
        "sim_idle_desc": "Adjust the parameters above and click Run to compare against standard FIFO.",
        "sim_m_wait": "Avg Wait Time",
        "sim_m_ot": "Overtime",
        "sim_m_lines": "Active Lines",
        "sim_m_acid": "Acidity Risk",
        "sim_stage_title": "Waiting Time Across the 6 Mill Stages",
        "sim_hist_title": "Distribution of Farmer Waiting Times",
        "sim_stages": ["1. Weigh", "2. Wash", "3. Malax", "4. Decanter", "5. Separator", "6. Filling"],
        "sim_hist_x": "Total Wait (min)",
        "sim_hist_y": "Farmers",
        "sim_tbl_title": "Daily Simulation Outputs",
        "sim_dl_btn": "📥 Download Results (CSV)",
        "sim_rep_cols": {
            "seed": "Day (Seed)",
            "policy": "Policy",
            "n_farmers": "Farmers",
            "avg_wait_min": "Avg Wait (min)",
            "overtime_hours": "Overtime (hrs)",
            "avg_active_lines": "Active Lines",
            "effective_util_pct": "Util (%)",
            "real_acidity_risk_pct": "Acidity Risk (%)",
            "total_downtime_min": "Downtime (min)",
        },
        "sens_exp": "Season Load Stress Test (±15% Demand & Breakdowns)",
        "chart_sens_title": "Average Waiting Time Across Demand & Breakdown Scenarios",
        "sens_cols": {
            "Scenario": "Scenario",
            "Avg_Wait_Min": "Avg Wait (min)",
            "Wait_CI95": "±95% CI",
            "Overtime_Hrs": "Overtime (hrs)",
            "Acidity_Risk_Pct": "Acidity Risk (%)",
            "Avg_Active_Lines": "Active Lines",
            "Effective_Util_Pct": "Util (%)",
        },
        "ml_k_acc": "Acidity Risk Accuracy",
        "ml_k_auc": "ROC-AUC Score",
        "ml_k_f1": "F1-Score",
        "ml_k_mae": "Wait Time MAE",
        "ml_c1_title": "Wait-Time Prediction Error MAE (min) by Policy",
        "ml_c2_title": "Top 10 Factors Affecting Waiting Time",
        "ml_c2_fallback": "Acidity Risk Classification Accuracy (%) by Policy",
        "ml_tbl_title": "Forecast Accuracy by Scheduling Policy",
        "ml_cols": {
            "Policy": "Policy",
            "Test_Rows": "Test Samples",
            "Wait_MAE_Min": "MAE (min)",
            "Wait_R2": "R² Score",
            "Acidity_Acc_Pct": "Acidity Acc (%)",
            "Acidity_AUC": "ROC-AUC",
        },
    },
}


# =====================================================================
# LIVE MILL STATE PERSISTENCE (STARTS EMPTY — REAL DATA ONLY)
# =====================================================================
def empty_state():
    return {"queue": [], "log": [], "counter": 1}


def load_live_state():
    if os.path.exists(LIVE_STATE_PATH):
        try:
            with open(LIVE_STATE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("queue"), list) and isinstance(data.get("log"), list):
                data.setdefault("counter", 1)
                recalculate_queue_waits(data["queue"])
                return data
        except Exception:
            pass
    return empty_state()


def save_live_state(state):
    os.makedirs(os.path.dirname(LIVE_STATE_PATH) or ".", exist_ok=True)
    with open(LIVE_STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def get_required_lines(total_kg):
    if total_kg <= 0:
        return 0
    return max(1, min(4, math.ceil(total_kg / LINE_FULL_THRESHOLD_KG)))


def choose_target_line(queue, new_kg, down_lines=0):
    healthy_count = max(1, 4 - int(down_lines))
    total_kg = sum(float(q["kg"]) for q in queue) + float(new_kg)
    needed = max(1, min(healthy_count, get_required_lines(total_kg)))
    best_line = 1
    min_load = float("inf")
    for ln in range(1, needed + 1):
        l_kg = sum(float(q["kg"]) for q in queue if int(q["line"]) == ln)
        if l_kg < min_load:
            min_load = l_kg
            best_line = ln
    return best_line


def format_hm(total_min, is_rtl=True):
    mins = max(0, int(round(total_min)))
    h, m = divmod(mins, 60)
    if h == 0:
        return f"{m} د" if is_rtl else f"{m}m"
    if m == 0:
        return f"{h} س" if is_rtl else f"{h}h"
    return f"{h} س {m} د" if is_rtl else f"{h}h {m}m"


def recalculate_queue_waits(queue):
    """Exact v3.4 pipeline schedule across lines (includes own weigh+M1+45m, decanter 30 kg/min, 5m changeover & tail)."""
    stage_rank = {"bottling": 5, "pressing": 4, "malaxing": 3, "washing": 2, "weighing": 1}
    queue.sort(key=lambda x: (-stage_rank.get(x.get("stage", "weighing"), 1), -x.get("priority_score", 1), x["kg"]))
    line_dec_free = {}
    for q in queue:
        ln = int(q["line"])
        tl = compute_batch_timeline(float(q["kg"]))
        q["wash_min"] = tl["wash_total_min"]
        q["dec_min"] = tl["decanter_min"]
        q["tail_min"] = tl["tail_min"]
        q["dur_min"] = tl["total_duration_min"]
        stg = q.get("stage", "weighing")
        dec_free = line_dec_free.get(ln, 0.0)

        if stg == "bottling":
            oil_start = 0.0
            dec_end = 0.0
            pickup_min = tl["tail_min"]
        elif stg == "pressing":
            oil_start = 0.0
            dec_end = tl["decanter_min"]
            pickup_min = dec_end + tl["tail_min"]
        else:
            if stg == "malaxing":
                own_ready = max(0.0, tl["malax_after_wash_min"])
            elif stg == "washing":
                own_ready = max(tl["wash_rem_min"], tl["malax_min"])
            else:
                own_ready = tl["ready_for_oil_min"]
            oil_start = max(dec_free, own_ready)
            dec_end = oil_start + tl["decanter_min"]
            pickup_min = dec_end + tl["tail_min"]

        q["oil_start_min"] = int(round(oil_start))
        q["wait_min"] = int(round(oil_start))
        q["pickup_min"] = int(round(pickup_min))
        line_dec_free[ln] = dec_end + CHANGEOVER_MINUTES


# =====================================================================
# CACHED ARTIFACTS & MODEL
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
    def read_json(path, fallback):
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return fallback.copy()
        return fallback.copy()

    def read_csv(path, fallback):
        if os.path.exists(path):
            try:
                return pd.read_csv(path)
            except Exception:
                return fallback.copy()
        return fallback.copy()

    return (
        read_json("results/run_metadata.json", FALLBACK_RUN_META),
        read_json("results/ml_metadata.json", FALLBACK_ML_META),
        read_csv("results/summary_comparison.csv", FALLBACK_SUMMARY),
        read_csv("results/sensitivity_analysis.csv", FALLBACK_SENSITIVITY),
        read_csv("results/ml_policy_comparison.csv", FALLBACK_ML_POLICY),
    )


# =====================================================================
# UI HELPERS
# =====================================================================
def raw_html(markup: str) -> str:
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def inject_css(is_rtl: bool):
    d = "rtl" if is_rtl else "ltr"
    al = "right" if is_rtl else "left"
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
            padding-top: 3.6rem !important;
            padding-bottom: 2.4rem !important;
            max-width: 1380px;
        }}
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #e8efe8 0%, #f1f5f1 100%) !important;
            border-right: 1px solid #d4dfd4;
            border-left: 1px solid #d4dfd4;
        }}
        @media (min-width: 769px) {{
            section[data-testid="stSidebar"] {{
                min-width: 275px !important;
                max-width: 300px !important;
            }}
        }}
        section[data-testid="stSidebar"] > div,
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
        code {{
            direction: ltr !important;
            unicode-bidi: isolate !important;
        }}

        /* Hero Banner */
        .hero-banner {{
            background: linear-gradient(135deg, #182b1b 0%, #2a4d2f 100%);
            color: #ffffff;
            padding: 20px 26px;
            border-radius: 16px;
            border-bottom: 5px solid #c89d3c;
            box-shadow: 0 8px 24px rgba(24,43,27,0.14);
            margin-bottom: 14px;
            direction: {d};
            text-align: {al};
        }}
        .hero-badges {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
        }}
        .hero-badge {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: rgba(255,255,255,0.12);
            border: 1px solid rgba(200,157,60,0.65);
            color: #f9e8be;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.80rem;
            font-weight: 700;
        }}
        .hero-banner h1 {{
            margin: 2px 0 4px 0 !important;
            font-size: 1.72rem !important;
            font-weight: 800 !important;
            color: #ffffff !important;
            line-height: 1.3;
        }}
        .hero-banner p {{
            margin: 0 !important;
            color: #d9e7db;
            font-size: 0.92rem;
        }}

        /* Clean Tabs */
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
            padding: 8px 16px !important;
            font-weight: 700 !important;
            font-size: 0.91rem !important;
            color: #182b1b !important;
            border: none !important;
            outline: none !important;
            box-shadow: none !important;
            background: transparent !important;
        }}
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
            background: #2a4d2f !important;
            color: #ffffff !important;
        }}
        div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
            display: none !important;
        }}

        /* Always-balanced 4-column KPI row */
        .kpi-grid-4 {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            margin: 8px 0 18px 0;
            direction: {d};
        }}
        @media (max-width: 1024px) {{
            .kpi-grid-4 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
        }}
        @media (max-width: 560px) {{
            .kpi-grid-4 {{ grid-template-columns: 1fr; }}
        }}
        .kpi-card {{
            background: #ffffff;
            border: 1px solid #dce3dc;
            border-top: 4px solid #2a4d2f;
            border-radius: 13px;
            padding: 15px 16px;
            box-shadow: 0 3px 10px rgba(0,0,0,0.03);
            text-align: {al};
        }}
        .kpi-card.gold {{ border-top-color: #c89d3c; }}
        .kpi-card.ok {{ border-top-color: #1e7e34; }}
        .kpi-card.blue {{ border-top-color: #1d4ed8; }}
        .kpi-card.warn {{ border-top-color: #d97706; }}
        .kpi-lbl {{ font-size: 0.80rem; color: #5a665c; font-weight: 700; margin-bottom: 4px; }}
        .kpi-val {{ font-size: 1.54rem; font-weight: 900; color: #182b1b; line-height: 1.25; }}
        .kpi-sub {{ font-size: 0.78rem; color: #2a4d2f; font-weight: 600; margin-top: 5px; line-height: 1.45; }}

        .sec-title {{
            font-size: 1.08rem;
            font-weight: 800;
            color: #182b1b;
            margin: 14px 0 10px 0;
            padding-bottom: 5px;
            border-bottom: 2px solid #dce3dc;
            direction: {d};
            text-align: {al};
        }}
        .empty-box {{
            background: #ffffff;
            border: 2px dashed #b9ccb9;
            border-radius: 14px;
            padding: 26px 22px;
            text-align: center;
            margin-top: 8px;
            direction: {d};
        }}
        .empty-box h4 {{ margin: 0 0 6px 0; color: #182b1b; }}
        .empty-box p {{ margin: 0; color: #5a665c; font-size: 0.90rem; }}

        .alert-ok {{
            background: #edf7ee;
            border: 1px solid #7cc482;
            color: #14532d;
            border-radius: 10px;
            padding: 10px 14px;
            font-size: 0.88rem;
            font-weight: 700;
            margin: 10px 0;
            direction: {d};
            text-align: {al};
        }}
        .alert-warn {{
            background: #fffbeb;
            border: 1px solid #f59e0b;
            color: #92400e;
            border-radius: 10px;
            padding: 10px 14px;
            font-size: 0.88rem;
            font-weight: 700;
            margin: 10px 0;
            direction: {d};
            text-align: {al};
        }}

        /* Executive HTML Table */
        .tbl-wrap {{
            overflow-x: auto;
            background: #ffffff;
            border: 1px solid #dce3dc;
            border-radius: 12px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.025);
            direction: {d};
            margin-bottom: 10px;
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

        /* Bank-Style Farmer Receipt */
        .bank-ticket {{
            background: #ffffff;
            border: 2px dashed #182b1b;
            border-radius: 16px;
            padding: 20px 22px;
            max-width: 430px;
            margin: 0 auto;
            box-shadow: 0 10px 26px rgba(24,43,27,0.09);
            direction: {d};
        }}
        .tk-head {{
            text-align: center;
            border-bottom: 1px dashed #c7d1c8;
            padding-bottom: 10px;
            margin-bottom: 8px;
        }}
        .tk-head h3 {{ margin: 0; color: #182b1b; font-size: 1.2rem; font-weight: 800; }}
        .tk-head span {{ font-size: 0.79rem; color: #5a665c; }}
        .tk-num {{
            text-align: center;
            font-size: 2.5rem;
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
        .tk-k {{ color: #5a665c; font-weight: 600; }}
        .tk-v {{ color: #182b1b; font-weight: 800; text-align: {"left" if is_rtl else "right"}; }}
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
            margin: 10px auto 0 auto;
            max-width: 430px;
            font-size: 0.91rem;
        }}
        .tk-wa-link:hover {{ background: #15803d; }}

        /* Sidebar Cards */
        .sb-box {{
            background: #ffffff;
            border: 1px solid #d4dfd4;
            border-radius: 11px;
            padding: 11px 13px;
            margin: 10px 0;
            font-size: 0.84rem;
            direction: {d};
            text-align: {al};
        }}
        .sb-stat {{
            display: flex;
            justify-content: space-between;
            padding: 4px 0;
            border-bottom: 1px solid #f0f3f0;
        }}
        .sb-stat:last-child {{ border-bottom: none; }}
        .sb-link {{
            display: block;
            background: #ffffff;
            border: 1px solid #cdd9ce;
            color: #182b1b !important;
            text-decoration: none !important;
            font-weight: 700;
            font-size: 0.83rem;
            padding: 8px 12px;
            border-radius: 9px;
            margin-bottom: 7px;
            text-align: {al};
        }}
        .sb-link:hover {{ background: #e1eee2; border-color: #2a4d2f; }}

        button[kind="primary"] {{
            background-color: #2a4d2f !important;
            border-color: #182b1b !important;
            color: #ffffff !important;
            font-weight: 800 !important;
            border-radius: 10px !important;
        }}
        button[kind="primary"]:hover {{ background-color: #182b1b !important; }}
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
                elif c in ("seed", "n_farmers", "malax", "line", "kg"):
                    txt = f"{int(round(val))}"
                else:
                    txt = f"{val:.2f}"
            elif val is None or (isinstance(val, str) and val == ""):
                txt = "—"
            else:
                txt = html.escape(str(val))
            if is_best and c == highlight_col:
                txt = f'{txt}<span class="best-pill">{html.escape(best_badge)}</span>'
            if c in ("name", "Scenario", "risk", "stage_lbl", "status", "line_lbl", "oil_start_lbl", "dur_lbl", "pickup_lbl"):
                tds.append(f"<td>{txt}</td>")
            else:
                tds.append(f'<td dir="ltr">{txt}</td>')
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
        margin=dict(l=48, r=28, t=52, b=56),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
    )
    fig.update_xaxes(showgrid=False, linecolor="#cbd5cd", fixedrange=True)
    fig.update_yaxes(gridcolor="#e4ebe4", gridwidth=1, griddash="dot", linecolor="#cbd5cd", fixedrange=True)
    return fig


def translate_risk(status_text: str, t: dict) -> str:
    if "🔴" in status_text:
        return t["risk_high"]
    if "🟡" in status_text:
        return t["risk_med"]
    return t["risk_ok"]


def export_log_csv(log_rows):
    headers = [
        "رقم الدور", "اسم المزارع", "الهاتف", "الزيتون (كغم)", "الخلاطات", "الخط",
        "عمر القطاف (ساعة)", "حالة الجودة", "وقت التسجيل", "وقت الانتهاء",
        "الزيت الناتج (كغم)", "عدد التنك (16 كغم)", "نسبة التصافي (%)", "الحالة",
    ]
    rows = []
    for d in log_rows:
        rows.append([
            d.get("ticket", ""), d.get("name", ""), d.get("phone", ""),
            d.get("kg", ""), d.get("malax", ""), d.get("line", ""),
            d.get("age", ""), d.get("risk", ""), d.get("registered_at", ""),
            d.get("finished_at", ""), d.get("oil_kg", ""), d.get("oil_tins", ""),
            d.get("yield_pct", ""), d.get("status", ""),
        ])
    df_out = pd.DataFrame(rows, columns=headers)
    return df_out.to_csv(index=False).encode("utf-8-sig")


# =====================================================================
# INITIALIZE LIVE MILL STATE + LOAD ARTIFACTS
# =====================================================================
if "mill_state" not in st.session_state:
    st.session_state["mill_state"] = load_live_state()

state = st.session_state["mill_state"]
recalculate_queue_waits(state["queue"])

ml_bundle = load_ml_bundle()
run_meta, ml_meta, df_sum, df_sens, df_ml = load_artifacts()

# =====================================================================
# SIDEBAR (LANGUAGE + LIVE MILL SUMMARY + LINKS)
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

    sb_total_kg = sum(float(q["kg"]) for q in state["queue"])
    sb_active_lines = get_required_lines(sb_total_kg)
    yield_rows = [d for d in state["log"] if float(d.get("oil_kg") or 0) > 0 and float(d.get("kg") or 0) > 0]
    sb_avg_yield = (
        f"{(sum(float(d['oil_kg']) for d in yield_rows) / sum(float(d['kg']) for d in yield_rows)) * 100:.1f}%"
        if yield_rows
        else "—"
    )

    st.markdown(
        raw_html(f"""
        <div style="margin-top:6px;">
          <div style="font-size:1.12rem; font-weight:900; color:#182b1b;">{t['sidebar_title']}</div>
          <div style="font-size:0.79rem; color:#4b5c4e; margin-top:2px;">{t['sidebar_sub']}</div>
        </div>
        <div class="sb-box">
          <strong>{t['sidebar_stats_title']}</strong>
          <div class="sb-stat"><span>{t['sb_loads']}</span><strong dir="ltr">{len(state['queue'])}</strong></div>
          <div class="sb-stat"><span>{t['sb_weight']}</span><strong><span dir="ltr">{sb_total_kg:,.0f}</span> {t['tk_unit_kg']}</strong></div>
          <div class="sb-stat"><span>{t['sb_lines']}</span><strong dir="ltr">{sb_active_lines} / 4</strong></div>
          <div class="sb-stat"><span>{t['sb_yield']}</span><strong dir="ltr">{sb_avg_yield}</strong></div>
        </div>
        <div style="font-size:0.81rem; font-weight:800; color:#182b1b; margin:12px 0 6px 0;">{t['sidebar_links_title']}</div>
        <a class="sb-link" href="{LIVE_URL}" target="_blank">{t['link_live']}</a>
        <a class="sb-link" href="{REPO_URL}" target="_blank">{t['link_repo']}</a>
        """),
        unsafe_allow_html=True,
    )

# =====================================================================
# HERO HEADER (CLEAN PRODUCT BRANDING)
# =====================================================================
st.markdown(
    raw_html(f"""
    <div class="hero-banner">
      <div class="hero-badges">
        <span class="hero-badge">{t['badge_left']}</span>
        <span class="hero-badge">{t['badge_right']}</span>
      </div>
      <h1>{t['hero_title']}</h1>
      <p>{t['hero_sub']}</p>
    </div>
    """),
    unsafe_allow_html=True,
)

# =====================================================================
# MAIN TABS (OPERATIONS FIRST!)
# =====================================================================
tab_ops, tab_perf, tab_sim, tab_diag = st.tabs(t["tabs"])

# ---------------------------------------------------------------------
# TAB 1: REAL MILL RECEPTION, ADD OLIVES (SPLIT-TICKET), LIVE QUEUE & YIELD
# ---------------------------------------------------------------------
with tab_ops:
    sub_new, sub_add, sub_q = st.tabs(t["sub_tabs"])

    # ---------- SUB-TAB 1: ISSUE NEW TICKET (NO "UNANNOUNCED EXTRA"!) ----------
    with sub_new:
        col_form, col_card = st.columns([1.15, 0.85], gap="large")
        with col_form:
            with st.container(border=True):
                fc1, fc2 = st.columns(2)
                with fc1:
                    farmer_name = st.text_input(t["tk_name"], placeholder=t["tk_name_ph"], key="nt_name")
                    weight_kg = st.number_input(t["tk_kg"], min_value=100, max_value=10000, value=600, step=50, key="nt_kg")
                    harvest_age = st.selectbox(t["tk_age"], [4, 12, 24, 36, 48], index=1, key="nt_age")
                with fc2:
                    farmer_phone = st.text_input(t["tk_phone"], placeholder="079xxxxxxx", key="nt_phone")
                    container_label = st.selectbox(t["tk_cont"], list(t["tk_cont_opts"].keys()), index=1, key=f"nt_cont_{lang}")
                    booking_day = st.selectbox(t["tk_day"], t["tk_day_opts"], index=0, key=f"nt_day_{lang}")

                with st.expander(t["tk_adv"], expanded=False):
                    ac1, ac2, ac3 = st.columns(3)
                    with ac1:
                        ticket_policy = st.selectbox(t["tk_pol"], POLICY_ORDER, index=3, key="nt_policy")
                    with ac2:
                        down_lines = st.selectbox(t["tk_down"], [0, 1, 2, 3], index=0, key="nt_down_lines")
                    with ac3:
                        shift_hour = st.slider(t["tk_hour"], 0.0, 12.0, 6.0, 0.5, key="nt_shift_hour")

                issue_clicked = st.button(t["tk_issue_btn"], type="primary", use_container_width=True, key="nt_issue_btn")

        live_q_len = len(state["queue"])
        live_pending = sum(float(q["kg"]) for q in state["queue"])
        ticket_est = estimate_farmer_ticket(
            farmer_name or "—",
            float(weight_kg),
            live_q_len,
            policy=ticket_policy,
            max_lines=4,
            harvest_age_hrs=float(harvest_age),
            container=t["tk_cont_opts"][container_label],
            pending_kg=live_pending,
            down_lines=down_lines,
            arrival_time=shift_hour * 60.0,
            ml_bundle=ml_bundle,
        )

        # Exact v3.4 pipeline timing synced with live queue & weight
        tl_new = compute_batch_timeline(float(weight_kg))
        assigned_line = choose_target_line(state["queue"], float(weight_kg), down_lines=down_lines)
        active_lines_after = max(1, min(4 - int(down_lines), get_required_lines(live_pending + float(weight_kg))))
        line_ahead = [q for q in state["queue"] if int(q["line"]) == assigned_line]
        dec_free_min = 0.0
        for aq in line_ahead:
            if aq.get("stage") == "bottling":
                continue
            dec_free_min = max(dec_free_min, float(aq.get("oil_start_min", 0)) + float(aq.get("dec_min", float(aq["kg"]) / 30.0)) + CHANGEOVER_MINUTES)

        est_wait_min = int(round(max(dec_free_min, tl_new["ready_for_oil_min"])))
        est_pickup_min = int(round(est_wait_min + tl_new["decanter_min"] + tl_new["tail_min"]))
        day_add = t["tk_day_opts"].index(booking_day)
        now_dt = datetime.now()
        est_start = now_dt + timedelta(days=day_add, minutes=est_wait_min)
        est_end = now_dt + timedelta(days=day_add, minutes=est_pickup_min)
        day_str = t["tk_days"][est_start.weekday()]
        t_code = f"M-{int(state['counter']):03d}"
        risk_lbl = translate_risk(ticket_est["fermentation_status"], t)
        prio_score = 3 if "🔴" in ticket_est["fermentation_status"] else (2 if "🟡" in ticket_est["fermentation_status"] else 1)

        if issue_clicked:
            clean_name = farmer_name.strip()
            if not clean_name:
                st.warning(t["tk_err_name"])
            else:
                entry = {
                    "ticket": t_code,
                    "name": clean_name,
                    "phone": farmer_phone.strip(),
                    "kg": int(weight_kg),
                    "malax": int(ticket_est["malaxers_needed"]),
                    "line": int(assigned_line),
                    "age": int(harvest_age),
                    "container": t["tk_cont_opts"][container_label],
                    "priority_score": prio_score,
                    "risk": risk_lbl,
                    "stage": "weighing",
                    "wait_min": int(est_wait_min),
                    "registered_at": now_dt.strftime("%I:%M %p"),
                }
                state["queue"].append(entry)
                state["log"].append({
                    **entry,
                    "finished_at": "",
                    "oil_kg": "",
                    "oil_tins": "",
                    "yield_pct": "",
                    "status": "توزين وغسيل" if is_rtl else "Weighing",
                })
                state["counter"] = int(state["counter"]) + 1
                recalculate_queue_waits(state["queue"])
                save_live_state(state)
                st.success(t["tk_issued_ok"].format(code=t_code, name=clean_name, kg=int(weight_kg), line=assigned_line))
                st.rerun()

        qr_payload = urllib.parse.quote(f"Ticket:{t_code}|Farmer:{farmer_name or '-'}|Line:{assigned_line}|Kg:{int(weight_kg)}")
        qr_url = f"https://api.qrserver.com/v1/create-qr-code/?size=110x110&data={qr_payload}"

        with col_card:
            st.markdown(
                raw_html(f"""
                <div class="bank-ticket">
                  <div class="tk-head">
                    <h3>{t['tk_card_title']}</h3>
                    <span>{t['tk_card_sub']}</span>
                  </div>
                  <div class="tk-num">{t_code}</div>
                  <div class="tk-row"><span class="tk-k">{t['tk_r_name']}</span><span class="tk-v">{html.escape(farmer_name.strip() or '—')}</span></div>
                  <div class="tk-row"><span class="tk-k">{t['tk_r_wt']}</span><span class="tk-v"><span dir="ltr">{int(weight_kg):,}</span> {t['tk_unit_kg']}</span></div>
                  <div class="tk-row"><span class="tk-k">{t['tk_r_mal']}</span><span class="tk-v"><span dir="ltr">{ticket_est['malaxers_needed']}</span> {t['tk_unit_mal']} ({t['tk_cap']} <span dir="ltr">{ticket_est['malaxers_needed'] * MALAXER_CAP_KG:,}</span>)</span></div>
                  <div class="tk-row"><span class="tk-k">{t['tk_r_line']}</span><span class="tk-v">{t['tk_line_word']} <span dir="ltr">#{assigned_line}</span> (<span dir="ltr">{active_lines_after}/4</span>)</span></div>
                  <div class="tk-row"><span class="tk-k">{t['tk_r_breakdown']}</span><span class="tk-v" style="font-size:0.79rem;">{f"{tl_new['wash_total_min']:.0f}د غسيل • {tl_new['malax_min']:.0f}د عجن • {tl_new['decanter_min']:.0f}د ديكانتر • {tl_new['tail_min']:.0f}د تعبئة" if is_rtl else f"{tl_new['wash_total_min']:.0f}m wash • {tl_new['malax_min']:.0f}m malax • {tl_new['decanter_min']:.0f}m press • {tl_new['tail_min']:.0f}m fill"}</span></div>
                  <div class="tk-row"><span class="tk-k">{t['tk_r_wait']}</span><span class="tk-v">{format_hm(tl_new['total_duration_min'], is_rtl)}</span></div>
                  <div class="tk-row"><span class="tk-k">{t['tk_r_start']}</span><span class="tk-v">{day_str} — <span dir="ltr">{est_start.strftime('%I:%M %p')}</span></span></div>
                  <div class="tk-row"><span class="tk-k">{t['tk_r_end']}</span><span class="tk-v" dir="ltr">{est_end.strftime('%I:%M %p')}</span></div>
                  <div class="tk-row"><span class="tk-k">{t['tk_r_risk']}</span><span class="tk-v">{risk_lbl}</span></div>
                  <div class="tk-qr">
                    <img src="{qr_url}" alt="QR Code" />
                    <div style="font-size:0.75rem; color:#5a665c; margin-top:4px;">{t['tk_qr_note']}</div>
                  </div>
                </div>
                """),
                unsafe_allow_html=True,
            )

            clean_phone = "".join(ch for ch in farmer_phone if ch.isdigit())
            if clean_phone.startswith("0"):
                clean_phone = "962" + clean_phone[1:]
            if is_rtl:
                wa_msg = f"مرحباً {farmer_name or ''}، تذكرة دورك ({t_code}): الخط #{assigned_line} | الوزن: {int(weight_kg)} كغم | المدة: {format_hm(tl_new['total_duration_min'], True)} | بدء الزيت: {est_start.strftime('%I:%M %p')} | الاستلام المتوقع: {est_end.strftime('%I:%M %p')}."
            else:
                wa_msg = f"Hello {farmer_name or ''}, ticket {t_code}: Line #{assigned_line} | {int(weight_kg)} kg | Duration: {format_hm(tl_new['total_duration_min'], False)} | Oil start: {est_start.strftime('%I:%M %p')} | Pickup: {est_end.strftime('%I:%M %p')}."
            wa_url = f"https://wa.me/{clean_phone}?text={urllib.parse.quote(wa_msg)}"
            st.markdown(f'<a class="tk-wa-link" href="{wa_url}" target="_blank">{t["tk_wa_btn"]}</a>', unsafe_allow_html=True)

    # ---------- SUB-TAB 2: ADD OLIVES / REAL SPLIT-TICKET FOR EXISTING FARMER ----------
    with sub_add:
        if not state["queue"]:
            st.markdown(
                raw_html(f"""
                <div class="empty-box">
                  <h4>{t['add_empty_title']}</h4>
                  <p>{t['add_empty_desc']}</p>
                </div>
                """),
                unsafe_allow_html=True,
            )
        else:
            q_labels = {
                f"{q['ticket']} — {q['name']} ({q['kg']} {t['tk_unit_kg']} | {t['tk_line_word']} #{q['line']})": q["ticket"]
                for q in state["queue"]
            }
            with st.container(border=True):
                sel_lbl = st.selectbox(t["add_select"], list(q_labels.keys()), key=f"ao_select_{lang}")
                sel_code = q_labels[sel_lbl]
                target_q = next(q for q in state["queue"] if q["ticket"] == sel_code)
                cur_kg = int(target_q["kg"])
                cur_malax = int(target_q["malax"])
                res_cap = cur_malax * MALAXER_CAP_KG

                extra_kg = st.number_input(t["add_extra_kg"], min_value=50, max_value=5000, value=200, step=50, key="ao_extra_kg")
                new_total = cur_kg + int(extra_kg)
                has_ov = new_total > res_cap
                ov_kg = max(0, new_total - res_cap)
                extra_mal = math.ceil(ov_kg / MALAXER_CAP_KG) if has_ov else 0

                st.markdown(
                    raw_html(f"""
                    <div class="kpi-grid-4">
                      <div class="kpi-card"><div class="kpi-lbl">{t['add_cur_wt']}</div><div class="kpi-val" dir="ltr">{cur_kg:,}</div><div class="kpi-sub">{t['tk_unit_kg']}</div></div>
                      <div class="kpi-card blue"><div class="kpi-lbl">{t['add_res_mal']}</div><div class="kpi-val" dir="ltr">{cur_malax}</div><div class="kpi-sub">{t['tk_unit_mal']}</div></div>
                      <div class="kpi-card gold"><div class="kpi-lbl">{t['add_res_cap']}</div><div class="kpi-val" dir="ltr">{res_cap:,}</div><div class="kpi-sub">{t['tk_unit_kg']}</div></div>
                      <div class="kpi-card {'warn' if has_ov else 'ok'}"><div class="kpi-lbl">{t['add_new_tot']}</div><div class="kpi-val" dir="ltr">{new_total:,}</div><div class="kpi-sub">{t['tk_unit_kg']}</div></div>
                    </div>
                    """),
                    unsafe_allow_html=True,
                )

                split_choice = 0
                if not has_ov:
                    st.markdown(f'<div class="alert-ok">{t["add_fit_ok"].format(tot=new_total, cap=res_cap, wash=compute_batch_timeline(new_total)["wash_total_min"], dec=compute_batch_timeline(new_total)["decanter_min"], dur=format_hm(compute_batch_timeline(new_total)["total_duration_min"], is_rtl))}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="alert-warn">{t["add_overflow_warn"].format(tot=new_total, cap=res_cap, ov=ov_kg, em=extra_mal)}</div>', unsafe_allow_html=True)
                    chosen_mode = st.radio(t["add_mode_lbl"], t["add_mode_opts"], horizontal=True, key=f"ao_mode_{lang}")
                    split_choice = 0 if chosen_mode == t["add_mode_opts"][0] else 1

                if st.button(t["add_apply_btn"], type="primary", use_container_width=True, key="ao_apply_btn"):
                    log_ref = next((d for d in state["log"] if d["ticket"] == sel_code), None)
                    if not has_ov:
                        target_q["kg"] = new_total
                        if log_ref:
                            log_ref["kg"] = new_total
                        msg = t["add_done_fit"].format(code=sel_code, tot=new_total)
                    elif split_choice == 0:
                        # Keep original ticket at reserved capacity, issue Ticket 2 for overflow
                        target_q["kg"] = res_cap
                        if log_ref:
                            log_ref["kg"] = res_cap
                        t2_code = f"M-{int(state['counter']):03d}"
                        t2_line = choose_target_line(state["queue"], float(ov_kg))
                        t2_entry = {
                            "ticket": t2_code,
                            "name": target_q["name"],
                            "phone": target_q.get("phone", ""),
                            "kg": int(ov_kg),
                            "malax": int(extra_mal),
                            "line": int(t2_line),
                            "age": int(target_q.get("age", 12)),
                            "container": target_q.get("container", "Burlap"),
                            "priority_score": int(target_q.get("priority_score", 1)),
                            "risk": target_q.get("risk", t["risk_ok"]),
                            "stage": "weighing",
                            "wait_min": 0,
                            "registered_at": datetime.now().strftime("%I:%M %p"),
                        }
                        state["queue"].append(t2_entry)
                        state["log"].append({
                            **t2_entry,
                            "finished_at": "",
                            "oil_kg": "",
                            "oil_tins": "",
                            "yield_pct": "",
                            "status": "توزين وغسيل (مفصولة)" if is_rtl else "Weighing (Split)",
                        })
                        state["counter"] = int(state["counter"]) + 1
                        msg = t["add_done_split"].format(c1=sel_code, w1=res_cap, c2=t2_code, w2=ov_kg, ln=t2_line)
                    else:
                        new_m = max(1, math.ceil(new_total / MALAXER_CAP_KG))
                        target_q["kg"] = new_total
                        target_q["malax"] = new_m
                        if log_ref:
                            log_ref["kg"] = new_total
                            log_ref["malax"] = new_m
                        msg = t["add_done_merge"].format(code=sel_code, tot=new_total, m=new_m)

                    recalculate_queue_waits(state["queue"])
                    save_live_state(state)
                    st.success(msg)
                    st.rerun()

    # ---------- SUB-TAB 3: LIVE QUEUE, STAGE CONTROL & OIL YIELD ----------
    with sub_q:
        tot_olive_kg = sum(float(q["kg"]) for q in state["queue"])
        y_rows = [d for d in state["log"] if float(d.get("oil_kg") or 0) > 0 and float(d.get("kg") or 0) > 0]
        tot_oil = sum(float(d["oil_kg"]) for d in y_rows)
        avg_y = f"{(tot_oil / sum(float(d['kg']) for d in y_rows)) * 100:.1f}%" if y_rows else "—"

        st.markdown(
            raw_html(f"""
            <div class="kpi-grid-4">
              <div class="kpi-card gold"><div class="kpi-lbl">{t['q_kpi_kg']}</div><div class="kpi-val" dir="ltr">{tot_olive_kg:,.0f}</div><div class="kpi-sub">{t['tk_unit_kg']}</div></div>
              <div class="kpi-card blue"><div class="kpi-lbl">{t['q_kpi_cnt']}</div><div class="kpi-val" dir="ltr">{len(state['queue'])}</div><div class="kpi-sub">{t['sb_lines']}: {get_required_lines(tot_olive_kg)} / 4</div></div>
              <div class="kpi-card ok"><div class="kpi-lbl">{t['q_kpi_yield']}</div><div class="kpi-val" dir="ltr">{avg_y}</div><div class="kpi-sub">{len(y_rows)} {"حمولات" if is_rtl else "loads"}</div></div>
              <div class="kpi-card"><div class="kpi-lbl">{t['q_kpi_oil']}</div><div class="kpi-val" dir="ltr">{tot_oil:.1f}</div><div class="kpi-sub">{tot_oil / TIN_WEIGHT_KG:.1f} {"تنكة (16 كغم)" if is_rtl else "tins (16 kg)"}</div></div>
            </div>
            """),
            unsafe_allow_html=True,
        )

        search_q = st.text_input(t["q_search"], key="lq_search").strip().lower()
        filtered = [
            q for q in state["queue"]
            if not search_q or search_q in q["ticket"].lower() or search_q in q["name"].lower()
        ]

        if not filtered:
            st.markdown(f'<div class="empty-box"><p>{t["q_empty"]}</p></div>', unsafe_allow_html=True)
        else:
            disp_rows = []
            for q in filtered:
                disp_rows.append({
                    "ticket": q["ticket"],
                    "name": q["name"],
                    "kg": int(q["kg"]),
                    "malax": int(q["malax"]),
                    "line_lbl": f"{t['tk_line_word']} #{q['line']}",
                    "oil_start_lbl": ("الآن" if is_rtl else "Now") if q["stage"] in ("pressing", "bottling") else (datetime.now() + timedelta(minutes=int(q.get("oil_start_min", 0)))).strftime("%I:%M %p"),
                    "dur_lbl": format_hm(q.get("dur_min", compute_batch_timeline(q["kg"])["total_duration_min"]), is_rtl),
                    "pickup_lbl": (datetime.now() + timedelta(minutes=int(q.get("pickup_min", 0)))).strftime("%I:%M %p"),
                    "risk": q["risk"],
                    "stage_lbl": t["stage_names"].get(q["stage"], q["stage"]),
                })
            st.markdown(render_exec_table(pd.DataFrame(disp_rows), t["q_cols"]), unsafe_allow_html=True)

            # Action Panel for Selected Ticket
            with st.container(border=True):
                st.markdown(f"**{t['q_act_title']}**")
                act_map = {f"{q['ticket']} — {q['name']} ({t['stage_names'].get(q['stage'], q['stage'])})": q["ticket"] for q in filtered}
                act_lbl = st.selectbox(t["q_act_pick"], list(act_map.keys()), key=f"lq_pick_{lang}")
                act_code = act_map[act_lbl]
                act_q = next(q for q in state["queue"] if q["ticket"] == act_code)

                b1, b2, b3, b4 = st.columns([1.3, 1.4, 1.0, 1.0])
                with b1:
                    if act_q["stage"] != "bottling":
                        if st.button(t["q_btn_next"], type="primary", use_container_width=True, key="lq_next_btn"):
                            log_ref = next((d for d in state["log"] if d["ticket"] == act_code), None)
                            order = ["weighing", "washing", "malaxing", "pressing", "bottling"]
                            cur_idx = order.index(act_q["stage"]) if act_q["stage"] in order else 0
                            nxt = order[min(cur_idx + 1, len(order) - 1)]
                            act_q["stage"] = nxt
                            if log_ref:
                                log_ref["status"] = t["stage_names"].get(nxt, nxt)
                            recalculate_queue_waits(state["queue"])
                            save_live_state(state)
                            st.rerun()
                with b2:
                    move_ln = st.selectbox(t["q_btn_move"], [1, 2, 3, 4], index=int(act_q["line"]) - 1, key="lq_move_ln")
                    if move_ln != int(act_q["line"]):
                        if st.button(f"⇄ #{move_ln}", use_container_width=True, key="lq_move_apply"):
                            act_q["line"] = int(move_ln)
                            log_ref = next((d for d in state["log"] if d["ticket"] == act_code), None)
                            if log_ref:
                                log_ref["line"] = int(move_ln)
                            recalculate_queue_waits(state["queue"])
                            save_live_state(state)
                            st.rerun()
                with b3:
                    ph = "".join(ch for ch in str(act_q.get("phone", "")) if ch.isdigit())
                    if ph.startswith("0"):
                        ph = "962" + ph[1:]
                    wmsg = (
                        f"مرحباً {act_q['name']}، تحديث دورك ({act_code}): الخط #{act_q['line']} | الوزن: {act_q['kg']} كغم."
                        if is_rtl
                        else f"Hello {act_q['name']}, ticket {act_code} update: Line #{act_q['line']} | {act_q['kg']} kg."
                    )
                    st.link_button(t["q_btn_wa"], f"https://wa.me/{ph}?text={urllib.parse.quote(wmsg)}", use_container_width=True)
                with b4:
                    if st.button(t["q_btn_cancel"], use_container_width=True, key="lq_cancel_btn"):
                        state["queue"] = [x for x in state["queue"] if x["ticket"] != act_code]
                        log_ref = next((d for d in state["log"] if d["ticket"] == act_code), None)
                        if log_ref:
                            log_ref["status"] = "ملغاة" if is_rtl else "Cancelled"
                        recalculate_queue_waits(state["queue"])
                        save_live_state(state)
                        st.rerun()

                # Oil Yield Entry (available once ticket reaches pressing)
                if act_q["stage"] in ("pressing", "bottling"):
                    st.markdown(f"<hr style='margin:12px 0; border-color:#e2ebe2;'/>", unsafe_allow_html=True)
                    st.markdown(f"**{t['q_yield_title']} — {act_code} ({act_q['kg']} {t['tk_unit_kg']})**")
                    yc1, yc2, yc3 = st.columns([1.0, 1.0, 1.0])
                    with yc1:
                        oil_kg_in = st.number_input(t["q_yield_kg"], min_value=0.0, max_value=5000.0, value=0.0, step=1.0, key="lq_oil_kg")
                    with yc2:
                        oil_tins_in = st.number_input(t["q_yield_tins"], min_value=0.0, max_value=300.0, value=0.0, step=0.25, key="lq_oil_tins")
                    eff_oil_kg = oil_kg_in if oil_kg_in > 0 else (oil_tins_in * TIN_WEIGHT_KG)
                    calc_pct = (eff_oil_kg / float(act_q["kg"]) * 100.0) if eff_oil_kg > 0 else 0.0
                    with yc3:
                        st.metric(t["q_yield_calc"], f"{calc_pct:.2f}%" if eff_oil_kg > 0 else "—")

                    yf1, yf2 = st.columns(2)
                    with yf1:
                        if st.button(t["q_btn_finish_save"], type="primary", use_container_width=True, key="lq_fin_save"):
                            if eff_oil_kg > 0:
                                state["queue"] = [x for x in state["queue"] if x["ticket"] != act_code]
                                log_ref = next((d for d in state["log"] if d["ticket"] == act_code), None)
                                if log_ref:
                                    log_ref["status"] = "تم العصر" if is_rtl else "Completed"
                                    log_ref["finished_at"] = datetime.now().strftime("%I:%M %p")
                                    log_ref["oil_kg"] = round(eff_oil_kg, 1)
                                    log_ref["oil_tins"] = round(eff_oil_kg / TIN_WEIGHT_KG, 2)
                                    log_ref["yield_pct"] = round(calc_pct, 2)
                                recalculate_queue_waits(state["queue"])
                                save_live_state(state)
                                st.rerun()
                    with yf2:
                        if st.button(t["q_btn_finish_skip"], use_container_width=True, key="lq_fin_skip"):
                            state["queue"] = [x for x in state["queue"] if x["ticket"] != act_code]
                            log_ref = next((d for d in state["log"] if d["ticket"] == act_code), None)
                            if log_ref:
                                log_ref["status"] = "تم العصر" if is_rtl else "Completed"
                                log_ref["finished_at"] = datetime.now().strftime("%I:%M %p")
                            recalculate_queue_waits(state["queue"])
                            save_live_state(state)
                            st.rerun()

        # Daily Log Export & Password-Protected Reset
        if state["log"]:
            st.markdown(f'<div class="sec-title">{t["q_log_title"]}</div>', unsafe_allow_html=True)
            st.markdown(render_exec_table(pd.DataFrame(state["log"]), t["log_cols"]), unsafe_allow_html=True)
            st.download_button(
                t["q_dl_csv"],
                data=export_log_csv(state["log"]),
                file_name=f"olive_mill_daily_log_{datetime.now().strftime('%Y-%m-%d')}.csv",
                mime="text/csv",
                key="lq_dl_csv",
            )

        with st.expander(t["q_reset_exp"], expanded=False):
            pw = st.text_input(t["q_reset_pw"], type="password", key="lq_reset_pw")
            if st.button(t["q_reset_btn"], key="lq_reset_btn"):
                if pw == RESET_PASSWORD:
                    st.session_state["mill_state"] = empty_state()
                    save_live_state(st.session_state["mill_state"])
                    st.success(t["q_reset_ok"])
                    st.rerun()
                else:
                    st.error(t["q_reset_err"])

# ---------------------------------------------------------------------
# TAB 2: MILL PERFORMANCE (CLEAN 4 KPI ROW, 2 CHARTS, 1 TABLE — NO CLUTTER!)
# ---------------------------------------------------------------------
with tab_perf:
    best_pol = str(run_meta.get("best_policy", "HYBRID"))
    best_row = df_sum[df_sum["Policy"] == best_pol]
    best_util = float(best_row["Effective_Util_Pct"].iloc[0]) if not best_row.empty else 81.13
    nobrk_row = df_sens[df_sens["Scenario"].astype(str).str.contains("No Breakdowns", case=False, na=False)]
    nobrk_util = float(nobrk_row["Effective_Util_Pct"].iloc[0]) if not nobrk_row.empty else 84.79

    st.markdown(
        raw_html(f"""
        <div class="kpi-grid-4">
          <div class="kpi-card ok">
            <div class="kpi-lbl">{t['kpi_wait_lbl']} ({best_pol})</div>
            <div class="kpi-val" dir="ltr">{run_meta.get('wait_reduction_pct', 31.98):.2f}%</div>
            <div class="kpi-sub">{t['kpi_wait_sub'].format(fifo=run_meta.get('fifo_wait_min', 203.49), best=run_meta.get('best_wait_min', 138.41))}</div>
          </div>
          <div class="kpi-card gold">
            <div class="kpi-lbl">{t['kpi_ot_lbl']}</div>
            <div class="kpi-val" dir="ltr">-{run_meta.get('overtime_saved_hrs', 1.57):.2f} h</div>
            <div class="kpi-sub">{t['kpi_ot_sub'].format(fifo=run_meta.get('fifo_overtime_hrs', 9.62), best=run_meta.get('best_overtime_hrs', 8.05))}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-lbl">{t['kpi_util_lbl']}</div>
            <div class="kpi-val" dir="ltr">{best_util:.2f}%</div>
            <div class="kpi-sub">{t['kpi_util_sub'].format(nobrk=nobrk_util)}</div>
          </div>
          <div class="kpi-card warn">
            <div class="kpi-lbl">{t['kpi_brk_lbl']}</div>
            <div class="kpi-val" dir="ltr">+{run_meta.get('breakdown_wait_delta_min', 18.99):.2f} m</div>
            <div class="kpi-sub">{t['kpi_brk_sub'].format(ot=run_meta.get('breakdown_ot_delta_hrs', 0.83))}</div>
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
        style_plotly(fig_wait, t["chart_wait_title"], height=375)
        fig_wait.update_yaxes(title_text=t["chart_wait_y"], range=[0, float(y_top.max()) * 1.24], fixedrange=True)
        st.plotly_chart(fig_wait, use_container_width=True, config=PLOT_CFG)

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
        style_plotly(fig_dual, t["chart_util_title"], height=375)
        fig_dual.update_layout(
            margin=dict(l=54, r=66, t=52, b=68),
            yaxis=dict(title=t["chart_util_y1"], range=[0, y1_max], fixedrange=True),
            yaxis2=dict(title=t["chart_util_y2"], overlaying="y", side="right", range=[y2_bot, y2_top], showgrid=False, fixedrange=True),
        )
        st.plotly_chart(fig_dual, use_container_width=True, config=PLOT_CFG)

    st.markdown(f'<div class="sec-title">{t["sec_summary_tbl"]}</div>', unsafe_allow_html=True)
    st.markdown(
        render_exec_table(df_sum, t["sum_cols"], highlight_col="Policy", highlight_val=best_pol, best_badge=t["best_badge"]),
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------
# TAB 3: WHAT-IF OPERATIONAL SIMULATOR + FULL-WIDTH STRESS TEST EXPANDER
# ---------------------------------------------------------------------
with tab_sim:
    st.markdown(f'<div class="sec-title">{t["sim_title"]}</div>', unsafe_allow_html=True)
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            sim_policy = st.selectbox(t["sim_policy"], POLICY_ORDER, index=3, key="sim_policy")
        with c2:
            max_lines = st.slider(t["sim_lines"], 1, 4, 4, key="sim_max_lines")
        with c3:
            malaxers_per_line = st.slider(t["sim_malax"], 4, 10, 7, key="sim_malaxers")
        with c4:
            n_reps = st.slider(t["sim_reps"], 5, 30, 10, key="sim_reps")

        c5, c6, c7, c8 = st.columns([1.2, 1.1, 1.1, 1.0])
        with c5:
            rate_mult = st.slider(t["sim_mult"], 0.70, 1.30, 1.00, 0.05, key="sim_rate_mult")
        with c6:
            dynamic_scaling = st.checkbox(t["sim_dyn"], value=True, key="sim_dynamic_scaling")
        with c7:
            enable_breakdowns = st.checkbox(t["sim_brk"], value=True, key="sim_breakdowns")
        with c8:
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
                    seed=s, policy=sim_policy, max_lines=max_lines,
                    malaxers_per_line=malaxers_per_line, rate_multiplier=rate_mult,
                    dynamic_scaling=dynamic_scaling, enable_breakdowns=enable_breakdowns,
                )
                fifo_runs.append(f_sum)
                pol_runs.append(p_sum)
                last_df = df_det
            st.session_state["live_sim"] = {
                "df_f": pd.DataFrame(fifo_runs),
                "df_p": pd.DataFrame(pol_runs),
                "last_df": last_df,
                "policy": sim_policy,
                "max_lines": max_lines,
            }

    if "live_sim" in st.session_state:
        sim = st.session_state["live_sim"]
        df_f, df_p, last_df = sim["df_f"], sim["df_p"], sim["last_df"]
        spol, smax = sim["policy"], sim["max_lines"]
        base_wait = float(df_f["avg_wait_min"].mean())
        curr_wait = float(df_p["avg_wait_min"].mean())
        red_pct = ((base_wait - curr_wait) / base_wait) * 100.0 if base_wait > 0 else 0.0

        st.markdown(
            raw_html(f"""
            <div class="kpi-grid-4">
              <div class="kpi-card ok"><div class="kpi-lbl">{t['sim_m_wait']} ({spol})</div><div class="kpi-val" dir="ltr">{curr_wait:.1f} min</div><div class="kpi-sub">{-red_pct:+.1f}% vs FIFO ({base_wait:.1f})</div></div>
              <div class="kpi-card gold"><div class="kpi-lbl">{t['sim_m_ot']}</div><div class="kpi-val" dir="ltr">{df_p['overtime_hours'].mean():.2f} hrs</div><div class="kpi-sub">FIFO: {df_f['overtime_hours'].mean():.2f} hrs</div></div>
              <div class="kpi-card"><div class="kpi-lbl">{t['sim_m_lines']}</div><div class="kpi-val" dir="ltr">{df_p['avg_active_lines'].mean():.2f} / {smax}</div><div class="kpi-sub">{df_p['effective_util_pct'].mean():.1f}% util</div></div>
              <div class="kpi-card warn"><div class="kpi-lbl">{t['sim_m_acid']}</div><div class="kpi-val" dir="ltr">{df_p['real_acidity_risk_pct'].mean():.1f}%</div><div class="kpi-sub">FIFO: {df_f['real_acidity_risk_pct'].mean():.1f}%</div></div>
            </div>
            """),
            unsafe_allow_html=True,
        )

        sc1, sc2 = st.columns(2)
        with sc1:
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
            style_plotly(fig_st, t["sim_stage_title"], height=350)
            fig_st.update_yaxes(title_text=t["chart_wait_y"], fixedrange=True)
            fig_st.update_xaxes(title_text="", fixedrange=True)
            st.plotly_chart(fig_st, use_container_width=True, config=PLOT_CFG)

        with sc2:
            fig_h = px.histogram(last_df, x="total_wait", nbins=24, color_discrete_sequence=[POLICY_COLORS.get(spol, "#2e7d32")])
            fig_h.add_vline(
                x=float(last_df["total_wait"].mean()),
                line_dash="dash", line_color="#c81e1e",
                annotation_text=f"Mean: {last_df['total_wait'].mean():.1f}m",
            )
            style_plotly(fig_h, f"{t['sim_hist_title']} ({spol})", height=350)
            fig_h.update_xaxes(title_text=t["sim_hist_x"], fixedrange=True)
            fig_h.update_yaxes(title_text=t["sim_hist_y"], fixedrange=True)
            st.plotly_chart(fig_h, use_container_width=True, config=PLOT_CFG)

        st.markdown(f'<div class="sec-title">{t["sim_tbl_title"]}</div>', unsafe_allow_html=True)
        st.markdown(render_exec_table(df_p, t["sim_rep_cols"]), unsafe_allow_html=True)
        st.download_button(
            t["sim_dl_btn"],
            data=df_p.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"olive_mill_sim_{spol}_{n_reps}runs.csv",
            mime="text/csv",
            key="sim_download_csv",
        )
    else:
        st.markdown(
            raw_html(f"""
            <div class="empty-box">
              <h4>{t['sim_idle_title']}</h4>
              <p>{t['sim_idle_desc']}</p>
            </div>
            """),
            unsafe_allow_html=True,
        )

    # Full-width clean Stress Test expander (fixed axis, zero clipping, tucked away cleanly)
    with st.expander(t["sens_exp"], expanded=False):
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
                    textfont=dict(size=12, color="#182b1b"),
                    showlegend=False,
                    hoverinfo="skip",
                ),
            ]
        )
        style_plotly(fig_sens, t["chart_sens_title"], height=360)
        fig_sens.update_yaxes(autorange="reversed", showgrid=False, fixedrange=True)
        fig_sens.update_xaxes(title_text=t["chart_wait_y"], range=[0, float(x_end.max()) * 1.25], showgrid=True, fixedrange=True)
        fig_sens.update_layout(margin=dict(l=210, r=42, t=52, b=46))
        st.plotly_chart(fig_sens, use_container_width=True, config=PLOT_CFG)
        st.markdown(
            render_exec_table(df_sens, t["sens_cols"], highlight_col="Scenario", highlight_val="HYBRID (Base + Breakdowns)", best_badge=t["best_badge"]),
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------
# TAB 4: FORECAST DIAGNOSTICS (PURE TECHNICAL VIEW — NO PROFESSOR NOTES!)
# ---------------------------------------------------------------------
with tab_diag:
    st.markdown(
        raw_html(f"""
        <div class="kpi-grid-4">
          <div class="kpi-card ok"><div class="kpi-lbl">{t['ml_k_acc']}</div><div class="kpi-val" dir="ltr">{ml_meta.get('overall_acidity_acc_pct', 99.31):.2f}%</div><div class="kpi-sub">{ml_meta.get('engine', 'XGBoost')}</div></div>
          <div class="kpi-card blue"><div class="kpi-lbl">{t['ml_k_auc']}</div><div class="kpi-val" dir="ltr">{ml_meta.get('overall_acidity_auc', 0.9990):.4f}</div><div class="kpi-sub">Test: {ml_meta.get('test_rows', 4915):,} rows</div></div>
          <div class="kpi-card gold"><div class="kpi-lbl">{t['ml_k_f1']}</div><div class="kpi-val" dir="ltr">{ml_meta.get('overall_acidity_f1', 0.9874):.4f}</div><div class="kpi-sub">Train: {ml_meta.get('train_rows', 20470):,} rows</div></div>
          <div class="kpi-card warn"><div class="kpi-lbl">{t['ml_k_mae']}</div><div class="kpi-val" dir="ltr">{ml_meta.get('overall_wait_mae_min', 86.43):.2f} m</div><div class="kpi-sub">R² = {ml_meta.get('overall_wait_r2', 0.3343):.4f}</div></div>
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
                    text=[f"<b>{m:.1f}m</b><br>(R²={r:.2f})" for m, r in zip(df_ml["Wait_MAE_Min"], df_ml["Wait_R2"])],
                    textposition="outside",
                )
            ]
        )
        style_plotly(fig_mae, t["ml_c1_title"], height=375)
        fig_mae.update_yaxes(title_text="MAE (min)", range=[0, float(df_ml["Wait_MAE_Min"].max()) * 1.28], fixedrange=True)
        st.plotly_chart(fig_mae, use_container_width=True, config=PLOT_CFG)

    with mc2:
        has_imp = (
            ml_bundle is not None
            and hasattr(ml_bundle.get("reg"), "feature_importances_")
            and "columns" in ml_bundle
        )
        if has_imp:
            imp = pd.Series(ml_bundle["reg"].feature_importances_, index=ml_bundle["columns"]).sort_values(ascending=True).tail(10)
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
            style_plotly(fig_imp, t["ml_c2_title"], height=375)
            fig_imp.update_xaxes(range=[0, float(imp.max()) * 1.25], title_text="Importance", fixedrange=True)
            fig_imp.update_yaxes(showgrid=False, fixedrange=True)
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
            style_plotly(fig_imp, t["ml_c2_fallback"], height=375)
            fig_imp.update_yaxes(range=[97.5, 100.3], title_text="Accuracy (%)", fixedrange=True)
        st.plotly_chart(fig_imp, use_container_width=True, config=PLOT_CFG)

    st.markdown(f'<div class="sec-title">{t["ml_tbl_title"]}</div>', unsafe_allow_html=True)
    st.markdown(
        render_exec_table(df_ml, t["ml_cols"], highlight_col="Policy", highlight_val=best_pol, best_badge=t["best_badge"]),
        unsafe_allow_html=True,
    )
