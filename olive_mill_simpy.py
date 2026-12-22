import math
import simpy
import numpy as np
import pandas as pd

CONTAINER_MULT = {"Crate": 0.6, "Burlap": 1.0, "Nylon": 1.5}
MALAXER_CAP_KG = 600.0
DEFAULT_MALAXERS_PER_LINE = 7
LINE_CAPACITY_KG_PER_HR = 1800.0
DECANTER_KG_PER_MIN = LINE_CAPACITY_KG_PER_HR / 60.0  # 30.0 kg/min

WEIGH_MINUTES = 5.0
WASH_BASE_MIN = 2.0
WASH_PER_KG_MIN = 0.012
MALAX_MINUTES = 45.0  # Cold-press standard (<= 27 C, 30-45 min optimal)
SEP_BASE_MIN = 2.0
SEP_PER_KG_MIN = 0.0015
FILL_BASE_MIN = 2.0
FILL_PER_KG_MIN = 0.0010
CHANGEOVER_MINUTES = 5.0  # Flush/switch between farmers to prevent oil mixing


def compute_batch_timeline(weight_kg, malax_minutes=MALAX_MINUTES, weigh_minutes=WEIGH_MINUTES):
    """
    Single source of truth for olive mill stage durations (v3.4).
    Matches index.html and app.py identically.
    - Weighing & unloading: ~5 min
    - Defoliation, washing & crushing: 2 + 0.012 * weight_kg
      (Malaxer 1 fills after 2 + 0.012 * min(weight_kg, 600) and starts malaxing in parallel)
    - Malaxation (cold-press): 45 min per malaxer
    - Decanter pressing (1,800 kg/hr = 30 kg/min): weight_kg / 30
    - Separator & filling tail: (2 + 0.0015 * weight_kg) + (2 + 0.0010 * weight_kg) = 4 + 0.0025 * weight_kg
    """
    w = max(50.0, float(weight_kg))
    malaxers_needed = max(1, math.ceil(w / MALAXER_CAP_KG))
    weigh_min = float(weigh_minutes)
    wash_total_min = WASH_BASE_MIN + WASH_PER_KG_MIN * w
    wash_m1_min = WASH_BASE_MIN + WASH_PER_KG_MIN * min(w, MALAXER_CAP_KG)
    wash_rem_min = max(0.0, wash_total_min - wash_m1_min)
    malax_min = float(malax_minutes)
    malax_after_wash_min = max(0.0, malax_min - wash_rem_min)
    decanter_min = w / DECANTER_KG_PER_MIN
    sep_min = SEP_BASE_MIN + SEP_PER_KG_MIN * w
    fill_min = FILL_BASE_MIN + FILL_PER_KG_MIN * w
    tail_min = sep_min + fill_min

    # Time from arrival on an empty line until first oil exits the decanter
    ready_for_oil_min = weigh_min + wash_m1_min + malax_min
    # Ensure washing finishes before final malaxer is needed by the decanter
    if weigh_min + wash_total_min > ready_for_oil_min:
        ready_for_oil_min = weigh_min + wash_total_min
    total_duration_min = ready_for_oil_min + decanter_min + tail_min

    return {
        "weight_kg": w,
        "malaxers_needed": malaxers_needed,
        "weigh_min": round(weigh_min, 2),
        "wash_total_min": round(wash_total_min, 2),
        "wash_m1_min": round(wash_m1_min, 2),
        "wash_rem_min": round(wash_rem_min, 2),
        "malax_min": round(malax_min, 2),
        "malax_after_wash_min": round(malax_after_wash_min, 2),
        "decanter_min": round(decanter_min, 2),
        "sep_min": round(sep_min, 2),
        "fill_min": round(fill_min, 2),
        "tail_min": round(tail_min, 2),
        "ready_for_oil_min": round(ready_for_oil_min, 2),
        "total_duration_min": round(total_duration_min, 2),
        "changeover_min": CHANGEOVER_MINUTES,
    }


def get_active_lines_count(
    current_pending_kg,
    max_lines=4,
    dynamic_scaling=True,
    malaxers_per_line=DEFAULT_MALAXERS_PER_LINE,
    malaxer_cap_kg=MALAXER_CAP_KG,
):
    """
    Unified weight-based Dynamic Line Scaling (identical across Python & HTML):
    Opens line 2 above 4,200 kg, line 3 above 8,400 kg, line 4 above 12,600 kg.
    """
    if not dynamic_scaling:
        return max_lines
    if current_pending_kg <= 0:
        return 0
    threshold = malaxers_per_line * malaxer_cap_kg
    needed = math.ceil(current_pending_kg / threshold)
    return max(1, min(needed, max_lines))


def generate_arrivals(seed, shift_minutes=720, rate_multiplier=1.0, appointments=False):
    """
    Strict Common Random Numbers (CRN) arrival & farmer generator (v3.4).
    All 5 policies share identical farmer counts and attributes for a given `seed`.
    """
    rng_arr = np.random.default_rng(seed + 10_000)
    lambda_peak = (19.0 / 60.0) * rate_multiplier
    lambda_off = (8.5 / 60.0) * rate_multiplier
    random_arrivals = []
    t = 0.0
    while True:
        t += rng_arr.exponential(1.0 / lambda_peak)
        if t >= shift_minutes:
            break
        current_rate = lambda_peak if (120 <= t <= 480) else lambda_off
        if rng_arr.random() <= (current_rate / lambda_peak):
            random_arrivals.append(t)

    n = len(random_arrivals)
    if n == 0:
        return pd.DataFrame(columns=[
            "farmer_id", "arrival_time", "weight_kg", "malaxers_needed",
            "harvest_age_hrs", "container", "container_mult", "breakdown_roll",
            "breakdown_dur", "rec_service", "wash_m1_service", "wash_service",
            "malax_service", "decanter_service", "separator_service", "filling_service",
        ])

    rng_attr = np.random.default_rng(seed)
    weights = np.clip(rng_attr.normal(650.0, 320.0, size=n), 150.0, 1800.0)
    rec_times = rng_attr.triangular(3.0, WEIGH_MINUTES, 8.0, size=n)
    malax_times = np.clip(rng_attr.normal(MALAX_MINUTES, 4.0, size=n), 35.0, 55.0)
    harvest_age_hrs = rng_attr.choice(
        [4.0, 12.0, 24.0, 36.0, 48.0], size=n, p=[0.25, 0.30, 0.25, 0.15, 0.05]
    )
    containers = rng_attr.choice(["Crate", "Burlap", "Nylon"], size=n, p=[0.25, 0.25, 0.50])
    breakdown_roll = rng_attr.random(size=n)
    breakdown_dur = rng_attr.uniform(12.0, 25.0, size=n)

    if appointments:
        rng_appt = np.random.default_rng(seed + 20_000)
        base_slots = np.linspace(4.0, shift_minutes - 8.0, n)
        jitter = rng_appt.normal(0.0, 2.5, size=n)
        arrivals = sorted(np.clip(base_slots + jitter, 0.0, shift_minutes - 1.0).tolist())
    else:
        arrivals = random_arrivals

    wash_m1 = WASH_BASE_MIN + WASH_PER_KG_MIN * np.minimum(weights, MALAXER_CAP_KG)
    wash_total = WASH_BASE_MIN + WASH_PER_KG_MIN * weights

    return pd.DataFrame({
        "farmer_id": np.arange(1, n + 1),
        "arrival_time": arrivals,
        "weight_kg": weights,
        "malaxers_needed": np.ceil(weights / MALAXER_CAP_KG).astype(int),
        "harvest_age_hrs": harvest_age_hrs,
        "container": containers,
        "container_mult": [CONTAINER_MULT[c] for c in containers],
        "breakdown_roll": breakdown_roll,
        "breakdown_dur": breakdown_dur,
        "rec_service": rec_times,
        "wash_m1_service": wash_m1,
        "wash_service": wash_total,
        "malax_service": malax_times,
        "decanter_service": weights / DECANTER_KG_PER_MIN,
        "separator_service": SEP_BASE_MIN + SEP_PER_KG_MIN * weights,
        "filling_service": FILL_BASE_MIN + FILL_PER_KG_MIN * weights,
    })


def estimate_farmer_ticket(
    farmer_name,
    weight_kg,
    queue_loads,
    policy="HYBRID",
    max_lines=4,
    harvest_age_hrs=12.0,
    container="Burlap",
    pending_kg=None,
    down_lines=0,
    arrival_time=360.0,
    malaxers_per_line=DEFAULT_MALAXERS_PER_LINE,
    decanter_queue=None,
    ml_bundle=None,
):
    """
    Estimate ticket metrics using unified v3.4 pipeline timings.
    When `ml_bundle` is provided and queue_loads > 0, XGBoost predicts expected
    queue wait & acidity risk probability; deterministic pipeline computes exact
    batch processing durations (weigh, wash, malax, decanter, tail).
    """
    tl = compute_batch_timeline(weight_kg)
    malaxers_needed = tl["malaxers_needed"]
    est_pending_kg = float(pending_kg) if pending_kg is not None else float(queue_loads * 650.0)
    active_lines = max(
        1,
        get_active_lines_count(
            est_pending_kg + float(weight_kg),
            max_lines=max_lines,
            dynamic_scaling=True,
            malaxers_per_line=malaxers_per_line,
        ),
    )
    healthy_lines = max(1, active_lines - int(down_lines))
    assigned_line = (queue_loads % healthy_lines) + 1

    est_busy_malaxers = min(active_lines * malaxers_per_line, int(round(est_pending_kg / MALAXER_CAP_KG)))
    est_decanter_q = (
        int(decanter_queue)
        if decanter_queue is not None
        else max(0, int(round(queue_loads * 0.65)))
    )

    prediction_source = "Pipeline Model"
    acidity_risk_prob_pct = None
    est_wait_min = None

    if ml_bundle is not None and "reg" in ml_bundle and "clf" in ml_bundle and "columns" in ml_bundle:
        feat = {
            "arrival_time": float(arrival_time),
            "weight_kg": float(weight_kg),
            "malaxers_needed": float(malaxers_needed),
            "harvest_age_hrs": float(harvest_age_hrs),
            "queue_at_arrival": float(queue_loads),
            "pending_kg_at_arrival": float(est_pending_kg),
            "busy_malaxers_at_arrival": float(est_busy_malaxers),
            "decanter_queue_at_arrival": float(est_decanter_q),
            "down_lines_at_arrival": float(down_lines),
            "active_lines_at_arrival": float(active_lines),
            f"container_{container}": 1.0,
            f"policy_{policy}": 1.0,
        }
        X_row = (
            pd.DataFrame([feat])
            .reindex(columns=ml_bundle["columns"], fill_value=0.0)
            .astype(float)
        )
        pred_wait = float(np.clip(ml_bundle["reg"].predict(X_row)[0], 0.0, None))
        est_wait_min = int(round(pred_wait)) if queue_loads > 0 else 0
        prob_high_risk = float(ml_bundle["clf"].predict_proba(X_row)[0, 1])
        acidity_risk_prob_pct = round(prob_high_risk * 100.0, 1)
        prediction_source = ml_bundle.get("engine", "XGBoost")

    if est_wait_min is None:
        if queue_loads == 0:
            est_wait_min = 0
        else:
            avg_kg_ahead = est_pending_kg / healthy_lines
            loads_ahead = queue_loads / healthy_lines
            est_wait_min = int(round((avg_kg_ahead / DECANTER_KG_PER_MIN) + (loads_ahead * CHANGEOVER_MINUTES)))

    est_oil_start_min = int(round(max(est_wait_min, tl["ready_for_oil_min"])))
    est_total_min = int(round(est_oil_start_min + tl["decanter_min"] + tl["tail_min"]))

    cont_mult = CONTAINER_MULT.get(container, 1.0)
    eff_age = (harvest_age_hrs + (est_oil_start_min / 60.0)) * cont_mult
    if eff_age > 36.0:
        fermentation_status = "🔴 مرتفع جداً (أولوية قصوى)"
    elif eff_age > 24.0:
        fermentation_status = "🟡 متوسط (يُنصح بالعصر قريباً)"
    else:
        fermentation_status = "✅ آمن (حموضة طبيعية)"

    return {
        "farmer_name": farmer_name,
        "weight_kg": weight_kg,
        "malaxers_needed": malaxers_needed,
        "active_lines": active_lines,
        "assigned_line": assigned_line,
        "est_wait_min": est_wait_min,
        "est_oil_start_min": est_oil_start_min,
        "est_proc_min": int(round(tl["total_duration_min"])),
        "est_total_min": est_total_min,
        "timeline": tl,
        "effective_age_hrs": round(eff_age, 1),
        "fermentation_status": fermentation_status,
        "acidity_risk_prob_pct": acidity_risk_prob_pct,
        "prediction_source": prediction_source,
        "est_pending_kg": round(est_pending_kg, 0),
        "est_busy_malaxers": est_busy_malaxers,
        "est_decanter_queue": est_decanter_q,
    }


def run_simulation(
    seed=300,
    policy="HYBRID",
    max_lines=4,
    malaxers_per_line=DEFAULT_MALAXERS_PER_LINE,
    rate_multiplier=1.0,
    dynamic_scaling=True,
    enable_breakdowns=True,
    shift_minutes=720,
):
    """
    Industrial 6-Stage Olive Mill DES (v3.4):
    - Strict CRN across all 5 policies
    - Unified cold-press pipeline:
        1) Weigh & unload (~5 min)
        2) Wash & crush (2 + 0.012*kg; Malaxer 1 starts malaxing in parallel after 2 + 0.012*min(kg, 600))
        3) Malaxation (45 min mean, 600 kg batch integrity — no mixing)
        4) Decanter pressing (1,800 kg/hr = 30 kg/min) + 5 min changeover between farmers
        5) Vertical separator tail (2 + 0.0015*kg)
        6) Filling tail (2 + 0.0010*kg)
    - Weight-based dynamic line scaling (4,200 kg per line)
    - Time-weighted active line utilization
    - Real-time state snapshot strictly at arrival
    """
    use_appointments = policy in ("APPOINTMENTS", "HYBRID", "SMART_QUALITY")
    use_spt = policy in ("SPT", "HYBRID")
    use_smart_quality = policy == "SMART_QUALITY"

    df_in = generate_arrivals(
        seed=seed,
        shift_minutes=shift_minutes,
        rate_multiplier=rate_multiplier,
        appointments=use_appointments,
    )

    env = simpy.Environment()
    scales = simpy.Resource(env, capacity=2)

    lines = []
    for i in range(max_lines):
        lines.append({
            "id": i + 1,
            "washer": simpy.Resource(env, capacity=1),
            "malaxers": simpy.Container(env, capacity=malaxers_per_line, init=malaxers_per_line),
            "decanter": simpy.PriorityResource(env, capacity=1),
            "separator": simpy.Resource(env, capacity=1),
            "filler": simpy.Resource(env, capacity=1),
            "decanter_busy": 0.0,
            "kg_since_clean": 0.0,
            "downtime_min": 0.0,
            "breakdowns": 0,
            "in_maintenance": False,
        })

    records = []
    in_system_count = [0]
    pending_kg = [0.0]

    line_state = {
        "last_t": 0.0,
        "last_n": 0 if dynamic_scaling else max_lines,
        "area_active": 0.0,
    }

    def update_active_lines_integral():
        now = env.now
        dt = now - line_state["last_t"]
        if dt > 0:
            line_state["area_active"] += line_state["last_n"] * dt
            line_state["last_t"] = now

        if not dynamic_scaling:
            line_state["last_n"] = max_lines
            return

        busy_lines_count = sum(
            1
            for ln in lines
            if (
                ln["washer"].count > 0 or len(ln["washer"].queue) > 0
                or ln["malaxers"].level < malaxers_per_line
                or ln["decanter"].count > 0 or len(ln["decanter"].queue) > 0
                or ln["separator"].count > 0 or len(ln["separator"].queue) > 0
                or ln["filler"].count > 0 or len(ln["filler"].queue) > 0
            )
        )
        weight_n = get_active_lines_count(
            pending_kg[0],
            max_lines=max_lines,
            dynamic_scaling=True,
            malaxers_per_line=malaxers_per_line,
        )
        line_state["last_n"] = max(weight_n, busy_lines_count)

    def choose_line():
        n_active = max(
            1,
            get_active_lines_count(
                pending_kg[0],
                max_lines=max_lines,
                dynamic_scaling=dynamic_scaling,
                malaxers_per_line=malaxers_per_line,
            ),
        )
        candidates = lines[:n_active]
        healthy = [ln for ln in candidates if not ln["in_maintenance"]]
        if not healthy:
            healthy = [ln for ln in lines if not ln["in_maintenance"]]
        pool = healthy if healthy else candidates
        best = min(
            pool,
            key=lambda ln: (len(ln["decanter"].queue) + ln["decanter"].count, -ln["malaxers"].level),
        )
        return best

    def farmer_process(row):
        yield env.timeout(row["arrival_time"])
        arr = env.now

        # Snapshot exact live mill state at arrival
        q_at_arrival = in_system_count[0]
        kg_at_arrival = pending_kg[0]
        busy_malax_at_arrival = sum(malaxers_per_line - ln["malaxers"].level for ln in lines)
        dec_q_at_arrival = sum(len(ln["decanter"].queue) + ln["decanter"].count for ln in lines)
        down_lines_at_arrival = sum(1 for ln in lines if ln["in_maintenance"])
        active_n_at_arrival = max(
            1,
            get_active_lines_count(
                kg_at_arrival + row["weight_kg"],
                max_lines=max_lines,
                dynamic_scaling=dynamic_scaling,
                malaxers_per_line=malaxers_per_line,
            ),
        )

        in_system_count[0] += 1
        pending_kg[0] += row["weight_kg"]
        update_active_lines_integral()

        # Stage 1: Weighing & Unloading
        with scales.request() as req:
            yield req
            w1 = env.now - arr
            yield env.timeout(row["rec_service"])

        line = choose_line()
        m_needed = int(row["malaxers_needed"])

        # Reserve malaxers first (no deadlock, prevents mixing or blocking washer)
        t3 = env.now
        yield line["malaxers"].get(m_needed)
        update_active_lines_integral()
        w3 = env.now - t3

        # Stage 2: Defoliation & Washing (overlaps M1 malaxation after M1 fills)
        t2 = env.now
        with line["washer"].request() as req:
            update_active_lines_integral()
            yield req
            w2 = env.now - t2
            yield env.timeout(row["wash_m1_service"])
            m1_ready_time = env.now + row["malax_service"]
            wash_rem = max(0.0, row["wash_service"] - row["wash_m1_service"])
            if wash_rem > 0:
                yield env.timeout(wash_rem)

        # Stage 3: Remaining malaxation until Malaxer 1 completes its 45-min cold-press cycle
        rem_malax = max(0.0, m1_ready_time - env.now)
        if rem_malax > 0:
            yield env.timeout(rem_malax)

        # Stage 4: Decanter / Pressing (1,800 kg/hr = 30 kg/min) + 5 min changeover
        t4 = env.now
        if use_smart_quality:
            urgency = (row["harvest_age_hrs"] * row["container_mult"] * 20.0) - (row["weight_kg"] * 0.04)
            prio = -urgency
        elif use_spt:
            prio = row["weight_kg"]
        else:
            prio = t4

        with line["decanter"].request(priority=prio) as req:
            yield req
            w4 = env.now - t4
            yield env.timeout(row["decanter_service"])
            line["decanter_busy"] += row["decanter_service"]
            line["kg_since_clean"] += row["weight_kg"]
            yield env.timeout(CHANGEOVER_MINUTES)

            if enable_breakdowns:
                if line["kg_since_clean"] >= 10000.0:
                    line["in_maintenance"] = True
                    line["kg_since_clean"] = 0.0
                    yield env.timeout(15.0)
                    line["downtime_min"] += 15.0
                    line["in_maintenance"] = False
                elif row["breakdown_roll"] < 0.025:
                    line["in_maintenance"] = True
                    line["breakdowns"] += 1
                    yield env.timeout(row["breakdown_dur"])
                    line["downtime_min"] += row["breakdown_dur"]
                    line["in_maintenance"] = False

        yield line["malaxers"].put(m_needed)

        # Stage 5: Vertical Separator tail
        t5 = env.now
        with line["separator"].request() as req:
            yield req
            w5 = env.now - t5
            yield env.timeout(row["separator_service"])

        # Stage 6: Oil Filling tail
        t6 = env.now
        with line["filler"].request() as req:
            yield req
            w6 = env.now - t6
            yield env.timeout(row["filling_service"])

        finish_time = env.now
        in_system_count[0] -= 1
        pending_kg[0] = max(0.0, pending_kg[0] - row["weight_kg"])
        update_active_lines_integral()

        total_wait = w1 + w2 + w3 + w4 + w5 + w6
        effective_age_hrs = (row["harvest_age_hrs"] + (total_wait / 60.0)) * row["container_mult"]
        high_acidity_risk = effective_age_hrs > 36.0

        records.append({
            "farmer_id": int(row["farmer_id"]),
            "arrival_time": arr,
            "queue_at_arrival": q_at_arrival,
            "pending_kg_at_arrival": kg_at_arrival,
            "busy_malaxers_at_arrival": busy_malax_at_arrival,
            "decanter_queue_at_arrival": dec_q_at_arrival,
            "down_lines_at_arrival": down_lines_at_arrival,
            "active_lines_at_arrival": active_n_at_arrival,
            "malaxers_needed": m_needed,
            "assigned_line": line["id"],
            "weight_kg": row["weight_kg"],
            "harvest_age_hrs": row["harvest_age_hrs"],
            "container": row["container"],
            "wait_weigh": w1,
            "wait_wash": w2,
            "wait_malax": w3,
            "wait_decanter": w4,
            "wait_sep": w5,
            "wait_fill": w6,
            "total_wait": total_wait,
            "effective_age_hrs": effective_age_hrs,
            "high_acidity_risk": int(high_acidity_risk),
            "finish_time": finish_time,
        })

    for _, r in df_in.iterrows():
        env.process(farmer_process(r))

    env.run()
    res_df = pd.DataFrame(records).sort_values("farmer_id").reset_index(drop=True)

    total_horizon = max(shift_minutes, float(res_df["finish_time"].max())) if len(res_df) else shift_minutes
    final_dt = total_horizon - line_state["last_t"]
    if final_dt > 0:
        line_state["area_active"] += line_state["last_n"] * final_dt

    overtime_hrs = max(0.0, (total_horizon - shift_minutes) / 60.0)
    avg_active_lines = (line_state["area_active"] / total_horizon) if total_horizon > 0 else 0.0
    total_decanter_busy = sum(ln["decanter_busy"] for ln in lines)
    effective_util = (
        min((total_decanter_busy / line_state["area_active"]) * 100.0, 100.0)
        if line_state["area_active"] > 0
        else 0.0
    )

    summary = {
        "seed": seed,
        "policy": policy,
        "n_farmers": len(res_df),
        "avg_wait_min": float(res_df["total_wait"].mean()) if len(res_df) else 0.0,
        "overtime_hours": overtime_hrs,
        "avg_active_lines": avg_active_lines,
        "effective_util_pct": effective_util,
        "real_acidity_risk_pct": float(res_df["high_acidity_risk"].mean() * 100.0) if len(res_df) else 0.0,
        "total_downtime_min": sum(ln["downtime_min"] for ln in lines),
    }
    return summary, res_df
