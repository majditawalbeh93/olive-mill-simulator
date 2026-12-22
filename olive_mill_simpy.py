import math
import simpy
import numpy as np
import pandas as pd

CONTAINER_MULT = {"Crate": 0.6, "Burlap": 1.0, "Nylon": 1.5}
MALAXER_CAP_KG = 600.0
DEFAULT_MALAXERS_PER_LINE = 7


def get_active_lines_count(
    current_pending_kg,
    max_lines=4,
    dynamic_scaling=True,
    malaxers_per_line=DEFAULT_MALAXERS_PER_LINE,
    malaxer_cap_kg=MALAXER_CAP_KG,
):
    """
    Unified weight-based Dynamic Line Scaling (identical to index.html v3.0):
    Opens line 2 above 4,200 kg, line 3 above 8,400 kg, line 4 above 12,600 kg
    (for 7 malaxers x 600 kg per line).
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
    Strict Common Random Numbers (CRN) arrival & farmer generator.
    For any given `seed`, ALL 5 policies receive the exact same count of farmers (n)
    and identical farmer attributes (weights, harvest ages, containers, breakdown rolls,
    breakdown durations, and stage service times). ONLY arrival timing differs between
    unscheduled Poisson arrivals and smoothed appointment slots.
    """
    # Stream 1: Unscheduled non-homogeneous Poisson process fixes the exact day population size `n`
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
            "breakdown_dur", "rec_service", "wash_service", "malax_service",
            "decanter_service", "separator_service", "filling_service",
        ])

    # Stream 2: Identical farmer attributes for BOTH scheduled and unscheduled policies
    rng_attr = np.random.default_rng(seed)
    weights = np.clip(rng_attr.normal(650.0, 320.0, size=n), 150.0, 1800.0)
    rec_times = rng_attr.triangular(3.0, 5.0, 8.0, size=n)
    malax_times = np.clip(rng_attr.normal(32.0, 4.0, size=n), 22.0, 45.0)
    harvest_age_hrs = rng_attr.choice(
        [4.0, 12.0, 24.0, 36.0, 48.0], size=n, p=[0.25, 0.30, 0.25, 0.15, 0.05]
    )
    containers = rng_attr.choice(["Crate", "Burlap", "Nylon"], size=n, p=[0.25, 0.25, 0.50])
    breakdown_roll = rng_attr.random(size=n)
    breakdown_dur = rng_attr.uniform(12.0, 25.0, size=n)

    # Stream 3: Arrival times only
    if appointments:
        rng_appt = np.random.default_rng(seed + 20_000)
        base_slots = np.linspace(4.0, shift_minutes - 8.0, n)
        jitter = rng_appt.normal(0.0, 2.5, size=n)
        arrivals = sorted(np.clip(base_slots + jitter, 0.0, shift_minutes - 1.0).tolist())
    else:
        arrivals = random_arrivals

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
        "wash_service": 2.0 + 0.012 * weights,
        "malax_service": malax_times,
        "decanter_service": 4.0 + 0.024 * weights,
        "separator_service": 2.0 + 0.008 * weights,
        "filling_service": 3.0 + 0.006 * weights,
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
    Estimate bank-style ticket metrics for an incoming farmer load.
    Uses the trained XGBoost surrogate model (`ml_bundle`) when available;
    falls back transparently to the operational heuristic if no model file is loaded.
    """
    malaxers_needed = max(1, math.ceil(weight_kg / MALAXER_CAP_KG))
    est_pending_kg = float(pending_kg) if pending_kg is not None else float(queue_loads * 650.0)
    active_lines = max(
        1,
        get_active_lines_count(
            est_pending_kg + weight_kg,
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

    prediction_source = "Heuristic Fallback"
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
        est_wait_min = int(round(pred_wait))
        prob_high_risk = float(ml_bundle["clf"].predict_proba(X_row)[0, 1])
        acidity_risk_prob_pct = round(prob_high_risk * 100.0, 1)
        engine_name = ml_bundle.get("engine", "XGBoost")
        prediction_source = f"{engine_name} Surrogate Model"

    if est_wait_min is None:
        policy_factor = {
            "FIFO": 1.00,
            "SPT": 0.96,
            "APPOINTMENTS": 0.72,
            "HYBRID": 0.66,
            "SMART_QUALITY": 0.73,
        }.get(policy, 1.00)
        loads_ahead_on_line = queue_loads / healthy_lines
        est_wait_min = int(round(loads_ahead_on_line * 24.0 * policy_factor))

    est_proc_min = int(round(5.0 + 30.0 + (0.04 * weight_kg)))
    est_total_min = est_wait_min + est_proc_min

    cont_mult = CONTAINER_MULT.get(container, 1.0)
    eff_age = (harvest_age_hrs + (est_wait_min / 60.0)) * cont_mult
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
        "est_proc_min": est_proc_min,
        "est_total_min": est_total_min,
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
    Industrial 6-Stage Olive Mill DES (v3.0):
    - Strict CRN across all 5 policies
    - Unified weight-based dynamic line scaling (4,200 kg per line for 7x600 kg)
    - Exact time-weighted average active lines (integral of n(t) dt / T)
    - Real-time state snapshot strictly at arrival (Zero Data Leakage)
    - Operational KPIs only (no JOD financials)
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

    # Exact time-weighted active-lines accumulator: integral of n(t) dt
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
            # Failover to any healthy standby line if all currently active lines are down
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

        # Snapshot exact live mill state strictly at arrival (Zero Data Leakage)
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

        # Stage 2: Defoliation & Washing
        t2 = env.now
        with line["washer"].request() as req:
            update_active_lines_integral()
            yield req
            w2 = env.now - t2
            yield env.timeout(row["wash_service"])

        # Stage 3: Crushing & Malaxation (600 kg batch integrity — no mixing)
        t3 = env.now
        m_needed = int(row["malaxers_needed"])
        yield line["malaxers"].get(m_needed)
        update_active_lines_integral()
        w3 = env.now - t3
        yield env.timeout(row["malax_service"])

        # Stage 4: Decanter / Pressing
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

        # Stage 5: Vertical Separator
        t5 = env.now
        with line["separator"].request() as req:
            yield req
            w5 = env.now - t5
            yield env.timeout(row["separator_service"])

        # Stage 6: Oil Filling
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
