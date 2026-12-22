import math
import simpy
import numpy as np
import pandas as pd

CONTAINER_MULT = {"Crate": 0.6, "Burlap": 1.0, "Nylon": 1.5}


def generate_arrivals(seed, shift_minutes=720, rate_multiplier=1.0, appointments=False):
    """Generate realistic farmer arrivals with harvest age and container type (~165 farmers/shift)."""
    rng = np.random.default_rng(seed)
    arrivals = []

    if not appointments:
        lambda_peak = (19.0 / 60.0) * rate_multiplier
        lambda_off = (8.5 / 60.0) * rate_multiplier
        t = 0.0
        while True:
            t += rng.exponential(1.0 / lambda_peak)
            if t >= shift_minutes:
                break
            current_rate = lambda_peak if (120 <= t <= 480) else lambda_off
            if rng.random() <= (current_rate / lambda_peak):
                arrivals.append(t)
    else:
        expected_n = int(round(165 * rate_multiplier))
        base_slots = np.linspace(4.0, shift_minutes - 8.0, expected_n)
        jitter = rng.normal(0.0, 2.5, size=expected_n)
        arrivals = sorted(np.clip(base_slots + jitter, 0.0, shift_minutes - 1.0).tolist())

    n = len(arrivals)
    weights = np.clip(rng.normal(650.0, 320.0, size=n), 150.0, 1800.0)
    rec_times = rng.triangular(3.0, 5.0, 8.0, size=n)
    malax_times = np.clip(rng.normal(32.0, 4.0, size=n), 22.0, 45.0)

    harvest_age_hrs = rng.choice([4.0, 12.0, 24.0, 36.0, 48.0], size=n, p=[0.25, 0.30, 0.25, 0.15, 0.05])
    containers = rng.choice(["Crate", "Burlap", "Nylon"], size=n, p=[0.25, 0.25, 0.50])
    breakdown_roll = rng.random(size=n)
    breakdown_dur = rng.uniform(12.0, 25.0, size=n)

    return pd.DataFrame({
        "farmer_id": np.arange(1, n + 1),
        "arrival_time": arrivals,
        "weight_kg": weights,
        "malaxers_needed": np.ceil(weights / 600.0).astype(int),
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


def get_active_lines_count(current_load, max_lines=4, dynamic_scaling=True):
    if not dynamic_scaling:
        return max_lines
    if current_load >= 15:
        return min(4, max_lines)
    elif current_load >= 9:
        return min(3, max_lines)
    elif current_load >= 4:
        return min(2, max_lines)
    return 1


def estimate_farmer_ticket(
    farmer_name,
    weight_kg,
    queue_loads,
    policy="HYBRID",
    max_lines=4,
    harvest_age_hrs=12.0,
    container="Burlap",
):
    """Estimate bank-style ticket metrics for a single incoming farmer load."""
    malaxers_needed = max(1, math.ceil(weight_kg / 600.0))
    active_lines = get_active_lines_count(queue_loads + 1, max_lines=max_lines, dynamic_scaling=True)
    assigned_line = (queue_loads % active_lines) + 1

    policy_factor = {
        "FIFO": 1.00,
        "SPT": 0.96,
        "APPOINTMENTS": 0.72,
        "HYBRID": 0.66,
        "SMART_QUALITY": 0.73,
    }.get(policy, 1.00)

    loads_ahead_on_line = queue_loads / max(1, active_lines)
    est_wait_min = round(loads_ahead_on_line * 24.0 * policy_factor)
    est_proc_min = round(5.0 + 30.0 + (0.04 * weight_kg))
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
    }


def run_simulation(
    seed=300,
    policy="SMART_QUALITY",
    max_lines=4,
    malaxers_per_line=7,
    rate_multiplier=1.0,
    dynamic_scaling=True,
    enable_breakdowns=True,
    shift_minutes=720,
):
    """
    Industrial 6-Stage Olive Mill DES (v2.6 - Operational Focus):
    Logs real-time mill state at arrival (pending_kg, busy_malaxers, decanter_queue, down_lines)
    for high-accuracy Surrogate ML prediction.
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
    active_lines_log = []

    def choose_line():
        n_active = get_active_lines_count(in_system_count[0], max_lines, dynamic_scaling)
        active_lines_log.append((env.now, n_active))
        candidates = lines[:n_active]
        healthy = [ln for ln in candidates if not ln["in_maintenance"]]
        pool = healthy if healthy else candidates
        best = min(
            pool,
            key=lambda ln: (len(ln["decanter"].queue) + ln["decanter"].count, -ln["malaxers"].level)
        )
        return best, n_active

    def farmer_process(row):
        yield env.timeout(row["arrival_time"])
        arr = env.now

        # Snapshot exact live mill state at arrival (Zero Data Leakage)
        q_at_arrival = in_system_count[0]
        kg_at_arrival = pending_kg[0]
        busy_malax_at_arrival = sum(malaxers_per_line - ln["malaxers"].level for ln in lines)
        dec_q_at_arrival = sum(len(ln["decanter"].queue) + ln["decanter"].count for ln in lines)
        down_lines_at_arrival = sum(1 for ln in lines if ln["in_maintenance"])

        in_system_count[0] += 1
        pending_kg[0] += row["weight_kg"]

        # Stage 1: Weighing & Unloading
        with scales.request() as req:
            yield req
            w1 = env.now - arr
            yield env.timeout(row["rec_service"])

        line, active_n = choose_line()

        # Stage 2: Defoliation & Washing
        t2 = env.now
        with line["washer"].request() as req:
            yield req
            w2 = env.now - t2
            yield env.timeout(row["wash_service"])

        # Stage 3: Crushing & Malaxation (600 kg batch integrity)
        t3 = env.now
        m_needed = int(row["malaxers_needed"])
        yield line["malaxers"].get(m_needed)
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
            "active_lines_at_arrival": active_n,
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

    total_horizon = max(shift_minutes, res_df["finish_time"].max())
    overtime_hrs = max(0.0, (total_horizon - shift_minutes) / 60.0)
    avg_active_lines = float(np.mean([x[1] for x in active_lines_log])) if active_lines_log else max_lines
    total_decanter_busy = sum(ln["decanter_busy"] for ln in lines)
    effective_util = min((total_decanter_busy / (avg_active_lines * total_horizon)) * 100.0, 100.0)

    summary = {
        "seed": seed,
        "policy": policy,
        "n_farmers": len(res_df),
        "avg_wait_min": res_df["total_wait"].mean(),
        "overtime_hours": overtime_hrs,
        "avg_active_lines": avg_active_lines,
        "effective_util_pct": effective_util,
        "real_acidity_risk_pct": res_df["high_acidity_risk"].mean() * 100.0,
        "total_downtime_min": sum(ln["downtime_min"] for ln in lines),
    }
    return summary, res_df