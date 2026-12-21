import math
import simpy
import numpy as np
import pandas as pd


def generate_arrivals(seed, shift_minutes=720, rate_multiplier=1.0, appointments=False):
    """Generate realistic farmer arrivals for a large 4-line olive mill (~165 farmers/shift)."""
    rng = np.random.default_rng(seed)
    arrivals = []

    if not appointments:
        # Non-Homogeneous Poisson: Peak surge between Hours 2 and 8 (120–480 min)
        # Off-peak ~8.5 farmers/hr, Peak ~19.0 farmers/hr -> ~165 farmers/shift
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
        # Appointment Scheduling: Smooth ~165 slots across the 12-hour shift
        expected_n = int(round(165 * rate_multiplier))
        base_slots = np.linspace(4.0, shift_minutes - 8.0, expected_n)
        jitter = rng.normal(0.0, 2.5, size=expected_n)
        arrivals = sorted(np.clip(base_slots + jitter, 0.0, shift_minutes - 1.0).tolist())

    # Realistic weights for a large mill: Clipped Normal(650 kg, 320 kg, [150, 1800] kg)
    weights = np.clip(rng.normal(650.0, 320.0, size=len(arrivals)), 150.0, 1800.0)
    rec_times = rng.triangular(3.0, 5.0, 8.0, size=len(arrivals))
    malax_times = np.clip(rng.normal(32.0, 4.0, size=len(arrivals)), 22.0, 45.0)

    return pd.DataFrame({
        "farmer_id": np.arange(1, len(arrivals) + 1),
        "arrival_time": arrivals,
        "weight_kg": weights,
        "malaxers_needed": np.ceil(weights / 600.0).astype(int),  # 600 kg per malaxer
        "rec_service": rec_times,
        "wash_service": 2.0 + 0.012 * weights,
        "malax_service": malax_times,
        "decanter_service": 4.0 + 0.024 * weights,
        "separator_service": 2.0 + 0.008 * weights,
        "filling_service": 3.0 + 0.006 * weights,
    })


def get_active_lines_count(current_load, max_lines=4, dynamic_scaling=True):
    """Determine how many production lines should be active based on current pressure."""
    if not dynamic_scaling:
        return max_lines
    if current_load >= 15:
        return min(4, max_lines)
    elif current_load >= 9:
        return min(3, max_lines)
    elif current_load >= 4:
        return min(2, max_lines)
    return 1


def run_simulation(
    seed=300,
    policy="HYBRID",
    max_lines=4,
    malaxers_per_line=7,
    rate_multiplier=1.0,
    dynamic_scaling=True,
    shift_minutes=720,
):
    """
    Realistic 6-Stage Olive Mill DES:
    1) Weighing & Unloading -> 2) Defoliation & Washing -> 3) Crushing & Malaxation (7/line, 600kg)
    -> 4) Decanter (Pressing) -> 5) Separators -> 6) Oil Filling
    """
    use_appointments = policy in ("APPOINTMENTS", "HYBRID")
    use_spt = policy in ("SPT", "HYBRID")

    df_in = generate_arrivals(
        seed=seed,
        shift_minutes=shift_minutes,
        rate_multiplier=rate_multiplier,
        appointments=use_appointments,
    )

    env = simpy.Environment()

    # Stage 1: 2 shared weighbridges for a 4-line mill
    scales = simpy.Resource(env, capacity=2)

    # Stages 2–6: Dedicated per production line (1..max_lines)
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
            "loads_assigned": 0,
        })

    records = []
    in_system_count = [0]
    active_lines_log = []  # (time, active_lines)

    def choose_line():
        n_active = get_active_lines_count(in_system_count[0], max_lines, dynamic_scaling)
        active_lines_log.append((env.now, n_active))
        candidates = lines[:n_active]
        # Pick the active line with the shortest decanter queue + busy status
        best = min(
            candidates,
            key=lambda ln: (len(ln["decanter"].queue) + ln["decanter"].count, -ln["malaxers"].level)
        )
        return best, n_active

    def farmer_process(row):
        yield env.timeout(row["arrival_time"])
        arr = env.now
        in_system_count[0] += 1

        # Stage 1: Weighing & Unloading
        with scales.request() as req:
            yield req
            w1 = env.now - arr
            yield env.timeout(row["rec_service"])

        # Assign to an active production line based on current pressure
        line, active_n = choose_line()
        line["loads_assigned"] += 1

        # Stage 2: Defoliation & Washing
        t2 = env.now
        with line["washer"].request() as req:
            yield req
            w2 = env.now - t2
            yield env.timeout(row["wash_service"])

        # Stage 3: Crushing & Malaxation (reserve ceil(W/600) malaxers; batch integrity!)
        t3 = env.now
        m_needed = int(row["malaxers_needed"])
        yield line["malaxers"].get(m_needed)
        w3 = env.now - t3
        yield env.timeout(row["malax_service"])

        # Stage 4: Decanter / Pressing (Priority by weight for SPT/HYBRID, or arrival for FIFO)
        t4 = env.now
        prio = row["weight_kg"] if use_spt else t4
        with line["decanter"].request(priority=prio) as req:
            yield req
            w4 = env.now - t4
            p_start = env.now
            yield env.timeout(row["decanter_service"])
            p_end = env.now
            line["decanter_busy"] += row["decanter_service"]

        # Release malaxers once decanter finishes emptying them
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

        total_wait = w1 + w2 + w3 + w4 + w5 + w6
        total_service = (
            row["rec_service"] + row["wash_service"] + row["malax_service"]
            + row["decanter_service"] + row["separator_service"] + row["filling_service"]
        )

        records.append({
            "farmer_id": int(row["farmer_id"]),
            "assigned_line": line["id"],
            "active_lines_at_entry": active_n,
            "arrival_time": arr,
            "weight_kg": row["weight_kg"],
            "malaxers_used": m_needed,
            "wait_weigh": w1,
            "wait_wash": w2,
            "wait_malax": w3,
            "wait_decanter": w4,
            "wait_sep": w5,
            "wait_fill": w6,
            "total_wait": total_wait,
            "total_service": total_service,
            "press_start": p_start,
            "finish_time": finish_time,
        })

    for _, r in df_in.iterrows():
        env.process(farmer_process(r))

    env.run()
    res_df = pd.DataFrame(records).sort_values("farmer_id").reset_index(drop=True)

    total_horizon = max(shift_minutes, res_df["finish_time"].max())
    total_decanter_busy = sum(ln["decanter_busy"] for ln in lines)
    avg_active_lines = float(np.mean([x[1] for x in active_lines_log])) if active_lines_log else max_lines
    effective_util = (total_decanter_busy / (avg_active_lines * total_horizon)) * 100.0
    energy_saving_pct = ((max_lines - avg_active_lines) / max_lines) * 100.0

    summary = {
        "seed": seed,
        "policy": policy,
        "dynamic_scaling": dynamic_scaling,
        "n_farmers": len(res_df),
        "avg_active_lines": avg_active_lines,
        "energy_saving_pct": energy_saving_pct,
        "avg_wait_min": res_df["total_wait"].mean(),
        "avg_decanter_wait_min": res_df["wait_decanter"].mean(),
        "pct_over_60m": (res_df["total_wait"] > 60.0).mean() * 100.0,
        "effective_util_pct": min(effective_util, 100.0),
        "avg_time_in_sys_min": (res_df["total_wait"] + res_df["total_service"]).mean(),
    }
    return summary, res_df


def estimate_farmer_ticket(farmer_name, weight_kg, current_queue_loads, policy="HYBRID", max_lines=4):
    """Bank-style queue ticket estimator for a newly arriving farmer."""
    malaxers_needed = math.ceil(weight_kg / 600.0)
    active_lines = get_active_lines_count(current_queue_loads + 1, max_lines=max_lines, dynamic_scaling=True)
    loads_per_line = current_queue_loads / active_lines

    # Estimate wait based on policy & active lines
    avg_decanter_per_load = 4.0 + 0.024 * 650.0  # ~19.6 min
    if policy == "HYBRID":
        est_wait = max(5.0, loads_per_line * (avg_decanter_per_load * 0.45) + (weight_kg / 600.0) * 3.0)
    elif policy == "APPOINTMENTS":
        est_wait = max(5.0, loads_per_line * (avg_decanter_per_load * 0.55))
    elif policy == "SPT":
        est_wait = max(8.0, loads_per_line * avg_decanter_per_load * (weight_kg / 650.0))
    else:  # FIFO
        est_wait = max(10.0, loads_per_line * avg_decanter_per_load)

    est_process = (5.0) + (2.0 + 0.012 * weight_kg) + 32.0 + (4.0 + 0.024 * weight_kg) + (2.0 + 0.008 * weight_kg) + (3.0 + 0.006 * weight_kg)
    assigned_line = (current_queue_loads % active_lines) + 1

    return {
        "farmer_name": farmer_name,
        "weight_kg": weight_kg,
        "malaxers_needed": malaxers_needed,
        "active_lines": active_lines,
        "assigned_line": assigned_line,
        "loads_ahead": current_queue_loads,
        "est_wait_min": round(est_wait, 1),
        "est_total_min": round(est_wait + est_process, 1),
        "fermentation_status": "آمن (Safe)" if est_wait <= 60 else "خطر تخمّر (High Risk)",
    }


if __name__ == "__main__":
    for pol in ["FIFO", "SPT", "APPOINTMENTS", "HYBRID"]:
        s, _ = run_simulation(seed=300, policy=pol, dynamic_scaling=True)
        print(f"{pol:12s} | Wait: {s['avg_wait_min']:6.2f}m | Active Lines: {s['avg_active_lines']:.2f}/4 | Saving: {s['energy_saving_pct']:5.1f}% | Risk>60m: {s['pct_over_60m']:5.1f}%")