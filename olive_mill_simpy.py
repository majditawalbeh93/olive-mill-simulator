import simpy
import numpy as np
import pandas as pd


def generate_arrivals(seed, shift_minutes=720, rate_multiplier=1.0, appointments=False):
    """Generate identical farmer arrival streams (CRN) using Non-Homogeneous Poisson or Appointments."""
    rng = np.random.default_rng(seed)
    arrivals = []

    if not appointments:
        # Non-Homogeneous Poisson (Thinning): Peak surge between Hours 2 and 8 (120–480 min)
        # Off-peak ~4.0 farmers/hr, Peak ~7.2 farmers/hr -> ~67 farmers per 12h shift
        lambda_peak = (7.2 / 60.0) * rate_multiplier
        lambda_off = (4.0 / 60.0) * rate_multiplier
        t = 0.0
        while True:
            t += rng.exponential(1.0 / lambda_peak)
            if t >= shift_minutes:
                break
            current_rate = lambda_peak if (120 <= t <= 480) else lambda_off
            if rng.random() <= (current_rate / lambda_peak):
                arrivals.append(t)
    else:
        # Appointment Scheduling: Smooth ~67 slots across the 12-hour shift with small jitter N(0, 3 min)
        expected_n = int(round(67 * rate_multiplier))
        base_slots = np.linspace(5.0, shift_minutes - 10.0, expected_n)
        jitter = rng.normal(0.0, 3.0, size=expected_n)
        arrivals = sorted(np.clip(base_slots + jitter, 0.0, shift_minutes - 1.0).tolist())

    # Generate olive load weights W ~ Clipped Normal(450, 140, [150, 900]) kg
    weights = np.clip(rng.normal(450.0, 140.0, size=len(arrivals)), 150.0, 900.0)
    # Reception service times ~ Triangular(3, 5, 8) min
    rec_times = rng.triangular(3.0, 5.0, 8.0, size=len(arrivals))

    return pd.DataFrame({
        "farmer_id": np.arange(1, len(arrivals) + 1),
        "arrival_time": arrivals,
        "weight_kg": weights,
        "rec_service": rec_times,
        "wash_service": 2.0 + 0.015 * weights,
        "press_service": 6.0 + 0.036 * weights,
    })


def run_simulation(seed=300, policy="FIFO", n_press_lines=2, rate_multiplier=1.0, shift_minutes=720):
    """
    Run one 12-hour shift simulation.
    policy: 'FIFO', 'SPT', 'APPOINTMENTS', or 'HYBRID' (Appointments + SPT)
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
    reception = simpy.Resource(env, capacity=1)
    washing = simpy.Resource(env, capacity=1)
    pressing = simpy.PriorityResource(env, capacity=n_press_lines)

    records = []
    press_busy_time = [0.0]

    def farmer_process(row):
        yield env.timeout(row["arrival_time"])
        arr = env.now

        # Stage 1: Reception & Weighing (M(t)/G/1)
        with reception.request() as req:
            yield req
            w1 = env.now - arr
            yield env.timeout(row["rec_service"])

        # Stage 2: Washing & Leaf Removal (G/G/1)
        t_wash_arr = env.now
        with washing.request() as req:
            yield req
            w2 = env.now - t_wash_arr
            yield env.timeout(row["wash_service"])

        # Stage 3: Pressing (G/G/c) - Priority by weight (SPT) or arrival time (FIFO)
        t_press_arr = env.now
        prio = row["weight_kg"] if use_spt else t_press_arr
        with pressing.request(priority=prio) as req:
            yield req
            w3 = env.now - t_press_arr
            p_start = env.now
            yield env.timeout(row["press_service"])
            p_end = env.now
            press_busy_time[0] += row["press_service"]

        total_wait = w1 + w2 + w3
        total_service = row["rec_service"] + row["wash_service"] + row["press_service"]
        records.append({
            "farmer_id": int(row["farmer_id"]),
            "arrival_time": arr,
            "weight_kg": row["weight_kg"],
            "wait_rec": w1,
            "wait_wash": w2,
            "wait_press": w3,
            "total_wait": total_wait,
            "total_service": total_service,
            "time_in_system": total_wait + total_service,
            "press_start": p_start,
            "press_end": p_end,
        })

    for _, r in df_in.iterrows():
        env.process(farmer_process(r))

    env.run()
    res_df = pd.DataFrame(records).sort_values("farmer_id").reset_index(drop=True)

    total_horizon = max(shift_minutes, res_df["press_end"].max())
    utilization = (press_busy_time[0] / (n_press_lines * total_horizon)) * 100.0

    summary = {
        "seed": seed,
        "policy": policy,
        "n_press_lines": n_press_lines,
        "rate_multiplier": rate_multiplier,
        "n_farmers": len(res_df),
        "avg_wait_min": res_df["total_wait"].mean(),
        "avg_press_wait_min": res_df["wait_press"].mean(),
        "p_wait": (res_df["total_wait"] > 0.001).mean(),
        "pct_over_60m": (res_df["total_wait"] > 60.0).mean() * 100.0,
        "avg_service_min": res_df["total_service"].mean(),
        "avg_time_in_sys_min": res_df["time_in_system"].mean(),
        "press_util_pct": utilization,
    }
    return summary, res_df


if __name__ == "__main__":
    summary, _ = run_simulation(seed=300, policy="FIFO")
    print("Single Run Verification (Seed 300, FIFO):")
    for k, v in summary.items():
        print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")