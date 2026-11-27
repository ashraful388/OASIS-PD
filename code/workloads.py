"""
Reproducible LLM Inference Workload Generator calibrated to published statistics of:
- Azure LLM Inference Trace 2024 (Conversation & Coding services)
- BurstGPT (Wang et al., 2024) heavy-tailed prompt/decode length distributions
- Flash-Crowd Non-Stationary Distribution Shift stress benchmark
"""
from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class WorkloadTrace:
    name: str
    slot_idx: np.ndarray        # Slot index (0..n_slots-1), 1-min resolution
    l_in: np.ndarray            # Input prompt tokens
    l_out: np.ndarray           # Output decode tokens
    tier: np.ndarray            # Sovereignty tier: 0=S0 Domestic, 1=S1 Split-Residency, 2=S2 Global
    ttft_slo_ms: float          # Target TTFT SLO (ms)
    tpot_slo_ms: float          # Target TPOT SLO (ms)
    n_slots: int
    slot_minutes: int


def generate_workload(
    workload_type: str = "conversation",
    num_hours: int = 48,
    slot_minutes: int = 1,
    sov_mix: Tuple[float, float, float] = (0.40, 0.35, 0.25),
    seed: int = 42,
    flash_crowd: bool = False,
) -> WorkloadTrace:
    """
    Generate realistic slot-indexed LLM macro-request streams over 48 hours.
    Calibrated so peak fleet utilization sits around 70-85% nominally and exceeds 95% under flash crowd.
    """
    rng = np.random.default_rng(seed)
    n_slots = int(num_hours * 60 / slot_minutes)
    hours = np.arange(n_slots, dtype=np.float64) * (slot_minutes / 60.0)
    local_h = hours % 24.0

    # Diurnal arrival rate profile peaking during KSA business hours (10:00-17:00)
    diurnal = (
        0.52
        + 0.48 * np.exp(-0.5 * ((local_h - 13.5) / 3.8) ** 2)
        + 0.24 * np.exp(-0.5 * ((local_h - 20.5) / 2.2) ** 2)
    )

    if workload_type == "conversation":
        base_rpm = 13.5    # ~29,400 macro-requests (~2.35M equivalent requests with FLEET_MULT=80)
        ttft_slo_ms = 1150.0
        tpot_slo_ms = 46.0
    elif workload_type == "code":
        base_rpm = 10.5    # ~22,900 macro-requests (~1.83M equivalent long-context coding requests)
        ttft_slo_ms = 2100.0
        tpot_slo_ms = 50.0
    else:
        raise ValueError(f"Unknown workload_type: {workload_type}")

    lam = base_rpm * diurnal

    # Optional Flash-Crowd Distribution Shift (Hours 13.5 - 16.5 on Day 1, peak arid heat)
    shift_mask = np.zeros(n_slots, dtype=bool)
    if flash_crowd:
        shift_mask = (hours >= 13.5) & (hours <= 16.5)
        lam = np.where(shift_mask, lam * 1.95, lam)

    # BurstGPT-like overdispersed arrivals (Negative Binomial / Gamma-Poisson mixture)
    gamma_rate = rng.gamma(shape=3.2, scale=lam / 3.2)
    counts = rng.poisson(gamma_rate)
    total_reqs = int(counts.sum())

    slot_idx = np.repeat(np.arange(n_slots, dtype=np.int32), counts)
    is_shift_req = shift_mask[slot_idx]

    if workload_type == "conversation":
        l_in = rng.lognormal(mean=6.35, sigma=0.82, size=total_reqs)
        l_out = rng.lognormal(mean=5.20, sigma=0.70, size=total_reqs)
        tail = rng.random(total_reqs) < 0.05
        l_in[tail] *= rng.uniform(2.0, 3.6, size=tail.sum())
    else:  # code
        l_in = rng.lognormal(mean=7.45, sigma=0.78, size=total_reqs)
        l_out = rng.lognormal(mean=5.35, sigma=0.80, size=total_reqs)
        tail = rng.random(total_reqs) < 0.08
        l_in[tail] *= rng.uniform(1.8, 3.0, size=tail.sum())

    if flash_crowd:
        l_in[is_shift_req] *= rng.lognormal(mean=0.38, sigma=0.32, size=is_shift_req.sum())
        l_out[is_shift_req] *= rng.lognormal(mean=0.22, sigma=0.22, size=is_shift_req.sum())

    l_in = np.clip(l_in, 32.0, 12288.0)
    l_out = np.clip(l_out, 16.0, 2048.0)

    probs = np.array(sov_mix, dtype=np.float64)
    probs = probs / probs.sum()
    tier = rng.choice([0, 1, 2], size=total_reqs, p=probs).astype(np.int8)

    return WorkloadTrace(
        name=workload_type + ("_shift" if flash_crowd else ""),
        slot_idx=slot_idx,
        l_in=l_in,
        l_out=l_out,
        tier=tier,
        ttft_slo_ms=ttft_slo_ms,
        tpot_slo_ms=tpot_slo_ms,
        n_slots=n_slots,
        slot_minutes=slot_minutes,
    )
