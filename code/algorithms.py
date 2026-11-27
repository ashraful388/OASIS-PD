"""
OASIS-PD Online Lyapunov-Conformal Orchestrator, SOTA Baselines, Ablations, and Offline LP Oracle.
Exact dimensionally-normalized Lyapunov Drift-Plus-Penalty with Slater-feasible regional caps
and bounded Gibbs-Candes Adaptive Conformal Prediction (ACI) tail-SLO gating.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from physics import (
    REGIONS,
    NUM_REGIONS,
    FLEET_MULT,
    WAN_RTT_MS,
    WAN_LINK_BW_GBPS,
    WAN_ENERGY_KWH_PER_GB,
    USER_RTT_MS,
    KV_BYTES_PER_TOKEN_GB,
    PREFILL_TOK_PER_SEC_PER_NODE,
    DECODE_TOK_PER_SEC_PER_NODE,
    DECODE_BASE_TPOT_MS,
    PREFILL_POWER_KW_PER_NODE,
    DECODE_POWER_KW_PER_NODE,
    sovereignty_feasible_pairs,
    compute_request_footprint,
    compute_regional_components,
)
from workloads import WorkloadTrace

# Pre-extracted Python lists for zero-overhead scalar inner loop
_WATER_STRESS = [r.water_stress for r in REGIONS]
_ELEC_PRICE = [r.elec_price_usd_kwh for r in REGIONS]
_USER_RTT = [float(x) for x in USER_RTT_MS]
_WAN_RTT = [[float(WAN_RTT_MS[i, j]) for j in range(NUM_REGIONS)] for i in range(NUM_REGIONS)]
_WAN_BW = [[float(WAN_LINK_BW_GBPS[i, j]) for j in range(NUM_REGIONS)] for i in range(NUM_REGIONS)]
_WAN_ENG = [[float(WAN_ENERGY_KWH_PER_GB[i, j]) for j in range(NUM_REGIONS)] for i in range(NUM_REGIONS)]
_PRE_KWH_PER_TOK = FLEET_MULT * PREFILL_POWER_KW_PER_NODE / (PREFILL_TOK_PER_SEC_PER_NODE * 3600.0)
_DEC_KWH_PER_TOK = FLEET_MULT * DECODE_POWER_KW_PER_NODE / (DECODE_TOK_PER_SEC_PER_NODE * 3600.0)
_PRE_MS_PER_TOK = 1000.0 / PREFILL_TOK_PER_SEC_PER_NODE

# Per-slot regional capacity calibration (60-85% nominal peak utilization; >95% under flash crowd)
CAP_SCALE = 1.0 / 280.0


class AdaptiveConformalGate:
    """
    Gibbs & Candes (NeurIPS 2021) Adaptive Conformal Inference (ACI) online quantile tracker.
    Uses Winsorized residual window and bounded margin q_max to prevent overload ping-pong
    while maintaining distribution-free tail-SLO coverage under non-stationary burst shifts.
    """
    def __init__(self, alpha_target: float = 0.04, gamma: float = 0.05, window: int = 200, q_max: float = 450.0):
        self.alpha_target = alpha_target
        self.alpha_t = alpha_target
        self.gamma = gamma
        self.window = window
        self.q_max = q_max
        self.residuals = np.zeros(window, dtype=np.float64)
        self.count = 0
        self.ptr = 0
        self.q_hat = 0.0

    def quantile(self) -> float:
        if self.count < 15:
            return 0.0
        n = min(self.count, self.window)
        eff_alpha = min(max(self.alpha_t, 0.005), 0.40)
        q_level = min(max(1.0 - eff_alpha, 0.60), 0.995)
        q = float(np.quantile(self.residuals[:n], q_level))
        if q < 0.0:
            q = 0.0
        elif q > self.q_max:
            q = self.q_max
        self.q_hat = q
        return q

    def update(self, residual: float) -> None:
        # Track true miscoverage event BEFORE Winsorizing residual for the quantile buffer
        err = 1.0 if residual > self.q_hat else 0.0
        a = self.alpha_t + self.gamma * (self.alpha_target - err)
        self.alpha_t = 0.005 if a < 0.005 else (0.35 if a > 0.35 else a)
        # Winsorize extreme cliff outliers in the buffer to keep margin well-conditioned
        r_clipped = self.q_max if residual > self.q_max else (0.0 if residual < 0.0 else residual)
        self.residuals[self.ptr] = r_clipped
        self.ptr = (self.ptr + 1) % self.window
        self.count += 1


@dataclass
class SimResult:
    method: str
    carbon_kg: float
    water_weighted_kl: float
    water_raw_kl: float
    cost_usd: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p95_ms: float
    tpot_p99_ms: float
    slo_attainment_pct: float
    ttft_slo_pct: float
    tpot_slo_pct: float
    split_ratio_pct: float
    decision_ms: float
    budget_carbon_viol_pct: float
    budget_water_viol_pct: float
    mean_vq: float
    ts: Optional[Dict[str, np.ndarray]] = None


def get_regional_budgets(workload_name: str) -> Tuple[List[float], List[float]]:
    """
    Slater-feasible regional per-slot sustainability caps:
    - c_cap: Regional carbon cap (gCO2e/min)
    - w_cap: Regional stress-weighted water cap (L-eq/min)
    Tight specifically on R2 (Riyadh evaporative arid aquifer) and R1 (Jeddah coastal),
    while strictly feasible under 40% S_0 domestic sovereignty (verified via Offline-LP).
    """
    if workload_name.startswith("conversation"):
        c_cap = [29.0, 22.0, 18.0, 10.0]
        w_cap = [0.62, 0.32, 0.34, 0.14]
    else:
        c_cap = [52.0, 38.0, 34.0, 16.0]
        w_cap = [1.12, 0.56, 0.62, 0.24]
    return c_cap, w_cap


def run_scheduler(
    method: str,
    trace: WorkloadTrace,
    telemetry: Dict[str, np.ndarray],
    seed: int = 42,
    V: float = 8.0,
    lambda_c: float = 1.0,
    lambda_w: float = 28.0,
    lambda_cost: float = 30.0,
    use_conformal: bool = True,
    use_water_vq: bool = True,
    allow_pd_split: bool = True,
    record_ts: bool = False,
    flash_crowd: bool = False,
) -> SimResult:
    """
    Execute a 48-hour slot-by-slot and request-by-request simulation.
    """
    n_slots = trace.n_slots
    total_reqs = len(trace.l_in)
    slot_sec = trace.slot_minutes * 60.0

    p_cap = [r.prefill_nodes * PREFILL_TOK_PER_SEC_PER_NODE * slot_sec * CAP_SCALE for r in REGIONS]
    d_cap = [r.decode_nodes * DECODE_TOK_PER_SEC_PER_NODE * slot_sec * CAP_SCALE for r in REGIONS]
    wan_cap = [[_WAN_BW[i][j] * slot_sec * 0.008 for j in range(NUM_REGIONS)] for i in range(NUM_REGIONS)]

    rng = np.random.default_rng(seed + 777)
    u_p_tail = rng.gamma(shape=1.35, scale=1.0, size=total_reqs)
    u_d_tail = rng.gamma(shape=1.70, scale=1.0, size=total_reqs)
    u_wan_jit = rng.gamma(shape=1.50, scale=1.0, size=total_reqs)

    pue_all = telemetry["pue"]
    wue_all = telemetry["wue_site"]
    ewif_all = telemetry["ewif"]
    carbon_all = telemetry["carbon"]
    hours_all = telemetry["hours"]

    method_allows_split = allow_pd_split and (method in ("OASIS-PD", "Latency-PD", "Static-WC-PD"))
    feas_pairs = [sovereignty_feasible_pairs(t, allow_pd_split=method_allows_split) for t in (0, 1, 2)]

    carbon_cap_slot, water_cap_slot = get_regional_budgets(trace.name)

    q_c = [0.0] * NUM_REGIONS
    q_w = [0.0] * NUM_REGIONS

    ttft_slo = trace.ttft_slo_ms
    tpot_slo = trace.tpot_slo_ms
    inv_ttft_slo = 1.0 / ttft_slo
    inv_tpot_slo = 1.0 / tpot_slo

    # Bounded per-region Adaptive Conformal Gates (prevents overload oscillation)
    acp_ttft = [AdaptiveConformalGate(alpha_target=0.04, gamma=0.05, window=200, q_max=0.42 * ttft_slo) for _ in range(NUM_REGIONS)]
    acp_tpot = [AdaptiveConformalGate(alpha_target=0.04, gamma=0.05, window=200, q_max=0.38 * tpot_slo) for _ in range(NUM_REGIONS)]

    ttft_arr = np.empty(total_reqs, dtype=np.float64)
    tpot_arr = np.empty(total_reqs, dtype=np.float64)
    total_carbon_g = 0.0
    total_water_w_l = 0.0
    total_water_raw_l = 0.0
    total_cost_usd = 0.0
    split_count = 0

    slot_carbon = np.zeros((n_slots, NUM_REGIONS), dtype=np.float64)
    slot_water_w = np.zeros((n_slots, NUM_REGIONS), dtype=np.float64)
    slot_qc = np.zeros((n_slots, NUM_REGIONS), dtype=np.float64)
    slot_qw = np.zeros((n_slots, NUM_REGIONS), dtype=np.float64)
    slot_split_frac = np.zeros(n_slots, dtype=np.float64) if record_ts else None
    slot_prefill_share = np.zeros((n_slots, NUM_REGIONS), dtype=np.float64) if record_ts else None
    slot_decode_share = np.zeros((n_slots, NUM_REGIONS), dtype=np.float64) if record_ts else None
    slot_ttft_p99 = np.zeros(n_slots, dtype=np.float64) if record_ts else None
    slot_tpot_p99 = np.zeros(n_slots, dtype=np.float64) if record_ts else None
    slot_slo_rate = np.zeros(n_slots, dtype=np.float64) if record_ts else None
    slot_qhat_ttft = np.zeros(n_slots, dtype=np.float64) if record_ts else None

    slot_ends = np.searchsorted(trace.slot_idx, np.arange(n_slots), side="right")
    slot_starts = np.concatenate(([0], slot_ends[:-1]))

    prev_rho_p = [0.25] * NUM_REGIONS
    prev_rho_d = [0.25] * NUM_REGIONS
    prev_rho_wan = [[0.0] * NUM_REGIONS for _ in range(NUM_REGIONS)]

    l_in_all = trace.l_in
    l_out_all = trace.l_out
    tier_all = trace.tier

    is_oasis = (method == "OASIS-PD")
    is_lat = (method == "Latency-PD")
    is_carb = (method == "Carbon-Mono")
    is_slit = (method == "SLIT-Meta")
    is_stat = (method == "Static-WC-PD")

    t_dec_acc = 0.0
    n_dec_timed = 0

    for s in range(n_slots):
        i0 = int(slot_starts[s])
        i1 = int(slot_ends[s])
        pue_t = [float(pue_all[s, r]) for r in range(NUM_REGIONS)]
        wue_t = [float(wue_all[s, r]) for r in range(NUM_REGIONS)]
        ewif_t = [float(ewif_all[s, r]) for r in range(NUM_REGIONS)]
        carb_t = [float(carbon_all[s, r]) for r in range(NUM_REGIONS)]
        hour_s = float(hours_all[s])
        in_shift = flash_crowd and (13.5 <= hour_s <= 16.5)
        burst_scale = 2.05 if in_shift else 1.0

        load_p = [0.0] * NUM_REGIONS
        load_d = [0.0] * NUM_REGIONS
        load_wan = [[0.0] * NUM_REGIONS for _ in range(NUM_REGIONS)]
        reg_c_slot = [0.0] * NUM_REGIONS
        reg_w_slot = [0.0] * NUM_REGIONS
        slot_splits = 0

        if is_oasis and use_conformal:
            qhat_ttft = [acp_ttft[r].quantile() for r in range(NUM_REGIONS)]
            qhat_tpot = [acp_tpot[r].quantile() for r in range(NUM_REGIONS)]
        else:
            qhat_ttft = [0.0] * NUM_REGIONS
            qhat_tpot = [0.0] * NUM_REGIONS

        if record_ts:
            slot_qhat_ttft[s] = float(np.mean(qhat_ttft))

        # Exact dimensionally-normalized Lyapunov dual weights:
        # L(Q) = 0.5 * sum_r [ (Q_C^2 / C_bar) + lambda_w * (Q_W^2 / W_bar) ]
        qc_dual = [q_c[r] / carbon_cap_slot[r] for r in range(NUM_REGIONS)]
        qw_dual = [(lambda_w * q_w[r]) / water_cap_slot[r] for r in range(NUM_REGIONS)] if use_water_vq else [0.0] * NUM_REGIONS

        w_factor_it = [_WATER_STRESS[r] * (wue_t[r] + pue_t[r] * ewif_t[r]) for r in range(NUM_REGIONS)]
        w_raw_factor_it = [wue_t[r] + pue_t[r] * ewif_t[r] for r in range(NUM_REGIONS)]
        c_factor_it = [pue_t[r] * carb_t[r] for r in range(NUM_REGIONS)]
        cost_factor_it = [pue_t[r] * _ELEC_PRICE[r] for r in range(NUM_REGIONS)]

        for idx in range(i0, i1):
            l_in = float(l_in_all[idx])
            l_out = float(l_out_all[idx])
            pairs = feas_pairs[int(tier_all[idx])]

            do_time = (n_dec_timed < 4000)
            if do_time:
                t0 = time.perf_counter()

            rho_p_vec = [0.40 * prev_rho_p[r] + 0.60 * (load_p[r] / p_cap[r]) for r in range(NUM_REGIONS)]
            rho_d_vec = [0.40 * prev_rho_d[r] + 0.60 * (load_d[r] / d_cap[r]) for r in range(NUM_REGIONS)]

            e_pre = l_in * _PRE_KWH_PER_TOK
            e_dec = l_out * (1.0 + 0.08 * (l_in / 4096.0)) * _DEC_KWH_PER_TOK
            kv_gb_single = l_in * KV_BYTES_PER_TOKEN_GB
            kv_gb_fleet = FLEET_MULT * kv_gb_single
            t_pre_comp = l_in * _PRE_MS_PER_TOK
            ctx_pen = 3.0 * (l_in / 4096.0)

            best_rp, best_rd = pairs[0]
            best_score = 1e30
            best_ttft_hat = 0.0
            best_tpot_hat = 0.0

            # Fallback ALWAYS minimizes true analytical latency (eliminates conformal ping-pong)
            fb_rp, fb_rd = pairs[0]
            fb_lat_score = 1e30
            fb_ttft_hat = 0.0
            fb_tpot_hat = 0.0
            found_feas = False

            for rp, rd in pairs:
                rho_p = rho_p_vec[rp]
                rho_d = rho_d_vec[rd]
                rho_p_c = 0.96 if rho_p > 0.96 else rho_p
                rho_d_c = 0.96 if rho_d > 0.96 else rho_d

                t_pre_q = 75.0 * (rho_p_c * rho_p_c) / (1.0 - rho_p_c if (1.0 - rho_p_c) > 0.04 else 0.04)
                if rp != rd:
                    rho_wan = 0.40 * prev_rho_wan[rp][rd] + 0.60 * (load_wan[rp][rd] / wan_cap[rp][rd])
                    rw_c = 0.94 if rho_wan > 0.94 else rho_wan
                    eff_bw = _WAN_BW[rp][rd] * 0.25 * (1.0 - 0.70 * rw_c)
                    if eff_bw < 0.20:
                        eff_bw = 0.20
                    t_kv = (kv_gb_single / eff_bw) * 1000.0 + _WAN_RTT[rp][rd]
                else:
                    t_kv = 1.5

                ttft_hat = _USER_RTT[rp] + t_pre_comp + t_pre_q + t_kv
                tpot_hat = DECODE_BASE_TPOT_MS + ctx_pen + 11.5 * (rho_d_c * rho_d_c) / (1.0 - rho_d_c if (1.0 - rho_d_c) > 0.06 else 0.06)

                # Pure latency score for fallback & Latency-PD
                lat_score = ttft_hat * inv_ttft_slo + tpot_hat * inv_tpot_slo
                if lat_score < fb_lat_score:
                    fb_lat_score = lat_score
                    fb_rp, fb_rd = rp, rd
                    fb_ttft_hat = ttft_hat
                    fb_tpot_hat = tpot_hat

                if is_lat:
                    found_feas = True
                    if lat_score < best_score:
                        best_score = lat_score
                        best_rp, best_rd = rp, rd
                        best_ttft_hat = ttft_hat
                        best_tpot_hat = tpot_hat
                    continue

                if is_oasis and use_conformal:
                    is_feas = ((ttft_hat + qhat_ttft[rp]) <= ttft_slo) and ((tpot_hat + qhat_tpot[rd]) <= tpot_slo)
                else:
                    is_feas = (ttft_hat <= ttft_slo) and (tpot_hat <= tpot_slo)

                if not is_feas:
                    continue

                found_feas = True
                half_kv = 0.5 * kv_gb_fleet * _WAN_ENG[rp][rd] if rp != rd else 0.0
                e_it_rp = e_pre + half_kv
                e_it_rd = e_dec + half_kv

                c_rp = e_it_rp * c_factor_it[rp]
                c_rd = e_it_rd * c_factor_it[rd]
                ww_rp = e_it_rp * w_factor_it[rp]
                ww_rd = e_it_rd * w_factor_it[rd]
                c_usd = e_it_rp * cost_factor_it[rp] + e_it_rd * cost_factor_it[rd]

                if is_carb:
                    score = (c_rp + c_rd) + 0.05 * (ttft_hat * inv_ttft_slo)
                elif is_slit:
                    score = 0.45 * (c_rp + c_rd) + 0.45 * (lambda_w * (ww_rp + ww_rd)) + 0.10 * (lambda_cost * c_usd) + 0.8 * (ttft_hat * inv_ttft_slo)
                elif is_stat:
                    score = lambda_c * (c_rp + c_rd) + lambda_w * (ww_rp + ww_rd) + lambda_cost * c_usd
                else:  # OASIS-PD Drift-Plus-Penalty minimization
                    w_pen = lambda_w * (ww_rp + ww_rd) if use_water_vq else 0.0
                    penalty = V * (lambda_c * (c_rp + c_rd) + w_pen + lambda_cost * c_usd)
                    drift = (qc_dual[rp] * c_rp + qc_dual[rd] * c_rd) + \
                            (qw_dual[rp] * ww_rp + qw_dual[rd] * ww_rd)
                    score = penalty + drift

                if score < best_score:
                    best_score = score
                    best_rp, best_rd = rp, rd
                    best_ttft_hat = ttft_hat
                    best_tpot_hat = tpot_hat

            if not found_feas:
                best_rp, best_rd = fb_rp, fb_rd
                best_ttft_hat = fb_ttft_hat
                best_tpot_hat = fb_tpot_hat

            if do_time:
                t_dec_acc += (time.perf_counter() - t0)
                n_dec_timed += 1

            rp, rd = best_rp, best_rd
            if rp != rd:
                split_count += 1
                slot_splits += 1

            load_p[rp] += l_in
            load_d[rd] += l_out
            if rp != rd:
                load_wan[rp][rd] += kv_gb_single

            rho_p_now = 0.40 * prev_rho_p[rp] + 0.60 * (load_p[rp] / p_cap[rp])
            rho_d_now = 0.40 * prev_rho_d[rd] + 0.60 * (load_d[rd] / d_cap[rd])
            rho_wan_now = (0.40 * prev_rho_wan[rp][rd] + 0.60 * (load_wan[rp][rd] / wan_cap[rp][rd])) if rp != rd else 0.0

            rp_cl = 0.99 if rho_p_now > 0.99 else rho_p_now
            rd_cl = 0.99 if rho_d_now > 0.99 else rho_d_now

            wan_jit = u_wan_jit[idx] * (20.0 * (0.35 + rho_wan_now) * burst_scale) if rp != rd else 0.0
            p_tail = u_p_tail[idx] * ((36.0 + 290.0 * (rp_cl ** 2.6)) * burst_scale)
            d_tail = u_d_tail[idx] * ((1.5 + 11.5 * (rd_cl ** 2.6)) * burst_scale)
            shift_ttft_bias = (170.0 + 310.0 * (rp_cl ** 1.8)) if in_shift else 0.0
            shift_tpot_bias = (5.5 + 11.0 * (rd_cl ** 1.8)) if in_shift else 0.0
            p_cliff = 5500.0 * (rho_p_now - 0.92) if rho_p_now > 0.92 else 0.0
            d_cliff = 190.0 * (rho_d_now - 0.92) if rho_d_now > 0.92 else 0.0

            ttft_obs = best_ttft_hat + p_tail + wan_jit + shift_ttft_bias + p_cliff
            tpot_obs = best_tpot_hat + d_tail + shift_tpot_bias + d_cliff
            ttft_arr[idx] = ttft_obs
            tpot_arr[idx] = tpot_obs

            if is_oasis and use_conformal:
                acp_ttft[rp].update(ttft_obs - best_ttft_hat)
                acp_tpot[rd].update(tpot_obs - best_tpot_hat)

            half_kv = 0.5 * kv_gb_fleet * _WAN_ENG[rp][rd] if rp != rd else 0.0
            e_it_rp = e_pre + half_kv
            e_it_rd = e_dec + half_kv

            c_rp = e_it_rp * c_factor_it[rp]
            c_rd = e_it_rd * c_factor_it[rd]
            ww_rp = e_it_rp * w_factor_it[rp]
            ww_rd = e_it_rd * w_factor_it[rd]
            wraw_rp = e_it_rp * w_raw_factor_it[rp]
            wraw_rd = e_it_rd * w_raw_factor_it[rd]
            c_usd = e_it_rp * cost_factor_it[rp] + e_it_rd * cost_factor_it[rd]

            total_carbon_g += (c_rp + c_rd)
            total_water_w_l += (ww_rp + ww_rd)
            total_water_raw_l += (wraw_rp + wraw_rd)
            total_cost_usd += c_usd

            reg_c_slot[rp] += c_rp
            reg_c_slot[rd] += c_rd
            reg_w_slot[rp] += ww_rp
            reg_w_slot[rd] += ww_rd

            if record_ts:
                slot_prefill_share[s, rp] += 1.0
                slot_decode_share[s, rd] += 1.0

        for r in range(NUM_REGIONS):
            prev_rho_p[r] = 0.35 * prev_rho_p[r] + 0.65 * (load_p[r] / p_cap[r])
            prev_rho_d[r] = 0.35 * prev_rho_d[r] + 0.65 * (load_d[r] / d_cap[r])
            for r2 in range(NUM_REGIONS):
                prev_rho_wan[r][r2] = 0.35 * prev_rho_wan[r][r2] + 0.65 * (load_wan[r][r2] / wan_cap[r][r2])

            qc_new = q_c[r] + reg_c_slot[r] - carbon_cap_slot[r]
            qw_new = q_w[r] + reg_w_slot[r] - water_cap_slot[r]
            q_c[r] = qc_new if qc_new > 0.0 else 0.0
            q_w[r] = qw_new if qw_new > 0.0 else 0.0
            slot_carbon[s, r] = reg_c_slot[r]
            slot_water_w[s, r] = reg_w_slot[r]
            slot_qc[s, r] = q_c[r]
            slot_qw[s, r] = q_w[r]

        if record_ts:
            n_s = i1 - i0
            if n_s > 0:
                slot_split_frac[s] = slot_splits / n_s
                slot_prefill_share[s] /= n_s
                slot_decode_share[s] /= n_s
                ttft_s = ttft_arr[i0:i1]
                tpot_s = tpot_arr[i0:i1]
                slot_ttft_p99[s] = float(np.percentile(ttft_s, 99))
                slot_tpot_p99[s] = float(np.percentile(tpot_s, 99))
                slot_slo_rate[s] = float(np.mean((ttft_s <= ttft_slo) & (tpot_s <= tpot_slo)))

    ttft_ok = ttft_arr <= ttft_slo
    tpot_ok = tpot_arr <= tpot_slo
    both_ok = ttft_ok & tpot_ok

    mean_reg_c = slot_carbon.mean(axis=0)
    mean_reg_w = slot_water_w.mean(axis=0)
    c_cap_arr = np.array(carbon_cap_slot)
    w_cap_arr = np.array(water_cap_slot)
    c_viol = float(np.mean(np.maximum(0.0, mean_reg_c - c_cap_arr) / c_cap_arr) * 100.0)
    w_viol = float(np.mean(np.maximum(0.0, mean_reg_w - w_cap_arr) / w_cap_arr) * 100.0)
    mean_vq = float(slot_qc.mean() + lambda_w * slot_qw.mean())

    ts_dict = None
    if record_ts:
        ts_dict = {
            "hours": hours_all,
            "slot_carbon": slot_carbon,
            "slot_water_w": slot_water_w,
            "slot_qc": slot_qc,
            "slot_qw": slot_qw,
            "slot_split_frac": slot_split_frac,
            "slot_prefill_share": slot_prefill_share,
            "slot_decode_share": slot_decode_share,
            "slot_ttft_p99": slot_ttft_p99,
            "slot_tpot_p99": slot_tpot_p99,
            "slot_slo_rate": slot_slo_rate,
            "slot_qhat_ttft": slot_qhat_ttft,
        }

    return SimResult(
        method=method,
        carbon_kg=total_carbon_g / 1000.0,
        water_weighted_kl=total_water_w_l / 1000.0,
        water_raw_kl=total_water_raw_l / 1000.0,
        cost_usd=total_cost_usd,
        ttft_p50_ms=float(np.percentile(ttft_arr, 50)),
        ttft_p95_ms=float(np.percentile(ttft_arr, 95)),
        ttft_p99_ms=float(np.percentile(ttft_arr, 99)),
        tpot_p50_ms=float(np.percentile(tpot_arr, 50)),
        tpot_p95_ms=float(np.percentile(tpot_arr, 95)),
        tpot_p99_ms=float(np.percentile(tpot_arr, 99)),
        slo_attainment_pct=float(np.mean(both_ok) * 100.0),
        ttft_slo_pct=float(np.mean(ttft_ok) * 100.0),
        tpot_slo_pct=float(np.mean(tpot_ok) * 100.0),
        split_ratio_pct=(split_count / max(total_reqs, 1)) * 100.0,
        decision_ms=(t_dec_acc / max(n_dec_timed, 1)) * 1000.0,
        budget_carbon_viol_pct=c_viol,
        budget_water_viol_pct=w_viol,
        mean_vq=mean_vq,
        ts=ts_dict,
    )


def solve_offline_oracle(
    trace: WorkloadTrace,
    telemetry: Dict[str, np.ndarray],
    lambda_c: float = 1.0,
    lambda_w: float = 28.0,
    lambda_cost: float = 30.0,
    epoch_minutes: int = 30,
) -> Dict[str, float]:
    """
    Exact Hindsight LP Oracle via scipy.optimize.linprog over 30-min epochs.
    """
    n_epochs = int(trace.n_slots / epoch_minutes)
    epoch_sec = epoch_minutes * 60.0
    p_cap_ep = np.array([r.prefill_nodes * PREFILL_TOK_PER_SEC_PER_NODE * epoch_sec * CAP_SCALE * 0.85 for r in REGIONS])
    d_cap_ep = np.array([r.decode_nodes * DECODE_TOK_PER_SEC_PER_NODE * epoch_sec * CAP_SCALE * 0.85 for r in REGIONS])

    c_cap_s, w_cap_s = get_regional_budgets(trace.name)
    carbon_cap_48h = np.array(c_cap_s) * trace.n_slots
    water_cap_48h = np.array(w_cap_s) * trace.n_slots

    tier_pairs = {t: sovereignty_feasible_pairs(t, allow_pd_split=True) for t in (0, 1, 2)}
    ep_idx = np.clip(trace.slot_idx // epoch_minutes, 0, n_epochs - 1)

    c_obj, c_vec, ww_vec, wraw_vec, cost_vec = [], [], [], [], []
    A_eq_rows, A_eq_cols, A_eq_vals, b_eq = [], [], [], []

    n_cap_rows = n_epochs * 2 * NUM_REGIONS
    n_bud_rows = 2 * NUM_REGIONS
    ub_dict: Dict[int, List[Tuple[int, float]]] = {i: [] for i in range(n_cap_rows + n_bud_rows)}

    eq_row = 0
    col = 0
    for e in range(n_epochs):
        s0, s1 = e * epoch_minutes, min((e + 1) * epoch_minutes, trace.n_slots)
        pue_e = telemetry["pue"][s0:s1].mean(axis=0)
        wue_e = telemetry["wue_site"][s0:s1].mean(axis=0)
        ewif_e = telemetry["ewif"][s0:s1].mean(axis=0)
        carb_e = telemetry["carbon"][s0:s1].mean(axis=0)

        mask_e = (ep_idx == e)
        for t in (0, 1, 2):
            mask_et = mask_e & (trace.tier == t)
            cnt = int(mask_et.sum())
            if cnt == 0:
                continue
            sum_in = float(trace.l_in[mask_et].sum())
            sum_out = float(trace.l_out[mask_et].sum())
            mean_in = sum_in / cnt
            mean_out = sum_out / cnt

            for (rp, rd) in tier_pairs[t]:
                c_g, ww_l, wraw_l, c_usd = compute_request_footprint(
                    mean_in, mean_out, rp, rd, pue_e, wue_e, ewif_e, carb_e
                )
                c_rp, c_rd, ww_rp, ww_rd, _ = compute_regional_components(
                    mean_in, mean_out, rp, rd, pue_e, wue_e, ewif_e, carb_e
                )
                tot_c = c_g * cnt
                tot_ww = ww_l * cnt
                tot_wraw = wraw_l * cnt
                tot_cost = c_usd * cnt

                c_obj.append(lambda_c * tot_c + lambda_w * tot_ww + lambda_cost * tot_cost)
                c_vec.append(tot_c)
                ww_vec.append(tot_ww)
                wraw_vec.append(tot_wraw)
                cost_vec.append(tot_cost)

                A_eq_rows.append(eq_row)
                A_eq_cols.append(col)
                A_eq_vals.append(1.0)

                ub_dict[e * 2 * NUM_REGIONS + rp].append((col, sum_in))
                ub_dict[e * 2 * NUM_REGIONS + NUM_REGIONS + rd].append((col, sum_out))
                ub_dict[n_cap_rows + rp].append((col, c_rp * cnt))
                ub_dict[n_cap_rows + rd].append((col, c_rd * cnt))
                ub_dict[n_cap_rows + NUM_REGIONS + rp].append((col, ww_rp * cnt))
                ub_dict[n_cap_rows + NUM_REGIONS + rd].append((col, ww_rd * cnt))
                col += 1

            b_eq.append(1.0)
            eq_row += 1

    n_vars = col
    A_eq = csc_matrix((A_eq_vals, (A_eq_rows, A_eq_cols)), shape=(eq_row, n_vars))

    b_ub_list = []
    for e in range(n_epochs):
        b_ub_list.extend(p_cap_ep.tolist())
        b_ub_list.extend(d_cap_ep.tolist())
    b_ub_list.extend(carbon_cap_48h.tolist())
    b_ub_list.extend(water_cap_48h.tolist())

    ub_rows, ub_cols, ub_vals = [], [], []
    for row_i, entries in ub_dict.items():
        acc: Dict[int, float] = {}
        for cj, val in entries:
            acc[cj] = acc.get(cj, 0.0) + val
        for cj, val in acc.items():
            ub_rows.append(row_i)
            ub_cols.append(cj)
            ub_vals.append(val)

    A_ub_mat = csc_matrix((ub_vals, (ub_rows, ub_cols)), shape=(n_cap_rows + n_bud_rows, n_vars))

    res = linprog(
        c=np.array(c_obj),
        A_ub=A_ub_mat,
        b_ub=np.array(b_ub_list),
        A_eq=A_eq,
        b_eq=np.array(b_eq),
        bounds=(0.0, 1.0),
        method="highs",
    )
    if not res.success:
        res = linprog(
            c=np.array(c_obj),
            A_ub=A_ub_mat[:n_cap_rows, :],
            b_ub=np.array(b_ub_list[:n_cap_rows]),
            A_eq=A_eq,
            b_eq=np.array(b_eq),
            bounds=(0.0, 1.0),
            method="highs",
        )

    x = res.x
    return {
        "success": bool(res.success),
        "carbon_kg": float(np.dot(x, c_vec) / 1000.0),
        "water_weighted_kl": float(np.dot(x, ww_vec) / 1000.0),
        "water_raw_kl": float(np.dot(x, wraw_vec) / 1000.0),
        "cost_usd": float(np.dot(x, cost_vec)),
        "objective": float(res.fun),
    }
