"""
OASIS-PD Coupled Physical, Psychrometric, Energy, Carbon, Water, and Sovereignty Model.
Calibrated to Llama-3-70B (FP8 KV-cache, GQA, TP=4 on NVIDIA H100-SXM5 nodes) across four
geo-distributed AI factory archetypes (arid coastal, arid continental, temperate, cold).
"""
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class RegionSpec:
    idx: int
    code: str
    name: str
    jurisdiction: str          # "DOM", "CORR", "GLOB"
    water_stress: float        # WRI Aqueduct 4.0 baseline water stress multiplier omega_r
    prefill_nodes: int         # Number of 4xH100 prefill TP4 instances
    decode_nodes: int          # Number of 4xH100 decode TP4 instances
    elec_price_usd_kwh: float  # Average industrial tariff ($/kWh)
    cooling_type: str          # "hybrid_coastal", "evap_arid", "economizer", "free_air"
    tz_offset_h: float         # Solar peak shift relative to KSA (UTC+3)
    twb_min_c: float           # Daily min wet-bulb temp (C)
    twb_max_c: float           # Daily max wet-bulb temp (C)
    ci_night: float            # Nighttime baseload carbon intensity (gCO2e/kWh)
    ci_solar_dip: float        # Midday solar/renewable reduction (gCO2e/kWh)
    ewif_base: float           # Indirect power-gen water intensity factor (L/kWh)
    ewif_solar_dip: float


# Four realistic geo-distributed AI factory archetypes (asymmetrically provisioned for PD disaggregation)
REGIONS: List[RegionSpec] = [
    RegionSpec(
        idx=0, code="R1-JED", name="Jeddah Coastal (KSA)",
        jurisdiction="DOM", water_stress=4.2,
        prefill_nodes=8, decode_nodes=14, elec_price_usd_kwh=0.055,
        cooling_type="hybrid_coastal", tz_offset_h=0.0,
        twb_min_c=23.5, twb_max_c=30.5,
        ci_night=505.0, ci_solar_dip=245.0,
        ewif_base=1.15, ewif_solar_dip=0.50,
    ),
    RegionSpec(
        idx=1, code="R2-RUH", name="Riyadh Inland (KSA)",
        jurisdiction="DOM", water_stress=5.0,
        prefill_nodes=12, decode_nodes=10, elec_price_usd_kwh=0.048,
        cooling_type="evap_arid", tz_offset_h=-0.3,
        twb_min_c=18.5, twb_max_c=29.0,
        ci_night=530.0, ci_solar_dip=365.0,   # Strong midday solar PV dip -> ~165 gCO2/kWh
        ewif_base=1.45, ewif_solar_dip=0.85,
    ),
    RegionSpec(
        idx=2, code="R3-FRA", name="Frankfurt Corridor (EU)",
        jurisdiction="CORR", water_stress=1.6,
        prefill_nodes=10, decode_nodes=8, elec_price_usd_kwh=0.145,
        cooling_type="economizer", tz_offset_h=-2.0,
        twb_min_c=10.5, twb_max_c=18.0,
        ci_night=325.0, ci_solar_dip=175.0,
        ewif_base=1.35, ewif_solar_dip=0.55,
    ),
    RegionSpec(
        idx=3, code="R4-STO", name="Nordic Hub (SE)",
        jurisdiction="GLOB", water_stress=0.5,
        prefill_nodes=6, decode_nodes=6, elec_price_usd_kwh=0.072,
        cooling_type="free_air", tz_offset_h=-2.0,
        twb_min_c=4.0, twb_max_c=10.5,
        ci_night=46.0, ci_solar_dip=16.0,
        ewif_base=0.45, ewif_solar_dip=0.10,
    ),
]

NUM_REGIONS = len(REGIONS)

# Inter-region one-way propagation + serialization RTT overhead (ms)
WAN_RTT_MS = np.array([
    [1.0,  14.0,  68.0,  96.0],
    [14.0,  1.0,  74.0, 104.0],
    [68.0, 74.0,   1.0,  26.0],
    [96.0,104.0,  26.0,   1.0],
], dtype=np.float64)

# Per-region-pair dedicated KV-transfer optical link bandwidth (GB/s aggregate)
WAN_LINK_BW_GBPS = np.array([
    [160.0,  40.0,   8.0,   4.8],
    [ 40.0, 160.0,   7.2,   4.2],
    [  8.0,   7.2, 160.0,  24.0],
    [  4.8,   4.2,  24.0, 160.0],
], dtype=np.float64)

# Modern 400G/800G DWDM optical core + NIC transport energy (kWh/GB)
# Calibrated to ~0.0001 - 0.0005 kWh/GB (coherent optical backbone, Coroama/IEA)
WAN_ENERGY_KWH_PER_GB = np.array([
    [0.00001, 0.00012, 0.00038, 0.00052],
    [0.00012, 0.00001, 0.00042, 0.00056],
    [0.00038, 0.00042, 0.00001, 0.00016],
    [0.00052, 0.00056, 0.00016, 0.00001],
], dtype=np.float64)

# User ingress RTT from KSA user population to each region (ms)
USER_RTT_MS = np.array([8.0, 12.0, 68.0, 96.0], dtype=np.float64)

# Llama-3-70B FP8 GQA KV-cache size per token:
# 2 (K,V) * 80 layers * 8 kv_heads * 128 dim * 1 byte (FP8) = 163,840 B = 0.15625 MiB/token
KV_BYTES_PER_TOKEN_GB = (2 * 80 * 8 * 128 * 1) / (1024.0 ** 3)  # ~0.000152588 GB/token

# Node throughput & power constants (calibrated to Splitwise ISCA'24 & DistServe OSDI'24 on 4xH100 TP4)
# Each simulated request represents a production cluster macro-batch of FLEET_MULT concurrent requests
# so total 48h facility footprints correspond to a full multi-rack AI factory (hundreds of kgCO2e, kL-eq).
FLEET_MULT = 80.0
PREFILL_TOK_PER_SEC_PER_NODE = 8800.0   # Compute-bound prefill tok/s per 4xH100 node
DECODE_TOK_PER_SEC_PER_NODE = 2200.0    # Aggregate batched decode tok/s per 4xH100 node
DECODE_BASE_TPOT_MS = 18.0              # Unloaded inter-token latency (ms/token)
PREFILL_POWER_KW_PER_NODE = 2.80        # 4xH100 compute-bound prefill (~700W/GPU + host)
DECODE_POWER_KW_PER_NODE = 1.65         # 4xH100 memory-BW-bound decode (~410W/GPU + host)


def compute_psychrometric_telemetry(num_hours: int = 48, slot_minutes: int = 1) -> Dict[str, np.ndarray]:
    """
    Generate realistic 48-hour slot-level meteorological, cooling, and grid carbon telemetry.
    """
    n_slots = int(num_hours * 60 / slot_minutes)
    hours = np.arange(n_slots, dtype=np.float64) * (slot_minutes / 60.0)

    twb = np.zeros((n_slots, NUM_REGIONS), dtype=np.float64)
    pue = np.zeros((n_slots, NUM_REGIONS), dtype=np.float64)
    wue_site = np.zeros((n_slots, NUM_REGIONS), dtype=np.float64)
    ewif = np.zeros((n_slots, NUM_REGIONS), dtype=np.float64)
    carbon = np.zeros((n_slots, NUM_REGIONS), dtype=np.float64)

    for r, reg in enumerate(REGIONS):
        local_h = (hours + reg.tz_offset_h) % 24.0
        day_factor = 1.0 + 0.04 * np.sin(2.0 * np.pi * hours / 48.0 - 0.5)

        # Wet-bulb temperature peaks around 14:30 local time, troughs at 04:30
        temp_wave = 0.5 * (1.0 - np.cos(2.0 * np.pi * (local_h - 4.5) / 24.0))
        twb[:, r] = reg.twb_min_c + (reg.twb_max_c - reg.twb_min_c) * (temp_wave ** 1.15) * day_factor

        # Smooth raised-sine solar PV curve (0 at 06:00 and 19:00, peaking at 12:30; zero step artifacts)
        in_day = (local_h > 6.0) & (local_h < 19.0)
        solar_bell = np.where(in_day, np.maximum(0.0, np.sin(np.pi * np.clip(local_h - 6.0, 0.0, 13.0) / 13.0)) ** 1.85, 0.0)
        grid_ripple = 1.0 + 0.05 * np.sin(2.0 * np.pi * hours / 11.3 + r)

        carbon[:, r] = np.clip((reg.ci_night - reg.ci_solar_dip * solar_bell) * grid_ripple, 18.0, 620.0)
        ewif[:, r] = np.clip(reg.ewif_base - reg.ewif_solar_dip * solar_bell, 0.20, 2.20)

        t_cur = twb[:, r]
        if reg.cooling_type == "evap_arid":
            # Evaporative cooling tower in arid inland desert (Riyadh):
            # Sharp WUE explosion above 20 C wet-bulb during midday heat
            pue[:, r] = 1.22 + 0.015 * np.maximum(0.0, t_cur - 16.0) + 0.0014 * np.maximum(0.0, t_cur - 22.0) ** 2
            wue_site[:, r] = 0.90 + 0.18 * np.maximum(0.0, t_cur - 15.0) + 0.026 * np.maximum(0.0, t_cur - 21.0) ** 2
        elif reg.cooling_type == "hybrid_coastal":
            # Hybrid liquid / seawater-desalinated cooling (Jeddah Coastal):
            # Higher chiller electricity (higher PUE) but capped freshwater evaporative WUE
            pue[:, r] = 1.32 + 0.019 * np.maximum(0.0, t_cur - 18.0) + 0.0011 * np.maximum(0.0, t_cur - 25.0) ** 2
            wue_site[:, r] = 0.52 + 0.055 * np.maximum(0.0, t_cur - 18.0) + 0.004 * np.maximum(0.0, t_cur - 25.0) ** 2
        elif reg.cooling_type == "economizer":
            pue[:, r] = 1.18 + 0.011 * np.maximum(0.0, t_cur - 10.0)
            wue_site[:, r] = 0.24 + 0.055 * np.maximum(0.0, t_cur - 11.0)
        else:  # free_air (Nordic)
            pue[:, r] = 1.10 + 0.005 * np.maximum(0.0, t_cur - 5.0)
            wue_site[:, r] = 0.06 + 0.012 * np.maximum(0.0, t_cur - 6.0)

    return {
        "hours": hours,
        "twb": twb,
        "pue": pue,
        "wue_site": wue_site,
        "ewif": ewif,
        "carbon": carbon,
    }


def sovereignty_feasible_pairs(tier: int, allow_pd_split: bool = True) -> List[Tuple[int, int]]:
    """
    3-Tier Data Sovereignty Policy Matrix F_sov(s_j):
    - Tier 0 (S_0, Strict Domestic Sovereign): r_p, r_d in {0, 1} (Jeddah, Riyadh)
    - Tier 1 (S_1, Split-Residency Enclave):   r_p in {0, 1, 2}, r_d in {0, 1}
    - Tier 2 (S_2, Global Federated):          r_p, r_d in {0, 1, 2, 3}
    """
    dom = [0, 1]
    corr = [0, 1, 2]
    all_r = [0, 1, 2, 3]

    if tier == 0:
        p_set, d_set = dom, dom
    elif tier == 1:
        p_set, d_set = corr, dom
    else:
        p_set, d_set = all_r, all_r

    pairs = []
    for rp in p_set:
        for rd in d_set:
            if (not allow_pd_split) and (rp != rd):
                continue
            pairs.append((rp, rd))
    return pairs


def compute_request_footprint(
    l_in: float,
    l_out: float,
    rp: int,
    rd: int,
    pue_t: np.ndarray,
    wue_t: np.ndarray,
    ewif_t: np.ndarray,
    carbon_t: np.ndarray,
) -> Tuple[float, float, float, float]:
    """
    Compute per-macro-request operational footprint (gCO2e, stress-weighted L-eq, raw L, USD).
    """
    e_pre_kwh = FLEET_MULT * (l_in / PREFILL_TOK_PER_SEC_PER_NODE) * (PREFILL_POWER_KW_PER_NODE / 3600.0)
    ctx_factor = 1.0 + 0.08 * (l_in / 4096.0)
    e_dec_kwh = FLEET_MULT * (l_out / DECODE_TOK_PER_SEC_PER_NODE) * ctx_factor * (DECODE_POWER_KW_PER_NODE / 3600.0)

    kv_gb = FLEET_MULT * l_in * KV_BYTES_PER_TOKEN_GB
    e_kv_kwh = kv_gb * WAN_ENERGY_KWH_PER_GB[rp, rd] if rp != rd else 0.0

    e_it_rp = e_pre_kwh + 0.5 * e_kv_kwh
    e_it_rd = e_dec_kwh + 0.5 * e_kv_kwh

    e_tot_rp = e_it_rp * pue_t[rp]
    e_tot_rd = e_it_rd * pue_t[rd]

    carbon_g = e_tot_rp * carbon_t[rp] + e_tot_rd * carbon_t[rd]
    w_raw_rp = e_it_rp * wue_t[rp] + e_tot_rp * ewif_t[rp]
    w_raw_rd = e_it_rd * wue_t[rd] + e_tot_rd * ewif_t[rd]
    water_raw_l = w_raw_rp + w_raw_rd
    water_w_l = REGIONS[rp].water_stress * w_raw_rp + REGIONS[rd].water_stress * w_raw_rd
    cost_usd = e_tot_rp * REGIONS[rp].elec_price_usd_kwh + e_tot_rd * REGIONS[rd].elec_price_usd_kwh
    return carbon_g, water_w_l, water_raw_l, cost_usd


def compute_regional_components(
    l_in: float,
    l_out: float,
    rp: int,
    rd: int,
    pue_t: np.ndarray,
    wue_t: np.ndarray,
    ewif_t: np.ndarray,
    carbon_t: np.ndarray,
) -> Tuple[float, float, float, float, float]:
    e_pre_kwh = FLEET_MULT * (l_in / PREFILL_TOK_PER_SEC_PER_NODE) * (PREFILL_POWER_KW_PER_NODE / 3600.0)
    ctx_factor = 1.0 + 0.08 * (l_in / 4096.0)
    e_dec_kwh = FLEET_MULT * (l_out / DECODE_TOK_PER_SEC_PER_NODE) * ctx_factor * (DECODE_POWER_KW_PER_NODE / 3600.0)
    kv_gb = FLEET_MULT * l_in * KV_BYTES_PER_TOKEN_GB
    e_kv_kwh = kv_gb * WAN_ENERGY_KWH_PER_GB[rp, rd] if rp != rd else 0.0

    e_it_rp = e_pre_kwh + 0.5 * e_kv_kwh
    e_it_rd = e_dec_kwh + 0.5 * e_kv_kwh

    e_tot_rp = e_it_rp * pue_t[rp]
    e_tot_rd = e_it_rd * pue_t[rd]

    c_rp = e_tot_rp * carbon_t[rp]
    c_rd = e_tot_rd * carbon_t[rd]
    w_w_rp = REGIONS[rp].water_stress * (e_it_rp * wue_t[rp] + e_tot_rp * ewif_t[rp])
    w_w_rd = REGIONS[rd].water_stress * (e_it_rd * wue_t[rd] + e_tot_rd * ewif_t[rd])
    cost_usd = e_tot_rp * REGIONS[rp].elec_price_usd_kwh + e_tot_rd * REGIONS[rd].elec_price_usd_kwh
    return c_rp, c_rd, w_w_rp, w_w_rd, cost_usd
