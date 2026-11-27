"""
Export deterministic, publication-ready CSV/JSON datasets for the OASIS-PD paper:
  "OASIS-PD: Online Scheduling for Disaggregated LLM Inference Under Sovereignty,
   Carbon, and Water Constraints"

Generates:
  - datasets/region_metadata.csv
  - datasets/wan_topology_matrices.json
  - datasets/regional_telemetry_48h.csv
  - datasets/workload_conversation_seed101.csv
  - datasets/workload_code_seed101.csv
  - datasets/workload_flash_crowd_seed101.csv
  - datasets/benchmark_exp1_main_5seeds.csv
  - datasets/benchmark_exp3_sovereignty_5seeds.csv
  - datasets/benchmark_exp4_ablation_5seeds.csv
  - datasets/benchmark_exp5_vsensitivity_5seeds.csv
"""
import csv
import json
import os
import numpy as np

from physics import (
    REGIONS,
    WAN_RTT_MS,
    WAN_LINK_BW_GBPS,
    WAN_ENERGY_KWH_PER_GB,
    USER_RTT_MS,
    KV_BYTES_PER_TOKEN_GB,
    FLEET_MULT,
    compute_psychrometric_telemetry,
)
from workloads import generate_workload

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(ROOT_DIR, "datasets")
RESULTS_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "metrics_summary.json")
os.makedirs(DATASET_DIR, exist_ok=True)


def export_region_metadata():
    path = os.path.join(DATASET_DIR, "region_metadata.csv")
    fields = [
        "region_idx", "code", "name", "jurisdiction", "water_stress_omega",
        "prefill_nodes_4xH100", "decode_nodes_4xH100", "elec_price_usd_kwh",
        "cooling_type", "tz_offset_h", "twb_min_c", "twb_max_c",
        "ci_night_g_kwh", "ci_solar_dip_g_kwh", "ewif_base_l_kwh",
        "ewif_solar_dip_l_kwh", "user_ingress_rtt_ms",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for r in REGIONS:
            writer.writerow([
                r.idx, r.code, r.name, r.jurisdiction, r.water_stress,
                r.prefill_nodes, r.decode_nodes, r.elec_price_usd_kwh,
                r.cooling_type, r.tz_offset_h, r.twb_min_c, r.twb_max_c,
                r.ci_night, r.ci_solar_dip, r.ewif_base, r.ewif_solar_dip,
                float(USER_RTT_MS[r.idx]),
            ])

    wan_path = os.path.join(DATASET_DIR, "wan_topology_matrices.json")
    with open(wan_path, "w", encoding="utf-8") as f:
        json.dump({
            "regions": [r.code for r in REGIONS],
            "user_ingress_rtt_ms": USER_RTT_MS.tolist(),
            "wan_rtt_ms": WAN_RTT_MS.tolist(),
            "wan_link_bw_gbps": WAN_LINK_BW_GBPS.tolist(),
            "wan_energy_kwh_per_gb": WAN_ENERGY_KWH_PER_GB.tolist(),
            "kv_bytes_per_token_gb": KV_BYTES_PER_TOKEN_GB,
            "fleet_multiplier": FLEET_MULT,
        }, f, indent=2)
    print(f"Exported {path} and {wan_path}")


def export_telemetry():
    tel = compute_psychrometric_telemetry(num_hours=48, slot_minutes=1)
    path = os.path.join(DATASET_DIR, "regional_telemetry_48h.csv")
    fields = [
        "slot_idx", "hour", "region_idx", "region_code", "jurisdiction",
        "wet_bulb_temp_c", "pue", "wue_site_l_per_kwh_it",
        "ewif_l_per_kwh", "carbon_intensity_gco2e_per_kwh",
        "water_stress_omega", "tariff_usd_per_kwh",
    ]
    n_slots = len(tel["hours"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for t in range(n_slots):
            hr = round(float(tel["hours"][t]), 4)
            for r in REGIONS:
                i = r.idx
                writer.writerow([
                    t, hr, i, r.code, r.jurisdiction,
                    round(float(tel["twb"][t, i]), 4),
                    round(float(tel["pue"][t, i]), 4),
                    round(float(tel["wue_site"][t, i]), 4),
                    round(float(tel["ewif"][t, i]), 4),
                    round(float(tel["carbon"][t, i]), 4),
                    r.water_stress,
                    r.elec_price_usd_kwh,
                ])
    print(f"Exported {path} ({n_slots * len(REGIONS)} rows)")


def export_workload_csv(filename: str, workload_type: str, seed: int = 101, flash_crowd: bool = False):
    trace = generate_workload(
        workload_type=workload_type,
        num_hours=48,
        slot_minutes=1,
        sov_mix=(0.40, 0.35, 0.25),
        seed=seed,
        flash_crowd=flash_crowd,
    )
    path = os.path.join(DATASET_DIR, filename)
    fields = [
        "request_id", "slot_idx", "hour", "prompt_tokens", "output_tokens",
        "residency_tier", "ttft_slo_ms", "tpot_slo_ms", "fleet_multiplier",
    ]
    tier_labels = {0: "S0_Domestic", 1: "S1_SplitEnclave", 2: "S2_GlobalFederated"}
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for idx in range(len(trace.l_in)):
            slot = int(trace.slot_idx[idx])
            writer.writerow([
                idx,
                slot,
                round(slot / 60.0, 4),
                round(float(trace.l_in[idx]), 2),
                round(float(trace.l_out[idx]), 2),
                tier_labels[int(trace.tier[idx])],
                trace.ttft_slo_ms,
                trace.tpot_slo_ms,
                int(FLEET_MULT),
            ])
    print(f"Exported {path} ({len(trace.l_in)} macro-requests = {int(len(trace.l_in) * FLEET_MULT):,} equiv. requests)")


def export_benchmark_summaries():
    if not os.path.exists(RESULTS_JSON):
        print(f"Warning: {RESULTS_JSON} not found; skipping benchmark CSV export.")
        return
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Exp 1: Main 5-seed benchmark
    p1 = os.path.join(DATASET_DIR, "benchmark_exp1_main_5seeds.csv")
    with open(p1, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "workload", "algorithm",
            "carbon_kg_mean", "carbon_kg_ci95",
            "water_weighted_kl_mean", "water_weighted_kl_ci95",
            "ttft_p99_ms_mean", "tpot_p99_ms_mean",
            "slo_attainment_pct_mean", "slo_attainment_pct_ci95",
            "co2_cap_viol_pct_mean", "h2o_cap_viol_pct_mean",
            "pd_split_pct_mean", "comp_ratio_mean", "decision_ms_mean",
        ])
        for wtype, block in data["exp1_main"].items():
            for alg, m in block.items():
                if alg == "p_values_vs_OASIS":
                    continue
                if alg == "Offline-Oracle":
                    w.writerow([
                        wtype, "Offline-LP",
                        round(m["carbon_kg"]["mean"], 3), "",
                        round(m["water_weighted_kl"]["mean"], 4), "",
                        "", "", "", "",
                        0.0, 0.0, "", 1.0, "",
                    ])
                else:
                    w.writerow([
                        wtype, alg,
                        round(m["carbon_kg"]["mean"], 3), round(m["carbon_kg"]["ci95"], 3),
                        round(m["water_weighted_kl"]["mean"], 4), round(m["water_weighted_kl"]["ci95"], 4),
                        round(m["ttft_p99_ms"]["mean"], 2), round(m["tpot_p99_ms"]["mean"], 2),
                        round(m["slo_attainment_pct"]["mean"], 3), round(m["slo_attainment_pct"]["ci95"], 3),
                        round(m["budget_carbon_viol_pct"]["mean"], 3), round(m["budget_water_viol_pct"]["mean"], 3),
                        round(m["split_ratio_pct"]["mean"], 2), round(m["comp_ratio"]["mean"], 4),
                        round(m["decision_ms"]["mean"], 5),
                    ])

    # Exp 3: Sovereignty sweep
    p3 = os.path.join(DATASET_DIR, "benchmark_exp3_sovereignty_5seeds.csv")
    with open(p3, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "strict_domestic_share_pct", "algorithm",
            "carbon_kg_mean", "carbon_kg_ci95",
            "water_weighted_kl_mean", "water_weighted_kl_ci95",
            "slo_attainment_pct_mean", "slo_attainment_pct_ci95",
            "pd_split_pct_mean",
        ])
        for s0_key, block in data["exp3_sovereignty"].items():
            s0_pct = int(round(block["rho_S0"] * 100))
            for alg, m in block.items():
                if alg == "rho_S0":
                    continue
                w.writerow([
                    s0_pct, alg,
                    round(m["carbon_kg"]["mean"], 3), round(m["carbon_kg"]["ci95"], 3),
                    round(m["water_weighted_kl"]["mean"], 4), round(m["water_weighted_kl"]["ci95"], 4),
                    round(m["slo_attainment_pct"]["mean"], 3), round(m["slo_attainment_pct"]["ci95"], 3),
                    round(m["split_ratio_pct"]["mean"], 2),
                ])

    # Exp 4: Flash-crowd ablation
    p4 = os.path.join(DATASET_DIR, "benchmark_exp4_ablation_5seeds.csv")
    with open(p4, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "variant",
            "carbon_kg_mean", "carbon_kg_ci95",
            "water_weighted_kl_mean", "water_weighted_kl_ci95",
            "ttft_p99_ms_mean", "tpot_p99_ms_mean",
            "slo_attainment_pct_mean", "slo_attainment_pct_ci95",
        ])
        for variant, m in data["exp4_ablation_shift"].items():
            w.writerow([
                variant,
                round(m["carbon_kg"]["mean"], 3), round(m["carbon_kg"]["ci95"], 3),
                round(m["water_weighted_kl"]["mean"], 4), round(m["water_weighted_kl"]["ci95"], 4),
                round(m["ttft_p99_ms"]["mean"], 2), round(m["tpot_p99_ms"]["mean"], 2),
                round(m["slo_attainment_pct"]["mean"], 3), round(m["slo_attainment_pct"]["ci95"], 3),
            ])

    # Exp 5: Lyapunov V sensitivity
    p5 = os.path.join(DATASET_DIR, "benchmark_exp5_vsensitivity_5seeds.csv")
    with open(p5, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "V",
            "carbon_kg_mean", "carbon_kg_ci95",
            "water_weighted_kl_mean", "water_weighted_kl_ci95",
            "mean_weighted_vq_gco2e_eq", "vq_ci95",
            "h2o_cap_viol_pct_mean", "slo_attainment_pct_mean",
        ])
        for v_val, m in data["exp5_v_sensitivity"].items():
            w.writerow([
                m["V"],
                round(m["carbon_kg"], 3), round(m["carbon_ci95"], 3),
                round(m["water_weighted_kl"], 4), round(m["water_ci95"], 4),
                round(m["mean_virtual_queue"], 2), round(m["vq_ci95"], 2),
                round(m["budget_water_viol_pct"], 4), round(m["slo_attainment_pct"], 3),
            ])

    print(f"Exported benchmark summary CSVs: {p1}, {p3}, {p4}, {p5}")


if __name__ == "__main__":
    export_region_metadata()
    export_telemetry()
    export_workload_csv("workload_conversation_seed101.csv", "conversation", seed=101, flash_crowd=False)
    export_workload_csv("workload_code_seed101.csv", "code", seed=101, flash_crowd=False)
    export_workload_csv("workload_flash_crowd_seed101.csv", "conversation", seed=101, flash_crowd=True)
    export_benchmark_summaries()
