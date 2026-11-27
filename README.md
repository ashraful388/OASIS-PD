# OASIS-PD: Online Scheduling for Disaggregated LLM Inference Under Sovereignty, Carbon, and Water Constraints

Simulation codebase, trace-calibrated synthetic datasets, and publication figures for:

> **OASIS-PD: Online Scheduling for Disaggregated LLM Inference Under Sovereignty, Carbon, and Water Constraints**
>
> Md. Ashraful Babu<sup>1</sup>, Mehal Khan<sup>1</sup>, Mohammed Lahby<sup>2</sup>, and Mufti Mahmud<sup>3</sup>
>
> <sup>1</sup> Department of Physical Sciences, Explainable Artificial Intelligence and Optimization Research (XAiOR), Independent University, Bangladesh (IUB), Dhaka-1245, Bangladesh.
> <sup>2</sup> Laboratory of Mathematics, Artificial Intelligence, and Digital Learning, Higher Normal School, Hassan II University, Casablanca 50069, Morocco.
> <sup>3</sup> Information and Computer Science Department, SDAIA-KFUPM Joint Research Center for AI, Interdisciplinary Research Center for Bio Systems and Machines, King Fahd University of Petroleum and Minerals, Dhahran 31261, Saudi Arabia.

---

## Overview

Large language model (LLM) inference deployments in arid, solar-abundant regions encounter a coupled physical and regulatory trade-off: midday photovoltaic generation drives grid carbon intensity to its daily minimum during the same hours that high wet-bulb temperatures push evaporative cooling towers to peak freshwater withdrawal, while national data residency policies restrict cross-border prompt and KV-cache movement.

**OASIS-PD** (*Online Adaptive Sovereign Inference Scheduling for Prefill–Decode*) is a causal $O(R^2)$ per-request online scheduler for geo-distributed, disaggregated prefill–decode LLM inference. It integrates:
- Wet-bulb psychrometric cooling physics ($\mathrm{PUE}_r(T_{\mathrm{wb}})$, $\mathrm{WUE}^{\mathrm{site}}_r(T_{\mathrm{wb}})$), indirect generation water ($\mathrm{EWIF}_r$), WRI Aqueduct 4.0 water-stress weights ($\omega_r$), and coherent optical WAN KV-cache transport energy;
- A three-tier data sovereignty residency matrix ($\mathcal{S}_0$ Strict Domestic, $\mathcal{S}_1$ Split Enclave, $\mathcal{S}_2$ Global Federated);
- Dimensionally normalized Lyapunov virtual queues ($Q^C_r(t), Q^W_r(t)$) enforcing long-term regional carbon and water caps; and
- Bounded per-region Adaptive Conformal Inference (ACI) latency gates with latency-minimal fallback under distribution shifts.

---

## Repository Structure

```text
OASIS-PD/
├── code/
│   ├── physics.py                 # 4-region psychrometric cooling, energy, optical WAN & sovereignty model
│   ├── workloads.py               # Trace-calibrated Azure 2024 / BurstGPT heavy-tailed workload generator
│   ├── algorithms.py              # OASIS-PD, 4 online baselines, and HiGHS Offline-LP oracle
│   ├── run_experiments.py         # Full 5-seed benchmark suite (Student-t 95% CIs, paired t-tests)
│   ├── export_datasets.py         # Exports deterministic CSV/JSON datasets into datasets/
│   ├── generate_figures.py        # Generates all publication figures (PDF, SVG, 600 DPI PNG)
│   └── results/
│       ├── metrics_summary.json   # Complete 5-seed numerical metrics across Exp 1, 2, 3, 4, 5
│       └── timeseries.npz         # 48-hour slot-level trajectories for diurnal & flash-crowd plots
├── datasets/
│   ├── region_metadata.csv                   # Static calibration parameters for R1–R4
│   ├── wan_topology_matrices.json            # RTT, optical link bandwidth, and DWDM transport energy
│   ├── regional_telemetry_48h.csv            # 48-hour 1-min meteorological, cooling, and carbon telemetry (11,520 rows)
│   ├── workload_conversation_seed101.csv     # Calibrated Conversation trace (2.35M equiv. requests)
│   ├── workload_code_seed101.csv             # Calibrated Code trace (1.83M equiv. requests)
│   ├── workload_flash_crowd_seed101.csv      # 1.95x flash-crowd distribution-shift trace
│   ├── benchmark_exp1_main_5seeds.csv        # Main comparison table (Conversation & Code, 5 seeds)
│   ├── benchmark_exp3_sovereignty_5seeds.csv # Price of sovereignty sweep (0%–100% strict domestic)
│   ├── benchmark_exp4_ablation_5seeds.csv    # Flash-crowd component ablations (5 seeds)
│   └── benchmark_exp5_vsensitivity_5seeds.csv# Lyapunov V-sensitivity sweep (5 seeds)
├── figures/
│   ├── fig1_architecture.{pdf,svg,png}       # OASIS-PD control plane architecture
│   ├── fig2_diurnal_inversion.{pdf,svg,png}  # Diurnal solar–evaporation inversion & queue stability
│   ├── fig3_sovereignty_pareto.{pdf,svg,png} # Carbon–water Pareto frontier & price of sovereignty
│   └── fig4_ablation_conformal.{pdf,svg,png} # Flash-crowd tail-SLO dynamics & ablations
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Dataset Provenance and Calibration

The evaluation uses deterministic **trace-calibrated synthetic workloads and regional telemetry** (seeds `101, 202, 303, 404, 505`) rather than proprietary datacenter logs. Parameters are calibrated to four public references:
1. **Azure LLM Inference Trace 2024** (*Conversation* and *Code* services, published with Splitwise, ISCA 2024) — prompt/output distributions and service tiers.
2. **BurstGPT** (Wang *et al.*, 2024) — overdispersed Gamma–Poisson arrival burstiness and heavy-tailed prompt lengths.
3. **Llama-3-70B FP8** (Dubey *et al.*, 2024) on 4×H100 (`TP=4`) nodes — GQA KV-cache size ($0.15625\ \mathrm{MiB/token}$) and disaggregated prefill/decode power and throughput.
4. **WRI Aqueduct 4.0** (Kuzma *et al.*, 2023) — regional baseline water-stress weights ($\omega_r$) across Jeddah Coastal (`R1`, $\omega_1=4.2$), Riyadh Inland (`R2`, $\omega_2=5.0$), Frankfurt Corridor (`R3`, $\omega_3=1.6$), and Nordic Hub (`R4`, $\omega_4=0.5$).

Each simulated macro-request aggregates `FLEET_MULT = 80` concurrent requests, yielding ~2.35M equivalent *Conversation* requests and ~1.83M equivalent *Code* requests over 48 hours (`2,880` one-minute slots).

---

## Quick Start & Reproduction

### 1. Install Dependencies
Python 3.10+ is recommended:
```bash
pip install -r requirements.txt
```

### 2. Re-run All 5-Seed Experiments
Recomputes `code/results/metrics_summary.json` and `code/results/timeseries.npz` (exact 5-seed Student-$t$ 95% CIs and HiGHS Offline-LP lower bounds):
```bash
python code/run_experiments.py
```

### 3. Export CSV/JSON Datasets
Regenerates all files in `datasets/` deterministically from `physics.py`, `workloads.py`, and `code/results/metrics_summary.json`:
```bash
python code/export_datasets.py
```

### 4. Regenerate Publication Figures
Exports editable PDF, editable SVG, and 600 DPI PNG files into `figures/`:
```bash
python code/generate_figures.py
```

---

## Summary of 5-Seed Benchmark Results (Code Workload, 48 h)

| Algorithm | Carbon (kgCO₂e) | Weighted Water (kL-eq) | p99 TTFT (ms) | p99 TPOT (ms) | SLO Attain. (%) | CO₂ Cap Viol. (%) | H₂O Cap Viol. (%) | PD Split (%) | Comp. Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Latency-PD | 298.9 ± 4.0 | 8.60 ± 0.10 | 2427.2 | 33.1 | 98.72 ± 0.18 | 7.0 | 68.3 | 6.8 | 1.45 |
| Carbon-Mono | 225.7 ± 3.5 | 8.64 ± 0.08 | 4486.4 | 50.0 | 91.62 ± 0.40 | 18.1 | 100.1 | 0.0 | 1.26 |
| SLIT-Meta | 251.0 ± 3.3 | 5.05 ± 0.12 | 5999.5 | 37.7 | 82.76 ± 0.43 | 11.0 | 3.1 | 0.0 | 1.06 |
| Static-WC-PD | 253.1 ± 3.6 | 4.14 ± 0.10 | 4970.5 | 41.6 | 91.39 ± 0.61 | 7.4 | 0.4 | 27.9 | 1.00 |
| **OASIS-PD (Proposed)** | **253.6 ± 4.1** | **4.77 ± 0.08** | **2280.0** | **37.9** | **98.55 ± 0.11** | **1.2** | **0.0** | **33.1** | **1.05** |
| Offline-LP (Oracle) | 252.5 | 4.19 | — | — | — | 0.0 | 0.0 | — | 1.00 |

---

## Acknowledgment

This research is supported by Independent University, Bangladesh (IUB).

## License

Released under the [MIT License](LICENSE).
