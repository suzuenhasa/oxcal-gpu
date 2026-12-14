> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# oxcal-gpu

**Zero-dependency CUDA C++17 Parallel Bayesian Radiocarbon (`¹⁴C`) Stratigraphic Chronology Engine on Official `IntCal20` (inspired by Bronk Ramsey's `OxCal` & `Bchron`).**

## Why This Exists

Almost every radiocarbon-dated archaeological site, ancient DNA skeleton, and paleoclimate core relies on Bayesian stratigraphic modeling (`Sequence` / `Phase` / `Boundary`) against the `IntCal20` calibration curve — typically run on single-threaded CPU MCMC (`OxCal`, `Bchron`), where complex multi-phase models take hours to days.

`oxcal-gpu` runs **thousands of independent Bayesian stratigraphic MCMC chains simultaneously on GPU** directly against the official Reimer et al. (2020) `IntCal20` calibration curve (zero external dependencies, 0 compiler warnings):
- **Exact `IntCal20` Radiocarbon Likelihood** over a 55,001-year 1-year pre-interpolated LUT (`0–55,000 cal BP`).
- **Exact `OxCal` Uniform Phase & Sequence Boundary Priors** (Bronk Ramsey 2009) preventing ungrounded phase inflation.
- **Mode-Hopping + Joint Block-Shift Proposals** enabling clean mixing across bimodal `IntCal20` radiocarbon plateaus (`Gelman–Rubin R̂ = 1.0022`).

## Real Bronze Age Santorini (Thera) Minoan Eruption Benchmark (`IntCal20`)

Evaluated on **28 real published Aegean Bronze Age `¹⁴C` determinations** (Manning et al. *Science* 2006; Friedrich et al. *Science* 2006; Bronk Ramsey et al. 2004) in a 4-phase stratigraphic sequence (`Middle Cycladic → Early LM IA → Akrotiri Volcanic Destruction Layer [VDL] → Post-Eruption LM IB`) on an RTX 2070:

| Metric | `oxcal-gpu` (FP64) | `oxcal-gpu --precision hilo` *(0 `.f64` ops!)* | Compiled C++17 `-O3` CPU Oracle |
| :--- | ---: | ---: | ---: |
| **Workload** | **2,048 chains × 50,000 sweeps = `102.4M` sweeps** | Same model & proposal kernel | Same model & proposal kernel |
| **Runtime & Throughput** | `4.92 s` (`20.8M` sweeps/s) | **`1.53 s`** (**`67.1M` sweeps/s — `3.23×` vs FP64!**) | `280.6 s` (1T = **`183.8×`**) / `63.3 s` (8T = **`41.5×`**) |
| **Convergence** | `Gelman–Rubin R̂ = 1.00222` | **`Gelman–Rubin R̂ = 1.00229`** | Fully converged stationary posterior |
| **Minoan Eruption (`B[3]`)** | `1539 ± 13.9 BCE` \| Mode `1534 BCE` \| `1573–1516 BCE` | **`1539 ± 13.9 BCE` \| Mode `1534 BCE` \| `1573–1516 BCE`** | Identical `IntCal20` 16th-century BCE posterior |

## Build & Run
```bash
make ARCH=sm_75
python3 run_oxcal_thera.py
./oxcal_gpu thera_model.bin oxcal_hilo.json --precision hilo   # Pure FP32 + Hi-Lo accumulators (~3.2x faster on RTX!)
```

## License
GNU General Public License v3.0 (GPL-3.0) — aligned with the open-source Bayesian radiocarbon ecosystem (`Bchron` / `rcarbon`), with full attribution to Bronk Ramsey (1995, 2009) and Reimer et al. (`IntCal20`, 2020).

## Interactive Aegean Bronze Age & IntCal20 Chronology Map
Open [`aegean_thera_intcal20_map.html`](aegean_thera_intcal20_map.html) offline in any browser (zero external dependencies) to scrub through `1820–1420 BCE` across the Aegean alongside the real **`IntCal20`** calibration curve and `oxcal-gpu` 1-year Santorini eruption posterior.
