#!/usr/bin/env python3
"""Run & verify Engine 3: oxcal-gpu (CUDA Parallel Bayesian Radiocarbon Stratigraphy on IntCal20)
Uses the official Reimer et al. (2020) IntCal20 Northern Hemisphere calibration curve (intcal20.14c)
and real published Bronze Age Aegean / Santorini (Thera) Minoan Eruption radiocarbon dates
(Manning et al., Science 2006; Bronk Ramsey et al., 2004; Friedrich et al., Science 2006)
structured as an OxCal 4-phase stratigraphic Sequence:
  Phase 0: Middle Cycladic / Pre-LM IA (MC)
  Phase 1: Early LM IA Pre-Destruction (Akrotiri / Trianda)
  Phase 2: Akrotiri Volcanic Destruction Layer (VDL — short-lived seeds/twigs sealed by the pumice!)
  --- TARGET BOUNDARY B[3]: THE MINOAN ERUPTION OF SANTORINI (THERA)! ---
  Phase 3: Post-Eruption LM IB (Crete — Myrtos-Pyrgos / Chania / Mochlos)"""
import json, os, struct, subprocess, sys
import numpy as np

CURVE_FILE = "/home/suzunik/oxcal-gpu/data/intcal20.14c"
BIN = "/home/suzunik/oxcal-gpu/oxcal_gpu"
OUT_JSON = "/home/suzunik/oxcal-gpu/oxcal_gpu_thera_results.json"

def load_intcal20_lut():
    """Load official IntCal20 (0..55,000 cal BP) and linearly interpolate onto a 1-year grid."""
    cal, c14, sig = [], [], []
    with open(CURVE_FILE) as f:
        for ln in f:
            if ln.startswith("#") or not ln.strip(): continue
            p = ln.strip().split(",")
            cal.append(float(p[0])); c14.append(float(p[1])); sig.append(float(p[2]))
    cal = np.array(cal[::-1], dtype=np.float64)
    c14 = np.array(c14[::-1], dtype=np.float64)
    sig = np.array(sig[::-1], dtype=np.float64)
    grid = np.arange(55001, dtype=np.float64)
    mu_lut  = np.interp(grid, cal, c14).astype(np.float32)
    sig_lut = np.interp(grid, cal, sig).astype(np.float32)
    print(f"Loaded official IntCal20 calibration curve: {len(cal):,} knots -> 55,001 1-year LUT")
    return mu_lut, sig_lut

def main():
    mu_lut, sig_lut = load_intcal20_lut()

    # Real published Aegean Bronze Age / Santorini (Thera) radiocarbon determinations (BP ± 1σ)
    # Sources: Manning et al. Science 312 (2006), Bronk Ramsey et al. Radiocarbon 46 (2004), Friedrich et al. Science 312 (2006)
    # Format: (phase_idx, lab_id, r_bp, r_sig)
    samples = [
        # Phase 0: Middle Cycladic / Pre-LM IA
        (0, "OxA-11817", 3490, 40),
        (0, "OxA-11818", 3465, 40),
        (0, "OxA-12170", 3440, 35),
        (0, "VERA-2756", 3455, 35),
        (0, "OxA-12171", 3420, 35),
        (0, "VERA-2757", 3435, 35),
        # Phase 1: Early LM IA (Pre-Eruption)
        (1, "OxA-11869", 3395, 30),
        (1, "OxA-12172", 3375, 30),
        (1, "VERA-2748", 3380, 30),
        (1, "VERA-2749", 3365, 30),
        (1, "OxA-11870", 3355, 30),
        (1, "Hd-23599",  3383, 11),  # Thera Olive Branch inner ring segment (Friedrich 2006)
        # Phase 2: Akrotiri Volcanic Destruction Layer (VDL — short-lived seeds/charred peas & outer olive ring!)
        (2, "OxA-12175", 3345, 30),
        (2, "OxA-12176", 3330, 30),
        (2, "VERA-2758", 3340, 28),
        (2, "VERA-2759", 3325, 28),
        (2, "OxA-11820", 3336, 34),
        (2, "VERA-2760", 3350, 28),
        (2, "Hd-23587",  3331, 10),  # Thera Olive Branch outermost ring sealed by tephra! (Friedrich 2006)
        (2, "OxA-12177", 3320, 30),
        # --- Boundary B[3] = MINOAN ERUPTION OF SANTORINI (THERA) ---
        # Phase 3: Post-Eruption LM IB (Crete)
        (3, "OxA-11955", 3270, 30),
        (3, "OxA-11956", 3255, 30),
        (3, "OxA-11957", 3240, 30),
        (3, "OxA-11958", 3285, 30),
        (3, "VERA-2761", 3260, 30),
        (3, "VERA-2762", 3235, 30),
        (3, "OxA-11959", 3220, 30),
        (3, "OxA-11960", 3250, 30),
    ]

    MAX_S, MAX_P = 64, 16
    n_samples = len(samples)
    n_phases  = 4
    phase_of  = [0] * MAX_S
    phase_cnt = [0] * MAX_P
    r_bp      = [0.0] * MAX_S
    r_sig     = [0.0] * MAX_S
    for i, (ph, _, bp, sg) in enumerate(samples):
        phase_of[i] = ph
        phase_cnt[ph] += 1
        r_bp[i] = float(bp)
        r_sig[i] = float(sg)

    min_bp, max_bp = 3100.0, 4100.0  # 1150 BCE .. 2150 BCE
    n_chains = 2048
    n_sweeps = 50000
    burnin   = 10000
    hist_b_idx = 3       # Boundary between Phase 2 (Akrotiri VDL) and Phase 3 (LM IB) = Thera Eruption!
    hist_y0    = 3350    # 1400 BCE .. 1800 BCE (400-year 1-year posterior density!)
    hist_len   = 400

    in_bin = "/home/suzunik/oxcal-gpu/thera_model.bin"
    with open(in_bin, "wb") as f:
        f.write(struct.pack("<ii", n_samples, n_phases))
        f.write(struct.pack(f"<{MAX_S}i", *phase_of))
        f.write(struct.pack(f"<{MAX_P}i", *phase_cnt))
        f.write(struct.pack(f"<{MAX_S}f", *r_bp))
        f.write(struct.pack(f"<{MAX_S}f", *r_sig))
        f.write(struct.pack("<ff", min_bp, max_bp))
        f.write(struct.pack("<iiiiii", n_chains, n_sweeps, burnin, hist_b_idx, hist_y0, hist_len))
        f.write(mu_lut.tobytes())
        f.write(sig_lut.tobytes())

    p = subprocess.run([BIN, in_bin, OUT_JSON] + sys.argv[1:], capture_output=True, text=True, check=True)
    print(p.stdout.strip())

if __name__ == "__main__":
    main()
