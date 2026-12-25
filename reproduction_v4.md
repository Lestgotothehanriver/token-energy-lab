# Reproducing v4

The original study and v3 remain in this branch. Start with paper_v4.pdf and experiment_report_v4_ko.md. All new trials are below data/scale_v4. Use Python 3.12 without -O. The v4 files are additions. Earlier checksums and final_results.zip describe v3. Use final_results_v4.zip and its internal SHA256SUMS-v4.txt for v4.

## CPU-only audit

Run the following from the repository root in a disposable checkout. Analysis modules regenerate derived tables. The numbered JSON records are the source of truth and are never rewritten by the analysis.

    python -m scripts.analysis_v4
    python -m scripts.sensitivity_v4
    python -m scripts.test_rule_v4
    python -m scripts.check_matched_v4
    python -m scripts.trace_v4
    python -m scripts.verify_v4
    python -m scripts.figures_v4

The first six commands need only the standard library. The last uses matplotlib 3.8.4 and numpy 1.26.4. Compile paper_v4.tex twice with pdfLaTeX. The arxiv-source-v4.zip file contains the manuscript and the 19 figures it uses. Check the internal SHA-256 manifest before regenerating files. The PDF build was tested separately with TeX Live 2024.

## Fresh measurements

Use a separate directory containing model, scripts, requirements.txt and the three v4 design files. Do not bring any existing data/scale_v4 into a fresh measurement run. Use the v3 Python environment instructions in reproduction.md. Run from Windows with a single RTX 3080 Laptop GPU, a compatible NVIDIA driver, PyTorch 2.5.1+cu121 and Multi30K inputs verified by scripts/corpus.py. The initial experiment began on battery. For new replications prefer stable external power throughout. Monitor battery and temperature, avoid concurrent GPU work and allow long charging breaks. Run each step to completion before starting the next.

    python -m scripts.scale_v4
    python -m scripts.analysis_v4
    python -m scripts.profile_v4
    python -m scripts.scale_v4 --holdout
    python -m scripts.profile_v4 --extra
    python -m scripts.matched_v4

Energy and trace runs must be separate. CUPTI uses the Windows CUDA 12.1 DLL and activity record format. Each trace has one update following one warm-up. Activity durations are never used as unprofiled training times. No hardware performance-counter permissions were changed.

The energy workers check charge at trial boundaries and release the GPU on low charge. The supervisor waits for AC and 75 percent after a low-charge stop. Reissue the same command to resume a partial run. Only complete blocks have numbered JSON files. A block with an interrupted trial sequence is archived separately, then repeated. Completed files are reused. In the matched panel the second and third items in the block key identify the last treatment. Use the per-row dimensions for all analyses. All measurements use the training step in scripts/run.py and the variable-width model in model/scaled.py.

## Record map and units

- protocol_v4.md defines the crossed experiment and planned contrasts. holdout_v4.md freezes the two-model decision test after the crossed results. matched_v4.md defines the trace-motivated exploratory comparison. These are local plans, not external registrations. SHA-256 hashes in device.json use LF line endings.
- Numbered JSON files contain counter readings in mJ and telemetry samples in the order seconds from start, temperature in Celsius, SM clock MHz, GPU busy percent and NVML reason mask. Trials CSVs omit the nested samples. Power is GPU watts. Allocator peaks are in MiB. The 7 GiB limit is a PyTorch allocation ceiling. The threshold flag masks are 32 for software thermal slowdown and 4 for software power cap.
- In the six-model panel config 0, 1, 2 and 3 are respectively m=1 off, m=8 off, m=16 off, m=8 all. Read effects.csv for comparisons, contrasts.csv and sensitivity.csv for round-level inference. In support.csv, blocked means a feasible target choice was removed by incomplete donor support.
- Policy replay holds out an architecture and round jointly. Eight validation rounds use overlapping training folds. Results are conditional on the observed target feasibility mask and are descriptive. The held-out follow-up compares the resulting length rule to two fixed choices on new data.
- In holdout/policy.csv, positive savings favor the frozen rule. In matched/effects.csv, positive changes mean the deeper shape consumed more. In matched/contrast.csv, raw estimates are natural log contrasts and the pct fields are transformed using 100 times expm1. The sign tests assume independent symmetric signs under the null. Confidence intervals use paired round means. Do not count shared cells or the models themselves as independent draws from a population of GPUs.
- Profiles in both profiles directories contain times relative to first launch in ns, duration in ns, stream, grid, block and correlation ID. kernel_models.csv includes predictions for each case. The two nine-layer shapes are excluded from every fit.
