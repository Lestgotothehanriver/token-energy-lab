# Reproducing the study

Use Python 3.12 without -O. Keep the original measurement files intact. The v3 and v4 suffixes in script names identify different experiments in the same paper. Verify SHA256SUMS.txt before regenerating tables.

## Base model and policy experiments

### CPU audit

With Python 3.12, use a disposable copy of the branch for regeneration. Derived CSVs and figures in that copy will be rewritten. No GPU or downloaded text is needed for this audit.

    python -m scripts.verify
    python validate_zip.py data/rtx3080/replication-3080Laptop-20261225-033854.zip "NVIDIA GeForce RTX 3080 Laptop GPU"
    python -m scripts.freeze_v3
    python -m scripts.analyze_v3
    python -m scripts.robust_v3
    python -m scripts.audit_profiles_v3
    python -m scripts.verify_v3
    python -m scripts.figures_v3

The SHA256SUMS.txt manifest refers to the shipped files before regeneration. The figure step used Matplotlib 3.8.4 with NumPy 1.26.4. The original plots are preserved. The frozen and refitted decisions in choices.csv must equal calibration_choices.csv. 

### Fresh GPU execution on Windows

Use a clean working directory with scripts, model, requirements.txt, resume_grid.py, validate_zip.py and the historical data/raw.csv. Do not copy data/rtx3080 into a fresh run. Existing numbered JSON files tell the grid to resume. Never mix devices or sessions from different studies. Use Python 3.12.4 x64, a single RTX 3080 Laptop GPU on AC power and the project requirements. The measured driver was 555.97, CUDA runtime 12.1, PyTorch 2.5.1+cu121 and nominal VRAM 8 GiB. The driver advertised CUDA 12.5. The loader accepts cached .local/train.en.gz and train.de.gz only if their SHA-256 values match scripts/corpus.py. Otherwise it downloads the public Multi30K training data.

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    python -m scripts.replicate_laptop --smoke
    python -m scripts.replicate_laptop

Check the actual replication ZIP name using validate_zip.py as above, then copy the single corresponding unpacked directory to data/rtx3080/focus. For a partial focus run pass --resume followed by its directory. Preserve any interrupted file before resuming. Only completed trials count. Monitor AC and charge throughout. Run the following commands sequentially.

    python resume_grid.py
    python -m scripts.freeze_v3
    python -m scripts.cadence_v3
    python -m scripts.profile_v3

The supervisor waits for AC and at least 75 percent before starting and after a low-battery stop. Initial startup also works directly via python -m scripts.grid_v3. After a pause, completed JSON snapshots are reused and a 60 s warm-up precedes new measurements. The recorded pauses followed attempts 222, 439 and 656. A Windows low-battery flag can trigger before the numeric 25 percent guard. The balanced experiment used one uninterrupted measurement session. The grid has two fresh warm batches and fresh timed batches. The balanced protocol reused its one warm batch twice. Both reset the weights and optimizer for each attempt. Grid trials do not reuse the original shorter-window observations.

### Hardware diagnostics

Samples in grid/NNN.json contain seconds relative to the timed start, GPU temperature in degrees C, SM clock in MHz, GPU busy percent and the NVML reason mask. Bit 0x20 denotes software thermal slowdown and 0x04 denotes software power capping. The mask includes both endpoints and interior samples. The distributed CSV excludes the nested samples. OOM attempts retain their identity and setup time only. Allocator peaks are MiB. CUDA event elapsed time spans the stream interval including idle gaps.

Neither ncu nor nsys was located. The installed PyTorch profiler advertised CPU activity only. Seven failed tracing attempts supplied no data. The successful route directly used the bundled Windows CUPTI activity DLL and CUDA 12.1 CUpti_ActivityKernel9 records. Each trace ran in its own process after the energy grid. The raw CSV reports relative nanoseconds, kernel duration, stream, grid and block dimensions and correlation ID. No overlapping kernel intervals were found. Kernel spans include gaps. No profile timing enters the energy totals.

For the optional counter probe set CUPTI_BIN to the directory with nvperf_host.dll and nvperf_target.dll in NVIDIA cuda_cupti-windows-x86_64-12.1.105-archive.zip, add it to the process PATH and run python -m scripts.counter_probe_v3. The NVIDIA archive SHA-256 was 15d09e7226bc1157c57044af8cc6d01b74847954c856942d93a58f9450f43163. The full probe returned CUPTI_ERROR_INSUFFICIENT_PRIVILEGES. The initial probe without NVPerf failed initialization. No security settings were changed.

### Reading the statistics

A positive saving means lower energy for the candidate. Ratios of totals and arithmetic means of paired round percentages differ by weighting. Read values, mean, sd, low, high and sign_p in the paired tables. Student intervals are descriptive and sign probabilities assume independent fair signs. For conditions.csv only the location, spread and raw values are relevant. Policy replay expands each of 25 cells for each rule and round. Shared rows are intentional. Inference uses five round aggregates, never 125 independent samples. The sensitivity analysis enumerates all 3125 ordered calibration resamples using multinomial weights, keeping memory feasibility fixed. No validation data enter fitting. See diagnostics.csv for the per-budget fixed comparator F, held-out length and discordant cells. No new results are pooled into the historical 32.75 percent.


## Model scale and transfer

### CPU-only audit

Run the following from the repository root in a disposable checkout. Analysis modules regenerate derived tables. The numbered JSON records are the source of truth and are never rewritten by the analysis.

    python -m scripts.analysis_v4
    python -m scripts.sensitivity_v4
    python -m scripts.test_rule_v4
    python -m scripts.check_matched_v4
    python -m scripts.trace_v4
    python -m scripts.verify_v4
    python -m scripts.figures_v4

The first six commands need only the standard library. The last uses matplotlib 3.8.4 and numpy 1.26.4. Compile paper.tex twice with pdfLaTeX. The arxiv-source.zip file contains the manuscript and the 19 figures it uses. Check the internal SHA-256 manifest before regenerating files. The PDF build was tested separately with TeX Live 2024.

### Fresh measurements

Use a separate directory containing model, scripts, requirements.txt and the three v4 design files. Do not bring any existing data/scale_v4 into a fresh measurement run. Use the Python environment instructions above. Run from Windows with a single RTX 3080 Laptop GPU, a compatible NVIDIA driver, PyTorch 2.5.1+cu121 and Multi30K inputs verified by scripts/corpus.py. The initial experiment began on battery. For new replications prefer stable external power throughout. Monitor battery and temperature, avoid concurrent GPU work and allow long charging breaks. Run each step to completion before starting the next.

    python -m scripts.scale_v4
    python -m scripts.analysis_v4
    python -m scripts.profile_v4
    python -m scripts.scale_v4 --holdout
    python -m scripts.profile_v4 --extra
    python -m scripts.matched_v4

Energy and trace runs must be separate. CUPTI uses the Windows CUDA 12.1 DLL and activity record format. Each trace has one update following one warm-up. Activity durations are never used as unprofiled training times. No hardware performance-counter permissions were changed.

The energy workers check charge at trial boundaries and release the GPU on low charge. The supervisor waits for AC and 75 percent after a low-charge stop. Reissue the same command to resume a partial run. Only complete blocks have numbered JSON files. A block with an interrupted trial sequence is archived separately, then repeated. Completed files are reused. In the matched panel the second and third items in the block key identify the last treatment. Use the per-row dimensions for all analyses. All measurements use the training step in scripts/run.py and the variable-width model in model/scaled.py.

### Record map and units

- protocol_v4.md defines the crossed experiment and planned contrasts. holdout_v4.md freezes the two-model decision test after the crossed results. matched_v4.md defines the trace-motivated exploratory comparison. These are local plans, not external registrations. SHA-256 hashes in device.json use LF line endings.
- Numbered JSON files contain counter readings in mJ and telemetry samples in the order seconds from start, temperature in Celsius, SM clock MHz, GPU busy percent and NVML reason mask. Trials CSVs omit the nested samples. Power is GPU watts. Allocator peaks are in MiB. The 7 GiB limit is a PyTorch allocation ceiling. The threshold flag masks are 32 for software thermal slowdown and 4 for software power cap.
- In the six-model panel config 0, 1, 2 and 3 are respectively m=1 off, m=8 off, m=16 off, m=8 all. Read effects.csv for comparisons, contrasts.csv and sensitivity.csv for round-level inference. In support.csv, blocked means a feasible target choice was removed by incomplete donor support.
- Policy replay holds out an architecture and round jointly. Eight validation rounds use overlapping training folds. Results are conditional on the observed target feasibility mask and are descriptive. The held-out follow-up compares the resulting length rule to two fixed choices on new data.
- In holdout/policy.csv, positive savings favor the frozen rule. In matched/effects.csv, positive changes mean the deeper shape consumed more. In matched/contrast.csv, raw estimates are natural log contrasts and the pct fields are transformed using 100 times expm1. The sign tests assume independent symmetric signs under the null. Confidence intervals use paired round means. Do not count shared cells or the models themselves as independent draws from a population of GPUs.
- Profiles in both profiles directories contain times relative to first launch in ns, duration in ns, stream, grid, block and correlation ID. kernel_models.csv includes predictions for each case. The two nine-layer shapes are excluded from every fit.
