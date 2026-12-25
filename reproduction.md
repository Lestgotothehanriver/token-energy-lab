# Reproducing the same-device study

Use the research/rtx3080-v3 branch. The original data/raw.csv and data/confirm.csv are immutable. The new run is under data/rtx3080. The original launcher's 3090 seed is retained solely to reproduce its counterbalanced order. No second GPU was used.

## CPU audit

With Python 3.12, use a disposable copy of the branch for regeneration. Derived CSVs and figures in that copy will be rewritten. No GPU or downloaded text is needed for this audit.

    python -m scripts.verify
    python validate_zip.py data/rtx3080/replication-3080Laptop-20261225-033854.zip "NVIDIA GeForce RTX 3080 Laptop GPU"
    python -m scripts.freeze_v3
    python -m scripts.analyze_v3
    python -m scripts.robust_v3
    python -m scripts.audit_profiles_v3
    python -m scripts.verify_v3
    python -m scripts.figures_v3

The SHA256SUMS.txt manifest refers to the shipped files before regeneration. The figure step used Matplotlib 3.8.4 with NumPy 1.26.4. The original plots are preserved. The frozen and refitted decisions in choices.csv must equal calibration_choices.csv. Run pdfLaTeX twice on paper_v3.tex. The source archive contains only the manuscript and its 14 PDF figures. It was compiled separately with TeX Live 2024 and compared using pdftotext -layout.

## Fresh GPU execution on Windows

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

## Hardware diagnostics

Samples in grid/NNN.json contain seconds relative to the timed start, GPU temperature in degrees C, SM clock in MHz, GPU busy percent and the NVML reason mask. Bit 0x20 denotes software thermal slowdown and 0x04 denotes software power capping. The mask includes both endpoints and interior samples. The distributed CSV excludes the nested samples. OOM attempts retain their identity and setup time only. Allocator peaks are MiB. CUDA event elapsed time spans the stream interval including idle gaps.

Neither ncu nor nsys was located. The installed PyTorch profiler advertised CPU activity only. Seven failed tracing attempts supplied no data. The successful route directly used the bundled Windows CUPTI activity DLL and CUDA 12.1 CUpti_ActivityKernel9 records. Each trace ran in its own process after the energy grid. The raw CSV reports relative nanoseconds, kernel duration, stream, grid and block dimensions and correlation ID. No overlapping kernel intervals were found. Kernel spans include gaps. No profile timing enters the energy totals.

For the optional counter probe set CUPTI_BIN to the directory with nvperf_host.dll and nvperf_target.dll in NVIDIA cuda_cupti-windows-x86_64-12.1.105-archive.zip, add it to the process PATH and run python -m scripts.counter_probe_v3. The NVIDIA archive SHA-256 was 15d09e7226bc1157c57044af8cc6d01b74847954c856942d93a58f9450f43163. The full probe returned CUPTI_ERROR_INSUFFICIENT_PRIVILEGES. The initial probe without NVPerf failed initialization. No security settings were changed.

## Reading the statistics

A positive saving means lower energy for the candidate. Ratios of totals and arithmetic means of paired round percentages differ by weighting. Read values, mean, sd, low, high and sign_p in the paired tables. Student intervals are descriptive and sign probabilities assume independent fair signs. For conditions.csv only the location, spread and raw values are relevant. Policy replay expands each of 25 cells for each rule and round. Shared rows are intentional. Inference uses five round aggregates, never 125 independent samples. The sensitivity analysis enumerates all 3125 ordered calibration resamples using multinomial weights, keeping memory feasibility fixed. No validation data enter fitting. See diagnostics.csv for the per-budget fixed comparator F, held-out length and discordant cells. No new results are pooled into the historical 32.75 percent.
