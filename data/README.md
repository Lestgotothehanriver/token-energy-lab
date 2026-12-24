# Measurement notes

Run commands from the repository root with Python 3.12. The archived results are immutable inputs to analysis. Use a fresh copy without CSV files for a new GPU experiment. Existing keys in raw.csv and confirm.csv are skipped when resuming. Keep only rows from the same machine and software environment together.

## Inputs

- [raw.csv](raw.csv) contains 360 synthetic calibration attempts and 450 validation attempts on [Multi30K](https://github.com/multi30k/dataset/tree/master/data/task1/raw). Rows are in execution order. The first session ended after row 558 (excluding the header). The large gap in start_s is a pause, excluded from runtime.
- [confirm.csv](confirm.csv) contains a separate repeat of the union of choices across six policies. The extra lengths 192 and 768 use four new budgets. These are new shapes on the same corpus. The run is a hardware replicate, not an independent language test.
- [gradients.csv](gradients.csv) compares all successful main validation configurations on the first warm-up batch of repeat zero to accumulation with one sequence and no recomputation. No optimizer state is carried over.

Synthetic IDs are uniform over 12,288 entries. For real text, concatenate lowercased English and German captions separated by language markers, split on whitespace and keep 12,287 types plus unknown. The vocabulary is built once on train. Each repeat starts at word offset 135,000 times the zero-based repeat index. Lengths share text. Every sequence contributes L next-token targets. No padding is counted. The loader verifies both gzip digests. No corpus text or weights are redistributed.

## Fields and units

The key is (phase, rep, length, micro, mode). Modes off, half and all recompute zero, five alternating or ten transformer blocks. elapsed includes setup, one unmeasured warm update, timed steps and checks. start_s is Unix time. For OOM, measurements are blank and elapsed covers the failed attempt and cleanup.

joules is the NVML cumulative energy delta in J, watts is joules divided by elapsed time **inside** the timed window. ms_step is wall time per synchronized AdamW update and cuda_ms_step uses CUDA events. tps counts supervised targets per wall second. alloc and reserved are allocator peaks in MiB after warm-up. Neither measures DRAM traffic. temp (degrees C), mhz (SM clock), util (GPU busy percent) and throttle (NVML reason bitmask) are boundary samples, with 0 denoting start and 1 end. loss0 is the warm-up cross entropy and loss1 uses the last timed batch. These batches differ. grad is the final pre-update gradient norm read after the step.

## Derived files

summary.csv gives sample statistics per configuration and metric. replay.csv maps each budget and policy to the underlying validation trials. Reuse is deliberate. comparisons.csv reports aggregate energy savings and signed time and peak changes of P relative to each row. mean, median, sd, low and high summarize five paired round savings (two-sided Student interval, four degrees of freedom). cells.csv holds the individual workload effects. Prefixes confirm_ and transfer_ identify the two subsets of confirm.csv. sensitivity.csv uses all calibration rounds or only the final three for energy ranking, retaining all five for feasibility.

Budgets are filters on peak allocated memory under a 7 GiB PyTorch allocator ceiling. The nominal 8 GiB column means all tested feasible points. It cannot establish feasibility above that ceiling. The interpolation guard uses the upper length's allocation. A physically enforced cap on reserved memory can reject configurations that pass this filter.

## Fresh run

```sh
python -m pip install -r requirements.txt
python -m scripts.corpus
python -m scripts.run
python -m scripts.check
python -m scripts.run --confirm
python -m scripts.analyze
python -m scripts.analyze --confirm
python -m scripts.sensitivity
```

Use a dedicated NVIDIA GPU with BF16 and a working NVML energy counter. Use device 0 with no visibility remapping. Keep the power source fixed and monitor battery drain. Timing includes host dispatch and synchronization. The model starts from seed 42 each time. Kernel nondeterminism and dynamic clock changes can affect nearby rankings.

## Additional run and power state

The additional run paused after 241 attempts when the battery guard tripped. The last 74 trials completed after charging. Both replays use all five rounds. pooled.csv combines the main and repeat panels at the same 25 cells and excludes the eight transfer cells. All rows are retained for the descriptive state comparison. D maximizes m with recomputation disabled. T minimizes calibrated update time. Run python -m scripts.state to compare per-shape means for trials with bit 32 set at both endpoints versus clear at both. A bitmask describes a driver signal and does not identify its physical cause.

Measurements used Python 3.12.4, torch 2.5.1+cu121, nvidia-ml-py 13.620.70, NumPy 1.26.4 and SymPy 1.14.0 through the first 241 additional trials, then 1.13.1 for the remaining 74. The dependency list pins the PyTorch-declared SymPy 1.13.1 to avoid a resolver conflict. The training code uses eager execution.

