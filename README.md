# When Does Microbatching Save Energy?

## Model scale and transfer (v4)

[12-page paper](paper_v4.pdf) · [Complete results](final_results_v4.zip) · [TeX archive](arxiv-source-v4.zip) · [Korean report](experiment_report_v4_ko.md) · [Reproduction](reproduction_v4.md) · [Measurements](data/scale_v4)

Across six decoder shapes, the mean saving from increasing microbatch size from one to eight was 31.02 percentage points larger at length 128 than at 512. On two new models, a frozen rule saved 8.54% against fixed eight but consumed 3.28% more energy than fixed sixteen. In a paired follow-up, two decoders within 0.16% in parameter count differed by 44–48% in kernel count. All experiments used one RTX 3080 Laptop GPU.

The v4 extension comprises 512 scheduled trials, 504 successful windows and eight allocation failures. Five additional partial-block records are preserved separately. No cross-device or convergence claim is made.

## Same-device follow-up

[Paper v3](paper_v3.pdf) · [Source archive](arxiv-source-v3.zip) · [Korean report](experiment_report_ko.md) · [Reproduction](reproduction.md) · [Measurements](data/rtx3080)

On an RTX 3080 Laptop GPU, 832 additional energy measurements succeeded and 50 hit allocation limits. In a 25-cell equal-work replay, refitted energy selection saved 32.03% against the best common fixed setting and 1.11% against the largest feasible microbatch without checkpointing. The latter paired interval includes zero. At 512 tokens and eight sequences per pass, full checkpointing cut peak allocation by 35.73% and increased aggregate energy by 15.01% in the balanced follow-up. Separate CUPTI activity traces cover seven configurations. DRAM and SM counters were inaccessible.

The archive below describes earlier measurements. The new sessions remain separate.

## Historical study

At 128 tokens per sequence, a Transformer update cost 16.44 mJ per target with one sequence per pass and 2.77 mJ with 32. Both runs updated the same 81.1M parameters after 32 sequences. At 1,024 tokens, a pass with 32 sequences ran out of memory even with every block checkpointed.

![Energy per token by microbatch size at three sequence lengths](figures/microbatch.svg)

[Read the four-page paper](paper.pdf) · [LaTeX source](paper.tex) · [Raw measurements](data/raw.csv)

## Which comparison matters?

A lookup table fitted on synthetic IDs chooses the microbatch and recomputation mode for a given length and allocation budget. The validation workload uses packed English and German captions from Multi30K. Each rule processes 4,198,400 targets in a replay of 25 workload cells over five rounds.

| Selection rule | mJ/token | Tokens/s | Peak MiB | Energy saved by lookup |
|---|---:|---:|---:|---:|
| A · One sequence, no recomputation | 8.277 | 9,459 | 1,859 | 62.02% |
| B · Largest feasible, ties by energy | 3.219 | 24,441 | 6,134 | 2.35% |
| C · One setting for all cells | 5.032 | 13,853 | 1,999 | 37.54% |
| P · Minimum estimated energy | 3.143 | 25,026 | 4,784 | — |

The common setting used four sequences per pass and recomputed all ten blocks. Allowing a different fixed setting per budget narrowed the gap to 16.62%. Against B the paired 95% interval for mean round savings was −1.44% to 6.09%. The experiment does not establish an advantage over that adaptive rule.

![Selected microbatch sizes and recomputation modes](figures/choices.svg)

H marks five alternating checkpointed blocks and A marks all ten. The unmarked cells use none. Budgets filter observed peak tensor allocations under a 7 GiB allocator limit on an RTX 3080 Laptop GPU. The 8 GiB column includes all successful profiles. No DRAM traffic counters were recorded.

## Try one decision

Python 3.12 can run the archived policy and audit without third-party packages.

```sh
python -m scripts.policy 512 4096 32
python -m scripts.verify
```

The arguments are length, MiB and effective batch. The returned tuple `(8, 4, 'off')` means eight sequences per pass and four passes per update with no recomputation. Only batch 32 and lengths 128 through 1,024 are supported.

## Check the evidence

The [main sweep](data/summary.csv) contains 760 successful trials and 50 OOM attempts across calibration and validation. [Round-level replay](data/replay.csv) reuses measured rows for identical choices. The [additional experiment](data/confirm.csv) includes two more rules and eight previously unseen length–budget pairs. After a charging pause at trial 241, all 315 trials were completed. Across both five-round runs of the same 25 cells, [pooled savings](data/pooled.csv) were 32.75% against C and 5.93% against B. In the repeat, minimizing time alone used 0.73% less energy than P on these cells. The laptop changed power states during both experiments. See the [measurement notes](data/README.md) and [state diagnostics](data/states.csv).

```sh
python -m scripts.analyze
python -m scripts.analyze --confirm
python -m scripts.sensitivity
python -m scripts.state
python -m scripts.verify
```

## Build the paper

Install `requirements-figures.txt`, run `python -m scripts.figures` and compile `paper.tex` twice with pdfLaTeX. Both PDF and SVG plots are included. The GPU experiment uses a separate [dependency list](requirements.txt).

