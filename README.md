# When Does Microbatching Save Energy?
## A Controlled Study of Transformer Training

**[Read the paper (PDF)](paper.pdf)** · [한국어 연구 보고서](experiment_report_ko.md) · [Download results](https://github.com/Lestgotothehanriver/token-energy-lab/raw/refs/heads/main/final_results.zip)

Chiwoo Jeon · Ulsan National Institute of Science and Technology (UNIST)

Across six Transformer configurations, increasing the microbatch from one to eight saved **31.02 percentage points more energy at 128 tokens than at 512**. On two new configurations, a length-based rule saved 8.54% against fixed eight but used 3.28% more energy than fixed sixteen. All measurements used one RTX 3080 Laptop GPU.

[![Open the 12-page paper](figures/paper-preview.png)](paper.pdf)

[LaTeX source](paper.tex) · [Submission archive](arxiv-source.zip) · [Measurements](data/) · [Reproduction guide](reproduction.md)
