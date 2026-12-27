# ANAE: entropy-gap guided re-ranking under a certified relevance budget

Code and aggregated results for the news recommendation study on MIND-small.

## Data

The data set and the sentence encoder are not included.

1. MIND-small (Microsoft Research License Terms, https://msnews.github.io): unpack to `DATA/train` and `DATA/dev`.
2. `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face: save to `DATA/mini`.

## Run

    pip install -r requirements.txt
    bash run_all.sh DATA OUT FIG

The study was run on two CPU cores and 16 GB of memory. Training the nine base models takes most of the time.

## Files

| File | Purpose |
|---|---|
| `prep.py` | parse logs, encode titles and abstracts |
| `base.py` | train NRMS, NAML or LSTUR on frozen embeddings |
| `pack.py` | tuning, certification and test splits with similarity matrices |
| `kernels.py` | ANAE and the baseline re-rankers (Numba) |
| `core.py` | loading, temperature fit, matched-loss search |
| `certify.py` | betting test and fixed-sequence selection |
| `main_exp.py`, `ablate.py` | main comparison and ablation |
| `budget.py` | next-day transfer and repeated-sampling check |
| `labels.py`, `listlen.py`, `loop.py`, `latency.py` | label noise, list length, simulation, timing |
| `example.py` | worked example |
| `analyse.py` | aggregation and significance tests |
| `figs.py`, `fig_arch.py` | figures |
| `*.json` | aggregated results reported in the paper |

## Licence

No licence file is included. Add one before making the repository public.
