# pandas-coder-1.5b

[![pandas-coder-1.5b demo](media/demo.gif)](media/demo.mp4)

[Watch the 24-second demo](media/demo.mp4)

Fine-tune a small code model to translate natural language into **pandas** code, and
score it by **execution accuracy** — run the predicted code against a DataFrame and
compare its result to the gold result, rather than matching strings.

- **Model (QLoRA adapter):** [veermshah/pandas-coder-1.5b](https://huggingface.co/veermshah/pandas-coder-1.5b)
- **Base:** [Qwen/Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) (Apache-2.0)
- **Data:** [Rahima411/text-to-pandas](https://huggingface.co/datasets/Rahima411/text-to-pandas) (CC-BY-SA-4.0)

## Results

Execution accuracy on a held-out slice of the dataset (greedy decoding, result
comparison on synthesized DataFrames):

| Model | Execution accuracy |
|---|---|
| Qwen2.5-Coder-1.5B-Instruct (base) | 32.7% (49/150) |
| **pandas-coder-1.5b (fine-tuned)** | **86.0% (129/150)** |

Same 150-item scored set — a **+53.3 point** gain (**+163% relative**). Trained on a
single RTX 5070 Ti (16 GB) in ~34 min; train loss 0.017, token accuracy 99.7%. Harness
gold-as-prediction sanity = 100%.

## Why execution accuracy — and how the harness works

The source dataset is a SQL→pandas translation, and a large fraction of its "gold"
rows don't even run. A string-match metric would be measured against broken targets.
Instead, `eval_bench.py`:

1. **Parses the schema** in each item (`Table Name: t (col (type), ...)`), handling
   nested parentheses, and lowercases columns to match how the queries reference them.
2. **Synthesizes a DataFrame** per table. Column dtypes are inferred from how the gold
   query uses each column (numeric comparison/aggregation ⇒ numeric), and string/number
   **literals from the gold query are injected** so `WHERE`-style filters actually match
   rows instead of returning empty frames.
3. **Executes gold and prediction** in the *same* locked-down namespace (restricted
   builtins + an unsafe-token blocklist; no imports, file or OS access) and compares the
   canonicalized `result`.
4. **Scores only runnable, non-empty gold** — which excludes the dataset's broken rows
   and avoids trivial empty-equals-empty matches.

A gold-as-prediction sanity run scores 100%, confirming the scorer is sound.

The same executability filter is applied to the **training** data (`filter.py`): only
~36% of rows parse and run, and training on that clean subset removes a lot of label noise.

## Reproduce

```bash
conda create -n ml python=3.12 && conda activate ml
pip install -r requirements.txt   # PyTorch cu128 wheels — needed for Blackwell GPUs

python prep.py        # download dataset -> train.json / test.json
python filter.py      # -> train_clean.json (executable rows only)
python eval_bench.py --sanity   # harness self-test (expect 100%)
python train.py       # QLoRA, 2 epochs -> out/adapter
python eval_bench.py --base     # baseline
python eval_bench.py            # fine-tuned
```

`SMOKE=1 python train.py` runs a tiny smoke pass.

## Files

| File | Purpose |
|---|---|
| `prep.py` | Download dataset, save splits locally |
| `filter.py` | Keep only executable gold rows → `train_clean.json` |
| `train.py` | QLoRA fine-tuning (4-bit NF4, completion-only loss) |
| `eval_bench.py` | Execution-accuracy harness (schema synth + sandboxed exec) |
| `requirements.txt` | Pinned environment |

## License

Code: MIT. Released model weights: CC-BY-SA-4.0 (inherited from the training dataset).
See the [model card](https://huggingface.co/veermshah/pandas-coder-1.5b).
