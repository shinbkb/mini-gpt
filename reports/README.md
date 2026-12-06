# Reports and run status

`benchmark_kv.*` contains the M3 KV-cache measurements. Confirm it includes
context 2048 before using it as the final required cache comparison; the JSON
and CSV record per-context RoPE scaling factors.

`benchmark_context.json` is the corrected M5 zero-shot NIAH diagnostic. It puts
the query after the context, checks exact prompt length and needle presence,
and preserves the checkpoint RoPE factor for shorter contexts. Its 0/240 score
means this model did not retrieve the synthetic codes in that benchmark; it is
not a general language benchmark.

The M5b supervised fine-tuning run is recorded separately as
`benchmark_niah_ft.json`, with matching `benchmark_niah_ft.csv` and
`benchmark_niah_ft.svg`. It compares M5 before and after fine-tuning using the
same held-out `KEY*` benchmark set. Keep both checkpoints and the Kaggle notebook
version as provenance. Do not replace the original M5 report with the tuned
result.

`benchmark_moe.json` is the M4 Dense/MoE comparison, and
`benchmark_int8.json` is the M6 quantization evaluation.
