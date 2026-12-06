# Reports and run status

`benchmark_kv.*` contains the previous M3 run for contexts 128/512/1024. It
does not yet include the required 2048-token KV-cache comparison. After running
the updated M3 notebook, replace these files with the new `benchmark_kv.json`,
`.csv`, and `.svg`; the JSON/CSV record the per-context RoPE scaling factor.

`benchmark_context.json` is the M5 NIAH evaluation; `benchmark_moe.json` is
the M4 Dense/MoE comparison; and `benchmark_int8.json` is the M6 quantization
evaluation. Keep the matching Kaggle notebook versions and checkpoints as
provenance.
