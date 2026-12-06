# Reports and run status

`benchmark_kv.*` contains the M3 KV-cache measurements. Confirm it includes
context 2048 before using it as the final required cache comparison; the JSON
and CSV record per-context RoPE scaling factors.

The existing `benchmark_context.json` is a **legacy invalid M5 NIAH run**: the
query was placed inside the filler instead of after the context, and a shorter
context used a RoPE factor that did not match the checkpoint. Do not cite its
0/20 result. Rerun the corrected M5 notebook and replace this report; it now
places the query at the end, verifies exact prompt length and needle presence,
and preserves the trained RoPE factor. Keep the matching Kaggle notebook
version and checkpoint as provenance.

`benchmark_moe.json` is the M4 Dense/MoE comparison, and
`benchmark_int8.json` is the M6 quantization evaluation.
