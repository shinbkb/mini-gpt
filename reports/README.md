# Reports and run status

`benchmark_kv.*` contains the M3 KV-cache measurements. Confirm it includes
context 2048 before using it as the final required cache comparison; the JSON
and CSV record per-context RoPE scaling factors.

`benchmark_context.json` is the corrected M5 zero-shot NIAH diagnostic. It puts
the query after the context, checks exact prompt length and needle presence,
and preserves the checkpoint RoPE factor for shorter contexts. Its 0/240 score
means this model did not retrieve the synthetic codes in that benchmark; it is
not a general language benchmark.

The first M5b supervised fine-tuning run is recorded as `benchmark_niah_ft.*`.
It stayed at 0/240 exact match. The follow-up notebook uses the same visible key
format across splits and records free-generation validation exact match; save
its separate `benchmark_niah_sft_v2_*` reports and checkpoints for comparison.
Keep the original M5 report and first M5b output as provenance.

`benchmark_moe.json` is the M4 Dense/MoE comparison, and
`benchmark_int8.json` is the M6 quantization evaluation.
