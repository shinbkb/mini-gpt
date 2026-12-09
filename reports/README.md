# Reports and run status

`benchmark_kv.json`, `.csv`, and `.svg` are the final M3 KV-cache results. They use the Dense M2 checkpoint, FP16 on Tesla T4, contexts 128/512/768/1536, 256 generated tokens, one warm-up, and seven measured repeats (median). The 2×2 comparison covers manual attention and SDPA, with cache enabled and disabled. The JSON/CSV record per-context RoPE factor, first-token latency, TPOT, throughput, and peak allocated memory.

`benchmark_context.json` records the M5 zero-shot NIAH diagnostic with the query at the end of the context and checks for prompt length and needle presence. Its score describes synthetic-code retrieval in that benchmark, not general language ability.

The M5b supervised fine-tuning reports record curriculum NIAH evaluation. `benchmark_moe.json` is the M4 Dense/MoE comparison, and `benchmark_int8.json` is the M6 weight-only quantization evaluation.
