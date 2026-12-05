# Reports and run status

The checked-in `benchmark_kv.*` and `benchmark_context.json` are historical
results from the earlier ~54.3M, block-size-512 configuration. They are retained
for provenance and must not be cited as measurements for the new ~70.0M,
context-1024 model.

New Kaggle runs should save their outputs under the notebook output and then be
downloaded into this directory with a config/commit/GPU record. Expected new
reports are `benchmark_kv.json`, `benchmark_moe.json`, `benchmark_context.json`,
and `benchmark_int8.json`; preserve old results under versioned filenames before
replacing any report.
