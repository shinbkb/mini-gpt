# MiniGPT-Sys IEEE Conference Paper

`ieee_mini_gpt.tex` is the English manuscript using the IEEEtran conference layout. The model architecture, KV-cache throughput chart (with a two-row legend to prevent label collisions), and native INT8 execution and result figures are drawn directly in TikZ. The MoE routing and NIAH figures are PDF vector artwork in `figures/`. The native INT8 source measurements are included at `results/benchmark_int8_native_cuda.json` for provenance.

## Compile in Overleaf

Upload `ieee_mini_gpt_submission.zip`, then set `ieee_mini_gpt.tex` as the Main document and choose XeLaTeX as the compiler. The manuscript also builds locally with Tectonic:

```bash
tectonic -k -r 2 ieee_mini_gpt.tex
```

The paper follows IEEE conference two-column formatting. Most result tables and plots use compact single-column layouts so both columns can carry text and results without leaving large float-only gaps. The architecture overview and Dense/MoE comparison table remain full-width where their labels need the space. The current manuscript builds to six pages. Update the author and affiliation before submission if required by the course or venue.
