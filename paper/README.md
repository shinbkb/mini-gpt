# MiniGPT-Sys IEEE Conference Paper

`ieee_mini_gpt.tex` is the English-language manuscript. It uses the IEEEtran conference layout (US Letter, two columns, 10 pt) with Times-compatible text and math fonts. The tables use `booktabs`. The Dense Transformer architecture diagram and the KV-cache, MoE routing, and NIAH figures are embedded as PDF vector artwork in `figures/` to preserve typography and avoid SVG conversion during compilation. The M3 figure and results use the Dense M2 checkpoint, FP16/Tesla T4, contexts 128/512/768/1536, 256 generated tokens, one warm-up, and seven measured repeats (median); manual attention and SDPA are each compared with cache on/off.

## Compile

Requires TeX Live with `IEEEtran`, `newtxtext`, `newtxmath`, and `graphicx`. All report figures are PDF vector files, so no SVG converter or shell escape is needed. Compile from this directory:

```bash
xelatex -interaction=nonstopmode -halt-on-error ieee_mini_gpt.tex
xelatex -interaction=nonstopmode -halt-on-error ieee_mini_gpt.tex
```

Run XeLaTeX twice to resolve citations and references. The manuscript is drafted for the requested 6–7 pages; verify the final page count in the target TeX environment. Update the author and affiliation before submission if needed.
