# MiniGPT-Sys IEEE Conference Paper

`ieee_mini_gpt.tex` is the English-language manuscript. It uses the IEEEtran conference layout (US Letter, two columns, 10 pt) with Times-compatible text and math fonts. The tables use `booktabs`. The KV-cache, MoE routing, and NIAH charts are included from `figures/`, copied from the project's benchmark SVG artifacts.

## Compile

Requires TeX Live with `IEEEtran`, `newtxtext`, `newtxmath`, `svg`, `graphicx`, and Inkscape available for SVG conversion. Compile from this directory with shell escape enabled:

```bash
xelatex -shell-escape -interaction=nonstopmode -halt-on-error ieee_mini_gpt.tex
xelatex -shell-escape -interaction=nonstopmode -halt-on-error ieee_mini_gpt.tex
```

Run XeLaTeX twice to resolve citations and references. The manuscript is drafted for the requested 6–7 pages; verify the final page count in the target TeX environment. Update the author and affiliation before submission if needed.
