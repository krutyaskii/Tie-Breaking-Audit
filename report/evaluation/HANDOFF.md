# Evaluation contribution handoff

Scope: Evaluation Protocol, Results, Reproducibility and discussion material.
This is an insertable contribution, not the full six-page report or a slide
deck. The [final team PDF](../final_report.pdf) and
[provenance](../FINAL_REPORT.md) are separate artifacts; validated source,
tables and figures remain available here.

## Report integration

Copy this directory and include `evaluation_results.tex`. It has no
`documentclass`, preamble or bibliography command. Required packages are
`amsmath`, `amssymb`, `booktabs`, `graphicx` and `natbib`. Merge the entries from
`references.bib` into the shared bibliography, avoiding duplicate keys.

If compiling the main report from the repository root:

```tex
\newcommand{\evaluationRoot}{report/evaluation}
\input{report/evaluation/evaluation_results.tex}
```

If the main `.tex` file is compiled from `report/`, use `evaluation` as the root
instead. Labels are prefixed `evaluation-` to reduce collisions. The fragment loads
generated `numbers.tex` and the two main tables. The full-width `table*`
environments can be adapted to the final layout without editing values.

Main assets:

- `preview.pdf`: requested two-column integration preview, two pages.
- `preview_neurips.pdf`: single-column formatting reference, two pages of
  contribution text plus a references-only third page. The standard
  NeurIPS style is not a two-column conference format.
- `tables/main_results.tex` and `tables/tie_seed_summary.tex`.
- `figures/target_ties.pdf`: used in the main fragment.
- `figures/gap_comparison.pdf`: optional discussion/supplement figure; its
  caption must distinguish paper RANDOM (five-run mean) from analytic RANDOM.
- `figures/gap_comparison.tex`: ready-to-use caption for that optional figure.
Authorship is recorded in the final team report.

`tables/head_tail_results.tex` is optional detailed material. Full-precision
head/tail and seed CSVs are separate to keep the main contribution short.
Check final float placement and page count after combining all authors' text.
