# Lab 03 IEEE Conference report source

Entry point: `main.tex`. The report source is written in academic English. It compiles with `latexmk -pdf main.tex` or `tectonic main.tex`; the static checks below verify tables, citations and references but not layout.

## Template provenance

- Official IEEE guidance: https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/
- Class and bibliography style: IEEEtran 1.8b, conference mode, https://ctan.org/pkg/ieeetran (checked 6 December 2026).
- Paper: the IEEEtran default US Letter; no paper-size or margin override. Use the course’s actual paper-size requirement when its Moodle template is available.
- Uses standard LaTeX-distribution dependencies: IEEEtran class/style, fontenc, inputenc, amsmath, amssymb, graphicx, booktabs and url. The standard class and packages are not vendored.
- This adapts the standard IEEE Conference source structure; it does not claim to reproduce an unseen Moodle template. No custom cover page or chapter/report-class layout is used.

## Ownership

Known names are transliterated in the LaTeX author block to keep the standard T1 font setup simple. The original names are preserved here.

| Owner | Source / scope | Status |
|---|---|---|
| Trịnh Tấn Phát (Phat) | Few-shot methods in `sections/methods.tex`, results interpretation in `sections/results.tex` | Final |
| Nguyễn Trung Hiếu (Hieu) | Abstract in `main.tex`, introduction in `sections/introduction.tex`, background/related work in `sections/background.tex`, overall conclusion in `sections/conclusion.tex`, shared results integration in `sections/results.tex` | Final |
| Lê Minh Đức (Duc) | `sections/datasets-execution.tex`: dataset description; `sections/results.tex`: visualization narrative and visually verified error analysis | Final |
| Lại Minh Thông (Thong) | Zero-shot reproduction against Table 11 in `sections/application-reproduction.tex`, experiment environment, execution, statistics and ablations in `sections/datasets-execution.tex` | Final |
| Trần Đình Khoa (Khoa) | `sections/application-reproduction.tex`: Repository/application implementation, installation and demo | Final |
| Front matter | Author block in `main.tex` (names, student IDs, affiliation) | Final |

The checked tables and figures support Phát’s results interpretation. The legacy seed-42 grid is omitted because its full prediction sidecars are unavailable. The source documents that limitation and presents 16 verified seed-0 prediction examples.

## Static source checks and source ZIP

From the repository root in the project Python environment:

```sh
python -m clip_lab.publication
python -m clip_lab.results_report --check reports/final-report.md
python -m clip_lab.ieee_report --write --zip
python -m clip_lab.ieee_report
python -m unittest discover -s tests -p test_ieee_report.py -v
```

`--write` refreshes only the derivative tables, copied curve and source manifest after checking the evidence. Inspect intended source changes before regenerating the manifest. The ZIP is `outputs/tmp/ieee-report-source.zip`, with `main.tex` at ZIP root. It contains source and referenced assets, not a PDF. `source-manifest.json` identifies source-file hashes and frozen evidence inputs; it excludes itself from its own hash map. Lexical brace/environment checks are intentionally limited and are not a TeX parser or a substitute for compilation.

All LaTeX input and asset paths are relative to this directory. Keep the section, table and figure subdirectories when uploading to Overleaf. The ZIP is a portable handoff for manual Overleaf upload. The user manages remote creation/upload; MCP olcli is used only for read-only source inspection. README.md and source-manifest.json are local handoff metadata, not required remote report inputs.

## Overleaf storage

The user uploaded the source manually to [IntroML Lab3 - CLIP](https://www.overleaf.com/project/6b1513682a3f183aa601268b).
