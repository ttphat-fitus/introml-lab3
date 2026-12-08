# Lab 03 IEEE Conference source draft

Entry point: `main.tex`. This is a source-only draft in academic English. Phát’s methods and Results & Discussion contribution is complete; the whole team paper is not complete. No TeX compiler, Overleaf compile endpoint or PDF-download endpoint has been invoked. Static checks do not establish layout quality, page count, successful compilation or PDF compliance.

## Template provenance

- Official IEEE guidance: https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/
- Class and bibliography style: IEEEtran 1.8b, conference mode, https://ctan.org/pkg/ieeetran (checked 6 December 2026).
- Paper: the IEEEtran default US Letter; no paper-size or margin override. Use the course’s actual paper-size requirement when its Moodle template is available.
- Uses standard LaTeX-distribution dependencies: IEEEtran class/style, fontenc, inputenc, amsmath, amssymb, graphicx, booktabs and url. The standard class and packages are not vendored.
- This adapts the standard IEEE Conference source structure; it does not claim to reproduce an unseen Moodle template. No custom cover page or chapter/report-class layout is used.

## Ownership

Known names are transliterated in the LaTeX author block to keep the standard T1 font setup simple. The original names are preserved here. Unknown affiliations, group number, student IDs and email addresses remain explicitly pending.

| Owner | Source / scope | Status |
|---|---|---|
| Trịnh Tấn Phát (Phat) | `sections/methods.tex`: R09/R14–R17; `sections/results.tex`: his R24 interpretation | Complete draft; teammate review not implied |
| Nguyễn Trung Hiếu (Hieu) | Abstract in `main.tex`, introduction in `sections/introduction.tex`, background/related work in `sections/background.tex`, overall conclusion in `sections/conclusion.tex`, shared R24 integration in `sections/results.tex` | Visible owner placeholders |
| Lê Minh Đức (Duc) | `sections/datasets-execution.tex`: dataset description; `sections/results.tex`: visualization narrative and visually verified error analysis | Complete draft |
| Lại Minh Thông (Thong) | `sections/application-reproduction.tex` Application and Reproduction: R05 reproduction vs. Table 11; `sections/datasets-execution.tex` Experimental Execution: R20 environment, R19 statistics, R21 ablation execution | Complete draft; Hieu still adds 2–3 sentences on `clip-eval fewshot` (R18) via a visible placeholder |
| Trần Đình Khoa (Khoa) | `sections/application-reproduction.tex`: Repository/application implementation, installation and demo | Visible owner placeholder |
| Team | Institution, group number, IDs, email and final integration | Visible front-matter placeholder |

Existing checked tables and figures support Phát’s interpretation without claiming that other members have written their narrative sections. The legacy R23 seed-42 grid is not copied: its full prediction sidecars are unavailable. The source describes its provisional status and distinguishes the 16 verified R20 seed-0 prediction examples.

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
