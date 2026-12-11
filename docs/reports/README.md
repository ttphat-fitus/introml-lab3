# Lab 03 IEEE Conference report source

Entry point: `main.tex`. Academic English; IEEEtran conference mode, default US Letter. The source is not compiled as part of generation or validation. A rendered PDF still needs a separate layout check before submission.

## Report structure

1. Introduction and background: paper, research questions and related work.
2. Proposed method: frozen representations, shared support sampling and validation selection.
3. Experimental setup: datasets, environments, statistics and ablations.
4. CLIP reproduction: model recipe, published reference scores and controlled attribution.
5. Results and discussion: comparisons, limits, paired confusion matrices and 16 verified error images.
6. Demonstration application and conclusion.

Build instructions and repository operations belong here, outside the scientific report. The application demonstrates zero-shot classification/retrieval; it does not deploy the evaluated few-shot heads.

## Template and references

- IEEE author guidance: https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/
- IEEEtran 1.8b: https://ctan.org/pkg/ieeetran (conference mode; standard TeX distribution packages, including `cite`).
- This source adapts IEEE Conference format; conformity to an unseen Moodle template has not been verified.
- CLIP citation: ICML 2021, PMLR 139, pp. 8748–8763: https://proceedings.mlr.press/v139/radford21a.html
- Venue ranking: the historical **CORE2021** entry for ICML is A*: https://portal.core.edu.au/conf-ranks/1121/ (checked 10 December 2026).

## Contributions

- Phát: methods and shared results interpretation.
- Hiếu: abstract, introduction, related work, conclusion and results integration.
- Đức: datasets, visualization and image-error analysis.
- Thông: CLIP reproduction, execution, statistics and ablations.
- Khoa: demonstration application and repository implementation.

The revised IEEE report uses the fully paired **seed-0** CUB run for species changes and error images. It does not use the legacy seed-42 grid as verified evidence. The original 16-example selection is preserved: first stable IDs within six recovered, five regressed and five jointly wrong cases. This is a selected illustration, not a representative sample or an annotation of causal visual factors.

## Validate the supplied source

Run from the repository root in the project environment (`uv sync --locked`, Python 3.11):

```sh
python -m clip_lab.publication
python -m clip_lab.ieee_report
python -m unittest discover -s tests -p test_ieee_report.py -v
```

The supplied `source-manifest.json` records this source package and its frozen evidence inputs. Validation does not need images, a model download or a TeX compiler. It checks derivative tables, included assets, citations/references and source/evidence digests; lexical checks do not replace a TeX parser or visual inspection. Frozen model experiment identities remain in the original run/freeze/prediction artifacts. Creating a new source manifest does not authenticate an earlier package.

## Regenerate derivatives and package

After intentional source edits, review the diff before refreshing the manifest:

```sh
python -m clip_lab.ieee_report --write --zip
python -m clip_lab.ieee_report
```

`--write` refreshes derivative tables, the accuracy curve rebuilt from frozen CSV rows and the current source manifest. It does not train models, change the frozen experiments or regenerate CUB image figures. The ZIP is `outputs/tmp/ieee-report-source.zip`, with `main.tex` at the archive root. It contains the complete source and included assets, without a PDF.

To rebuild the CUB figures, obtain the official `CUB_200_2011.tgz` archive from https://data.caltech.edu/records/65de6-vp158 and verify its MD5 is `97eceeb196236b17998738112f37df78`. Keep the archive/images in ignored local data directories. Extract the images and official filename, class-label and split manifests, then run:

```sh
python -m clip_lab.report_figures --cub-root data/cache/cub200/CUB_200_2011
python -m clip_lab.ieee_report --write --zip
```

The figure builder verifies paired prediction digests, reconstructs confusion matrices and compares them with saved metrics, checks each image's official held-out membership/class, and records individual image hashes in `figure-provenance.json`. It preserves full image framing with letterboxing. Both confusion panels share baseline-selected classes, original row denominators and a fixed 0–100% color scale. The species table is computed from this same paired seed-0 run. The report places the 16 examples as eight two-example rows (`figures/cub200_examples_row1.png`–`row8.png`) so they flow in the two-column layout; these are cropped from the two example figures by `split_example_rows()` (white margins only) and can be refreshed without the CUB images with `python -c "from clip_lab.report_figures import split_example_rows; split_example_rows('docs/reports')"`.

## Compilation and Overleaf handoff

Keep `sections/`, `tables/`, `figures/` and `references.bib` beside `main.tex`. Compilation can use `latexmk -pdf main.tex` or `tectonic main.tex` from this directory. No PDF is generated by the source tools.

The editable project is hosted at [IntroML Lab3 - CLIP](https://www.overleaf.com/project/6b1513682a3f183aa601268b). The ZIP is the portable handoff; README and provenance/source manifests are supporting metadata and are not included in the rendered article. Upload the complete source package when updating the hosted project; local edits are not automatically synchronized.
