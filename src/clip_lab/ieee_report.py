"""Export and statically check the IEEE report source. Never invokes a compiler."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

from .publication import checked_inputs, pet_diagnostic
from .results_report import group_scores, read_csv, SUMMARY

DATASETS = {"cifar10": "CIFAR-10", "oxford_iiit_pet": "Oxford-IIIT Pet", "cub200": "CUB-200-2011"}
ARMS = {"linear_probe": "Linear probe", "text_init_sgd": "Text-init",
        "random_init_sgd": "Random-init", "logit_mix": "Logit mix"}
FIGURE = "outputs/figures/fewshot_accuracy_curves.png"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table(caption, label, columns, header, rows):
    return "\n".join([r"\begin{table*}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{4pt}",
                      r"\caption{" + caption + "}", r"\label{" + label + "}",
                      r"\begin{tabular}{" + columns + "}", r"\toprule", " & ".join(header) + " " + chr(92)*2,
                      r"\midrule", *[" & ".join(map(str, row)) + " " + chr(92)*2 for row in rows],
                      r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])


def generated_tables(root):
    import numpy as np
    rows, freezes, _ = checked_inputs(root)
    metrics = freezes["cifar10"]["protocol"]["primary_metrics"]
    scores = group_scores(rows, metrics)
    primary = []
    for dataset, name in DATASETS.items():
        zero = next(iter(scores[dataset, "zero_shot", "0"].values()))
        content = []
        for arm, label in ARMS.items():
            values = [list(scores[dataset, arm, str(k)].values()) for k in (1, 2, 4, 8, 16)]
            content.append([label, *[f"{100*np.mean(v):.2f} $\\pm$ {100*np.std(v, ddof=1):.2f}" for v in values]])
        metric = "MPCA" if dataset == "oxford_iiit_pet" else "top-1 accuracy"
        primary.append(table(f"{name}: {metric} (\\%). Mean $\\pm$ sample SD over support seeds 0--4. "
                             f"Zero-shot is one fixed reference: {100*zero:.2f}\\%.", "tab:" + dataset, "lrrrrr",
                             ["Arm", "$k=1$", "$k=2$", "$k=4$", "$k=8$", "$k=16$"], content))
    contrast_rows = []
    for row in read_csv(root, SUMMARY):
        if row["k"] not in {"1", "16"}: continue
        pair = (row["reference"], row["other"])
        if pair not in {("random_init_sgd", "text_init_sgd"), ("linear_probe", "logit_mix"), ("zero_shot", "logit_mix")}: continue
        label = {("random_init_sgd", "text_init_sgd"): "Text-init $-$ random-init",
                 ("linear_probe", "logit_mix"): "Logit mix $-$ linear probe", ("zero_shot", "logit_mix"): "Logit mix $-$ zero-shot"}[pair]
        contrast_rows.append([DATASETS[row["dataset"]], row["k"], label, f"{100*float(row['mean_delta']):+.2f}",
                              f"[{100*float(row['delta_seed_ci_low']):+.2f}, {100*float(row['delta_seed_ci_high']):+.2f}]",
                              row["seeds_significant_other_better"] + "/5"])
    contrast = table("Selected contrasts in percentage points; Oxford-IIIT Pet uses MPCA and others top-1. Intervals are paired seed 95\\% Student-$t$ intervals. The final column counts Holm-significant seeds in favor using per-image top-1 McNemar; it is not an MPCA-specific test.",
                     "tab:contrasts", "lllrll", ["Dataset", "$k$", "Contrast", "$\\Delta$ (pp)", "Seed CI (pp)", "Seeds"], contrast_rows)
    pet_rows = [[r["k"], r["learning_rate"], r["lambda"], r["steps"],
                 f"{100*r['text_init_sgd']:.2f}", f"{100*r['random_init_sgd']:.2f}",
                 f"{100*r['pooled_validation_mpca']:.2f}"] for r in pet_diagnostic(root)]
    pet = table("Oxford-IIIT Pet frozen initialization settings and validation MPCA (\\%), averaged over five seeds. The pooled score gives equal weight to both arms; these are validation scores, not test scores.",
                "tab:pet-selection", "rrrrrrr", ["$k$", "lr", "$\\lambda$", "Updates", "Text-init", "Random-init", "Pooled"], pet_rows)
    from .report_figures import species_table
    pet = pet.replace("{table*}", "{table}")
    return {"tables/cub-species.tex": species_table(root), "tables/main-results.tex": "\n".join(primary), "tables/contrasts.tex": contrast, "tables/pet-selection.tex": pet}


def source_files(directory):
    return sorted(p for p in directory.rglob("*") if p.is_file() and p.name not in {"source-manifest.json", ".DS_Store"})


def validate_sources(directory, root):
    directory, root = Path(directory), Path(root)
    main = (directory / "main.tex").read_text()
    if r"\documentclass[conference]{IEEEtran}" not in main or r"\bibliographystyle{IEEEtran}" not in main:
        raise ValueError("Expected IEEE Conference class and bibliography style")
    texts = {p: re.sub(r"(?<!\\)%.*", "", p.read_text()) for p in directory.rglob("*.tex")}
    combined = "\n".join(texts.values())
    for command, value in re.findall(r"\\(input|include|includegraphics|bibliography)(?:\[[^]]*\])?\{([^}]+)\}", combined):
        path = Path(value)
        if path.is_absolute() or ".." in path.parts or not (directory / path).resolve().is_relative_to(directory.resolve()):
            raise ValueError(f"Non-portable asset: {value}")
        suffix = ".tex" if command in {"input", "include"} else ".bib" if command == "bibliography" else ""
        if not (directory / (value if path.suffix else value + suffix)).is_file():
            raise ValueError(f"Missing asset: {value}")
    labels = re.findall(r"\\label\{([^}]+)\}", combined)
    if len(labels) != len(set(labels)): raise ValueError("Duplicate reference label")
    for key in re.findall(r"\\(?:eqref|ref|autoref)\{([^}]+)\}", combined):
        if key not in labels: raise ValueError(f"Unknown reference: {key}")
    bibliography = (directory / "references.bib").read_text()
    keys = re.findall(r"@\w+\{([^,]+),", bibliography)
    if len(keys) != len(set(keys)): raise ValueError("Duplicate bibliography key")
    for citation in re.findall(r"\\cite(?:\[[^]]*\])?\{([^}]+)\}", combined):
        for key in citation.split(","):
            if key.strip() not in keys: raise ValueError(f"Unknown citation: {key}")
    for owner in ("Phat", "Thong", "Duc", "Hieu", "Khoa"):
        if rf"\ownerplaceholder{{{owner}}}" in combined:
            raise ValueError(f"{owner} contribution still has a placeholder")
    for path, text in texts.items():
        stack = []
        environment_text = re.sub(r"(?m)^[^\S\n]*\\(?:newcommand|renewcommand|providecommand)(?![A-Za-z]).*$", "", text)
        for edge, name in re.findall(r"\\(begin|end)\{([^}]+)\}", environment_text):
            if edge == "begin": stack.append(name)
            elif not stack or stack.pop() != name: raise ValueError(f"Unbalanced environment: {path.name}")
        if stack: raise ValueError(f"Unclosed environment: {path.name}")
        depth = 0
        for brace in re.findall(r"(?<!\\)[{}]", text):
            depth += 1 if brace == "{" else -1
            if depth < 0: raise ValueError(f"Unbalanced braces: {path.name}")
        if depth: raise ValueError(f"Unbalanced braces: {path.name}")
    for token in ("eq:objective", "eq:mix", "200", "pooled", "McNemar", "74.92", "58.41"):
        if token not in combined: raise ValueError(f"Missing method/evidence definition: {token}")
    for name, expected in generated_tables(root).items():
        if (directory / name).read_text() != expected: raise ValueError(f"Stale numeric table: {name}")
    if any(p.suffix.lower() in {".pdf", ".aux", ".log", ".bbl", ".out"} for p in source_files(directory)):
        raise ValueError("Compiled artifacts are not allowed in the source draft")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Refresh derivative tables, figure and source manifest")
    parser.add_argument("--zip", action="store_true", help="Package sources into outputs/tmp/ without compiling")
    args = parser.parse_args()
    root = Path.cwd()
    directory = root / "docs/reports"
    if args.write:
        for name, text in generated_tables(root).items(): (directory / name).write_text(text)
        from .report_figures import accuracy_curve
        accuracy_curve(root, directory / "figures/fewshot_accuracy_curves.png")
    validate_sources(directory, root)
    paths = [root / "configs/fewshot/protocol-v1.yaml", root / "reports/final-report.md", root / SUMMARY, root / FIGURE]
    paths += sorted((root / "outputs/metrics/fewshot").glob("*/selection/freeze.json"))
    paths += [root / "outputs/metrics/fewshot/fewshot-test.csv", root / "outputs/metrics/fewshot/oxford_iiit_pet/selection/selection.json",
              root / "outputs/metrics/ablation/ablation-summary.csv", root / "outputs/metrics/publication/cub200-examples.json",
              root / "outputs/metrics/fewshot/cub200/test/linear_probe_k16_s0.json",
              root / "outputs/metrics/fewshot/cub200/test/logit_mix_k16_s0.json"]
    paths += sorted((root / "outputs/metrics/fewshot/cub200/test").glob("*_k16_s0.predictions.jsonl"))
    manifest = {"schema_version": 1, "validation": "static source only; no compilation or rendering",
                "template": {"class": "IEEEtran", "version": "1.8b", "mode": "conference", "paper": "default US Letter"},
                "sources": {p.relative_to(directory).as_posix(): digest(p) for p in source_files(directory)},
                "evidence_inputs": {p.relative_to(root).as_posix(): digest(p) for p in paths}}
    manifest_path = directory / "source-manifest.json"
    if args.write: manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    elif json.loads(manifest_path.read_text()) != manifest: raise ValueError("Stale source manifest; inspect changes before --write")
    if args.zip:
        output = root / "outputs/tmp/ieee-report-source.zip"
        output.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in [*source_files(directory), manifest_path]: archive.write(path, path.relative_to(directory))
        print(output)
    print("IEEE source checks passed; no compiler invoked. Rendered layout remains unverified.")


if __name__ == "__main__":
    main()
