# IntroML - Lab 03 — CLIP prompt study

This repository compares zero-shot prompt strategies for `sentence-transformers/clip-ViT-B-32` and provides a local image/text search demo. The selected model revision and the OpenAI paper-release prompt revision are pinned in the configs.

## Research question

Does a small task-aware prompt set, averaged in embedding space, improve validation-selected zero-shot classification over the prompts released with CLIP? The study compares general-object CIFAR-10 with fine-grained Oxford-IIIT Pet. It uses validation labels to select a prompt strategy, then evaluates the frozen strategy and paper-aligned baseline on the official test split. No model weights are fine-tuned.

The original paper’s metrics are reported as external context. Results from this repository use the selected B-32 checkpoint and are not an exact reproduction of every original CLIP result.