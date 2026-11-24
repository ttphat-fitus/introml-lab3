# Paper review: CLIP

## Paper card

| Field | Detail |
|---|---|
| Title | Learning Transferable Visual Models From Natural Language Supervision |
| Authors | Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, Ilya Sutskever |
| arXiv | 2103.00020, first submitted 26 February 2021 |
| Publication | Proceedings of the 38th International Conference on Machine Learning (ICML), 18–24 July 2021; PMLR 139, pp. 8748–8763 |
| Rank | ICML is ranked A* in the CORE/ICORE conference database (checked 8 November 2026) |
| Code/model | OpenAI released CLIP code and pretrained weights; this project uses the separate Sentence Transformers checkpoint `sentence-transformers/clip-ViT-B-32`, revision `327ab6726d33c0e22f920c83f2ff9e4bd38ca37f` |
| Training data | About 400 million image-text pairs collected from the internet (WIT), as described by the paper |

Primary references: [PMLR paper](https://proceedings.mlr.press/v139/radford21a.html), [PMLR supplementary benchmark tables](https://proceedings.mlr.press/v139/radford21a/radford21a-supp.pdf), [arXiv record](https://arxiv.org/abs/2103.00020), [CORE/ICORE ICML entry](https://portal.core.edu.au/conf-ranks/1121/), [OpenAI CLIP repository](https://github.com/openai/CLIP), [selected model card](https://huggingface.co/sentence-transformers/clip-ViT-B-32/tree/327ab6726d33c0e22f920c83f2ff9e4bd38ca37f).

## Problem and learning setting

Most image classifiers are trained for a fixed list of categories and need labeled examples or a new classifier when the task changes. CLIP studies whether a model can learn visual concepts from natural language paired with images, then transfer to downstream categories by describing those categories in text. Its pretraining setting is large-scale image-text contrastive learning; its downstream zero-shot setting does not fit a task-specific classifier on labeled examples.

## Method

CLIP has an image encoder and a text encoder. During pretraining, it encodes a batch of images and their paired captions, compares all image-text pairs in a shared embedding space, and optimizes a symmetric contrastive objective to rank each matched pair above the other pairs in the batch. At inference, a class name is inserted into a text template, the text encoder produces class embeddings, and an image is assigned the class with the highest image-text similarity. A set of templates can be combined into a class representation.

The important project distinction is that prompt wording changes the text representation and can change predictions without updating the model weights. Our proposed experiment still uses labeled validation examples to select among prompt configurations, so the report will call it **validation-selected zero-shot inference**, not a completely dataset-free adaptation.

## Results and evaluation

The paper evaluates transfer on more than 30 existing computer-vision datasets, including image classification, OCR, action recognition, geo-localization, and fine-grained recognition. The authors report that their zero-shot CLIP model matches the original ResNet-50’s ImageNet accuracy without using that ResNet-50’s 1.28 million task-labeled training examples. Across a 27-dataset comparison, zero-shot CLIP beats a supervised linear classifier on ResNet-50 features on 16 datasets, while results vary substantially by task. The paper reports notable weaknesses on several specialized or abstract tasks, including traffic-sign recognition, satellite-image classification, counting, and distance estimation.

The paper's zero-shot table (arXiv Table 11; Table 4 of the PMLR supplementary material) reports **zero-shot CLIP ViT-B/32** at 91.3% on CIFAR-10 and 87.0% on Oxford-IIIT Pet. These are the reference values for this project's zero-shot runs. The 95.1% (CIFAR-10) and 90.0% (Oxford-IIIT Pet) figures in arXiv Table 10 are **linear probe** results (a logistic regression trained on frozen CLIP features with the full labeled training set) and must not be used as zero-shot references. While CIFAR-10 is evaluated using standard **top-1 accuracy** (overall proportion of correctly classified images across 10 balanced classes), Oxford-IIIT Pet is evaluated using **mean per-class accuracy** (MPCA), defined across $C = 37$ classes as:

$$\text{MPCA} = \frac{1}{C} \sum_{c=1}^{C} \frac{\text{TP}_c}{N_c}$$

where $\text{TP}_c$ is the number of true positives and $N_c$ is the total number of ground-truth test examples for breed $c$ (equivalently, the unweighted macro-average of per-class recall). Unlike sample-weighted top-1 accuracy, MPCA weights every breed equally regardless of slight sample-count variations across the 3,669 test images, ensuring that performance on visually ambiguous or harder fine-grained breeds is not masked by easier ones. This project reports mean per-class accuracy alongside top-1 accuracy and macro-F1, while keeping the paper's original numbers as external reference points rather than direct measurements from the Sentence Transformers checkpoint.

CLIP’s training data and compute are too large for this course project to reproduce. The paper’s numbers are reference values only: they are not directly comparable to this project’s B-32 checkpoint, dataset preprocessing, or prompt protocol.

## Dataset and source availability

- **Pretraining:** WIT, approximately 400 million internet-collected image-text pairs. The released model weights let this project use CLIP without recreating that corpus.
- **Downstream project benchmarks:** CIFAR-10 and Oxford-IIIT Pet, both included in the paper’s evaluation suite and official CLIP prompt data.
- **CIFAR-10:** 60,000 32×32 color images across 10 classes, with the official 50,000-image train / 10,000-image test split. Use the University of Toronto source and cite its dataset page. The page supplies download checksums and creator guidance; do not redistribute the data bundle in this repository.
- **Oxford-IIIT Pet:** 7,349 images across 37 breeds, with official trainval/test splits. The Oxford page states CC BY-SA 4.0 and notes that image copyright remains with the original owners. Keep data local, preserve attribution, and do not redistribute the images from this repository.
- **Prompt baseline:** the OpenAI CLIP paper-release prompt file gives 18 templates for CIFAR-10 and one dataset-specific template for Oxford-IIIT Pet. The project pins that file at OpenAI/CLIP commit `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`.

References: [CIFAR-10 source](https://www.cs.toronto.edu/~kriz/cifar.html), [Oxford-IIIT Pet source and license](https://www.robots.ox.ac.uk/~vgg/data/pets/), [official CLIP prompts at the pinned revision](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/data/prompts.md), [Torchvision dataset interfaces](https://docs.pytorch.org/vision/stable/datasets.html).

## Related work

### CoOp — learned static context

Zhou et al.’s Context Optimization (CoOp) replaces human-written context words with trainable continuous context vectors while keeping the pretrained CLIP weights fixed. It uses a small labeled training set to adapt prompts and reports better results than hand-crafted templates in its few-shot experiments. This is more adaptive than our planned manual prompt bank, but it introduces gradient training and consumes labeled examples.

### CoCoOp — image-conditioned context

Zhou et al.’s Conditional Context Optimization (CoCoOp) adds a small network that generates an image-conditioned context token. The paper targets the limited transfer of static CoOp context to unseen classes and reports stronger base-to-new and domain generalization. CoCoOp is also a learned method; this project will compare against it in the literature review, not implement it.

Primary sources: [CoOp, arXiv 2109.01134](https://arxiv.org/abs/2109.01134); [CoCoOp, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Zhou_Conditional_Prompt_Learning_for_Vision-Language_Models_CVPR_2022_paper.html).

## Project hypothesis and proposed extension

**Hypothesis:** a small set of task-aware, human-written prompts combined by averaging normalized text embeddings can improve validation-selected zero-shot classification over the prompt templates released with CLIP; the size and direction of the difference may vary between general-object CIFAR-10 and fine-grained Oxford-IIIT Pet.

**Comparison:** keep the model revision, image preprocessing, class names, evaluation examples, and similarity computation fixed. Compare the paper-release prompt baseline against a predeclared custom prompt bank. Choose one candidate on validation data, freeze it, then report top-1 accuracy and macro-F1 on each official test split. Report per-class metrics and the external paper values separately. No model fine-tuning is planned.

This is a small, testable extension of prompt-based zero-shot transfer, not a claim of a new state of the art. A null or negative result is reportable.
