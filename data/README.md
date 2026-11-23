# Dataset and model data

Downloaded datasets, model files, gallery images, and embeddings are local artifacts. They are ignored by Git. The configs and reports record the sources and terms so the experiments can be regenerated.

## CIFAR-10

- Source: [University of Toronto CIFAR page](https://www.cs.toronto.edu/~kriz/cifar.html)
- Official data: 50,000 training images and 10,000 test images, 32×32 RGB, 10 classes.
- Split: preserve the official test split; use a stratified 10% validation subset of the official training split with seed 42.
- Usage: follow the dataset page’s citation/download guidance. Check redistribution terms before sharing data; this repository does not package the dataset.

## Oxford-IIIT Pet

- Source: [Oxford VGG dataset page](https://www.robots.ox.ac.uk/~vgg/data/pets/)
- Official data: 37 pet breeds with `trainval` and `test` splits.
- Split: preserve the official test split; use a stratified 10% validation subset of the official `trainval` split with seed 42.
- License: CC BY-SA 4.0 per the Oxford page. Copyright remains with the original image owners. Keep images local and include attribution in any derived report/demo material.
- The Oxford host may be slow. A [community-hosted Academic Torrents copy](https://academictorrents.com/details/b18bbd9ba03d50b0f7f479acc9f4228a408cecc1) can be used as a transport fallback; verify `images.tar.gz` (`5c4f3ee8e5d25df40f4fd59a7f44e54c`) and `annotations.tar.gz` (`95a8c909bbe2e81eed6a22bccdf3f68f`) against the pinned Torchvision metadata before use. The canonical dataset remains Oxford VGG, and the project does not redistribute either archive.

## CUB-200-2011 (Out-of-Paper Evaluation)

- Source: [Caltech-UCSD Birds-200-2011 page](https://www.vision.caltech.edu/datasets/cub_200_2011/) / [CaltechDATA archive](https://data.caltech.edu/records/65de6-vp158) (`doi:10.22002/D1.20098`). Selected as an out-of-paper fine-grained benchmark absent from Radford et al. (2021) (Lab 03 Section 3.3.4).
- Official data: 11,788 RGB images across 200 bird species, with official `train` (5,994 images) and `test` (5,794 images) splits defined in `train_test_split.txt`.
- Split: preserve the official 5,794-image test split; use a stratified 10% validation subset (~599 images) of the official 5,994-image training split with seed 42, leaving ~5,395 training images for few-shot sampling ($k \le 16$ per class).
- Pre-training overlap caveat: per the official dataset notice, CUB-200-2011 images are sourced from Flickr and partially overlap with ImageNet/web pre-training corpora. Absolute scores are therefore not directly equivalent to clean benchmarks, though relative comparisons between the frozen CLIP baseline and proposed improvements remain fair under identical evaluation splits.
- License & citation: non-commercial research and educational use per Caltech-UCSD terms; cite Wah et al. (2011), *The Caltech-UCSD Birds-200-2011 Dataset* (Technical Report CNS-TR-2011-001).
- Download & local path: download `CUB_200_2011.tgz` (MD5 `97eceeb196236b17998738112f37df78`) from CaltechDATA or the [group shared Google Drive mirror](<https://drive.google.com/drive/folders/1nnbrw3yCTJrKkSgxpPktF5CK6Vxgbojj?usp=sharing>) and extract into `data/cache/cub200/CUB_200_2011/`. Do not commit dataset files.

## Local paths

The default configuration uses `data/cache/torchvision`. Override it with `LAB3_DATA_DIR` if desired. Never commit downloaded data, model caches, gallery files, or embedding indexes.

## Selected model

`sentence-transformers/clip-ViT-B-32`, pinned in the evaluation configs to revision `327ab6726d33c0e22f920c83f2ff9e4bd38ca37f`. The model weights are downloaded into the user’s Hugging Face cache and are not committed.
