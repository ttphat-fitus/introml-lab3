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

## Local paths

The default configuration uses `data/cache/torchvision`. Override it with `LAB3_DATA_DIR` if desired. Never commit downloaded data, model caches, gallery files, or embedding indexes.

## Selected model

`sentence-transformers/clip-ViT-B-32`, pinned in the evaluation configs to revision `327ab6726d33c0e22f920c83f2ff9e4bd38ca37f`. The model weights are downloaded into the user’s Hugging Face cache and are not committed.
