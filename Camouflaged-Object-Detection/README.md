# Camouflaged-Object-Detection

A research / implementation repository for detecting camouflaged objects — objects visually blended into their surroundings. This project contains code, datasets configuration, training and evaluation scripts, and utilities for dataset preparation, inference, and visualization.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Results](#results)
- [Requirements](#requirements)
- [Installation](#installation)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Usage](#usage)
  - [Training](#training)
  - [Inference](#inference)
  - [Evaluation](#evaluation)
- [Configuration](#configuration)
- [Pretrained Models](#pretrained-models)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)
- [Acknowledgements](#acknowledgements)

## Overview

Camouflaged object detection (COD) aims to locate and segment objects that blend into the background. This repository is designed to be a clean, reproducible implementation for COD research and experiments with modular training, inference and evaluation pipelines.

## Features

- **Training pipeline** with configurable models and datasets
- **Inference utility** for single-image and batch predictions
- **Standard evaluation metrics** for COD (MAE, F-measure, S-measure, E-measure)
- **Data preprocessing** and dataset conversion scripts
- **Visualization utilities** for qualitative inspection

## Results

Train the model on COD10K, CAMO, or CHAMELEON datasets. Evaluation metrics (MAE, F-measure, S-measure, E-measure) are computed on test sets.

## Requirements

- Python 3.8+
- PyTorch (recommended >=1.10)
- torchvision
- numpy, scipy, opencv-python, pillow, matplotlib
- tqdm, yaml, scikit-learn (for metrics)
- pysodmetrics (for S-measure, E-measure)

Install common dependencies:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## Installation

1. Clone the repo:

```bash
git clone https://github.com/SindhuraShankeshi/Camouflaged-Object-Detection.git
cd Camouflaged-Object-Detection
```

2. (Optional) Create and activate a virtual environment:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset

This repository supports common COD datasets (e.g., CAMO, CHAMELEON, COD10K). You should download the dataset(s) separately and place them in a standard structure:

```
datasets/
  COD10K/
    images/
      train/
      test/
    masks/
      train/
      test/
  CAMO/
    images/
      train/
      test/
    masks/
      train/
      test/
```

Run any dataset conversion scripts in `scripts/` if your dataset is arranged differently:

```bash
python scripts/convert_dataset.py --input /path/to/raw/COD10K --output datasets/COD10K --dataset cod10k
python scripts/convert_dataset.py --input /path/to/raw/CAMO --output datasets/CAMO --dataset camo
python scripts/prepare_dataset.py --dataset COD10K
```

## Project Structure

```
.
├── configs/                # YAML configuration files for experiments
│   ├── default.yaml
│   ├── camo_experiment.yaml
│   └── cod10k_experiment.yaml
├── datasets/               # Dataset readers
│   ├── __init__.py
│   └── cod_dataset.py
├── models/                 # Model definitions
│   ├── __init__.py
│   └── cod_unet.py
├── scripts/                # Utilities (convert data, visualize)
│   ├── convert_dataset.py
│   ├── prepare_dataset.py
│   └── visualize_predictions.py
├── utils/                  # Helper functions (metrics, visualization)
│   ├── __init__.py
│   ├── metrics.py
│   └── visualization.py
├── checkpoints/            # Saved model weights
├── results/                # Inference outputs and visualizations
├── train.py                # Training script
├── inference.py            # Single-image inference
├── inference_batch.py      # Batch inference
├── evaluate.py             # Evaluation script
├── requirements.txt
└── README.md
```

## Web App

Run the app (FastAPI + HTML/CSS/JS, no Streamlit) for interactive detection:

```bash
python app.py
```

Then open **http://localhost:8000** in your browser. Upload an image to see the detection overlay, heatmap, and mask. Deployable to Render, Railway, Fly.io, etc.

## Quick Demo

Run the full pipeline (sample data → train → infer → evaluate → visualize):

```bash
python scripts/create_sample_data.py   # Create 24 sample images
python run_demo.py                     # Or run each step manually (see below)
```

### Training

Example command (adjust flags/config path to your code):

```bash
python train.py --config configs/cod10k_experiment.yaml --dataset-dir /path/to/datasets/COD10K --output-dir checkpoints/exp1
```

Or with default config:

```bash
python train.py -c configs/default.yaml -d datasets/COD10K -o checkpoints/exp1
```

Common config fields:

- model architecture and backbone
- learning rate, optimizer, scheduler
- batch size, epochs
- dataset split paths and augmentation

Check `configs/` for pre-made experiment settings.

### Inference

Run inference on a single image:

```bash
python inference.py --model checkpoints/exp1/best.pth --input ./examples/image.jpg --output ./results/image_pred.png
```

Batch inference:

```bash
python inference_batch.py --model checkpoints/exp1/best.pth --input-dir ./datasets/COD10K/images/test --output-dir ./results/test_preds
```

### Evaluation

Evaluate model predictions using standard COD metrics:

```bash
python evaluate.py --pred-dir ./results/test_preds --gt-dir ./datasets/COD10K/masks/test
```

Outputs include MAE, F-measure, S-measure, and E-measure.

### Visualization

Visualize predictions with overlay and optional heatmap:

```bash
python scripts/visualize_predictions.py --image path/to/image.jpg --pred path/to/pred.png --output results/vis.png --heatmap
```

## Configuration

Use YAML config files in `configs/` to reproduce experiments. Example fields:

```yaml
model:
  name: CODUNet
  backbone: resnet50

training:
  batch_size: 8
  lr: 0.0001
  epochs: 80

dataset:
  name: COD10K
  train_images: /path/to/train/images
  train_masks: /path/to/train/masks
  input_size: [352, 352]
  augment: true
```

## Pretrained Models

Place pretrained checkpoints in `checkpoints/`. The model expects a `.pth` file with a `model` key (or the state dict directly). Use `--config` with inference to match model architecture.

## Contributing

Contributions, bug reports and feature requests are welcome. Suggested workflow:

1. Fork the repo
2. Create a feature branch
3. Add tests / documentation
4. Open a pull request describing your changes

Please follow the code style used in the repository and include reproducible instructions for experiments.

## Citation

If you use this repository in academic work, please cite the implementation. Example BibTeX (replace with project/paper info):

```bibtex
@misc{camouflaged-object-detection,
  author = {SindhuraShankeshi},
  title = {Camouflaged-Object-Detection: code},
  year = {2026},
  howpublished = {\url{https://github.com/SindhuraShankeshi/Camouflaged-Object-Detection}}
}
```

## License

See LICENSE file.

## Contact

- **Maintainer**: SindhuraShankeshi
- **Email**: sindhuraa05@gmail.com

## Acknowledgements

- COD10K, CAMO, CHAMELEON dataset creators
- PyTorch and torchvision
- pysodmetrics for evaluation metrics
