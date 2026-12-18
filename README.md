# Deep Learning for Automated LEED Spot Detection: Physics-Inspired Synthetic Data and Validation

**Author:** Namryeol Kim (김남렬)  
**Course:** Machine Learning for Physics Research — Final Project, December 2026  
**Affiliation:** Department of Physics, Sungkyunkwan University

## Overview

This project investigates automated localization of diffraction spots in low-energy electron diffraction (LEED) images using a heatmap-based encoder–decoder convolutional neural network (CNN). Physics-inspired synthetic training images incorporate reciprocal-lattice geometry, Gaussian diffraction spots, varying spot intensities and radial background. The influence of the training-set size is evaluated using a common synthetic validation set. A trained CNN is also compared with a general-purpose multimodal LLM on one experimental Fe₂O₃ LEED image.

## Project files

Download and extract all four archives (`LEED_data_generation.zip`, `LEED_training_results.zip`, `LEED_best_checkpoints.zip`, and `LEED_detection_results.zip`) into the repository root before running the commands below. Folder paths refer to the extracted contents. The presentation and LLM prompt are separate root-level files. The bundle includes the source programs, generation settings/manifests, reference geometry image, training logs and best-F1 checkpoints for all four dataset sizes, and experimental detection outputs. Large generated synthetic image folders and other intermediate/resume checkpoints are not included; regenerate the datasets using the settings below.

- `Deep Learning for Automated LEED Spot Detection_Physics-Inspired Synthtic Data and Validation.pptx` — final presentation (original filename).
- `LEED_dataset_generator/leed_dataset_generator_v7_2_canonical_512.py` — synthetic dataset generator (V7.2-all-GT).
- `LEED_dataset_generator/LEED_data_structure_reference.JPG` — reference screen geometry image.
- `LEED_dataset_generator/LEED_V7_seed42/` — generation settings, reference masks and dataset manifests; the full generated datasets can be recreated.
- `LEED_train/leed_train_spot_keypoint_v4_3_canonical_512_gui.py` — heatmap CNN trainer (V4.3).
- `LEED_train/learner_v4_3_20261218_065845_820654/` — training settings, logs, best-F1 checkpoints, previews and curves.
- `LEED_detector/leed_detector_v5_1_canonical_512.py` — inference program (V5.1), supporting CLI and GUI.
- `LEED_detector_results/` — experimental CNN input, original/canonical overlays, predicted heatmap, spot coordinates and run metadata.
- `LEED_detecting_results_LLM(GPT6.2-sol)/` — LLM results and input image.
- `LLM_LEED-detection_prompt.txt` — prompt used for the comparison.

## Recorded execution environment

- Windows, Python 3.12.7
- NumPy 2.4.2, OpenCV 4.13.0, SciPy 1.17.1
- PyTorch 2.14.0+cu130 (CUDA 13.0; NVIDIA GeForce RTX 5060 Ti; cuDNN 9.24.0)
- Required packages: `numpy`, `opencv-python`, `scipy`, `torch`, `matplotlib`, `Pillow`; Tkinter is provided by standard Windows Python installations with Tcl/Tk enabled.

Install the dependencies in a Python virtual environment (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy==2.4.2 opencv-python scipy==1.17.1 matplotlib Pillow
# Install a PyTorch build compatible with your machine; the recorded training used CUDA 13.0.
python -m pip install torch
```

For an exact match, use the versions recorded in the JSON files and the appropriate PyTorch CUDA wheel. CPU execution may differ in speed, and retraining on a different hardware/software environment may not be bitwise identical.

## Reproduce the experimental CNN overlay

From the project root, run:

```powershell
python LEED_detector/leed_detector_v5_1_canonical_512.py --image LEED_detector_results/raw_image_E=261.5.png --model LEED_train/learner_v4_3_20261218_065845_820654/04_dataset_train_5000_train_5000/best_f1.pt --output reproduced_results
```

This runs the inference pipeline on the original 506 × 501 pixel experimental image. The detector creates canonical 512 × 512 input, screen/electron-gun masking, a probability heatmap and localized spot coordinates; it maps the detections back to original image coordinates. Compare the produced `detection_original.png` and `detected_spots.csv` with the saved files in `LEED_detector_results/` (37 CNN detections in the recorded run). The provided checkpoint was selected using the best synthetic validation F1 at epoch 48.

The recorded inference parameters are threshold 0.30, minimum peak separation 6 px, maximum peaks 1,500, and normalization percentiles 1.0/99.5. The CLI uses the checkpoint settings. See `LEED_detector_results/run.json`.

## Reproduce the synthetic datasets

```powershell
python LEED_dataset_generator/leed_dataset_generator_v7_2_canonical_512.py
```

Load `LEED_dataset_generator/LEED_V7_seed42/generation_settings.json` using the generator's settings-load button. Replace the original absolute output and reference-image paths with locations on your machine, selecting the supplied `LEED_data_structure_reference.JPG` and a fresh output directory. Generate the four training-set sizes (10, 100, 1,000 and 5,000 images), with 1,000 validation and 1,000 test images per dataset, using master seed 42.

The recorded parameters are 512 × 512 images; Gaussian spot sigma 3–7 px; target heatmap sigma 2.5–4 px; maximum diffraction index 3–5; relative spot intensity 0.05–1.0; radial background strength 0.25–0.75; diffraction-order decay disabled. All generated usable ground-truth spots are retained. Each dataset contains `train`, `val` and `test` image/heatmap/mask/metadata/spot files and its own configuration/manifest. The generator reports 7,000 unique images before duplication across the four folders.

## Retrain and reproduce the training results

```powershell
python LEED_train/leed_train_spot_keypoint_v4_3_canonical_512_gui.py
```

Load `LEED_train/learner_v4_3_20261218_065845_820654/training_settings.json`. Re-select the four generated dataset directories and set a new output directory because the saved paths refer to the original computer. Train for 50 epochs, batch size 2, initial learning rate 0.0002, weight decay 0.0001, seed 42, peak threshold 0.30, matching radius 6 px and minimum peak separation 6 px. Geometry/intensity augmentation, mixed precision and deterministic mode were enabled. The trainer records validation metrics and produces `training_curve.png`, `training_history.csv` and checkpoints for each dataset.

### Validation results at epoch 50 (from recorded training histories)

| Training images | F1 | Validation loss | Localization RMSE (px) |
|---:|---:|---:|---:|
| 10 | 0.633307 | 0.897238 | 0.717286 |
| 100 | 0.996003 | 0.036947 | 0.526696 |
| 1,000 | 0.998719 | 0.012783 | 0.416375 |
| 5,000 | 0.999566 | 0.005739 | 0.374210 |

These values are synthetic **validation** metrics, not measured accuracy on independent experimental LEED images. The best validation checkpoint is selected separately; its F1 is not necessarily the final-epoch F1. Refer to the raw histories if rounded presentation values differ.

## Experimental data and LLM comparison

- Experimental image: Fe2O3 (1-102)-(1x1), electron energy 261.5 eV, 506 × 501 pixels.
- Source: F. Kraushofer et al., *ViPErLEED Supporting Information*, TU Wien Research Data (2024), DOI: [10.48436/hgg42-xss85](https://doi.org/10.48436/hgg42-xss85). See `raw_image_E=261.5.png` in the supplied data or obtain the original dataset at the DOI.
- CNN: training set size 5,000; best validation F1 checkpoint, epoch 48; 37 spots in CSV.
- LLM: GPT-6.2 Sol, no task-specific fine-tuning; 38 spots in CSV. The prompt is provided in `LLM_LEED-detection_prompt.txt`. Submit the source image with this prompt to repeat the qualitative comparison; LLM responses may vary.

The real-image evaluation is a single comparative case study, not a statistically representative experimental benchmark. A spot missing from the ViPErLEED tracking result is not automatically a false positive; confirm candidates against the original images and physical reference information. The presentation summarizes processing time as a few seconds for the CNN versus approximately 120 seconds for the LLM; this was not a controlled hardware-identical timing benchmark.

## Integrity checks

The recorded SHA-256 values match the original local input image (`51e5db8fe0370d01c96916f8b3e9c38e44a1d2584dae9bd57495f2be5f8cf936`), best-F1 experimental checkpoint (`d62c37b4450e1c9c006b41139531a8008b0014ce33f941539786013d63b30249`), generator code and reference geometry image. The three Python source files passed Python AST syntax parsing. Full retraining/inference was not rerun during the submission audit.

The complete generated dataset is large; if generated images cannot be included in the repository, the generator, reference image, exact settings and manifests allow the dataset to be regenerated. Respect the original data provider's licensing terms when redistributing external experimental data.


## Synthetic dataset availability

**The generated synthetic dataset was removed from the submission folder and is not uploaded to GitHub due to its large storage size (approximately 3.1 GB).** This does not mean the generation configuration was lost: the original `generation_settings.json` was retained in the generator folder.

The submission includes the generator, the reference LEED image, the exact generation settings (`generation_settings.json`, master seed 42), and dataset manifests in `LEED_data_generation.zip`. Extract the archive, run the V7.2 generator, load the saved JSON file, update the local paths as necessary, and generate the datasets again using the original conditions. The training, validation and test splits can therefore be reconstructed without downloading the original generated images.


## Directly accessible source files (no extraction required)

The three original Python programs, generation and training settings, training summary, experimental image, CNN/LLM outputs, and the best-F1 checkpoint for the 5,000-image model are also available as individual files at the repository root. You can inspect the Python files directly in GitHub. To reproduce the experimental CNN overlay without extracting any ZIP archive, run from the repository root after installing the dependencies above:

```powershell
python leed_detector_v5_1_canonical_512.py --image raw_image_E=261.5.png --model best_f1.pt --output reproduced_results
```

To regenerate synthetic data, run `python leed_dataset_generator_v7_2_canonical_512.py`, and load the root-level `generation_settings.json` and `LEED_data_structure_reference.JPG`. For retraining, run `python leed_train_spot_keypoint_v4_3_canonical_512_gui.py` and load `training_settings.json`, then select regenerated dataset paths. The four ZIP archives remain available for the full organized directory structure and all four best-F1 checkpoints.
