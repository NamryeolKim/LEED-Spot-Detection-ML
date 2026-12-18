# Deep Learning for Automated LEED Spot Detection: Physics-Inspired Synthetic Data and Validation

**Presenter:** Namryeol Kim (김남렬), Department of Physics, Sungkyunkwan University
**Course:** Machine Learning for Physics Research

This project uses physics-inspired synthetic LEED data and an encoder–decoder CNN to localize diffraction spots, with validation across training-set sizes and a comparative experimental-image study.

## Repository structure

- `1_LEED_dataset_generator/`: V7.2 generator, reference geometry image, generation settings and status.
- `2_LEED_ML_training/`: V4.3 training script, run summary/settings, and 5,000-image best-F1 checkpoint.
- `3_LEED_detector/`: V5.1 inference code.
- `LEED_detector_results/`: experimental input, overlay images, heatmap, mask, detected coordinates and run metadata.
- `LEED_detecting_results_LLM(GPT6.2-sol)/`: LLM input image, overlay and coordinates.
- Root: presentation PPTX and LLM prompt.

## Environment and dependencies

Original environment: Windows, Python 3.12.7, NumPy 2.4.2, OpenCV 4.13.0, SciPy 1.17.1, PyTorch 2.14.0+cu130, CUDA 13.0, RTX 5060 Ti.
```bash
python -m pip install numpy opencv-python scipy torch matplotlib pillow
```
Tkinter is included with standard Windows Python. Use a compatible PyTorch CUDA build for GPU training.

## Reproduce the experimental CNN figure

Run from the repository root after installing dependencies:
```bash
python 3_LEED_detector/leed_detector_v5_1_canonical_512.py --image LEED_detector_results/raw_image_E=261.5.png --model 2_LEED_ML_training/learner_v4_3_20261218_065845_820654/04_dataset_train_5000_train_5000/best_f1.pt --output reproduced_results
```
Compare the output with `LEED_detector_results/detection_original.png` and `LEED_detector_results/detected_spots.csv`.

## Regenerate synthetic data and retrain

The generated synthetic dataset (approximately 3.1 GB) is omitted due to storage size; the original generation configuration is retained.
```bash
python 1_LEED_dataset_generator/leed_dataset_generator_v7_2_canonical_512.py
python 2_LEED_ML_training/leed_train_spot_keypoint_v4_3_canonical_512_gui.py
```
In the generator GUI, load `1_LEED_dataset_generator/generation_settings.json`, select the included `LEED_data_structure_reference.JPG`, update paths and regenerate with master seed 42. Training sizes: 10, 100, 1,000, and 5,000; validation and test each contain 1,000 images. In the trainer GUI, load `2_LEED_ML_training/learner_v4_3_20261218_065845_820654/training_settings.json` and select the regenerated dataset paths (batch size 2, 50 epochs, learning rate 0.0002, seed 42). Local absolute paths in JSON may need adjustment.

## Synthetic validation results (epoch 50)

| Training images | F1 | Validation loss | Localization RMSE (px) |
|---:|---:|---:|---:|
| 10 | 0.633307 | 0.897238 | 0.717286 |
| 100 | 0.996003 | 0.036947 | 0.526696 |
| 1,000 | 0.998719 | 0.012783 | 0.416375 |
| 5,000 | 0.999566 | 0.005739 | 0.374210 |

These are synthetic validation metrics, not independent experimental accuracy. The 5,000-image best-F1 checkpoint was selected at epoch 48.

## Experimental data and LLM comparison

Experimental image: Fe2O3 (1-102)-(1x1), 261.5 eV, 506 × 501 pixels. Source: F. Kraushofer et al., ViPErLEED Supporting Information, TU Wien Research Data (2024), [DOI: 10.48436/hgg42-xss85](https://doi.org/10.48436/hgg42-xss85). CNN: 37 detected spots; GPT-6.2 Sol: 38 detected spots. The LLM prompt is `LLM_LEED-detection_prompt.txt`. This is a single comparative case study, not a representative benchmark. Processing times were a few seconds for the CNN versus approximately 120 seconds for the LLM, not a controlled hardware-identical benchmark. LLM responses may vary.

## Submission notes

Files are provided directly without ZIP extraction. The original local folder retains additional training artifacts; the repository contains run settings, the summary CSV and the 5,000-image checkpoint required by the experimental reproduction command. The three Python files passed syntax parsing; full retraining and inference were not rerun during the submission audit.
