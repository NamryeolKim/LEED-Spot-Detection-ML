# Synthetic LEED Dataset Generation

## Dataset availability

The full generated synthetic datasets were removed from the submission folder and were not uploaded to GitHub because of their large storage requirement (approximately 3.1 GB). The original generation settings JSON was retained.

## Reproduction

1. Download [LEED_data_generation.zip](../LEED_data_generation.zip) from the repository root and extract it there. It contains the V7.2 generator, reference geometry image, original `LEED_V7_seed42/generation_settings.json`, generation status, reference masks and dataset manifests.
2. From the repository root, run:

```powershell
python LEED_dataset_generator/leed_dataset_generator_v7_2_canonical_512.py
```

3. Load `LEED_V7_seed42/generation_settings.json` in the generator GUI. Update the reference image and output paths for your computer, choosing `LEED_data_structure_reference.JPG` as the reference image. Preserve the saved generation parameters and master seed (42).
4. Generate the four original training sizes: 10, 100, 1,000 and 5,000 images, each with 1,000 validation and 1,000 test images.

These files provide the procedure and parameters required to regenerate the omitted synthetic images and ground-truth labels. See the [main README](../README.md) for dependencies, training instructions and experimental validation.
