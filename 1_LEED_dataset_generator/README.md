# Synthetic LEED data generation

The generated synthetic datasets (approximately 3.1 GB) were removed from the submission because of their large storage size and are not uploaded to GitHub. The original generation settings JSON was retained.

Included files:

- `leed_dataset_generator_v7_2_canonical_512.py` — dataset generator.
- `generation_settings.json` — saved generation parameters, including master seed 42.
- `generation_status.json` — recorded status of the original generation.
- `LEED_data_structure_reference.JPG` — reference LEED geometry image.

From the repository root:

```bash
python 1_LEED_dataset_generator/leed_dataset_generator_v7_2_canonical_512.py
```

Load `generation_settings.json` in the GUI, select the included reference image, update the output path and regenerate using the saved parameters. The stored seed and generation settings enable reconstruction of the original synthetic datasets under a compatible software environment; local absolute paths may require adjustment. No ZIP extraction is required.
