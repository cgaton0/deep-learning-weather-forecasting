# Configurations

This directory contains experiment configuration files for the project.

## Available configs

- `baseline.yaml`: default configuration for the CNN + BiLSTM forecasting pipeline.

All values in `baseline.yaml` are consumed by `main.py` or by
`scripts/generate_figures.py`. The figure script accepts the same configuration:

```bash
python scripts/generate_figures.py --config configs/baseline.yaml
```

Use `--show` or `--no-show` to override `plots.show_figures` for a single run.

Future experiments can be added here as separate YAML files.
