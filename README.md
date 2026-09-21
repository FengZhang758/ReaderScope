# ReaderScope
## Introduction
<p align="center">
  <img src="assets/OverView.png" alt="Overview of the ReaderScope framework" width="100%">
</p>


Official implementation of **ReaderScope: From Offline Reader-Response Calibration to Online Controlled Story Generation** (EMNLP 2026 main conference paper).

ReaderScope first calibrates reader-response patterns from offline reading traces and then uses the resulting control signals to guide long-form story generation. The framework models four reader-response dimensions:

- **Emotion**: variation in readers' emotional responses.
- **Entropy**: revelation of prior mysteries and introduction of new suspense.
- **Immersion**: the degree of reader engagement in the narrative.
- **Insight**: reflective or conceptual understanding elicited by the story.

## Repository workflow

The complete pipeline contains four stages:

1. Simulate offline reading and collect reader-response logs.
2. Preprocess and analyze the collected response curves.
3. Derive controller parameters and target curves.
4. Run online controlled story generation.

## Requirements

- Linux 
- Python 3.11
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- Access to an OpenAI-compatible language-model API

## Installation

Clone the repository and synchronize the locked environment:

```bash
git clone https://github.com/FengZhang758/ReaderScope.git
cd ReaderScope

uv sync --python 3.11 --locked
source .venv/bin/activate
```

`uv sync` creates the project-local `.venv` automatically. The main installation path therefore does not require a separate `uv venv` command or `uv pip install -r requirements.txt`.

## LLM configuration

Export the credentials for your language-model provider before running the pipeline:

```bash
export OPENAI_BASE_URL="https://your-openai-compatible-endpoint.example/v1"
export OPENAI_API_KEY="your-api-key"
```

Never commit real API keys to the repository. API calls may incur costs, and generated outputs may vary across models and providers.

## 1. Offline reading simulation

Run the offline reader simulation from the repository root:

```bash
python -m offline_reading.gpt4o-mini-story3
```

The generated reader-response logs are written under `offline_reading/logs/` and serve as the raw input for calibration.

## 2. Reader-response calibration

Enter the calibration module, create the raw-data directory, and copy the offline reading logs:

```bash
cd calibration

mkdir -p data/raw_data
cp -r ../offline_reading/logs/. data/raw_data/
```

### 2.1 Data preprocessing

```bash
python src/preprocessing/data_preprocessed.py
```

### 2.2 Soft-DTW K-Medoids clustering

```bash
python src/analysis_methods/soft_dtw-k_medoids.py z_interped 1 1.0
```

For this example:

- `z_interped` selects the standardized and interpolated curve representation.
- `1` selects the emotion-only weighting configuration.
- `1.0` sets the Soft-DTW gamma parameter.

Adjust these arguments when reproducing other weighting or gamma configurations.

### 2.3 Cross-dimension correlation analysis

```bash
python src/analysis_methods/cross_relation_plots.py
```

### 2.4 Controller-parameter analysis

Generate the control parameters for emotion and immersion:

```bash
python src/final_methods/emotion_immersion_windows_analysis.py
```

Generate the target curves for entropy and insight:

```bash
python src/final_methods/entropy_and_insight_analysis.py
```

The analysis outputs are stored under `calibration/results/`.

## 3. Configure the online controllers

Return to the repository root:

```bash
cd ..
```

### 3.1 Emotion and immersion

Copy the reported parameter values into the corresponding controller variables:

| Dimension | Controller file | Variable |
| --- | --- | --- |
| Emotion | `online_writing/controller/emotion_controller.py` | `emotion_var_max_window_rate` |
| Immersion | `online_writing/controller/immersion_controller.py` | `immersion_down_max_window_rate` |

Variable names are used here instead of fixed line numbers because line numbers may change as the code evolves.

### 3.2 Entropy and insight

Copy the generated target curves into the controller directory:

```bash
cp calibration/results/final_data/entropy.json \
  online_writing/controller/target_curves/entropy.json

cp calibration/results/final_data/insight.json \
  online_writing/controller/target_curves/insight.json
```

### 3.3 Online-writing settings

Review the online reading and writing settings in:

```text
online_writing/config/config.py
```

Keep credentials in environment variables rather than writing them directly into `config.py`.

## 4. Online controlled story generation

Run the online writing pipeline from the repository root:

```bash
python -m online_writing.run
```

Generated stories and associated outputs are written to the `output/` directory.

## End-to-end command summary

After installation and LLM configuration, the full workflow is:

```bash
# Run from the repository root.
python -m offline_reading.gpt4o-mini-story3

cd calibration
mkdir -p data/raw_data
cp -r ../offline_reading/logs/. data/raw_data/

python src/preprocessing/data_preprocessed.py
python src/analysis_methods/soft_dtw-k_medoids.py z_interped 1 1.0
python src/analysis_methods/cross_relation_plots.py
python src/final_methods/emotion_immersion_windows_analysis.py
python src/final_methods/entropy_and_insight_analysis.py

cd ..

# Update the emotion and immersion variables described above, then copy the
# generated entropy and insight target curves.
cp calibration/results/final_data/entropy.json \
  online_writing/controller/target_curves/entropy.json
cp calibration/results/final_data/insight.json \
  online_writing/controller/target_curves/insight.json

# Review online_writing/config/config.py before execution.
python -m online_writing.run
```

## Troubleshooting

### The virtual environment is not active

Run:

```bash
source .venv/bin/activate
```

Alternatively, prefix individual Python commands with `uv run`, for example:

```bash
uv run python -m online_writing.run
```

### Calibration cannot find raw data

Confirm that the offline simulation completed successfully and that its logs were copied into:

```text
calibration/data/raw_data/
```

### The locked environment cannot be synchronized

Confirm that Python 3.11 is available and that `pyproject.toml` and `uv.lock` are both present. Do not edit `uv.lock` manually; regenerate it from the project metadata when dependencies change.

<!-- ## Citation

If you use ReaderScope in your research, please cite:

```bibtex
@inproceedings{zhang2026readerscope,
  title     = {ReaderScope: From Offline Reader-Response Calibration to Online Controlled Story Generation},
  author    = {Zhang, Feng and Pan, Rong},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  year      = {2026}
}
```

The citation will be updated with the final ACL Anthology metadata when it becomes available. -->

## License

See [LICENSE](LICENSE) for the terms governing use of this repository. Dataset and model licenses may differ from the code license; consult their original sources before redistribution.
