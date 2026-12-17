# NavE-Waste

NavE-Waste helps you get rid of old electronics safely. Upload a photo of a device and enter a
ZIP code. The app identifies the device, tells you how to prepare it for disposal, and lists
electronics drop-off sites in New York City.

**Technical details about each part of the program is listed in the README for each of their folder**

## Features

- **Device recognition** from a photo (JPEG, PNG or HEIC).
- **Disposal preparation guidance**, such as what to erase and when to get help (for example,
  with a swollen battery).
- **Drop-off locator** for NYC sites within 5 miles of a ZIP code.

## Requirements

- Python 3.11 or 3.12
- Git
- For local models: [Ollama](https://ollama.com) with `qwen3-vl:8b-instruct` (used by device
  recognition and the guidance step) and `nomic-embed-text` (used for vector search in the
  guidance step)

## Installation

```bash
git clone https://github.com/Sowmyan14/NavE-Waste.git
cd NavE-Waste
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the image tagging model (not included in the repository):

```bash
mkdir -p electronics_classifier/checkpoints
curl -L -o electronics_classifier/checkpoints/ram_plus_swin_large_14m.pth \
  https://huggingface.co/xinyu1205/recognize-anything-plus-model/resolve/main/ram_plus_swin_large_14m.pth
```

Other model weights download automatically on first use.

To use local models, also run:

```bash
ollama pull qwen3-vl:8b-instruct
ollama pull nomic-embed-text
```

## Usage

```bash
streamlit run app.py
```

Then open the address that Streamlit prints, upload a photo,
check the detected device, enter a ZIP code and select **Get disposal plan**.

To try the app without loading any models:

```bash
EC_USE_FAKES=1 streamlit run app.py
```

Device recognition then returns placeholder results.

## Configuration

Set these in your shell or in a `.env` file in the repository root. Never commit `.env`.

| Variable | Purpose | Default |
| --- | --- | --- |
| `EC_VLM` | `local` or `openrouter` | `local` |
| `OPENROUTER_KEY` | API key, required when `EC_VLM=openrouter` | not set |
| `OLLAMA_URL` | Address of the Ollama server, for device recognition and the guidance step | `http://localhost:11434` |
| `EWASTE_RAG_NO_MODEL` | `1` runs the guidance step without a language model | off |
| `EC_USE_FAKES` | `1` replaces the models with fakes | off |

A variable that is already set in your shell overrides the same variable in `.env`.

Example `.env` (all lines are optional):

```
# Ollama running on another machine
OLLAMA_URL=http://192.168.1.20:11434

# Or use OpenRouter instead of local models
# EC_VLM=openrouter
# OPENROUTER_KEY=your-key-here
```

`OLLAMA_URL` applies when you run the app with `streamlit run app.py`. The command-line tools
do not read it. The classifier command uses the `base_url` in
`electronics_classifier/config/pipeline.yaml` (default `http://localhost:11434/v1`).

### Host qwen3-vl:8b-instruct on OpenRouter to increase speed

Set `EC_VLM=openrouter` and `OPENROUTER_KEY`. Your photo and cropped parts of it are sent to
OpenRouter.

**You must obtain your own API key**

## Command-line tools

Each part of the project can also run on its own.

```bash
# Identify devices in a photo (run `pip install -e electronics_classifier` first)
cd electronics_classifier
python -m electronics_classifier.cli run photo.jpg --out-dir out

# Get disposal guidance for a sample request
cd e-waste_disposal_rag
python -m ewaste_rag build
python -m ewaste_rag assess examples/request_phone.json --no-model

# Find drop-off sites
python ewaste_locator/find_recyclers.py 11220 --item laptop
```

Run each block from the repository root.

## Project structure

| Path | Contents |
| --- | --- |
| `app.py` | Streamlit web app |
| `navewaste/` | Code that connects the three parts below |
| [`electronics_classifier/`](electronics_classifier/README.md) | Device recognition |
| [`e-waste_disposal_rag/`](e-waste_disposal_rag/README.md) | Disposal guidance |
| `ewaste_locator/` | NYC drop-off site search |
| `pipeline_demo.ipynb` | Notebook demo |

## Running tests

Run each block from the repository root.

```bash
pytest navewaste/tests
pytest ewaste_locator/tests

cd electronics_classifier
pytest

cd e-waste_disposal_rag
pytest
```

## Data sources

**NYC Electronics Drop-Off Locations**

- Provider: New York City Department of Sanitation (DSNY)
- Platform: NYC Open Data
- Dataset: [Electronics Drop Off Locations in NYC](https://data.cityofnewyork.us/Environment/Electronics-Drop-Off-Locations-in-NYC-Map-/9wzr-uhik)

**NYC ZIP code centers**

- Provider: US Census Bureau
- Dataset: [2026 Gazetteer, ZIP Code Tabulation Areas](https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2026_Gazetteer/2026_Gaz_zcta_national.zip)

Contact details also come from OpenStreetMap (© OpenStreetMap contributors) and the sites' own
websites. Accepted items can change, so check with a site before you visit.

## Models and citations

### Used by default

| Model | Used for | Citation |
| --- | --- | --- |
| RAM++ (`ram_plus_swin_large_14m`) | Tagging objects in the photo | Huang et al., [Open-Set Image Tagging with Multi-Grained Text Supervision](https://arxiv.org/abs/2310.15200), arXiv:2310.15200, 2023 |
| RAM (basis of RAM++) | Tagging objects in the photo | Zhang et al., [Recognize Anything: A Strong Image Tagging Model](https://arxiv.org/abs/2306.03514), arXiv:2306.03514, 2023 |
| Grounding DINO (`grounding-dino-tiny`) | Drawing a box around each object | Liu et al., [Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection](https://arxiv.org/abs/2303.05499), arXiv:2303.05499, 2023 |
| Segment Anything (`sam-vit-base`) | Outlining each object | Kirillov et al., [Segment Anything](https://arxiv.org/abs/2304.02643), arXiv:2304.02643, 2023 |
| Qwen3-VL (`qwen3-vl:8b-instruct`) | Reading brand, model and color, and writing disposal explanations | Bai et al., [Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631), arXiv:2511.21631, 2025 |
| PP-OCRv6, through [RapidOCR](https://github.com/RapidAI/RapidOCR) | Checking model names against text in the photo | Zhang et al., [PP-OCRv6: From 1.5M to 34.5M Parameters, Surpassing Billion-Scale VLMs on OCR Tasks](https://arxiv.org/abs/2606.13108), arXiv:2606.13108, 2026 |

The tagging, box and outline pipeline follows Ren et al.,
[Grounded SAM: Assembling Open-World Models for Diverse Visual Tasks](https://arxiv.org/abs/2401.14159),
arXiv:2401.14159, 2024. OCR toolkit: Cui et al.,
[PaddleOCR 3.0 Technical Report](https://arxiv.org/abs/2507.05595), arXiv:2507.05595, 2025.

### Optional

| Model | Used for | Citation |
| --- | --- | --- |
| Qwen2-VL (`Qwen2-VL-2B-Instruct`) | The classifier's `fast` preset | Wang et al., [Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](https://arxiv.org/abs/2409.12191), arXiv:2409.12191, 2024 |
| SAM 2 | Alternative outlining step | Ravi et al., [SAM 2: Segment Anything in Images and Videos](https://arxiv.org/abs/2408.00714), arXiv:2408.00714, 2024 |
| Nomic Embed (`nomic-embed-text`) | Vector search in the disposal guidance | Nussbaum et al., [Nomic Embed: Training a Reproducible Long Context Text Embedder](https://arxiv.org/abs/2402.01613), arXiv:2402.01613, 2024 |

Each model has its own license. Check it before you redistribute the model weights.

## Disclaimer

The guidance reduces risk but cannot guarantee that all personal information is removed.

## License

[MIT](LICENSE)
