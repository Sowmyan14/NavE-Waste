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
  recognition and the guidance step)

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
### To increase speed by hosting qwen3-vl:8b-instruct on OpenRouter:

Set these in your shell or in a `.env` file in the repository root. Never commit `.env`.

| Variable | Purpose |
| --- | --- |
| `EC_VLM` | `local` (default) or `openrouter` |
| `OPENROUTER_KEY` | API key, required when `EC_VLM=openrouter` |
| `OLLAMA_URL` | Address of a local Ollama server, if not the default |
| `EWASTE_RAG_NO_MODEL` | `1` runs the guidance step without a language model |
| `EC_USE_FAKES` | `1` replaces the models with fakes |

With `EC_VLM=openrouter`, your photo and cropped parts of it are sent to OpenRouter.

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

## Disclaimer

The guidance reduces risk but cannot guarantee that all personal information is removed.

## License

[MIT](LICENSE)
