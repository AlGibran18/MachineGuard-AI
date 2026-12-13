"""Identity and source of the AI4I benchmark file used by MachineGuard."""

from pathlib import Path


DEFAULT_DATA_PATH = Path("data/raw/ai4i2020.csv")
BENCHMARK_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
UCI_ARCHIVE_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i%2B2020%2Bpredictive%2Bmaintenance%2Bdataset.zip"
)
