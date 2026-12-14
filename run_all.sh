#!/usr/bin/env bash
# Runs the five steps in order. Needs the two conda environments (envs/)
# and, if any recording needs diarization, HF_TOKEN in the environment.
set -euo pipefail
cd "$(dirname "$0")"

# Without data/recordings.xlsx (e.g. a fresh clone), prosodic_features/config.py
# points every step to the two example recordings in data/audio/examples/
if [[ -z "${CROWD_AUDIO_METADATA:-}" && ! -f "${CROWD_DATA_DIR:-data}/recordings.xlsx" ]]; then
  echo "[run_all] no data/recordings.xlsx: running on the examples in data/audio/examples/"
fi

conda run --no-capture-output -n crowd_audio      python 01_separate.py
conda run --no-capture-output -n crowd_transcribe python 02_transcribe.py
conda run --no-capture-output -n crowd_transcribe python 03_quality.py
conda run --no-capture-output -n crowd_transcribe python 04_crowd_detection.py
conda run --no-capture-output -n crowd_audio      python 05_features.py
