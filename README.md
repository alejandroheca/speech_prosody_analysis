# Prosodic features

Utterance-level prosodic features of speech recordings: speeches, sermons,
interviews, and debates. This is one of two parallel repositories of the same
project, to be used together with the crowd-reaction classifier in
[chymaera96/crowd_reaction_analysis](https://github.com/chymaera96/crowd_reaction_analysis).

The pipeline takes a recording (`.flac` recommended; `.wav` also accepted) and:

1. denoises the speech, separating the speaker's voice from the crowd and
   background;
2. transcribes the speech word by word, labelling
   who speaks when in multi-speaker recordings;
3. estimates speech quality (PESQ, by TorchAudio-Squim, on the denoised
   speech): one score per recording from a random sample of its speech
   chunks (recording metadata), or, by default, one score per chunk and per
   sentence (a column of the feature tables, e.g. as a control);
4. in recordings with an active crowd (`ACTIVE_CROWD = 1`), detects crowd
   reactions with the CNN of
   [crowd_reaction_analysis](https://github.com/chymaera96/crowd_reaction_analysis);
5. computes prosodic features for every speech chunk and for every sentence
   (one table each), on their voiced parts only: the eGeMAPS set, plus
   rhythm measures not in eGeMAPS (number of words, speech rate, and the
   duration of the gap after it).

For recordings with an active crowd, it also measures the crowd's loudness in
the gaps where the CNN detects a reaction: the loudness of the separated crowd
track in the gap after each chunk or sentence and, for sentences, summed over
the sentence's inner pauses and its end.

Before any feature is computed, the speech and crowd tracks are divided by the
99th percentile of the absolute amplitude of the original recording (one value
per recording, since both come from the same microphone), so features are
comparable across recordings with different gain.

The output is one table per recording, with one row per chunk or sentence,
and a summary table with one row per processed recording.

## Installation

Run commands from the repository root. The pipeline uses two Conda
environments: `crowd_audio` for steps 1 and 5, and `crowd_transcribe` for
steps 2 to 4.

```
conda env create -f envs/crowd_audio.yml
conda env create -f envs/crowd_transcribe.yml
```

Step 4 uses the CNN–TCN package installed by `crowd_transcribe.yml`.
Its weights download automatically on first use; no separate checkout is needed.

## Models

Download `gtcrn_simple.onnx` into `models/`. It is the 16 kHz model in the
`16k/` folder of [SpeechDenoiser](https://github.com/yuyun2000/SpeechDenoiser),
an ONNX export of [GTCRN](https://github.com/Xiaobin-Rong/gtcrn). Silero VAD,
WhisperX, and pyannote download automatically on first use.

Diarization requires a Hugging Face token. Accept the terms of
[pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1),
then set the token in your shell rather than in the code:

```
export HF_TOKEN=hf_...
```

The token is only needed when at least one recording has
`DIARIZATION_NEEDED = 1`.

## Data

Arrange the data as follows:

```
data/
  recordings.xlsx
  audio/raw/*.flac
```

Name each recording with the speaker's identifier as a prefix, followed by an
underscore: `shelton_1965_kkk_meeting.wav`, `mlk_1963_dream.wav`. The prefix
(everything before the first `_`) is the speaker's name in the transcripts and
the features table: every word of a single-speaker recording gets it, and so
does the target speaker of a diarized recording (see the speaker marks below).

Recordings can be `.flac` (recommended) or `.wav`. The metadata file can be `.xlsx` or
`.csv`, with one row per recording. Every step processes the recordings listed
in it; recordings without audio are reported and skipped. The pipeline only
reads this file. It uses these columns:

| Column | Values | Step | Meaning |
|---|---|---|---|
| `FILENAME` | e.g. `mlk_1963_dream.wav` | all | Audio file name in `data/audio/raw/`. The name without extension names every output; its prefix up to the first `_` is the speaker's name. |
| `DIARIZATION_NEEDED` | 1 / 0 | 2 | 1: several people speak (interview, debate, Q&A). The recording is diarized, and each word gets the speaker whose turn overlaps it most (`SPEAKER_00`, `SPEAKER_01`, ...); a word outside every turn gets `UNKNOWN`. 0: every word gets the speaker's name from the file name. |
| `ACTIVE_CROWD` | 1 / 0 | 4, 5 | 1: an audience reacts to the speaker, so the crowd is detected (step 4) and its loudness is measured in the gaps between chunks or sentences (step 5). 0: the gaps contain other speakers or silence, and the crowd columns stay empty. |
| `ONSET_S1`, `OFFSET_S1`, `ONSET_S2`, `OFFSET_S2` | seconds | 2 | Optional, for diarized recordings. One or two stretches where only the target speaker talks. The diarization speaker that talks most within them gets the speaker's name from the file name; the other voices keep their `SPEAKER_xx` labels. Leave both cells of a pair empty if unused. |

`1`, `yes`, `y`, and `true` count as 1; any other value, including an empty
cell, counts as 0. See `data/README.md` for how to choose the speaker marks.
Set `CROWD_DATA_DIR`, `CROWD_AUDIO_METADATA` and `CROWD_RAW_AUDIO_DIR` to use
another data folder, metadata file or audio folder (`data/audio/raw/` by
default; subfolders are searched too). Column names and all other paths and
parameters are in `prosodic_features/config.py`.

## Running the pipeline

Run the five steps in order:

```
./run_all.sh
```

To run one step at a time, activate its environment first:

```
conda activate crowd_audio
python 01_separate.py
conda activate crowd_transcribe
python 02_transcribe.py
python 03_quality.py
python 04_crowd_detection.py
conda activate crowd_audio
python 05_features.py
```

| Step | Script | What it does |
|---|---|---|
| 1 | `01_separate.py` | Splits each recording into speech (GTCRN speech enhancement) and crowd (the original minus the speech), mono 16 kHz. |
| 2 | `02_transcribe.py` | Finds speech chunks (Silero VAD), transcribes and word-aligns the whole recording in one pass (WhisperX), fits the words to the chunks (each chunk's first and last word kept inside it), and assigns each word a speaker. No sentence wrangling: sentences are built in step 5. Recordings with `DIARIZATION_NEEDED = 1` are diarized first (pyannote), and the target speaker is identified from the speaker marks. |
| 3 | `03_quality.py` | Estimates speech quality on the denoised speech of step 1, without a reference: PESQ from 1 (bad) to 4.5 (excellent), by TorchAudio-Squim. With `SQUIM_N_CHUNKS = None` (default), every chunk and sentence is scored on its own voiced pieces and saved in `data/derived/quality/` (step 5 adds it as a `speech_quality` column per row); with a number, that many speech chunks (Silero VAD) are drawn at random and one score per recording is written to `recordings_done.csv`. Needs the denoised speech, the step-2 transcript (per-row mode) and the original recording (whose file name keys `recordings_done.csv`). |
| 4 | `04_crowd_detection.py` | In recordings with `ACTIVE_CROWD = 1`, runs the crowd-reaction CNN (CNN-TCN, crowd-event head) on the original recording and saves all its crowd regions, each with its mean probability. Which regions count as crowd reactions is decided in step 05 (`CROWD_MIN_MEAN_SCORE`, 0.8). |
| 5 | `05_features.py` | Builds the sentences from the transcript's words (`prosodic_features/sentences.py`: abbreviations written out and ellipses turned into commas, then a sentence ends at . ? ! or at a change of speaker, where it gets a "."; no pause rule) and writes them as a label track. Normalizes the gain of the speech and crowd tracks, then computes, per chunk and per sentence (one table each), eGeMAPS (openSMILE) and speech rate on its voiced parts, and the duration and crowd loudness of its gaps. |

Each step skips recordings whose outputs already exist, so an interrupted run
can be restarted. `SEPARATE_N_WORKERS` and `FEATURES_N_WORKERS` in `config.py`
set how many recordings (step 1) and rows (step 5) are processed at once;
adapt them to your machine. To test on the start of each recording, set
`SEPARATE_MAX_SECONDS` and `TRANSCRIBE_MAX_SECONDS`.

The pipeline was developed on macOS (Apple silicon) with the package versions
in `envs/`. Diarization runs on the Apple GPU (`DIARIZATION_DEVICE = "mps"`)
and falls back to the CPU when needed.

On a cluster with PBS, `qsub run_prosody.pbs` runs the five steps on a GPU
node (`qsub -v DATA_SET=<subfolder> run_prosody.pbs` reads the recordings and
`recordings.xlsx` from `data/audio/raw/<subfolder>/`). It sets the devices
through environment variables that override `config.py`:
`CROWD_DIARIZATION_DEVICE`, `CROWD_WHISPER_DEVICE`, `CROWD_CNN_DEVICE`
(`cuda`) and `CROWD_WHISPER_COMPUTE_TYPE` (`float16`).

## Try the examples

`data/audio/examples/` holds two short recordings and their metadata file
(`recordings.csv`). Without your own `data/recordings.xlsx`, as right after
cloning, the pipeline runs on them:

| Recording | Length | What it shows |
|---|---|---|
| `reagan_1987_brandenburg_gate_speech_crowd_example.flac` | 38 s | A speech to an audience (`ACTIVE_CROWD = 1`): crowd detection and crowd features. One speaker, no diarization. |
| `warren_2013_banking_hearing_diarization_example.flac` | 68 s | A Senate hearing, Elizabeth Warren questioning a witness (`DIARIZATION_NEEDED = 1`): diarization, with speaker marks (1-12 s and 37-44 s) that name Warren's voice "warren". |

Both are public-domain recordings (US government works, from Wikimedia
Commons), mono 16 kHz FLAC. After the installation and models steps above,
and with `HF_TOKEN` set (for the diarization of the hearing), run:

```
./run_all.sh
```

The outputs go to `data/derived/` (see Outputs below), and
`recordings_done.csv` is written next to the metadata file. Once you add your
own `data/recordings.xlsx` and recordings in `data/audio/raw/`, the pipeline
runs on those instead.

## Outputs

```
data/
  audio/separated/denoised/pass01/denoised_<name>.flac   speech (step 1)
  audio/separated/noise/pass01/noise_<name>.flac         crowd (step 1)
  derived/diarization/                                   speaker turns, diarized recordings only (step 2)
  derived/transcripts/<name>.json                        WhisperX segments and words, with times and speakers (step 2)
  derived/transcripts/<name>_*.txt                       label tracks: chunks, words with their speaker (step 2)
  derived/features/<name>_sentences.txt                  label track: the final sentences, each with its speaker (step 5)
  derived/crowd_cnn/<name>_crowd_cnn.txt                 crowd regions, label track (step 4)
  derived/features/<name>_chunk_features.csv             one row per speech chunk (step 5)
  derived/features/<name>_sentence_features.csv          one row per sentence (step 5)
recordings_done.csv (next to recordings.xlsx)            one row per recording: speaker, duration,
                                                         diarized, speech_quality (steps 3, 5)
```

The `.txt` label tracks can be imported in Audacity, next to the audio, to
check the results by listening.

### Feature tables

Speech features use only the voiced parts of each row (its Silero chunks);
crowd features use the gaps after it. Columns empty on every row (e.g. the
crowd ones when `ACTIVE_CROWD = 0`) are left out.

| Column | Meaning |
|---|---|
| `start`, `end`, `speaker`, `text` | the chunk or sentence |
| `multi_speaker` | words of more than one speaker |
| `speech_quality` | speech quality (PESQ, 1–4.5): the row's own (default), or the recording's, same on every row (`SQUIM_N_CHUNKS` a number) |
| `sentence_end` / `n_chunks` | chunks: ends a sentence / sentences: number of chunks |
| `duration`, `n_words`, `word_rate` | voiced duration, words, words per second |
| `gap_duration`, `reaction_end` | the gap until the next row |
| `crowd_energy_end` | crowd loudness in the gap after the row |
| `crowd_energy_around` | sentences only: crowd loudness in the gaps inside and after the sentence |
| `crowd_energy_end_lag_rob` | crowd loudness of the reaction still going at the row's end or starting within 3 s after it, speech cut out |
| `crowd_energy_floor` | the recording's static: 10th percentile of the crowd loudness in the pauses without a crowd |
| `sp_<feature>` | the 88 eGeMAPS features of the speech |

`_rob` versions leave out 80 ms at each end of a gap. Crowd loudness counts
only in gaps where step 4 found a crowd reaction (0 otherwise), and is the
loudness above the recording's static: minus `crowd_energy_floor` (computed
per recording, from the pauses between speech chunks that no crowd region
overlaps), not below 0. Both audio
tracks are divided by the 99th percentile of the original recording's
amplitude, so recordings with different gain are comparable.

## Repository structure

```
01_separate.py, 02_transcribe.py,
03_quality.py, 04_crowd_detection.py,
05_features.py                                     the five steps
run_all.sh                                         runs them in order
envs/                                              Conda environments
models/                                            GTCRN model (not included)
data/                                              recordings and outputs (not included),
  audio/examples/                                  except two example recordings
prosodic_features/
  config.py            paths and parameters
  metadata.py          metadata file
  audio.py, labels.py, utils.py
  separation.py        step 1
  transcription.py     step 2: VAD, WhisperX, edge-word check
  diarization.py       step 2: pyannote
  speakers.py          step 2: speaker of each word and sentence
  speech_quality.py    step 3: speech quality (Squim)
  crowd_detection.py   step 4: crowd regions (CNN of crowd_reaction_analysis)
  sentences.py         step 5: sentences from the words (all sentence rules)
  segments.py          step 5: chunks or sentences and their voiced parts
  segment_features.py  step 5: all features of one chunk or sentence
  features/            step 5: one file per feature
```

## Acknowledgements

GTCRN ([Rong et al.](https://github.com/Xiaobin-Rong/gtcrn); ONNX export from
[SpeechDenoiser](https://github.com/yuyun2000/SpeechDenoiser)),
[Silero VAD](https://github.com/snakers4/silero-vad),
[WhisperX](https://github.com/m-bain/whisperX),
[pyannote.audio](https://github.com/pyannote/pyannote-audio),
[openSMILE](https://github.com/audeering/opensmile-python),
TorchAudio-Squim, and
[librosa](https://librosa.org).

## Citation

Hermida Carrillo, A. C., Bhattacharjee, A., & Benetos, E. (2026). [To the sound of
your applause: a signal processing approach to crowd-speaker communication in
political speeches.](https://spiral.imperial.ac.uk/entities/publication/29bbc09e-718a-4190-a838-fa276b371e9a) *UK and Ireland Speech (UKIS) Workshop*.
