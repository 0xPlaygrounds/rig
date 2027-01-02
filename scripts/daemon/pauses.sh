#!/usr/bin/env bash
# How often a sentence of people who read is cut, and how soon it is sent, for some pauses.
# It needs speech.sh's server.
set -euo pipefail
: "${GITHUB_ACTIONS:?}"
export SPEECH_CLIPS=${SPEECH_CLIPS:-$PWD/target/speech/clips} SPEECH_URL=http://127.0.0.1:18080/v1
if [ ! -d "$SPEECH_CLIPS" ]; then
  mkdir -p "$SPEECH_CLIPS"
  python3 -m venv /tmp/py && /tmp/py/bin/pip install -q pandas pyarrow soundfile
  curl -sSfL -o /tmp/read.parquet "https://huggingface.co/api/datasets/hf-internal-testing/librispeech_asr_dummy/parquet/clean/validation/0.parquet"
  /tmp/py/bin/python - <<'PY'
import io, os, pandas, soundfile
# LibriSpeech, people reading books, CC BY 4.0. The first 30 of 3 to 15 seconds.
kept = 0
for row in pandas.read_parquet('/tmp/read.parquet').itertuples():
    sound, rate = soundfile.read(io.BytesIO(row.audio['bytes']), dtype='int16')
    if 3 <= len(sound) / rate <= 15 and kept < 30:
        soundfile.write(f"{os.environ['SPEECH_CLIPS']}/{kept:02}.wav", sound, rate, subtype='PCM_16')
        kept += 1
print('recordings', kept)
PY
fi
cp Cargo.lock plugins/rig-voice/Cargo.lock
cargo test --manifest-path plugins/rig-voice/Cargo.toml --target-dir target/voice --lib -- --ignored --nocapture measure_the_pauses
