# Local voice activity detection

This native-only example implements `rig_core::live::SpeechDetector` with Silero ONNX.
It replaces the prerelease `rig-vad` package and the `rig` facade's `vad` feature.
Applications can implement the trait directly and send the resulting marks to a
live session with `LiveMedia::Activity`.

Download the [Silero v5 model](https://github.com/snakers4/silero-vad/raw/v5.1.2/src/silero_vad/data/silero_vad.onnx)
and run from the repository root:

```sh
cargo run -p vad_marks -- /path/to/silero_vad.onnx examples/vad_marks/tests/fixtures/three_phrases_16k.wav
```

The example verifies the model checksum and prints activity marks for a 16 kHz
mono 16-bit PCM WAV file. The default `download-binaries` feature downloads
prebuilt ONNX Runtime libraries at build time.
