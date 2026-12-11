# rig-vad

Local Silero ONNX voice activity detection implementing `rig_core::live::SpeechDetector`.

`rig-vad` spawns no background threads and reads no hardcoded model path. Callers supply the Silero ONNX model file path (or raw bytes) and choose where to run `push`, then feed the emitted `rig_core::live::Activity` marks straight into a live session (`LiveMedia::Activity`).

## Example

```rust,no_run
use std::time::Duration;
use rig_core::live::{SpeechDetector, TrackAt};
use rig_vad::{Silero, SileroConfig};

# fn run(model_path: &std::path::Path, pcm_20ms: &[i16]) -> Result<(), rig_vad::VadError> {
let mut vad = Silero::from_file(model_path, SileroConfig::default())?;
let marks = vad.push(pcm_20ms, TrackAt(Duration::ZERO));
for mark in marks {
    println!("{mark:?}");
}
# Ok(())
# }
```

## Features

- `download-binaries` (default): downloads prebuilt ONNX Runtime libraries at build time.
- `load-dynamic`: dynamically loads `libonnxruntime` at runtime (disable default features and enable `load-dynamic`).
