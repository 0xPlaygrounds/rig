# Ark Seed Audio 1.5

Seed Audio runs a synchronous Ark content-generation request and returns
temporary audio, video, and subtitle download URLs. Use a model-enabled Ark
API key in `ARK_API_KEY`. The example defaults to
`doubao-seed-audio-1-5-261128`. Set `ARK_AUDIO_MODEL_ID` to use another
model or endpoint ID, and `ARK_AUDIO_BASE_URL` to use another native API
root. The default Beijing root ends in `/api/v3`.

## Generate an audio clip

Run the following from the repository root. The command submits a billable
request.

```sh
cargo run -q -p ark_audio_generation -- \
  '{"content":[{"type":"text","text":"屋檐落下轻柔的雨声，几秒后响起一声清脆的风铃。"}],"output_format":"mp3"}'
```

The JSON argument is the native request body with the model selected by the
client. It accepts the documented content roles, output format, audio
settings, dubbing settings, additional outputs, and watermark. The program
prints the result JSON, including each link under `content.audios`.
Request `video_url` or a subtitle format in `include` for tasks that
support those outputs. The returned links expire.

## Use the Rust client

```rust,ignore
use rig_core::providers::ark::{ArkConfig, audio::SeedAudioRequest};

let ark = ArkConfig::from_env()?.client();
let seed_audio = ark.audio(None);
let generated = seed_audio
    .call(SeedAudioRequest::text("Gentle rain and a bell"))
    .await?;
let tracks = seed_audio
    .call(SeedAudioRequest::separate("Separate dialogue and music", audio_url))
    .await?;
let mut dub = SeedAudioRequest::dub(video_url, "fr");
dub.include = vec!["video_url".into(), "subtitles.srt".into()];
let dubbed = seed_audio.call(dub).await?;
```

Use `with_reference_audio`, `with_reference_image`, or
`with_reference_video` on a text request for reference generation.
Set `dubbing_config` to add a custom subtitle or glossary. See the
[Ark API reference](https://docs.volcengine.com/docs/ark/generate-audio-api?lang=zh)
for the supported input combinations and parameters.
