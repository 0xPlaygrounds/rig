# Video generation with Ark, Jimeng, Kling, and Wan

The example submits a text or first-frame request and prints a task handle. Save
the handle to query the task from a later process. A successful query prints
the provider's video URLs. The URLs expire, so save the video while they work.

Configure the environment variables for the provider you want to use.

| Provider | Model | Environment |
| --- | --- | --- |
| `ark` | [Ark Seedance 2.5](https://console.volcengine.com/ark/region%3Acn-beijing/docs/seedance-2-5) | `ARK_API_KEY` |
| `jimeng` | [Jimeng Video 3.0 Pro](https://docs.volcengine.com/docs/jimeng-ai/jimeng-ai-video-generation-30-pro-interface-documentation?lang=zh) | `VOLCENGINE_ACCESS_KEY`, `VOLCENGINE_SECRET_KEY` |
| `kling` | [Kling Video 3.0](https://docs.qingque.cn/d/home/eZQDkhg4h2Qg8SEVSUTBdzYeY?identityId=1oEG9JKKMFv) | `KLING_ACCESS_KEY`, `KLING_SECRET_KEY` |
| `wan` | [Wan 3.0](https://help.aliyun.com/zh/model-studio/wan3-video-generation-api-reference) | `DASHSCOPE_API_KEY`, `DASHSCOPE_WORKSPACE_ID` for the Beijing region |

### Custom endpoints and model IDs

Each provider can use a custom model ID and an HTTP(S) base URL. Set the
variables for the provider used in the request.

| Provider | Model override | Base URL override | Bearer key |
| --- | --- | --- | --- |
| `ark` | `ARK_VIDEO_MODEL_ID` | `ARK_VIDEO_BASE_URL` | `ARK_API_KEY` |
| `jimeng` | `JIMENG_MODEL_ID` | `JIMENG_BASE_URL` | `JIMENG_API_KEY` |
| `kling` | `KLING_MODEL_ID` | `KLING_BASE_URL` | `KLING_API_KEY` |
| `wan` | `DASHSCOPE_MODEL_ID` | `DASHSCOPE_BASE_URL` | `DASHSCOPE_API_KEY` |

For Ark, set the native API root, normally ending in `/api/v3`. For Jimeng,
set the exact request URL before the `Action` and `Version` query
parameters. For Kling, include the prefix that serves `/text2video` and
`/image2video`, normally ending in `/v1/videos`. For Wan, include the prefix
that serves `/services/aigc/video-generation/video-synthesis` and `/tasks`,
normally ending in `/api/v1`. With `DASHSCOPE_BASE_URL` set, the workspace ID
is optional.

The Jimeng and Kling Bearer keys take precedence over their access-key pairs.
A relay must use the selected provider's routes, request fields, and responses.
Reuse the endpoint and account for status queries. Jimeng also needs the model
ID used at submission.

For example, configure a Kling-compatible relay using the hostname and model
ID it supplies. Set `KLING_API_KEY` in the environment to the relay's key.

```sh
export KLING_BASE_URL='https://relay.example/kling/v1/videos'
export KLING_MODEL_ID='my-kling-model'
```

Run the following from the repository root. The submit command can incur charges.

```sh
cargo run -q -p domestic_video_generation -- submit \
  '{"provider":"kling","request":{"prompt":"雨后的街道，镜头缓慢向前推进","duration_seconds":5,"aspect_ratio":"9:16"}}' \
  > video-task.json

cargo run -q -p domestic_video_generation -- status "$(cat video-task.json)"
```

For first-frame generation, add `first_frame_url` to the request. It must be an
HTTP(S) URL reachable by the provider. Omit `aspect_ratio` for Jimeng and Kling
when using a first frame. Ark Seedance 2.5 uses the adaptive ratio for first-frame
jobs. If the status is `queued` or `running`, run the status
command again later using the same task file.

A Rig application can call `VideoClient::submit` and `VideoClient::status`
directly. Configure a custom route with `VideoClient::with_endpoint`.

```rust,ignore
use rig_core::video_generation::{VideoClient, VideoCredentials, VideoProvider};

let video_client = VideoClient::new().with_endpoint(
    VideoProvider::Kling,
    "https://relay.example/kling/v1/videos",
    Some("my-kling-model"),
    VideoCredentials::Bearer(std::env::var("KLING_API_KEY")?),
)?;
```

To expose both operations to an agent, add the tools to an existing
`AgentBuilder` using a configured `video_client`.

```rust,ignore
let agent = builder
    .tool(video_client.generate_tool())
    .tool(video_client.status_tool())
    .build();
```

### Ark and Model Studio clients

The Ark and Model Studio clients build OpenAI Chat Completions, Anthropic
Messages, and native video jobs on the same HTTP transport and credentials.
Each protocol has its own API root. Text and video model IDs are supplied
independently.

```rust,ignore
use rig_core::providers::{ark::ArkConfig, bailian::BailianConfig};

let ark = ArkConfig::from_env()?.client();
let ark_chat = ark.chat("my-ark-text-model");
let ark_messages = ark.messages("my-ark-text-model");
let seedance = ark.video(None)?;

let bailian = BailianConfig::from_env()?.client();
let qwen_chat = bailian.chat("my-bailian-text-model");
let qwen_messages = bailian.messages("my-bailian-text-model");
let wan = bailian.video(Some("wan3.0-video"))?;
```

Ark reads `ARK_OPENAI_BASE_URL` and `ARK_ANTHROPIC_BASE_URL` for text.
Model Studio reads `DASHSCOPE_OPENAI_BASE_URL` and
`DASHSCOPE_ANTHROPIC_BASE_URL`. Set `DASHSCOPE_WORKSPACE_ID` to use a Beijing
workspace for all three protocols. Existing `wan` task handles retain their
serialized provider name. The video example also accepts `bailian` as input.
