//! Submit or resume a video generation task without an LLM or a chat session.

use std::env::args;

use anyhow::{Result, bail};
use rig_core::client::env::{optional, required};
use rig_core::providers::{ark::ArkConfig, bailian::BailianConfig};
use rig_core::video_generation::{
    GenerateVideoArgs, VideoClient, VideoCredentials, VideoProvider, VideoTask,
};

fn connect(provider: VideoProvider) -> Result<VideoClient> {
    let (base_var, model_var, token_var, access_var, secret_var) = match provider {
        VideoProvider::Ark => {
            let model_id = optional("ARK_VIDEO_MODEL_ID")?;
            return Ok(ArkConfig::from_env()?.client().video(model_id.as_deref())?);
        }
        VideoProvider::Wan => {
            let model_id = optional("DASHSCOPE_MODEL_ID")?;
            let mut config = BailianConfig::new(required("DASHSCOPE_API_KEY")?);
            if let Some(base_url) = optional("DASHSCOPE_BASE_URL")? {
                config.video_base_url = Some(base_url);
            } else {
                config = config.with_workspace(&required("DASHSCOPE_WORKSPACE_ID")?)?;
            }
            return Ok(config.client().video(model_id.as_deref())?);
        }
        VideoProvider::Jimeng => (
            "JIMENG_BASE_URL",
            "JIMENG_MODEL_ID",
            "JIMENG_API_KEY",
            "VOLCENGINE_ACCESS_KEY",
            "VOLCENGINE_SECRET_KEY",
        ),
        VideoProvider::Kling => (
            "KLING_BASE_URL",
            "KLING_MODEL_ID",
            "KLING_API_KEY",
            "KLING_ACCESS_KEY",
            "KLING_SECRET_KEY",
        ),
    };
    let base_url = optional(base_var)?
        .or_else(|| provider.default_base_url().map(str::to_owned))
        .ok_or_else(|| anyhow::anyhow!("set {base_var}"))?;
    let model_id = optional(model_var)?;
    let credentials = match optional(token_var)? {
        Some(token) => VideoCredentials::Bearer(token),
        None => VideoCredentials::access_key(required(access_var)?, required(secret_var)?),
    };
    Ok(VideoClient::new().with_endpoint(provider, &base_url, model_id.as_deref(), credentials)?)
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let mut args = args().skip(1);
    let (Some(command), Some(json), None) = (args.next(), args.next(), args.next()) else {
        bail!("usage: domestic_video_generation <submit|status> '<JSON arguments>'");
    };
    let output = match command.as_str() {
        "submit" => {
            let args: GenerateVideoArgs = serde_json::from_str(&json)?;
            let task = connect(args.provider)?
                .submit(args.provider, args.request)
                .await?;
            serde_json::to_string_pretty(&task)?
        }
        "status" => {
            let task: VideoTask = serde_json::from_str(&json)?;
            let status = connect(task.provider)?.status(&task).await?;
            serde_json::to_string_pretty(&status)?
        }
        _ => bail!("expected submit or status"),
    };
    println!("{output}");
    Ok(())
}
