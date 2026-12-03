//! Send a native Ark Seed Audio request and print the returned asset links.

use std::env::args;

use anyhow::{Result, bail};
use rig_core::{
    client::env::optional,
    providers::ark::{ArkConfig, audio::SeedAudioRequest},
};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let mut args = args().skip(1);
    let (Some(json), None) = (args.next(), args.next()) else {
        bail!("usage: ark_audio_generation '<JSON request>'");
    };
    let request: SeedAudioRequest = serde_json::from_str(&json)?;
    let model = optional("ARK_AUDIO_MODEL_ID")?;
    let ark = ArkConfig::from_env()?.client();
    let response = ark.audio(model.as_deref()).call(request).await?;
    println!("{}", serde_json::to_string_pretty(&response)?);
    Ok(())
}
