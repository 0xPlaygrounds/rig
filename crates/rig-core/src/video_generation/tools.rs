use schemars::{JsonSchema, schema_for};
use serde::Deserialize;
use serde_json::Value;

use crate::{
    completion::ToolAnnotations,
    tool::{Tool, ToolContext, ToolExecutionError},
};

use super::{VideoClient, VideoError, VideoProvider, VideoRequest, VideoStatus, VideoTask};

/// Arguments for the `generate_video` tool.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct GenerateVideoArgs {
    /// Provider that should generate the video.
    pub provider: VideoProvider,
    /// Prompt and optional generation settings.
    pub request: VideoRequest,
}

/// Submit a video generation task and return the handle needed to check it.
#[derive(Clone)]
pub struct GenerateVideo(pub(super) VideoClient);

impl Tool for GenerateVideo {
    const NAME: &'static str = "generate_video";
    type Args = GenerateVideoArgs;
    type Output = VideoTask;
    type Error = VideoError;

    fn description(&self) -> String {
        "Submit a paid text-to-video or first-frame-to-video task. Return the task handle for the check_video tool.".into()
    }

    fn parameters(&self) -> Value {
        schema_for!(GenerateVideoArgs).to_value()
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations {
            read_only_hint: Some(false),
            destructive_hint: Some(false),
            idempotent_hint: Some(false),
            open_world_hint: Some(true),
            ..ToolAnnotations::default()
        }
    }

    fn map_error(&self, error: VideoError) -> ToolExecutionError {
        tool_error(error)
    }

    async fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> Result<VideoTask, VideoError> {
        self.0.submit(args.provider, args.request).await
    }
}

/// Read the current task state and the hosted video URLs after completion.
#[derive(Clone)]
pub struct CheckVideo(pub(super) VideoClient);

impl Tool for CheckVideo {
    const NAME: &'static str = "check_video";
    type Args = VideoTask;
    type Output = VideoStatus;
    type Error = VideoError;

    fn description(&self) -> String {
        "Check a video generation task using its complete handle. A successful task includes expiring video URLs.".into()
    }

    fn parameters(&self) -> Value {
        schema_for!(VideoTask).to_value()
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations {
            read_only_hint: Some(true),
            open_world_hint: Some(true),
            ..ToolAnnotations::default()
        }
    }

    fn map_error(&self, error: VideoError) -> ToolExecutionError {
        tool_error(error)
    }

    async fn call(
        &self,
        _context: &mut ToolContext,
        task: Self::Args,
    ) -> Result<VideoStatus, VideoError> {
        self.0.status(&task).await
    }
}

fn tool_error(error: VideoError) -> ToolExecutionError {
    match &error {
        VideoError::Invalid(_) | VideoError::Unconfigured(_) => {
            ToolExecutionError::invalid_args(error.to_string()).with_source(error)
        }
        _ => ToolExecutionError::from_error(error),
    }
}
