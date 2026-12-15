use anyhow::Result;
use rig::integrations::cli_chatbot::ChatBot;
use rig::prelude::*;
use rig::providers::openai::{GPT_4O, OpenAI};
use serde::Deserialize;
use serde_json::json;

// Define a wrapper around an agent so that it can be provided to another agent
// as a tool
struct TranslatorTool(Agent);

// The input that will be sent to the translator agent from the main agent
#[derive(Deserialize)]
struct TranslatorArgs {
    prompt: String,
}

impl Tool for TranslatorTool {
    const NAME: &'static str = "translator";

    type Error = PromptError;

    type Args = TranslatorArgs;
    type Output = String;

    fn description(&self) -> String {
        "Translate any text to English. If already in English, fix grammar and syntax issues."
            .to_string()
    }

    fn parameters(&self) -> serde_json::Value {
        json!({
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "The text to translate to English"
                }
            },
            "required": ["prompt"]
        })
    }

    async fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        let translated = self.0.chat(args.prompt, &mut Vec::new()).await?.output();
        println!("Translated prompt: {translated}");
        Ok(translated)
    }
}

/// A multi agent application that consists of two components:
/// an agent specialized in translating prompt into english and a simple GPT-4 model.
/// When provided with a prompt in a language besides english, the application will use
/// the translator agent to translate the prompt in english, before answering it with GPT-4.
/// The answer in english is returned.
#[tokio::main]
async fn main() -> Result<()> {
    let model = OpenAI::from_env()?.completion(GPT_4O).erase();

    let translator_agent = model
        .clone()
        .instruct(
            "You are a translator assistant that will translate any input text into english. \
            If the text is already in english, simply respond with the original text but fix any mistakes (grammar, syntax, etc.).",
        )
        .build();

    let multi_agent_system = model
        .instruct(format!(
            "You are a helpful assistant that can work with text in any language. \
            When you receive input that is not in English, or contains grammatical errors \
            use the {} tool first to ensure proper English, then provide your response. \
            Always show both the translated text and your final response.",
            TranslatorTool::NAME
        ))
        .tool(TranslatorTool(translator_agent))
        .build();

    // Spin up a CLI chatbot using the multi-agent system
    ChatBot::new(multi_agent_system).max_turns(2).run().await?;

    Ok(())
}
