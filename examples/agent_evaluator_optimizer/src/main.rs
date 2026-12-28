use rig::prelude::*;
use rig::providers::openai::{GPT_4O, OpenAI};

use schemars::JsonSchema;
use serde::Deserialize;

#[derive(Deserialize, JsonSchema)]
struct Evaluation {
    evaluation_status: EvalStatus,
    feedback: String,
}

#[derive(Deserialize, JsonSchema)]
enum EvalStatus {
    Pass,
    NeedsImprovement,
    Fail,
}

const TASK: &str = "Implement a Stack with:
1. push(x)
2. pop()
3. getMin()
All operations should be O(1).
";

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // One model serves both agents: erase it once, clone the handle.
    let model = OpenAI::from_env()?.completion(GPT_4O).erase();

    let generator = model
        .clone()
        .instruct(
            "
            Your goal is to complete the task based on <user input>. If there are feedback
            from your previous generations, you should reflect on them to improve your solution

            Output your answer concisely in the following format:

            Thoughts:
            [Your understanding of the task and feedback and how you plan to improve]

            Response:
            [Your code implementation here]
        ",
        )
        .build();

    let evaluator = AgentBuilder::new(model)
        .extractor::<Evaluation>()
        .append_preamble("
            Evaluate this following code implementation for:
            1. code correctness
            2. time complexity
            3. style and best practices

            You should be evaluating only and not attempting to solve the task.

            Only output \"PASS\" if all criteria are met and you have no further suggestions for improvements.

            Provide detailed feedback if there are areas that need improvement. You should specify what needs improvement and why.

            Only output JSON.
        ");

    let mut prompt = TASK.to_owned();
    loop {
        let response = generator.prompt(prompt).await?.output();
        let evaluation = evaluator
            .extract(format!("{TASK}\n\n{response}"))
            .await?
            .output;
        if let EvalStatus::Pass = evaluation.evaluation_status {
            println!("Response: {response}");
            return Ok(());
        }
        prompt = format!("{TASK}\n\n{}", evaluation.feedback);
    }
}
