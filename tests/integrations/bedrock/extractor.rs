//! AWS Bedrock extractor smoke tests inspired by the provider extractor tests.

use rig::message::Message;

use super::{
    BEDROCK_COMPLETION_MODEL, client,
    support::{SmokePerson, assert_extractor_smoke, assert_person},
};

#[tokio::test]
#[ignore = "requires AWS credentials and Bedrock model access"]
async fn extractor_smoke() {
    let extractor = client().extractor::<SmokePerson>(BEDROCK_COMPLETION_MODEL);

    assert_extractor_smoke(extractor).await;
}

#[tokio::test]
#[ignore = "requires AWS credentials and Bedrock model access"]
async fn extractor_with_chat_history_smoke() {
    let extractor = client().extractor::<SmokePerson>(BEDROCK_COMPLETION_MODEL);

    let response = extractor
        .extract("The text is about Ada Lovelace, a mathematician.")
        .history(vec![Message::user(
            "Extract the person's name and job from the next message.",
        )])
        .await
        .expect("extractor request with chat history should succeed");

    assert_person(&response);
}
