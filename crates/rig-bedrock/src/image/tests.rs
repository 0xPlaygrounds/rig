use super::*;

#[test]
fn encodes_non_square_request_with_escaped_prompt_and_exact_field_order() -> Result<(), EncodeError>
{
    let wire = Images::new(AMAZON_NOVA_CANVAS);
    let request = ImageGenerationRequest::new("a \"fox\" \\ line1\nline2")
        .width(1024)
        .height(768);
    let encoded = wire.encode(request, Mode::Unary)?;
    assert_eq!(encoded.model, AMAZON_NOVA_CANVAS);
    assert_eq!(
        encoded.body,
        r#"{"taskType":"TEXT_IMAGE","textToImageParams":{"text":"a \"fox\" \\ line1\nline2"},"imageGenerationConfig":{"quality":"standard","numberOfImages":1,"height":768,"width":1024}}"#
    );
    Ok(())
}
