fn plan() -> Result<Vec<Branch>, Box<dyn std::error::Error>> {
    Ok(vec![
        Branch::new("left", Input::Shared),
        Branch::new("right", Input::Shared),
    ])
}
