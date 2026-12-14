#[derive(Clone, Copy, Default)]
enum Input {
    #[default]
    Blind,
    Shared,
}

struct Branch {
    role: String,
    input: Input,
}

impl Branch {
    fn new(role: &str, input: Input) -> Self {
        Self {
            role: role.to_owned(),
            input,
        }
    }

    fn review(
        &self,
        evidence: &str,
        shared: &rig_host::Report,
    ) -> Result<rig_host::Report, rig_host::ToolError> {
        let mut prompt =
            format!("Did the change help? Give a short verdict.\nObservation: {evidence}");
        if let Input::Shared = self.input {
            prompt.push_str("\nBaseline: ");
            prompt.push_str(&shared.text);
            return rig_host::delegate_with_inputs(&self.role, &prompt, &[shared]);
        }
        rig_host::delegate_with_inputs(&self.role, &prompt, &[])
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut branches = plan()?;
    branches.sort_by(|a, b| a.role.cmp(&b.role));
    let [left, right] = branches.as_slice() else {
        return Err(format!("expected two reviewers, got {}", branches.len()).into());
    };
    if left.role != "left" || right.role != "right" {
        return Err(format!(
            "expected left and right, got {:?} and {:?}",
            left.role, right.role
        )
        .into());
    }
    if !matches!(left.input, Input::Shared) {
        return Err("left requires a shared baseline".into());
    }

    let shared =
        rig_host::delegate_with_inputs("shared", "Report the baseline success rate: 8 of 10.", &[])
            .map_err(|_| "shared: no final report")?;
    let reports = std::thread::scope(|scope| {
        let a = scope.spawn(|| left.review("LEFT_ONLY: 9 of 10", &shared));
        let b = right.review("RIGHT_ONLY: 7 of 10", &shared);
        [
            a.join()
                .unwrap_or_else(|_| Err(rig_host::ToolError::Unreachable("left stopped".into()))),
            b,
        ]
    });
    let mut incomplete = false;
    for (branch, result) in branches.iter().zip(reports) {
        match result {
            Ok(report) => println!("{}: {}", branch.role, report.text),
            Err(_) => {
                println!("{}: no final report", branch.role);
                incomplete = true;
            }
        }
    }
    if incomplete {
        return Err("incomplete review".into());
    }
    Ok(())
}
