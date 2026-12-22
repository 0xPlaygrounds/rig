//! Demonstrates a purely local, deterministic tool: exact unit conversion.
//! Requires `OPENAI_API_KEY` to run the agent; the conversion itself is a
//! pure function and is unit-tested below without network or a model call.
//! Run it to see the model delegate arithmetic it cannot do reliably itself
//! (exact conversion factors) to a typed `DynamicTool`.

use anyhow::Result;
use rig::ModelExt;
use rig::providers::openai::{GPT_4O, OpenAI};
use rig::tool::{DynamicTool, ToolExecutionError};

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct ConvertArgs {
    /// The numeric value to convert.
    value: f64,
    /// Source unit: mm, cm, m, km, in, ft, yd, mi, mg, g, kg, oz, lb,
    /// or a temperature: c, f, k.
    from: String,
    /// Target unit, in the same dimension as `from`.
    to: String,
}

#[derive(serde::Serialize)]
struct ConvertOutput {
    value: f64,
    from: String,
    to: String,
    result: f64,
}

/// A physical dimension a unit belongs to. Conversions only happen inside
/// one dimension.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Dimension {
    Length,
    Mass,
    Temperature,
}

/// Factor from a linear unit to its dimension's base unit (metre, kilogram).
/// Temperature is affine, not linear, so it is handled separately.
fn linear_unit(unit: &str) -> Option<(Dimension, f64)> {
    let (dimension, factor) = match unit {
        "mm" => (Dimension::Length, 0.001),
        "cm" => (Dimension::Length, 0.01),
        "m" => (Dimension::Length, 1.0),
        "km" => (Dimension::Length, 1_000.0),
        "in" => (Dimension::Length, 0.0254),
        "ft" => (Dimension::Length, 0.3048),
        "yd" => (Dimension::Length, 0.9144),
        "mi" => (Dimension::Length, 1_609.344),
        "mg" => (Dimension::Mass, 0.000_001),
        "g" => (Dimension::Mass, 0.001),
        "kg" => (Dimension::Mass, 1.0),
        "oz" => (Dimension::Mass, 0.028_349_523_125),
        "lb" => (Dimension::Mass, 0.453_592_37),
        _ => return None,
    };
    Some((dimension, factor))
}

fn to_celsius(value: f64, unit: &str) -> Option<f64> {
    match unit {
        "c" => Some(value),
        "f" => Some((value - 32.0) * 5.0 / 9.0),
        "k" => Some(value - 273.15),
        _ => None,
    }
}

fn from_celsius(value: f64, unit: &str) -> Option<f64> {
    match unit {
        "c" => Some(value),
        "f" => Some(value * 9.0 / 5.0 + 32.0),
        "k" => Some(value + 273.15),
        _ => None,
    }
}

fn convert(args: ConvertArgs) -> Result<ConvertOutput, ToolExecutionError> {
    if !args.value.is_finite() {
        return Err(ToolExecutionError::invalid_args("value must be finite"));
    }
    let from = args.from.trim().to_ascii_lowercase();
    let to = args.to.trim().to_ascii_lowercase();

    let result = match (linear_unit(&from), linear_unit(&to)) {
        (Some((from_dim, from_factor)), Some((to_dim, to_factor))) => {
            if from_dim != to_dim {
                return Err(ToolExecutionError::invalid_args(format!(
                    "cannot convert from {from} to {to}: different dimensions"
                )));
            }
            args.value * from_factor / to_factor
        }
        (None, None) => {
            let celsius = to_celsius(args.value, &from).ok_or_else(|| {
                ToolExecutionError::invalid_args(format!("unknown unit: {from}"))
            })?;
            from_celsius(celsius, &to).ok_or_else(|| {
                ToolExecutionError::invalid_args(format!("unknown unit: {to}"))
            })?
        }
        _ => {
            return Err(ToolExecutionError::invalid_args(format!(
                "cannot convert from {from} to {to}: different dimensions"
            )));
        }
    };

    Ok(ConvertOutput {
        value: args.value,
        from,
        to,
        result,
    })
}

#[tokio::main]
async fn main() -> Result<()> {
    let response = OpenAI::from_env()?
        .completion(GPT_4O)
        .instruct(
            "You are a unit conversion assistant. You must use the provided \
             tool for every conversion instead of computing it yourself.",
        )
        .tools([DynamicTool::typed(
            "convert_unit",
            "Convert a value between units of length (mm, cm, m, km, in, ft, yd, mi), \
             mass (mg, g, kg, oz, lb), or temperature (c, f, k).",
            |args: ConvertArgs| async move { convert(args) },
        )?])
        .max_tokens(1024)
        .max_turns(4)
        .prompt("How many miles is a 42.195 km marathon, and what is 98.6 f in c?")
        .await?;
    println!("{response}");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn converted(value: f64, from: &str, to: &str) -> Option<f64> {
        convert(ConvertArgs {
            value,
            from: from.to_string(),
            to: to.to_string(),
        })
        .ok()
        .map(|output| output.result)
    }

    fn assert_close(actual: Option<f64>, expected: f64) {
        assert!(actual.is_some(), "expected {expected}, conversion failed");
        if let Some(actual) = actual {
            assert!(
                (actual - expected).abs() < 1e-9,
                "expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn converts_length_with_exact_factors() {
        assert_close(converted(1.0, "mi", "m"), 1_609.344);
        assert_close(converted(42.195, "km", "mi"), 42.195 / 1.609_344);
        assert_close(converted(12.0, "in", "ft"), 1.0);
    }

    #[test]
    fn converts_mass_with_exact_factors() {
        assert_close(converted(1.0, "lb", "kg"), 0.453_592_37);
        assert_close(converted(16.0, "oz", "lb"), 1.0);
    }

    #[test]
    fn converts_temperature_affinely() {
        assert_close(converted(100.0, "c", "f"), 212.0);
        assert_close(converted(98.6, "f", "c"), 37.0);
        assert_close(converted(0.0, "c", "k"), 273.15);
    }

    #[test]
    fn rejects_cross_dimension_and_unknown_units() {
        assert!(converted(1.0, "km", "kg").is_none());
        assert!(converted(1.0, "c", "m").is_none());
        assert!(converted(1.0, "parsec", "km").is_none());
        assert!(converted(f64::NAN, "m", "km").is_none());
    }
}
