use super::*;

#[test]
fn a_text_error_is_found_wherever_a_result_names_it() {
    let source = "fn a() -> Result<u8, String> { b() }
fn b() -> std::result::Result<
    Vec<u8>,
    &'static str,
> { c() }
struct S { f: Option<Result<(), Cow<'static, str>>> }
fn d() { e().collect::<Result<Vec<_>, String>>(); }
impl FromStr for S { type Err = String; }
";
    assert_eq!(text_errors(source).unwrap(), [1, 2, 6, 7, 8]);
}

#[test]
fn typed_errors_text_answers_and_tests_pass() {
    let source = "fn a() -> Result<String, Error> { b() }
fn b() -> io::Result<String> { c() }
fn c() -> Result<(), Box<dyn Error>> { d() }
#[cfg(test)]
mod tests { fn e() -> Result<(), String> { f() } }
";
    assert!(text_errors(source).unwrap().is_empty());
}
