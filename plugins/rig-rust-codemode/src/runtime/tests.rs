use super::*;

#[test]
fn print_reads_only_its_budget_at_a_utf8_boundary() {
    let text = "a🌱b";
    let mut requested = 0;
    let prefix = print_prefix(3, text.len() as u32, |len| {
        requested = len;
        text.as_bytes()
            .get(..len as usize)
            .ok_or_else(|| Error::new("read beyond input"))
    });
    assert!(matches!(prefix, Ok("a")), "{prefix:?}");
    assert_eq!(requested, 3);
}

#[test]
fn saturated_prints_never_read_guest_memory() {
    let mut reads = 0;
    for _ in 0..4 {
        let result = print_prefix(0, 8 * 1024 * 1024, |_| {
            reads += 1;
            Ok(b"text")
        });
        assert!(matches!(result, Ok("")), "{result:?}");
    }
    assert_eq!(reads, 0);
}

#[test]
fn print_rejects_invalid_utf8_in_the_prefix() {
    // An invalid byte in a clipped prefix still traps, as does an incomplete
    // scalar at the end of an otherwise unclipped string.
    assert!(print_prefix(1, 2, |_| Ok(b"\xff")).is_err());
    assert!(print_prefix(1, 1, |_| Ok(b"\xf0")).is_err());
}

#[test]
fn rejects_start_functions_before_instantiation() {
    let wasm = b"\0asm\x01\0\0\0\
        \x01\x04\x01\x60\0\0\
        \x03\x02\x01\0\
        \x08\x01\0\
        \x0a\x04\x01\x02\0\x0b"; // (module (func) (start 0))
    let module = Module::new(&engine(), wasm);
    assert!(
        matches!(module, Err(error) if error.to_string().contains("disallows start functions"))
    );
}
