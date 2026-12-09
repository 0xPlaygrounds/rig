// Embedded by the host and compiled only for the guest target.
macro_rules! print {
    ($($arg:tt)*) => { $crate::prelude::write(format_args!($($arg)*), false) };
}
macro_rules! println {
    () => { $crate::prelude::write(format_args!(""), true) };
    ($($arg:tt)*) => { $crate::prelude::write(format_args!($($arg)*), true) };
}
macro_rules! eprint {
    ($($arg:tt)*) => { print!($($arg)*) };
}
macro_rules! eprintln {
    ($($arg:tt)*) => { println!($($arg)*) };
}

mod prelude {
    use std::fmt::{Arguments, Write};

    #[link(wasm_import_module = "rig")]
    unsafe extern "C" {
        #[link_name = "call"]
        fn host_call(op: i32, a: *const u8, a_len: usize, b: *const u8, b_len: usize) -> i32;
        #[link_name = "take"]
        fn host_take(dst: *mut u8, len: usize) -> i32;
        #[link_name = "print"]
        fn host_print(ptr: *const u8, len: usize);
    }

    pub(crate) fn call_tool(name: &str, args_json: &str) -> Result<String, String> {
        // Both slices live through the call. The host copies them before waiting.
        let size = unsafe {
            host_call(0, name.as_ptr(), name.len(), args_json.as_ptr(), args_json.len())
        };
        let len = if size < 0 { !size } else { size } as usize;
        let mut bytes = vec![0; len];
        // The guest owns this buffer and the host writes exactly its length or traps.
        unsafe { host_take(bytes.as_mut_ptr(), len); }
        let text = String::from_utf8(bytes).map_err(|error| error.to_string())?;
        if size < 0 { Err(text) } else { Ok(text) }
    }

    pub(crate) fn json_str(value: &str) -> String {
        let mut quoted = String::from("\"");
        for ch in value.chars() {
            match ch {
                '"' => quoted.push_str("\\\""),
                '\\' => quoted.push_str("\\\\"),
                '\n' => quoted.push_str("\\n"),
                '\r' => quoted.push_str("\\r"),
                '\t' => quoted.push_str("\\t"),
                '\0'..='\u{1f}' => { let _ = write!(quoted, "\\u{:04x}", u32::from(ch)); }
                _ => quoted.push(ch),
            }
        }
        quoted.push('"');
        quoted
    }

    pub(crate) fn write(args: Arguments<'_>, newline: bool) {
        struct Output;
        impl Write for Output {
            fn write_str(&mut self, text: &str) -> std::fmt::Result {
                // The host reads this live slice without retaining a pointer.
                unsafe { host_print(text.as_ptr(), text.len()); }
                Ok(())
            }
        }
        let _ = Output.write_fmt(args);
        if newline { let _ = Output.write_str("\n"); }
    }

    pub(crate) fn install_panic_hook() {
        std::panic::set_hook(Box::new(|info| write(format_args!("{info}"), true)));
    }
}
