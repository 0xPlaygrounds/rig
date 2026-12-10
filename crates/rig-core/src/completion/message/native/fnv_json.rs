//! Direct FNV-1a JSON serializer for [`super::Fingerprint`].
//!
//! Writes compact JSON tokens straight into a 64-bit FNV-1a accumulator so
//! hashing skips `serde_json`'s intermediate escape scan and matches
//! `serde_json::to_writer` byte for byte.

use std::fmt;

use serde::ser::{
    self, Serialize, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant,
    SerializeTuple, SerializeTupleStruct, SerializeTupleVariant, Serializer,
};

pub(super) const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// FNV-1a accumulator over bytes.
pub(super) struct Fnv(pub(super) u64);

impl Fnv {
    #[inline]
    pub(super) fn new() -> Self {
        Self(FNV_OFFSET)
    }

    #[inline]
    fn write_byte(&mut self, byte: u8) {
        self.0 ^= u64::from(byte);
        self.0 = self.0.wrapping_mul(FNV_PRIME);
    }

    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &byte in bytes {
            h ^= u64::from(byte);
            h = h.wrapping_mul(FNV_PRIME);
        }
        self.0 = h;
    }

    fn write_u64(&mut self, value: u64) {
        let mut buf = [0u8; 20];
        self.write_bytes(format_u64(value, &mut buf));
    }

    fn write_i64(&mut self, value: i64) {
        if value < 0 {
            self.write_byte(b'-');
        }
        self.write_u64(value.unsigned_abs());
    }

    fn write_u128(&mut self, mut value: u128) {
        let mut buf = [0u8; 39];
        let mut idx = buf.len();
        loop {
            idx -= 1;
            if let Some(slot) = buf.get_mut(idx) {
                *slot = b'0' + (value % 10) as u8;
            }
            value /= 10;
            if value == 0 {
                break;
            }
        }
        if let Some(digits) = buf.get(idx..) {
            self.write_bytes(digits);
        }
    }

    fn write_i128(&mut self, value: i128) {
        if value < 0 {
            self.write_byte(b'-');
        }
        self.write_u128(value.unsigned_abs());
    }

    #[cold]
    #[inline(never)]
    fn write_escaped_byte(&mut self, byte: u8) {
        match byte {
            b'"' => self.write_bytes(b"\\\""),
            b'\\' => self.write_bytes(b"\\\\"),
            0x08 => self.write_bytes(b"\\b"),
            0x0C => self.write_bytes(b"\\f"),
            b'\n' => self.write_bytes(b"\\n"),
            b'\r' => self.write_bytes(b"\\r"),
            b'\t' => self.write_bytes(b"\\t"),
            other => {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                let hi = usize::from(other >> 4);
                let lo = usize::from(other & 0x0f);
                let buf = [
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX.get(hi).copied().unwrap_or(b'0'),
                    HEX.get(lo).copied().unwrap_or(b'0'),
                ];
                self.write_bytes(&buf);
            }
        }
    }

    #[inline]
    fn write_json_str_contents(&mut self, value: &str) {
        #[inline]
        fn has_zero_byte(word: u64) -> u64 {
            word.wrapping_sub(0x0101_0101_0101_0101) & !word & 0x8080_8080_8080_8080
        }
        #[inline]
        fn chunk_needs_escape(word: u64) -> bool {
            let has_ctrl = word.wrapping_sub(0x2020_2020_2020_2020) & !word & 0x8080_8080_8080_8080;
            let has_quote = has_zero_byte(word ^ 0x2222_2222_2222_2222);
            let has_slash = has_zero_byte(word ^ 0x5c5c_5c5c_5c5c_5c5c);
            (has_ctrl | has_quote | has_slash) != 0
        }

        let mut h = self.0;
        let mut chunks = value.as_bytes().chunks_exact(8);
        for chunk in &mut chunks {
            let Ok(arr) = <[u8; 8]>::try_from(chunk) else {
                break;
            };
            let word = u64::from_le_bytes(arr);
            if !chunk_needs_escape(word) {
                for &byte in &arr {
                    h ^= u64::from(byte);
                    h = h.wrapping_mul(FNV_PRIME);
                }
            } else {
                for &byte in &arr {
                    if byte >= 0x20 && byte != b'"' && byte != b'\\' {
                        h ^= u64::from(byte);
                        h = h.wrapping_mul(FNV_PRIME);
                    } else {
                        self.0 = h;
                        self.write_escaped_byte(byte);
                        h = self.0;
                    }
                }
            }
        }
        for &byte in chunks.remainder() {
            if byte >= 0x20 && byte != b'"' && byte != b'\\' {
                h ^= u64::from(byte);
                h = h.wrapping_mul(FNV_PRIME);
            } else {
                self.0 = h;
                self.write_escaped_byte(byte);
                h = self.0;
            }
        }
        self.0 = h;
    }

    #[inline]
    fn write_json_str(&mut self, value: &str) {
        self.write_byte(b'"');
        self.write_json_str_contents(value);
        self.write_byte(b'"');
    }
}

impl std::io::Write for Fnv {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.write_bytes(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Formats `value` as ASCII decimal digits at the tail of `buf`.
pub(super) fn format_u64(mut value: u64, buf: &mut [u8; 20]) -> &[u8] {
    let mut idx = buf.len();
    loop {
        idx -= 1;
        if let Some(slot) = buf.get_mut(idx) {
            *slot = b'0' + (value % 10) as u8;
        }
        value /= 10;
        if value == 0 {
            break;
        }
    }
    buf.get(idx..).unwrap_or(b"0")
}

/// Formats `value` as ASCII decimal digits at the tail of `buf`.
pub(super) fn format_i64(value: i64, buf: &mut [u8; 21]) -> &[u8] {
    let mut abs = value.unsigned_abs();
    let mut idx = buf.len();
    loop {
        idx -= 1;
        if let Some(slot) = buf.get_mut(idx) {
            *slot = b'0' + (abs % 10) as u8;
        }
        abs /= 10;
        if abs == 0 {
            break;
        }
    }
    if value < 0 {
        idx -= 1;
        if let Some(slot) = buf.get_mut(idx) {
            *slot = b'-';
        }
    }
    buf.get(idx..).unwrap_or(b"0")
}

/// Hashes `value`'s compact JSON bytes into `hash`.
pub(super) fn hash_json(value: &impl Serialize) -> u64 {
    let mut hash = Fnv::new();
    let _ = value.serialize(FnvSerializer(&mut hash));
    hash.0
}

#[derive(Debug)]
struct FnvError;

impl fmt::Display for FnvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("fnv json serialization error")
    }
}

impl std::error::Error for FnvError {}

impl ser::Error for FnvError {
    fn custom<T: fmt::Display>(_msg: T) -> Self {
        Self
    }
}

struct FnvSerializer<'a>(&'a mut Fnv);

impl<'a> Serializer for FnvSerializer<'a> {
    type Ok = ();
    type Error = FnvError;
    type SerializeSeq = FnvSeq<'a>;
    type SerializeTuple = FnvSeq<'a>;
    type SerializeTupleStruct = FnvSeq<'a>;
    type SerializeTupleVariant = FnvTupleVariant<'a>;
    type SerializeMap = FnvMap<'a>;
    type SerializeStruct = FnvStruct<'a>;
    type SerializeStructVariant = FnvStructVariant<'a>;

    fn serialize_bool(self, v: bool) -> Result<(), FnvError> {
        self.0.write_bytes(if v { b"true" } else { b"false" });
        Ok(())
    }

    fn serialize_i8(self, v: i8) -> Result<(), FnvError> {
        self.0.write_i64(i64::from(v));
        Ok(())
    }

    fn serialize_i16(self, v: i16) -> Result<(), FnvError> {
        self.0.write_i64(i64::from(v));
        Ok(())
    }

    fn serialize_i32(self, v: i32) -> Result<(), FnvError> {
        self.0.write_i64(i64::from(v));
        Ok(())
    }

    fn serialize_i64(self, v: i64) -> Result<(), FnvError> {
        self.0.write_i64(v);
        Ok(())
    }

    fn serialize_i128(self, v: i128) -> Result<(), FnvError> {
        self.0.write_i128(v);
        Ok(())
    }

    fn serialize_u8(self, v: u8) -> Result<(), FnvError> {
        self.0.write_u64(u64::from(v));
        Ok(())
    }

    fn serialize_u16(self, v: u16) -> Result<(), FnvError> {
        self.0.write_u64(u64::from(v));
        Ok(())
    }

    fn serialize_u32(self, v: u32) -> Result<(), FnvError> {
        self.0.write_u64(u64::from(v));
        Ok(())
    }

    fn serialize_u64(self, v: u64) -> Result<(), FnvError> {
        self.0.write_u64(v);
        Ok(())
    }

    fn serialize_u128(self, v: u128) -> Result<(), FnvError> {
        self.0.write_u128(v);
        Ok(())
    }

    fn serialize_f32(self, v: f32) -> Result<(), FnvError> {
        serde_json::to_writer(self.0, &v).map_err(|_| FnvError)
    }

    fn serialize_f64(self, v: f64) -> Result<(), FnvError> {
        serde_json::to_writer(self.0, &v).map_err(|_| FnvError)
    }

    fn serialize_char(self, v: char) -> Result<(), FnvError> {
        let mut buf = [0u8; 4];
        self.0.write_json_str(v.encode_utf8(&mut buf));
        Ok(())
    }

    fn serialize_str(self, v: &str) -> Result<(), FnvError> {
        self.0.write_json_str(v);
        Ok(())
    }

    fn serialize_bytes(self, v: &[u8]) -> Result<(), FnvError> {
        self.0.write_byte(b'[');
        for (idx, &byte) in v.iter().enumerate() {
            if idx > 0 {
                self.0.write_byte(b',');
            }
            self.0.write_u64(u64::from(byte));
        }
        self.0.write_byte(b']');
        Ok(())
    }

    fn serialize_none(self) -> Result<(), FnvError> {
        self.0.write_bytes(b"null");
        Ok(())
    }

    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<(), FnvError> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<(), FnvError> {
        self.0.write_bytes(b"null");
        Ok(())
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<(), FnvError> {
        self.0.write_bytes(b"null");
        Ok(())
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<(), FnvError> {
        self.0.write_json_str(variant);
        Ok(())
    }

    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<(), FnvError> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<(), FnvError> {
        self.0.write_byte(b'{');
        self.0.write_json_str(variant);
        self.0.write_byte(b':');
        value.serialize(FnvSerializer(self.0))?;
        self.0.write_byte(b'}');
        Ok(())
    }

    fn serialize_seq(self, _len: Option<usize>) -> Result<FnvSeq<'a>, FnvError> {
        self.0.write_byte(b'[');
        Ok(FnvSeq {
            hash: self.0,
            first: true,
        })
    }

    fn serialize_tuple(self, len: usize) -> Result<FnvSeq<'a>, FnvError> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<FnvSeq<'a>, FnvError> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<FnvTupleVariant<'a>, FnvError> {
        self.0.write_byte(b'{');
        self.0.write_json_str(variant);
        self.0.write_bytes(b":[");
        Ok(FnvTupleVariant {
            hash: self.0,
            first: true,
        })
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<FnvMap<'a>, FnvError> {
        self.0.write_byte(b'{');
        Ok(FnvMap {
            hash: self.0,
            first: true,
        })
    }

    fn serialize_struct(self, name: &'static str, _len: usize) -> Result<FnvStruct<'a>, FnvError> {
        if name == "$serde_json::private::Number" || name == "$serde_json::private::RawValue" {
            return Ok(FnvStruct::Raw(self.0));
        }
        self.0.write_byte(b'{');
        Ok(FnvStruct::Object {
            hash: self.0,
            first: true,
        })
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<FnvStructVariant<'a>, FnvError> {
        self.0.write_byte(b'{');
        self.0.write_json_str(variant);
        self.0.write_bytes(b":{");
        Ok(FnvStructVariant {
            hash: self.0,
            first: true,
        })
    }

    fn collect_str<T: ?Sized + fmt::Display>(self, value: &T) -> Result<(), FnvError> {
        use fmt::Write as _;
        self.0.write_byte(b'"');
        let mut writer = EscapedFmt(self.0);
        write!(writer, "{value}").map_err(|_| FnvError)?;
        self.0.write_byte(b'"');
        Ok(())
    }
}

struct EscapedFmt<'a>(&'a mut Fnv);

impl fmt::Write for EscapedFmt<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.0.write_json_str_contents(s);
        Ok(())
    }
}

struct FnvSeq<'a> {
    hash: &'a mut Fnv,
    first: bool,
}

impl SerializeSeq for FnvSeq<'_> {
    type Ok = ();
    type Error = FnvError;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), FnvError> {
        if !self.first {
            self.hash.write_byte(b',');
        }
        self.first = false;
        value.serialize(FnvSerializer(self.hash))
    }

    fn end(self) -> Result<(), FnvError> {
        self.hash.write_byte(b']');
        Ok(())
    }
}

impl SerializeTuple for FnvSeq<'_> {
    type Ok = ();
    type Error = FnvError;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), FnvError> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<(), FnvError> {
        SerializeSeq::end(self)
    }
}

impl SerializeTupleStruct for FnvSeq<'_> {
    type Ok = ();
    type Error = FnvError;

    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), FnvError> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<(), FnvError> {
        SerializeSeq::end(self)
    }
}

struct FnvTupleVariant<'a> {
    hash: &'a mut Fnv,
    first: bool,
}

impl SerializeTupleVariant for FnvTupleVariant<'_> {
    type Ok = ();
    type Error = FnvError;

    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), FnvError> {
        if !self.first {
            self.hash.write_byte(b',');
        }
        self.first = false;
        value.serialize(FnvSerializer(self.hash))
    }

    fn end(self) -> Result<(), FnvError> {
        self.hash.write_bytes(b"]}");
        Ok(())
    }
}

struct FnvMap<'a> {
    hash: &'a mut Fnv,
    first: bool,
}

impl SerializeMap for FnvMap<'_> {
    type Ok = ();
    type Error = FnvError;

    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), FnvError> {
        if !self.first {
            self.hash.write_byte(b',');
        }
        self.first = false;
        key.serialize(FnvMapKeySerializer(self.hash))
    }

    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), FnvError> {
        self.hash.write_byte(b':');
        value.serialize(FnvSerializer(self.hash))
    }

    fn end(self) -> Result<(), FnvError> {
        self.hash.write_byte(b'}');
        Ok(())
    }
}

enum FnvStruct<'a> {
    Object { hash: &'a mut Fnv, first: bool },
    Raw(&'a mut Fnv),
}

impl SerializeStruct for FnvStruct<'_> {
    type Ok = ();
    type Error = FnvError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), FnvError> {
        match self {
            Self::Object { hash, first } => {
                if !*first {
                    hash.write_byte(b',');
                }
                *first = false;
                hash.write_json_str(key);
                hash.write_byte(b':');
                value.serialize(FnvSerializer(hash))
            }
            Self::Raw(hash) => value.serialize(RawStrSerializer(hash)),
        }
    }

    fn end(self) -> Result<(), FnvError> {
        if let Self::Object { hash, .. } = self {
            hash.write_byte(b'}');
        }
        Ok(())
    }
}

struct FnvStructVariant<'a> {
    hash: &'a mut Fnv,
    first: bool,
}

impl SerializeStructVariant for FnvStructVariant<'_> {
    type Ok = ();
    type Error = FnvError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), FnvError> {
        if !self.first {
            self.hash.write_byte(b',');
        }
        self.first = false;
        self.hash.write_json_str(key);
        self.hash.write_byte(b':');
        value.serialize(FnvSerializer(self.hash))
    }

    fn end(self) -> Result<(), FnvError> {
        self.hash.write_bytes(b"}}");
        Ok(())
    }
}

/// Serializes JSON map keys, matching `serde_json::ser::MapKeySerializer`.
struct FnvMapKeySerializer<'a>(&'a mut Fnv);

impl Serializer for FnvMapKeySerializer<'_> {
    type Ok = ();
    type Error = FnvError;
    type SerializeSeq = ser::Impossible<(), FnvError>;
    type SerializeTuple = ser::Impossible<(), FnvError>;
    type SerializeTupleStruct = ser::Impossible<(), FnvError>;
    type SerializeTupleVariant = ser::Impossible<(), FnvError>;
    type SerializeMap = ser::Impossible<(), FnvError>;
    type SerializeStruct = ser::Impossible<(), FnvError>;
    type SerializeStructVariant = ser::Impossible<(), FnvError>;

    fn serialize_bool(self, v: bool) -> Result<(), FnvError> {
        self.0
            .write_bytes(if v { b"\"true\"" } else { b"\"false\"" });
        Ok(())
    }

    fn serialize_i8(self, v: i8) -> Result<(), FnvError> {
        self.serialize_i64(i64::from(v))
    }

    fn serialize_i16(self, v: i16) -> Result<(), FnvError> {
        self.serialize_i64(i64::from(v))
    }

    fn serialize_i32(self, v: i32) -> Result<(), FnvError> {
        self.serialize_i64(i64::from(v))
    }

    fn serialize_i64(self, v: i64) -> Result<(), FnvError> {
        self.0.write_byte(b'"');
        self.0.write_i64(v);
        self.0.write_byte(b'"');
        Ok(())
    }

    fn serialize_i128(self, v: i128) -> Result<(), FnvError> {
        self.0.write_byte(b'"');
        self.0.write_i128(v);
        self.0.write_byte(b'"');
        Ok(())
    }

    fn serialize_u8(self, v: u8) -> Result<(), FnvError> {
        self.serialize_u64(u64::from(v))
    }

    fn serialize_u16(self, v: u16) -> Result<(), FnvError> {
        self.serialize_u64(u64::from(v))
    }

    fn serialize_u32(self, v: u32) -> Result<(), FnvError> {
        self.serialize_u64(u64::from(v))
    }

    fn serialize_u64(self, v: u64) -> Result<(), FnvError> {
        self.0.write_byte(b'"');
        self.0.write_u64(v);
        self.0.write_byte(b'"');
        Ok(())
    }

    fn serialize_u128(self, v: u128) -> Result<(), FnvError> {
        self.0.write_byte(b'"');
        self.0.write_u128(v);
        self.0.write_byte(b'"');
        Ok(())
    }

    fn serialize_f32(self, _v: f32) -> Result<(), FnvError> {
        Err(FnvError)
    }

    fn serialize_f64(self, _v: f64) -> Result<(), FnvError> {
        Err(FnvError)
    }

    fn serialize_char(self, v: char) -> Result<(), FnvError> {
        let mut buf = [0u8; 4];
        self.0.write_json_str(v.encode_utf8(&mut buf));
        Ok(())
    }

    fn serialize_str(self, v: &str) -> Result<(), FnvError> {
        self.0.write_json_str(v);
        Ok(())
    }

    fn serialize_bytes(self, _v: &[u8]) -> Result<(), FnvError> {
        Err(FnvError)
    }

    fn serialize_none(self) -> Result<(), FnvError> {
        Err(FnvError)
    }

    fn serialize_some<T: ?Sized + Serialize>(self, _value: &T) -> Result<(), FnvError> {
        Err(FnvError)
    }

    fn serialize_unit(self) -> Result<(), FnvError> {
        Err(FnvError)
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<(), FnvError> {
        Err(FnvError)
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<(), FnvError> {
        self.0.write_json_str(variant);
        Ok(())
    }

    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<(), FnvError> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _value: &T,
    ) -> Result<(), FnvError> {
        Err(FnvError)
    }

    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, FnvError> {
        Err(FnvError)
    }

    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, FnvError> {
        Err(FnvError)
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, FnvError> {
        Err(FnvError)
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, FnvError> {
        Err(FnvError)
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, FnvError> {
        Err(FnvError)
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, FnvError> {
        Err(FnvError)
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, FnvError> {
        Err(FnvError)
    }

    fn collect_str<T: ?Sized + fmt::Display>(self, value: &T) -> Result<(), FnvError> {
        use fmt::Write as _;
        self.0.write_byte(b'"');
        let mut writer = EscapedFmt(self.0);
        write!(writer, "{value}").map_err(|_| FnvError)?;
        self.0.write_byte(b'"');
        Ok(())
    }
}

/// Writes a `serde_json` raw-number or raw-value token without quotes.
struct RawStrSerializer<'a>(&'a mut Fnv);

impl Serializer for RawStrSerializer<'_> {
    type Ok = ();
    type Error = FnvError;
    type SerializeSeq = ser::Impossible<(), FnvError>;
    type SerializeTuple = ser::Impossible<(), FnvError>;
    type SerializeTupleStruct = ser::Impossible<(), FnvError>;
    type SerializeTupleVariant = ser::Impossible<(), FnvError>;
    type SerializeMap = ser::Impossible<(), FnvError>;
    type SerializeStruct = ser::Impossible<(), FnvError>;
    type SerializeStructVariant = ser::Impossible<(), FnvError>;

    fn serialize_str(self, v: &str) -> Result<(), FnvError> {
        self.0.write_bytes(v.as_bytes());
        Ok(())
    }

    fn serialize_bool(self, _v: bool) -> Result<(), FnvError> {
        Err(FnvError)
    }
    fn serialize_i8(self, _v: i8) -> Result<(), FnvError> {
        Err(FnvError)
    }
    fn serialize_i16(self, _v: i16) -> Result<(), FnvError> {
        Err(FnvError)
    }
    fn serialize_i32(self, _v: i32) -> Result<(), FnvError> {
        Err(FnvError)
    }
    fn serialize_i64(self, _v: i64) -> Result<(), FnvError> {
        Err(FnvError)
    }
    fn serialize_u8(self, _v: u8) -> Result<(), FnvError> {
        Err(FnvError)
    }
    fn serialize_u16(self, _v: u16) -> Result<(), FnvError> {
        Err(FnvError)
    }
    fn serialize_u32(self, _v: u32) -> Result<(), FnvError> {
        Err(FnvError)
    }
    fn serialize_u64(self, _v: u64) -> Result<(), FnvError> {
        Err(FnvError)
    }
    fn serialize_f32(self, _v: f32) -> Result<(), FnvError> {
        Err(FnvError)
    }
    fn serialize_f64(self, _v: f64) -> Result<(), FnvError> {
        Err(FnvError)
    }
    fn serialize_char(self, _v: char) -> Result<(), FnvError> {
        Err(FnvError)
    }
    fn serialize_bytes(self, _v: &[u8]) -> Result<(), FnvError> {
        Err(FnvError)
    }
    fn serialize_none(self) -> Result<(), FnvError> {
        Err(FnvError)
    }
    fn serialize_some<T: ?Sized + Serialize>(self, _v: &T) -> Result<(), FnvError> {
        Err(FnvError)
    }
    fn serialize_unit(self) -> Result<(), FnvError> {
        Err(FnvError)
    }
    fn serialize_unit_struct(self, _name: &'static str) -> Result<(), FnvError> {
        Err(FnvError)
    }
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _idx: u32,
        _variant: &'static str,
    ) -> Result<(), FnvError> {
        Err(FnvError)
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _v: &T,
    ) -> Result<(), FnvError> {
        Err(FnvError)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _idx: u32,
        _variant: &'static str,
        _v: &T,
    ) -> Result<(), FnvError> {
        Err(FnvError)
    }
    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, FnvError> {
        Err(FnvError)
    }
    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, FnvError> {
        Err(FnvError)
    }
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, FnvError> {
        Err(FnvError)
    }
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _idx: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, FnvError> {
        Err(FnvError)
    }
    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, FnvError> {
        Err(FnvError)
    }
    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, FnvError> {
        Err(FnvError)
    }
    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _idx: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, FnvError> {
        Err(FnvError)
    }
}
