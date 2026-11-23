//! The non-finite float probe behind [`StateBlob::encode`](super::StateBlob::encode).
//!
//! `serde_json` writes a `NaN` or infinite `f32`/`f64` as JSON `null`, which
//! [`StateBlob::decode`](super::StateBlob::decode) then rejects, so a blob that
//! encoded without complaint could never be read back. This module walks
//! a value through serde exactly as `serde_json::to_value` would, builds nothing,
//! and stops at the first non-finite float, reporting where it sits as an
//! RFC 6901 JSON Pointer into the JSON `to_value` would have produced:
//!
//! - struct fields and string map keys are segments by name, with `~` and `/`
//!   escaped as `~0` and `~1`;
//! - sequence and tuple elements are segments by index, and a non-string map
//!   key by its display form (a `u64` key `7` is `/7`, as `serde_json` writes
//!   it `"7"`);
//! - enums follow `serde_json`'s externally tagged layout: a newtype, tuple or
//!   struct variant adds its variant name as a segment, a unit variant is a
//!   string and holds nothing; `Option` and newtype structs add no segment, and
//!   the derive's internally, adjacently and untagged layouts are walked as the
//!   structs and maps the derive emits for them, as they appear in the JSON.
//!
//! The finite path allocates nothing beyond the path stack: field and variant
//! names are `&'static str`, indices are integers, and only map keys are
//! rendered, into one reusable buffer. The pointer text is built only on a hit.

use core::error;
use core::fmt::{self, Display, Formatter, Write as _};
use serde::ser::{
    self, Impossible, Serialize, SerializeMap, SerializeSeq, SerializeStruct,
    SerializeStructVariant, SerializeTuple, SerializeTupleStruct, SerializeTupleVariant,
    Serializer,
};

/// The JSON Pointer of the first non-finite `f32` or `f64` in `value`'s
/// serialization, or `None` if every float in it is finite.
///
/// The root location is the empty pointer `""`. A value whose `Serialize`
/// implementation fails before reaching a non-finite float yields `None`, and
/// the real serializer then reports that failure itself.
pub(crate) fn first_non_finite<T: Serialize + ?Sized>(value: &T) -> Option<String> {
    let mut probe = Probe::default();
    match value.serialize(&mut probe) {
        Ok(()) => None,
        Err(Stop) => probe.found,
    }
}

/// The walk's state: where it is and, once it stops on a hit, the pointer.
#[derive(Debug, Default)]
struct Probe {
    /// The path from the root to the value being walked.
    path: Vec<Segment>,
    /// The rendered map keys on [`path`](Probe::path), back to back; each
    /// [`Segment::Key`] holds its byte range.
    keys: String,
    /// The pointer to the first non-finite float, once the walk found one.
    found: Option<String>,
}

/// One step of a JSON Pointer.
#[derive(Debug, Clone, Copy)]
enum Segment {
    /// A struct field or an enum variant.
    Name(&'static str),
    /// A sequence or tuple element.
    Index(usize),
    /// A map key, as the byte range `start..end` of [`Probe::keys`].
    Key(usize, usize),
}

impl Probe {
    /// Walks `value` one segment deeper.
    fn enter<T: Serialize + ?Sized>(&mut self, segment: Segment, value: &T) -> Result<(), Stop> {
        self.path.push(segment);
        let walked = value.serialize(&mut *self);
        self.leave();
        walked
    }

    /// Steps back out of the innermost segment, releasing its rendered key.
    fn leave(&mut self) {
        if let Some(Segment::Key(start, _)) = self.path.pop() {
            self.keys.truncate(start);
        }
    }

    /// Passes a finite float; stops the walk at a non-finite one.
    fn float(&mut self, finite: bool) -> Result<(), Stop> {
        if finite {
            return Ok(());
        }
        self.found = Some(self.pointer());
        Err(Stop)
    }

    /// The RFC 6901 pointer of the current location.
    fn pointer(&self) -> String {
        let mut pointer = String::new();
        for &segment in &self.path {
            pointer.push('/');
            match segment {
                Segment::Name(name) => escape_into(&mut pointer, name),
                Segment::Index(index) => {
                    // Writing to a `String` cannot fail.
                    let _ = write!(pointer, "{index}");
                }
                Segment::Key(start, end) => {
                    escape_into(&mut pointer, self.keys.get(start..end).unwrap_or_default());
                }
            }
        }
        pointer
    }
}

/// Appends `token` with RFC 6901's escapes: `~` as `~0` and `/` as `~1`.
fn escape_into(pointer: &mut String, token: &str) {
    for character in token.chars() {
        match character {
            '~' => pointer.push_str("~0"),
            '/' => pointer.push_str("~1"),
            other => pointer.push(other),
        }
    }
}

/// Why a walk stopped early: a non-finite float (recorded in
/// [`Probe::found`]) or the value's own serialization error.
#[derive(Debug)]
struct Stop;

impl Display for Stop {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str("the non-finite float probe stopped")
    }
}

impl error::Error for Stop {}

impl ser::Error for Stop {
    fn custom<T: Display>(_msg: T) -> Self {
        Self
    }
}

impl<'probe> Serializer for &'probe mut Probe {
    type Ok = ();
    type Error = Stop;
    type SerializeSeq = Elements<'probe>;
    type SerializeTuple = Elements<'probe>;
    type SerializeTupleStruct = Elements<'probe>;
    type SerializeTupleVariant = Elements<'probe>;
    type SerializeMap = Entries<'probe>;
    type SerializeStruct = Fields<'probe>;
    type SerializeStructVariant = Fields<'probe>;

    fn serialize_bool(self, _v: bool) -> Result<(), Stop> {
        Ok(())
    }

    fn serialize_i8(self, _v: i8) -> Result<(), Stop> {
        Ok(())
    }

    fn serialize_i16(self, _v: i16) -> Result<(), Stop> {
        Ok(())
    }

    fn serialize_i32(self, _v: i32) -> Result<(), Stop> {
        Ok(())
    }

    fn serialize_i64(self, _v: i64) -> Result<(), Stop> {
        Ok(())
    }

    fn serialize_i128(self, _v: i128) -> Result<(), Stop> {
        Ok(())
    }

    fn serialize_u8(self, _v: u8) -> Result<(), Stop> {
        Ok(())
    }

    fn serialize_u16(self, _v: u16) -> Result<(), Stop> {
        Ok(())
    }

    fn serialize_u32(self, _v: u32) -> Result<(), Stop> {
        Ok(())
    }

    fn serialize_u64(self, _v: u64) -> Result<(), Stop> {
        Ok(())
    }

    fn serialize_u128(self, _v: u128) -> Result<(), Stop> {
        Ok(())
    }

    fn serialize_f32(self, v: f32) -> Result<(), Stop> {
        self.float(v.is_finite())
    }

    fn serialize_f64(self, v: f64) -> Result<(), Stop> {
        self.float(v.is_finite())
    }

    fn serialize_char(self, _v: char) -> Result<(), Stop> {
        Ok(())
    }

    fn serialize_str(self, _v: &str) -> Result<(), Stop> {
        Ok(())
    }

    fn serialize_bytes(self, _v: &[u8]) -> Result<(), Stop> {
        Ok(())
    }

    fn serialize_none(self) -> Result<(), Stop> {
        Ok(())
    }

    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<(), Stop> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<(), Stop> {
        Ok(())
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<(), Stop> {
        Ok(())
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
    ) -> Result<(), Stop> {
        Ok(())
    }

    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<(), Stop> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<(), Stop> {
        self.enter(Segment::Name(variant), value)
    }

    fn serialize_seq(self, _len: Option<usize>) -> Result<Elements<'probe>, Stop> {
        Ok(Elements::new(self, false))
    }

    fn serialize_tuple(self, _len: usize) -> Result<Elements<'probe>, Stop> {
        Ok(Elements::new(self, false))
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Elements<'probe>, Stop> {
        Ok(Elements::new(self, false))
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Elements<'probe>, Stop> {
        self.path.push(Segment::Name(variant));
        Ok(Elements::new(self, true))
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<Entries<'probe>, Stop> {
        Ok(Entries { probe: self })
    }

    fn serialize_struct(self, _name: &'static str, _len: usize) -> Result<Fields<'probe>, Stop> {
        Ok(Fields {
            probe: self,
            variant: false,
        })
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Fields<'probe>, Stop> {
        self.path.push(Segment::Name(variant));
        Ok(Fields {
            probe: self,
            variant: true,
        })
    }

    /// Strings hold no float, so a `Display` value is not even formatted.
    fn collect_str<T: Display + ?Sized>(self, _value: &T) -> Result<(), Stop> {
        Ok(())
    }
}

/// The elements of a sequence, tuple, tuple struct or tuple variant, walked
/// by index.
#[derive(Debug)]
struct Elements<'probe> {
    probe: &'probe mut Probe,
    /// The next element's index.
    next: usize,
    /// Whether a tuple variant's name segment is on the path, to leave at
    /// [`end`](Elements::end).
    variant: bool,
}

impl<'probe> Elements<'probe> {
    const fn new(probe: &'probe mut Probe, variant: bool) -> Self {
        Self {
            probe,
            next: 0,
            variant,
        }
    }

    fn element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Stop> {
        let index = self.next;
        self.next += 1;
        self.probe.enter(Segment::Index(index), value)
    }

    fn finish(self) {
        if self.variant {
            self.probe.leave();
        }
    }
}

impl SerializeSeq for Elements<'_> {
    type Ok = ();
    type Error = Stop;

    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Stop> {
        self.element(value)
    }

    fn end(self) -> Result<(), Stop> {
        self.finish();
        Ok(())
    }
}

impl SerializeTuple for Elements<'_> {
    type Ok = ();
    type Error = Stop;

    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Stop> {
        self.element(value)
    }

    fn end(self) -> Result<(), Stop> {
        self.finish();
        Ok(())
    }
}

impl SerializeTupleStruct for Elements<'_> {
    type Ok = ();
    type Error = Stop;

    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Stop> {
        self.element(value)
    }

    fn end(self) -> Result<(), Stop> {
        self.finish();
        Ok(())
    }
}

impl SerializeTupleVariant for Elements<'_> {
    type Ok = ();
    type Error = Stop;

    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Stop> {
        self.element(value)
    }

    fn end(self) -> Result<(), Stop> {
        self.finish();
        Ok(())
    }
}

/// The fields of a struct or struct variant, walked by name.
#[derive(Debug)]
struct Fields<'probe> {
    probe: &'probe mut Probe,
    /// Whether a struct variant's name segment is on the path, to leave at
    /// [`end`](Fields::end).
    variant: bool,
}

impl Fields<'_> {
    fn field<T: Serialize + ?Sized>(&mut self, key: &'static str, value: &T) -> Result<(), Stop> {
        self.probe.enter(Segment::Name(key), value)
    }

    fn finish(self) {
        if self.variant {
            self.probe.leave();
        }
    }
}

impl SerializeStruct for Fields<'_> {
    type Ok = ();
    type Error = Stop;

    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Stop> {
        self.field(key, value)
    }

    fn end(self) -> Result<(), Stop> {
        self.finish();
        Ok(())
    }
}

impl SerializeStructVariant for Fields<'_> {
    type Ok = ();
    type Error = Stop;

    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Stop> {
        self.field(key, value)
    }

    fn end(self) -> Result<(), Stop> {
        self.finish();
        Ok(())
    }
}

/// The entries of a map: [`serialize_key`](SerializeMap::serialize_key)
/// renders the key and enters it, and
/// [`serialize_value`](SerializeMap::serialize_value) walks the value and
/// leaves it.
#[derive(Debug)]
struct Entries<'probe> {
    probe: &'probe mut Probe,
}

impl SerializeMap for Entries<'_> {
    type Ok = ();
    type Error = Stop;

    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<(), Stop> {
        let start = self.probe.keys.len();
        let finite = key.serialize(KeyWriter {
            out: &mut self.probe.keys,
        })?;
        self.probe
            .path
            .push(Segment::Key(start, self.probe.keys.len()));
        self.probe.float(finite)
    }

    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Stop> {
        let walked = value.serialize(&mut *self.probe);
        self.probe.leave();
        walked
    }

    fn end(self) -> Result<(), Stop> {
        Ok(())
    }
}

/// Renders a map key as `serde_json` would name it, answering whether it is
/// free of a non-finite float.
///
/// The key kinds `serde_json` refuses (sequences, maps, structs, `Option`,
/// unit, bytes) stop the walk without a hit, so the real serializer reports its
/// own error.
#[derive(Debug)]
struct KeyWriter<'output> {
    out: &'output mut String,
}

impl KeyWriter<'_> {
    /// Appends `value`'s display form.
    fn display(self, value: impl Display) {
        // Writing to a `String` cannot fail.
        let _ = write!(self.out, "{value}");
    }

    /// Appends a float key as `serde_json` names it: its shortest round-trip
    /// form (`1.0`, not Rust's `1`), taken from `serde_json`'s own key
    /// serializer so the two cannot drift. A non-finite key, which
    /// `serde_json` refuses, keeps its display form.
    fn float<F: Serialize + Display + Copy>(self, value: F, finite: bool) {
        /// A one-entry map whose key is the float, for `serde_json` to name.
        struct OneKey<F>(F);

        impl<F: Serialize> Serialize for OneKey<F> {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry(&self.0, &())?;
                map.end()
            }
        }

        let named = finite
            .then(|| serde_json::to_value(OneKey(value)).ok())
            .flatten()
            .and_then(|json| match json {
                serde_json::Value::Object(map) => map.into_iter().next().map(|(key, _)| key),
                _ => None,
            });
        match named {
            Some(key) => self.out.push_str(&key),
            None => self.display(value),
        }
    }
}

impl Serializer for KeyWriter<'_> {
    type Ok = bool;
    type Error = Stop;
    type SerializeSeq = Impossible<bool, Stop>;
    type SerializeTuple = Impossible<bool, Stop>;
    type SerializeTupleStruct = Impossible<bool, Stop>;
    type SerializeTupleVariant = Impossible<bool, Stop>;
    type SerializeMap = Impossible<bool, Stop>;
    type SerializeStruct = Impossible<bool, Stop>;
    type SerializeStructVariant = Impossible<bool, Stop>;

    fn serialize_bool(self, v: bool) -> Result<bool, Stop> {
        self.display(v);
        Ok(true)
    }

    fn serialize_i8(self, v: i8) -> Result<bool, Stop> {
        self.display(v);
        Ok(true)
    }

    fn serialize_i16(self, v: i16) -> Result<bool, Stop> {
        self.display(v);
        Ok(true)
    }

    fn serialize_i32(self, v: i32) -> Result<bool, Stop> {
        self.display(v);
        Ok(true)
    }

    fn serialize_i64(self, v: i64) -> Result<bool, Stop> {
        self.display(v);
        Ok(true)
    }

    fn serialize_i128(self, v: i128) -> Result<bool, Stop> {
        self.display(v);
        Ok(true)
    }

    fn serialize_u8(self, v: u8) -> Result<bool, Stop> {
        self.display(v);
        Ok(true)
    }

    fn serialize_u16(self, v: u16) -> Result<bool, Stop> {
        self.display(v);
        Ok(true)
    }

    fn serialize_u32(self, v: u32) -> Result<bool, Stop> {
        self.display(v);
        Ok(true)
    }

    fn serialize_u64(self, v: u64) -> Result<bool, Stop> {
        self.display(v);
        Ok(true)
    }

    fn serialize_u128(self, v: u128) -> Result<bool, Stop> {
        self.display(v);
        Ok(true)
    }

    fn serialize_f32(self, v: f32) -> Result<bool, Stop> {
        self.float(v, v.is_finite());
        Ok(v.is_finite())
    }

    fn serialize_f64(self, v: f64) -> Result<bool, Stop> {
        self.float(v, v.is_finite());
        Ok(v.is_finite())
    }

    fn serialize_char(self, v: char) -> Result<bool, Stop> {
        self.out.push(v);
        Ok(true)
    }

    fn serialize_str(self, v: &str) -> Result<bool, Stop> {
        self.out.push_str(v);
        Ok(true)
    }

    fn serialize_bytes(self, _v: &[u8]) -> Result<bool, Stop> {
        Err(Stop)
    }

    fn serialize_none(self) -> Result<bool, Stop> {
        Err(Stop)
    }

    fn serialize_some<T: Serialize + ?Sized>(self, _value: &T) -> Result<bool, Stop> {
        Err(Stop)
    }

    fn serialize_unit(self) -> Result<bool, Stop> {
        Err(Stop)
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<bool, Stop> {
        Err(Stop)
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<bool, Stop> {
        self.out.push_str(variant);
        Ok(true)
    }

    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<bool, Stop> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _value: &T,
    ) -> Result<bool, Stop> {
        Err(Stop)
    }

    fn serialize_seq(self, _len: Option<usize>) -> Result<Impossible<bool, Stop>, Stop> {
        Err(Stop)
    }

    fn serialize_tuple(self, _len: usize) -> Result<Impossible<bool, Stop>, Stop> {
        Err(Stop)
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Impossible<bool, Stop>, Stop> {
        Err(Stop)
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Impossible<bool, Stop>, Stop> {
        Err(Stop)
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<Impossible<bool, Stop>, Stop> {
        Err(Stop)
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Impossible<bool, Stop>, Stop> {
        Err(Stop)
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Impossible<bool, Stop>, Stop> {
        Err(Stop)
    }

    fn collect_str<T: Display + ?Sized>(self, value: &T) -> Result<bool, Stop> {
        self.display(value);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use serde::{Serialize, Serializer};
    use std::collections::BTreeMap;

    #[derive(Debug, Clone, PartialEq, Serialize)]
    enum Shape {
        Unit,
        Newtype(f64),
        Tuple(u32, f64),
        Struct { radius: f32, centre: (f64, f64) },
    }

    #[derive(Debug, Clone, PartialEq, Serialize)]
    #[serde(tag = "kind")]
    enum Tagged {
        Circle { radius: f64 },
    }

    #[derive(Debug, Clone, PartialEq, Serialize)]
    struct Inner {
        values: Vec<f64>,
        by_name: BTreeMap<String, f64>,
        by_step: BTreeMap<u64, Vec<f32>>,
        best: Option<f64>,
        pair: (u8, f64),
        shape: Shape,
        tagged: Tagged,
        #[serde(rename = "x/y~z")]
        renamed: f64,
    }

    #[derive(Debug, Clone, PartialEq, Serialize)]
    struct Outer {
        label: String,
        inner: Vec<Inner>,
        #[serde(skip_serializing_if = "Option::is_none")]
        last: Option<f64>,
        /// Never serialized, so never inspected.
        #[serde(skip)]
        scratch: f64,
    }

    /// A finite value with every container kind, and a `NaN` the derive skips.
    fn finite() -> Outer {
        let inner = Inner {
            values: vec![0.0, -1.5, f64::MAX, f64::MIN_POSITIVE],
            by_name: BTreeMap::from([("a~b/c".to_owned(), 2.0), ("plain".to_owned(), 3.0)]),
            by_step: BTreeMap::from([(7, vec![1.0_f32, f32::MIN])]),
            best: Some(-0.0),
            pair: (1, 4.0),
            shape: Shape::Struct {
                radius: 1.0,
                centre: (0.5, 0.25),
            },
            tagged: Tagged::Circle { radius: 2.0 },
            renamed: 5.0,
        };
        Outer {
            label: "study".to_owned(),
            inner: vec![
                inner.clone(),
                Inner {
                    best: None,
                    shape: Shape::Unit,
                    ..inner
                },
            ],
            last: None,
            scratch: f64::NAN,
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
    enum Side {
        Left,
        Right,
    }

    /// A map with float keys, which serde's own map types cannot hold.
    struct FloatKeys(Vec<(f64, f64)>);

    impl Serialize for FloatKeys {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serializer.collect_map(self.0.iter().map(|(key, value)| (key, value)))
        }
    }

    #[test]
    fn finite_values_report_nothing() {
        let value = finite();
        assert!(value.scratch.is_nan(), "the skipped field holds a NaN");
        assert_eq!(super::first_non_finite(&value), None);
        assert_eq!(super::first_non_finite(&Shape::Newtype(1.0)), None);
        assert_eq!(super::first_non_finite(&Shape::Tuple(3, 2.0)), None);
        assert_eq!(super::first_non_finite(&()), None);
        assert_eq!(super::first_non_finite("text"), None);
        assert_eq!(super::first_non_finite(&[1.0_f32, 2.0]), None);
        assert_eq!(super::first_non_finite(&FloatKeys(vec![(1.5, 1.0)])), None);
        assert_eq!(
            super::first_non_finite(&serde_json::json!({"x": [1.0, {"y": 2}]})),
            None
        );
    }

    #[test]
    fn each_non_finite_float_reports_its_exact_pointer() {
        type Poison = fn(&mut Outer, f64, f32);
        for (wide, narrow) in [
            (f64::NAN, f32::NAN),
            (f64::INFINITY, f32::INFINITY),
            (f64::NEG_INFINITY, f32::NEG_INFINITY),
        ] {
            let cases: [(&str, Poison); 11] = [
                ("/inner/1/values/2", |o, v, _| o.inner[1].values[2] = v),
                ("/inner/0/by_name/plain", |o, v, _| {
                    o.inner[0].by_name.insert("plain".to_owned(), v);
                }),
                ("/inner/1/by_step/7/1", |o, _, w| {
                    o.inner[1].by_step.insert(7, vec![1.0, w]);
                }),
                ("/inner/0/best", |o, v, _| o.inner[0].best = Some(v)),
                ("/inner/1/pair/1", |o, v, _| o.inner[1].pair.1 = v),
                ("/inner/0/shape/Newtype", |o, v, _| {
                    o.inner[0].shape = Shape::Newtype(v);
                }),
                ("/inner/0/shape/Tuple/1", |o, v, _| {
                    o.inner[0].shape = Shape::Tuple(9, v);
                }),
                ("/inner/1/shape/Struct/radius", |o, _, w| {
                    o.inner[1].shape = Shape::Struct {
                        radius: w,
                        centre: (0.0, 0.0),
                    };
                }),
                ("/inner/1/tagged/radius", |o, v, _| {
                    o.inner[1].tagged = Tagged::Circle { radius: v };
                }),
                ("/inner/0/x~1y~0z", |o, v, _| o.inner[0].renamed = v),
                ("/last", |o, v, _| o.last = Some(v)),
            ];
            for (pointer, poison) in cases {
                let mut value = finite();
                poison(&mut value, wide, narrow);
                assert_eq!(
                    super::first_non_finite(&value).as_deref(),
                    Some(pointer),
                    "{wide} at {pointer}"
                );
                // The pointer addresses the `null` serde_json writes there.
                assert_eq!(
                    serde_json::to_value(&value).unwrap().pointer(pointer),
                    Some(&serde_json::Value::Null),
                    "{wide}: serde_json agrees on {pointer}"
                );
            }
            assert_eq!(
                super::first_non_finite(&wide).as_deref(),
                Some(""),
                "the root"
            );
            assert_eq!(super::first_non_finite(&Some(narrow)).as_deref(), Some(""));
            assert_eq!(
                super::first_non_finite(&Shape::Struct {
                    radius: 0.0,
                    centre: (1.0, wide),
                })
                .as_deref(),
                Some("/Struct/centre/1")
            );
        }
    }

    #[test]
    fn the_first_non_finite_float_in_serialization_order_wins() {
        let mut value = finite();
        value.inner[1].values[0] = f64::NAN;
        value.inner[0].pair.1 = f64::INFINITY;
        value.inner[1].best = Some(f64::NEG_INFINITY);
        assert_eq!(
            super::first_non_finite(&value).as_deref(),
            Some("/inner/0/pair/1"),
            "inner 0 is serialized before inner 1"
        );
    }

    #[test]
    fn map_keys_are_escaped_and_released_after_their_entry() {
        let mut value = finite();
        value.inner[0].by_name.insert("a~b/c".to_owned(), f64::NAN);
        assert_eq!(
            super::first_non_finite(&value).as_deref(),
            Some("/inner/0/by_name/a~0b~1c")
        );

        // A key's rendering never leaks into a sibling or a later segment.
        let nested = BTreeMap::from([
            ("first/".to_owned(), BTreeMap::from([("~".to_owned(), 1.0)])),
            (
                "second".to_owned(),
                BTreeMap::from([("k".to_owned(), f64::INFINITY)]),
            ),
        ]);
        assert_eq!(
            super::first_non_finite(&nested).as_deref(),
            Some("/second/k")
        );

        // Non-string keys by their display form, as serde_json names them.
        let by_number = BTreeMap::from([(-3_i64, vec![0.0, f64::NAN])]);
        assert_eq!(
            super::first_non_finite(&by_number).as_deref(),
            Some("/-3/1")
        );
        let by_char = BTreeMap::from([('/', f64::NAN)]);
        assert_eq!(super::first_non_finite(&by_char).as_deref(), Some("/~1"));
        let by_variant = BTreeMap::from([(Side::Left, 0.0), (Side::Right, f64::NAN)]);
        assert_eq!(
            super::first_non_finite(&by_variant).as_deref(),
            Some("/Right")
        );
        let by_float = FloatKeys(vec![(0.5, 1.0), (1.5, f64::NAN)]);
        assert_eq!(super::first_non_finite(&by_float).as_deref(), Some("/1.5"));
        // serde_json names a whole float key `1.0`, where Rust displays `1`.
        let by_whole_float = FloatKeys(vec![(1.0, f64::NAN)]);
        assert_eq!(
            super::first_non_finite(&by_whole_float).as_deref(),
            Some("/1.0")
        );
        assert!(serde_json::to_value(FloatKeys(vec![(1.0, 0.0)])).unwrap()["1.0"].is_number());
    }

    #[test]
    fn a_non_finite_float_key_is_reported_at_its_entry() {
        assert_eq!(
            super::first_non_finite(&FloatKeys(vec![(1.0, 0.0), (f64::NAN, 0.0)])).as_deref(),
            Some("/NaN")
        );
        assert_eq!(
            super::first_non_finite(&FloatKeys(vec![(f64::NEG_INFINITY, 0.0)])).as_deref(),
            Some("/-inf")
        );
    }

    #[test]
    fn a_key_serde_json_refuses_ends_the_walk_without_a_hit() {
        // serde_json reports its own error for such a key; the probe must not
        // claim a non-finite float it never reached.
        let by_list = BTreeMap::from([(vec![1_u8], f64::NAN)]);
        assert_eq!(super::first_non_finite(&by_list), None);
        serde_json::to_value(&by_list).expect_err("serde_json refuses a list key");
    }
}
