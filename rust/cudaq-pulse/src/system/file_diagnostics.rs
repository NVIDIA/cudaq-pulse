// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt, fs,
    path::{Path, PathBuf},
    str::Utf8Error,
};

use serde_json::Value;

use super::{Problem, ProblemKind, QuantumSystem, SystemError, write_problems};

/// A problem located at a JSON value in a quantum-system file.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LocatedProblem<'a> {
    /// The underlying validation problem.
    pub problem: &'a Problem,
    /// File that supplied the definition.
    #[doc = include_str!("../python_links/system/LocatedProblem/file.md")]
    pub file: &'a Path,
    /// One-based line of the value.
    #[doc = include_str!("../python_links/system/LocatedProblem/line.md")]
    pub line: usize,
    /// One-based Unicode character column of the value.
    #[doc = include_str!("../python_links/system/LocatedProblem/column.md")]
    pub column: usize,
    /// The trimmed source text of the line as it was read.
    #[doc = include_str!("../python_links/system/LocatedProblem/source.md")]
    pub source: &'a str,
}

impl fmt::Display for LocatedProblem<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{}:{}: {}",
            self.file.display(),
            self.line,
            self.column,
            self.problem
        )
    }
}

/// Diagnostics collected while reading a quantum-system file.
#[derive(Debug)]
pub struct FileDiagnostics {
    file: PathBuf,
    problems: Vec<Problem>,
    positions: Vec<(usize, usize)>,
    source_lines: BTreeMap<usize, Box<str>>,
    decode_error: Option<DecodeError>,
}

#[derive(Debug)]
enum DecodeError {
    Json(serde_json::Error),
    Utf8(Utf8Error),
}

impl FileDiagnostics {
    /// File containing the invalid definition.
    pub fn file(&self) -> &Path {
        &self.file
    }

    /// Validation problems in reporting order.
    pub fn problems(&self) -> &[Problem] {
        &self.problems
    }

    pub(super) fn decode_error(&self) -> Option<&(dyn Error + 'static)> {
        match self.decode_error.as_ref()? {
            DecodeError::Json(error) => Some(error),
            DecodeError::Utf8(error) => Some(error),
        }
    }

    /// Validation problems paired with their source coordinates.
    pub fn locations(&self) -> impl Iterator<Item = LocatedProblem<'_>> {
        self.problems
            .iter()
            .zip(&self.positions)
            .map(|(problem, &(line, column))| LocatedProblem {
                problem,
                file: &self.file,
                line,
                column,
                source: self.source_lines.get(&line).map_or("", Box::as_ref),
            })
    }
}

impl fmt::Display for FileDiagnostics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_problems(
            f,
            format_args!("quantum system file {}", self.file.display()),
            self.problems.len(),
            self.locations(),
        )
    }
}

pub(super) fn read(
    path: &Path,
    decode: impl FnOnce(&Value) -> Result<QuantumSystem, SystemError>,
) -> Result<QuantumSystem, SystemError> {
    let bytes = fs::read(path).map_err(SystemError::Io)?;
    let text = std::str::from_utf8(&bytes).map_err(|error| utf8_error(path, &bytes, error))?;
    let text = normalize_newlines(text);
    let document: Value =
        serde_json::from_str(&text).map_err(|error| syntax_error(path, &text, error))?;
    let problems = if !document.is_object() {
        let kind = match &document {
            Value::Array(_) => "list",
            Value::String(_) => "str",
            Value::Bool(_) => "bool",
            Value::Number(number) if number.as_str().contains(['.', 'e', 'E']) => "float",
            Value::Number(_) => "int",
            Value::Null => "NoneType",
            Value::Object(_) => unreachable!("checked above"),
        };
        vec![problem(
            format!("the file must hold a JSON object, got {kind}"),
            Some(document),
        )]
    } else {
        match decode(&document) {
            Err(SystemError::Definition(problems)) => problems,
            other => return other,
        }
    };
    let positions = positions(&text, &problems);
    let source_lines = source_lines(&text, &positions);
    Err(SystemError::FileDefinition(Box::new(FileDiagnostics {
        file: path.into(),
        problems,
        positions,
        source_lines,
        decode_error: None,
    })))
}

fn normalize_newlines(text: &str) -> Cow<'_, str> {
    if text.contains('\r') {
        Cow::Owned(text.replace("\r\n", "\n").replace('\r', "\n"))
    } else {
        Cow::Borrowed(text)
    }
}

fn utf8_error(path: &Path, bytes: &[u8], error: Utf8Error) -> SystemError {
    let prefix = std::str::from_utf8(&bytes[..error.valid_up_to()])
        .expect("the UTF-8 error identifies a valid prefix");
    let prefix = normalize_newlines(prefix);
    SystemError::FileDefinition(Box::new(FileDiagnostics {
        file: path.into(),
        problems: vec![problem(format!("not valid UTF-8: {error}"), None)],
        positions: vec![coordinate(&prefix, prefix.len())],
        source_lines: BTreeMap::new(),
        decode_error: Some(DecodeError::Utf8(error)),
    }))
}

fn problem(message: String, value: Option<Value>) -> Problem {
    Problem {
        path: String::new(),
        kind: ProblemKind::Invalid,
        message,
        value,
        fix: None,
    }
}

fn syntax_error(path: &Path, text: &str, error: serde_json::Error) -> SystemError {
    let (message, position) = if text.trim().is_empty() {
        (
            "the file is empty; a quantum system file is a JSON object, as {\"name\": \"transmon_surface17\"}".into(),
            (1, 1),
        )
    } else {
        let rendered = error.to_string();
        let suffix = format!(" at line {} column {}", error.line(), error.column());
        let detail = rendered.strip_suffix(&suffix).unwrap_or(&rendered);
        let mut offset = if error.is_eof() {
            text.len()
        } else {
            offset_of(text, error.line(), error.column())
        };
        let reason = match detail {
            "key must be a string" => EXPECTING_PROPERTY_NAME,
            "expected ident" => {
                // Python locates an unrecognized literal at the start of its token.
                while offset > 0 && text.as_bytes()[offset - 1].is_ascii_alphabetic() {
                    offset -= 1;
                }
                "Expecting value"
            }
            "expected value" => "Expecting value",
            "expected `:`" => "Expecting ':' delimiter",
            "expected `,` or `]`" | "expected `,` or `}`" => "Expecting ',' delimiter",
            "trailing comma" => match text.as_bytes().get(offset) {
                Some(b'}') => EXPECTING_PROPERTY_NAME,
                Some(b']') => "Expecting value",
                _ => detail,
            },
            "trailing characters" => "Extra data",
            "EOF while parsing a string"
            | "invalid escape"
            | "control character (\\u0000-\\u001F) found while parsing a string" => {
                if let Some((reason, start)) = string_syntax_diagnostic(text) {
                    offset = start;
                    reason
                } else {
                    detail
                }
            }
            _ => detail,
        };
        let hint = if path
            .extension()
            .is_some_and(|extension| matches!(extension.to_str(), Some("toml" | "yaml" | "yml")))
        {
            "; a quantum system file is JSON, whatever its extension"
        } else {
            ""
        };
        (
            format!("not valid JSON: {reason}{hint}"),
            coordinate(text, offset),
        )
    };
    SystemError::FileDefinition(Box::new(FileDiagnostics {
        file: path.into(),
        problems: vec![problem(message, None)],
        positions: vec![position],
        source_lines: source_lines(text, &[position]),
        decode_error: Some(DecodeError::Json(error)),
    }))
}

fn source_lines(text: &str, positions: &[(usize, usize)]) -> BTreeMap<usize, Box<str>> {
    let wanted: BTreeSet<_> = positions.iter().map(|&(line, _)| line).collect();
    text.split('\n')
        .zip(1..)
        .filter(|(_, line)| wanted.contains(line))
        .map(|(source, line)| (line, source.trim().into()))
        .collect()
}

const EXPECTING_PROPERTY_NAME: &str = "Expecting property name enclosed in double quotes";

fn string_syntax_diagnostic(text: &str) -> Option<(&'static str, usize)> {
    // The parser may report a later byte than Python, which points to the
    // opening quote or the escape introducer. Follow escapes to find that byte.
    let mut bytes = text.bytes().enumerate();
    let mut start = None;
    while let Some((index, byte)) = bytes.next() {
        match byte {
            b'"' => {
                start = if start.is_some() { None } else { Some(index) };
            }
            b'\\' if start.is_some() => {
                let Some((escaped_at, escaped)) = bytes.next() else {
                    break;
                };
                match escaped {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                    b'u' => {
                        let end = escaped_at + 5;
                        if end >= text.len()
                            || !text.as_bytes()[escaped_at + 1..end]
                                .iter()
                                .all(u8::is_ascii_hexdigit)
                        {
                            return Some((r"Invalid \uXXXX escape", escaped_at));
                        }
                        bytes.nth(3);
                    }
                    _ => return Some((r"Invalid \escape", index)),
                }
            }
            0..=0x1f if start.is_some() => return Some(("Invalid control character at", index)),
            _ => {}
        }
    }
    start.map(|offset| ("Unterminated string starting at", offset))
}

fn offset_of(text: &str, line: usize, column: usize) -> usize {
    let start = if line <= 1 {
        0
    } else {
        text.match_indices('\n')
            .nth(line - 2)
            .map_or(text.len(), |(offset, _)| offset + 1)
    };
    let mut offset = (start + column.saturating_sub(1)).min(text.len());
    while !text.is_char_boundary(offset) {
        offset -= 1;
    }
    offset
}

fn coordinate(text: &str, offset: usize) -> (usize, usize) {
    let prefix = &text[..offset];
    let line = prefix.bytes().filter(|&byte| byte == b'\n').count() + 1;
    let column = prefix.rsplit('\n').next().unwrap_or("").chars().count() + 1;
    (line, column)
}

fn parent(path: &str) -> &str {
    let dot = path.rfind('.').unwrap_or(0);
    let bracket = path.rfind('[').unwrap_or(0);
    &path[..dot.max(bracket)]
}

fn positions(text: &str, problems: &[Problem]) -> Vec<(usize, usize)> {
    let mut wanted = BTreeSet::new();
    for problem in problems {
        let mut path = problem.path.as_str();
        while wanted.insert(path) && !path.is_empty() {
            path = parent(path);
        }
    }
    let mut index = JsonIndex {
        text,
        offset: 0,
        wanted,
        found: BTreeMap::new(),
    };
    index.value(&mut String::new());
    problems
        .iter()
        .map(|problem| {
            let mut path = problem.path.as_str();
            while !path.is_empty() && !index.found.contains_key(path) {
                path = parent(path);
            }
            coordinate(text, index.found.get(path).copied().unwrap_or(0))
        })
        .collect()
}

// This walk runs only after serde_json has validated the input. It records
// value offsets without decoding the whole document a second time.
struct JsonIndex<'a, 'paths> {
    text: &'a str,
    offset: usize,
    wanted: BTreeSet<&'paths str>,
    found: BTreeMap<String, usize>,
}

impl JsonIndex<'_, '_> {
    fn byte(&self) -> Option<u8> {
        self.text.as_bytes().get(self.offset).copied()
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.byte(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.offset += 1;
        }
    }

    fn string(&mut self) {
        self.offset += 1;
        while let Some(byte) = self.byte() {
            self.offset += 1;
            match byte {
                b'"' => return,
                b'\\' => self.offset += 1,
                _ => {}
            }
        }
    }

    fn value(&mut self, path: &mut String) {
        self.skip_whitespace();
        if self.wanted.contains(path.as_str()) {
            self.found.insert(path.clone(), self.offset);
        }
        match self.byte() {
            Some(b'{') => self.collection(path, b'}'),
            Some(b'[') => self.collection(path, b']'),
            Some(b'"') => self.string(),
            _ => {
                while matches!(self.byte(), Some(byte) if !matches!(byte, b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}'))
                {
                    self.offset += 1;
                }
            }
        }
    }

    fn collection(&mut self, path: &mut String, close: u8) {
        use std::fmt::Write as _;

        self.offset += 1;
        let prefix = path.len();
        let mut item = 0;
        loop {
            self.skip_whitespace();
            if self.byte() == Some(close) {
                self.offset += 1;
                return;
            }
            if close == b'}' {
                let key_start = self.offset;
                self.string();
                let key = serde_json::from_str::<String>(&self.text[key_start..self.offset])
                    .expect("a JSON object key was validated");
                if prefix != 0 {
                    path.push('.');
                }
                path.push_str(&key);
                self.skip_whitespace();
                self.offset += 1;
            } else {
                write!(path, "[{item}]").expect("write to a string");
                item += 1;
            }
            self.value(path);
            path.truncate(prefix);
            self.skip_whitespace();
            if self.byte() == Some(b',') {
                self.offset += 1;
            }
        }
    }
}
