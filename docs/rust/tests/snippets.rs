// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, fs, io, path::Path, process::Command};

use serde::Deserialize;

#[derive(Deserialize)]
struct Example {
    source: String,
    regions: BTreeMap<String, Region>,
}

#[derive(Deserialize)]
struct Region {
    gpu: bool,
    output: Option<String>,
    #[serde(default)]
    abridged: bool,
    #[serde(default)]
    print_comments: Vec<String>,
}

fn sections(stdout: &str) -> Result<BTreeMap<&str, Vec<&str>>, String> {
    let mut seen = BTreeMap::new();
    let mut name = None;
    for line in stdout.lines().map(str::trim_end) {
        if let Some(region) = line.strip_prefix('\x1e') {
            if seen.insert(region, Vec::new()).is_some() {
                return Err(format!("region {region} was printed twice"));
            }
            name = Some(region);
        } else if let Some(region) = name {
            seen.get_mut(region).unwrap().push(line);
        } else if !line.is_empty() {
            return Err(format!("printed before the first region: {line:?}"));
        }
    }
    Ok(seen)
}

fn abridges(shown: &str, printed: &[&str]) -> bool {
    let mut text = String::new();
    let mut ends = Vec::new();
    for line in printed {
        text.extend(line.chars().filter(|c| !c.is_whitespace()));
        ends.push(text.len());
    }
    let compact: String = shown.chars().filter(|c| !c.is_whitespace()).collect();
    let pieces: Vec<_> = compact.split("...").collect();
    if pieces.len() == 1 {
        return compact == text;
    }
    if pieces.iter().all(|piece| piece.is_empty()) || !text.starts_with(pieces[0]) {
        return false;
    }
    let mut at = pieces[0].len();
    for (i, piece) in pieces.iter().enumerate().skip(1) {
        let found = if i + 1 == pieces.len() {
            text.ends_with(piece).then(|| text.len() - piece.len())
        } else {
            text[at..].find(piece).map(|relative| at + relative)
        };
        let Some(found) = found else { return false };
        if found < at || ends.iter().any(|&end| at < end && end < found) {
            return false;
        }
        at = found + piece.len();
    }
    at == text.len()
}

fn check_output(expected: &Region, printed: &[&str]) -> bool {
    if let Some(shown) = &expected.output {
        return if expected.abridged {
            abridges(shown, printed)
        } else {
            printed.iter().copied().eq(shown.lines().map(str::trim_end))
        };
    }
    expected.print_comments.len() <= printed.len()
        && expected
            .print_comments
            .iter()
            .zip(printed)
            .all(|(want, got)| {
                want == got
                    || want
                        .strip_prefix(got)
                        .is_some_and(|rest| rest.starts_with([',', ' ', ':']))
            })
}

fn run_example(package: &Path, name: &str, example: Example) -> Result<(), String> {
    let mut cargo = Command::new(env!("CARGO"));
    cargo.current_dir(package).args([
        "run",
        "--quiet",
        "--offline",
        "--locked",
        "-j",
        "1",
        "--example",
        name,
    ]);
    if cfg!(feature = "gpu") {
        cargo.args(["--features", "gpu"]);
    }
    let output = cargo
        .env("CUDAQ_PULSE_DOCS_REGIONS", "1")
        .output()
        .map_err(|error| error.to_string())?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).into_owned());
    }
    let stdout = String::from_utf8(output.stdout).map_err(|error| error.to_string())?;
    let mut seen = sections(&stdout)?;
    for (name, region) in &example.regions {
        if region.gpu && !cfg!(feature = "gpu") {
            continue;
        }
        let Some(printed) = seen.remove(name.as_str()) else {
            return Err(format!("{} did not print region {name}", example.source));
        };
        if !check_output(region, &printed) {
            return Err(format!(
                "{} region {name} printed {printed:?}",
                example.source
            ));
        }
    }
    if !seen.is_empty() {
        return Err(format!(
            "{} printed undocumented regions: {:?}",
            example.source,
            seen.keys()
        ));
    }
    Ok(())
}

#[test]
fn rust_snippets_match_the_documented_outputs() {
    let package = Path::new(env!("CARGO_MANIFEST_DIR"));
    let paths = match fs::read_dir(package.join("expected")) {
        Ok(paths) => paths,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return,
        Err(error) => panic!("could not read expected Rust snippets: {error}"),
    };
    let mut failures = Vec::new();
    for item in paths {
        let path = item.unwrap().path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
            continue;
        }
        let example = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        let name = path.file_stem().unwrap().to_str().unwrap();
        if let Err(error) = run_example(package, name, example) {
            failures.push(format!("{name}: {error}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn readme_rust_example_prints_the_documented_schedule() {
    let package = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = package.join("../..");
    let readme = fs::read_to_string(root.join("README.md")).unwrap();
    let section = readme
        .split_once("## Get started with Rust\n")
        .expect("README has a Rust Getting Started section")
        .1
        .split("\n## ")
        .next()
        .unwrap();
    let command = section
        .split_once("```bash\n")
        .expect("Rust README has a Cargo command")
        .1
        .split_once("\n```")
        .unwrap()
        .0;
    let expected = section
        .split_once("```text\n")
        .expect("Rust README has a schedule")
        .1
        .split_once("\n```")
        .unwrap()
        .0;
    let args = command
        .strip_prefix("cargo run ")
        .expect("Rust README runs a Cargo example");
    let output = Command::new(env!("CARGO"))
        .current_dir(root)
        .args(["run", "--quiet", "--offline", "--locked", "-j", "1"])
        .args(args.split_whitespace())
        .env_remove("CUDAQ_PULSE_DOCS_REGIONS")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(stdout.trim_end(), expected);
}
