// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
};

use super::{
    Adc, Dac, DigitalLink, Discriminator, FineDelay, Input, Line, Memory, Output, Rack, Reference,
    Result, Sequencer, System, Tones, Wire, WireSource, WireTarget,
};

macro_rules! parts {
    ($($kind:ident),+ $(,)?) => {
        /// An instrument part referenced by identity.
        #[derive(Clone, Debug)]
        #[doc = include_str!("../python_links/electronics/Part.md")]
        pub enum Part {
            $($kind(Rc<$kind>)),+
        }

        impl Part {
            fn address(&self) -> usize {
                match self { $(Self::$kind(part) => Rc::as_ptr(part) as usize),+ }
            }
        }

        $(
            impl From<Rc<$kind>> for Part {
                fn from(part: Rc<$kind>) -> Self {
                    Self::$kind(part)
                }
            }

            impl TryFrom<Part> for Rc<$kind> {
                type Error = super::ElectronicsError;

                fn try_from(part: Part) -> Result<Self> {
                    match part {
                        Part::$kind(part) => Ok(part),
                        _ => Err(concat!("expected ", stringify!($kind)).into()),
                    }
                }
            }
        )+
    };
}

parts!(
    Reference,
    Sequencer,
    Dac,
    Adc,
    Tones,
    Memory,
    Discriminator,
    DigitalLink,
    FineDelay,
    Output,
    Input,
    Wire
);

/// Named instrument parts in declaration order.
#[derive(Clone, Debug, Default)]
pub struct Parts(Vec<(String, Part)>);

impl Parts {
    pub fn insert(&mut self, name: impl Into<String>, part: impl Into<Part>) {
        let name = name.into();
        let part = part.into();
        if let Some((_, prior)) = self.0.iter_mut().find(|(existing, _)| existing == &name) {
            *prior = part;
        } else {
            self.0.push((name, part));
        }
    }

    pub fn get(&self, name: &str) -> Option<Part> {
        self.0
            .iter()
            .find_map(|(path, part)| (path == name).then(|| part.clone()))
            .or_else(|| {
                self.walk()
                    .into_iter()
                    .find_map(|(path, part)| (path == name).then_some(part))
            })
    }

    pub fn name_of(&self, part: &Part) -> Option<String> {
        self.walk()
            .into_iter()
            .find_map(|(path, item)| (item.address() == part.address()).then_some(path))
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &Part)> {
        self.0.iter().map(|(name, part)| (name.as_str(), part))
    }

    pub fn add_component(&mut self, name: &str, component: &impl Component) {
        for (field, part) in component.parts().0 {
            self.insert(format!("{name}.{field}"), part);
        }
    }

    fn walk(&self) -> Vec<(String, Part)> {
        fn visit(
            path: String,
            item: &Part,
            seen: &mut BTreeSet<usize>,
            parts: &mut Vec<(String, Part)>,
        ) {
            if !seen.insert(item.address()) {
                return;
            }
            parts.push((path.clone(), item.clone()));
            let mut child =
                |name: &str, part: Part| visit(format!("{path}.{name}"), &part, seen, parts);
            match item {
                Part::Output(output) => {
                    child("sequencer", output.sequencer.clone().into());
                    for (index, dac) in output.dacs.iter().enumerate() {
                        child(&format!("dacs[{index}]"), dac.clone().into());
                    }
                    child("tones", output.tones.clone().into());
                    child("memory", output.memory.clone().into());
                    if let Some(delay) = &output.fine_delay {
                        child("fine_delay", delay.clone().into());
                    }
                }
                Part::Input(input) => {
                    child("sequencer", input.sequencer.clone().into());
                    child("adc", input.adc.clone().into());
                    child("discriminator", input.discriminator.clone().into());
                    child("tones", input.tones.clone().into());
                }
                Part::Wire(wire) => {
                    if let Some(link) = &wire.via {
                        child("via", link.clone().into());
                    }
                }
                _ => {}
            }
        }

        let mut parts = Vec::new();
        let mut seen = BTreeSet::new();
        for (name, part) in &self.0 {
            visit(name.clone(), part, &mut seen, &mut parts);
        }
        parts
    }
}

/// An instrument made of named parts. Use `#[derive(Component)]` on a struct of parts.
pub trait Component {
    fn parts(&self) -> Parts;
}

/// Field expansion used by the component derive macro.
#[doc(hidden)]
pub trait ComponentField {
    fn append(&self, name: &str, parts: &mut Parts);
}

impl<T> ComponentField for Rc<T>
where
    Part: From<Rc<T>>,
{
    fn append(&self, name: &str, parts: &mut Parts) {
        parts.insert(name, self.clone());
    }
}

impl<T: ComponentField> ComponentField for Option<T> {
    fn append(&self, name: &str, parts: &mut Parts) {
        if let Some(part) = self {
            part.append(name, parts);
        }
    }
}

impl<T: ComponentField> ComponentField for [T] {
    fn append(&self, name: &str, parts: &mut Parts) {
        for (index, item) in self.iter().enumerate() {
            item.append(&format!("{name}[{index}]"), parts);
        }
    }
}

impl<T: ComponentField, const N: usize> ComponentField for [T; N] {
    fn append(&self, name: &str, parts: &mut Parts) {
        self.as_slice().append(name, parts);
    }
}

impl<T: ComponentField> ComponentField for Vec<T> {
    fn append(&self, name: &str, parts: &mut Parts) {
        self.as_slice().append(name, parts);
    }
}

struct CopyParts {
    names: BTreeMap<usize, String>,
    replacements: BTreeMap<usize, Part>,
    aliases: BTreeMap<usize, usize>,
    made: BTreeMap<usize, Part>,
}

impl CopyParts {
    fn new(parts: &Parts) -> Self {
        Self {
            names: parts
                .walk()
                .into_iter()
                .map(|(name, part)| (part.address(), name))
                .collect(),
            replacements: BTreeMap::new(),
            aliases: BTreeMap::new(),
            made: BTreeMap::new(),
        }
    }

    fn pointer<T>(&mut self, value: &Rc<T>) -> Rc<T>
    where
        Part: From<Rc<T>>,
        Rc<T>: TryFrom<Part>,
    {
        match self.part(&value.clone().into()).try_into() {
            Ok(value) => value,
            Err(_) => unreachable!("the part retains its kind"),
        }
    }

    fn part(&mut self, original: &Part) -> Part {
        let address = original.address();
        let key = self.aliases.get(&address).copied().unwrap_or(address);
        if let Some(part) = self.made.get(&key) {
            return part.clone();
        }
        if !self.names.contains_key(&key) {
            return original.clone();
        }
        let selected = self.replacements.get(&key).unwrap_or(original).clone();
        let name = self.names.get(&key).cloned();
        macro_rules! named {
            ($item:ident) => {{
                let mut copy = (*$item).clone();
                if let Some(name) = name {
                    copy.name = name;
                }
                Rc::new(copy).into()
            }};
        }
        let part: Part = match selected {
            Part::Reference(part) => named!(part),
            Part::Dac(part) => named!(part),
            Part::Adc(part) => named!(part),
            Part::Tones(part) => named!(part),
            Part::Memory(part) => named!(part),
            Part::Discriminator(part) => named!(part),
            Part::FineDelay(part) => named!(part),
            Part::DigitalLink(part) => Rc::new(*part).into(),
            Part::Sequencer(part) => {
                let mut part = (*part).clone();
                if let Some(name) = name {
                    part.name = name;
                }
                part.reference = part
                    .reference
                    .as_ref()
                    .map(|reference| self.pointer(reference));
                Rc::new(part).into()
            }
            Part::Output(part) => {
                let mut part = (*part).clone();
                if let Some(name) = name {
                    part.name = name;
                }
                part.sequencer = self.pointer(&part.sequencer);
                part.dacs = part.dacs.iter().map(|dac| self.pointer(dac)).collect();
                part.tones = self.pointer(&part.tones);
                part.memory = self.pointer(&part.memory);
                part.fine_delay = part.fine_delay.as_ref().map(|delay| self.pointer(delay));
                Rc::new(part).into()
            }
            Part::Input(part) => {
                let mut part = (*part).clone();
                if let Some(name) = name {
                    part.name = name;
                }
                part.sequencer = self.pointer(&part.sequencer);
                part.adc = self.pointer(&part.adc);
                part.discriminator = self.pointer(&part.discriminator);
                part.tones = self.pointer(&part.tones);
                Rc::new(part).into()
            }
            Part::Wire(part) => Rc::new(self.wire(&part)).into(),
        };
        self.made.insert(key, part.clone());
        part
    }

    fn wire(&mut self, wire: &Wire) -> Wire {
        Wire {
            source: match &wire.source {
                WireSource::Input(input) => self.pointer(input).into(),
                WireSource::Discriminator(discriminator) => self.pointer(discriminator).into(),
            },
            target: match &wire.target {
                WireTarget::Sequencer(sequencer) => self.pointer(sequencer).into(),
                WireTarget::Output(output) => self.pointer(output).into(),
            },
            via: wire.via.as_ref().map(|link| self.pointer(link)),
            measured_ns: wire.measured_ns,
        }
    }

    fn line(&mut self, line: Line) -> Line {
        match line {
            Line::Drive {
                output,
                element,
                stages,
            } => Line::Drive {
                output: self.pointer(&output),
                element,
                stages,
            },
            Line::Probe {
                output,
                element,
                stages,
            } => Line::Probe {
                output: self.pointer(&output),
                element,
                stages,
            },
            Line::Return {
                input,
                element,
                stages,
            } => Line::Return {
                input: self.pointer(&input),
                element,
                stages,
            },
        }
    }

    fn swap(&mut self, selected: &Part, replacement: Part) -> Result {
        let selected_name = self
            .names
            .get(&selected.address())
            .ok_or("the selected part is outside this component")?
            .clone();
        if std::mem::discriminant(selected) != std::mem::discriminant(&replacement) {
            return Err("a replacement must have the same kind as its selected part".into());
        }
        let before = Parts(vec![(selected_name.clone(), selected.clone())]);
        let after = Parts(vec![(selected_name, replacement)]);
        let after: BTreeMap<_, _> = after.walk().into_iter().collect();
        for (path, old) in before.walk() {
            if self.names.get(&old.address()) != Some(&path) {
                continue;
            }
            if let Some(new) = after.get(&path)
                && std::mem::discriminant(&old) == std::mem::discriminant(new)
            {
                if self.replacements.contains_key(&old.address()) {
                    return Err(format!("{path} was selected more than once").into());
                }
                if new.address() != old.address() {
                    let key = *self.aliases.entry(new.address()).or_insert(old.address());
                    self.aliases.insert(old.address(), key);
                }
                self.replacements.insert(old.address(), new.clone());
            }
        }
        Ok(())
    }
}

/// Copy a component's wiring with one selected part replaced everywhere it is used.
#[doc = include_str!("../python_links/electronics/replace.md")]
pub fn replace(parts: &Parts, selected: &Part, replacement: impl Into<Part>) -> Result<Parts> {
    replace_many(parts, [(selected.clone(), replacement.into())])
}

/// Replace several parts in one copy, keeping the instrument's shared references.
pub fn replace_many(
    parts: &Parts,
    replacements: impl IntoIterator<Item = (Part, Part)>,
) -> Result<Parts> {
    let mut copy = CopyParts::new(parts);
    for (selected, replacement) in replacements {
        copy.swap(&selected, replacement)?;
    }
    Ok(Parts(
        parts
            .iter()
            .map(|(name, part)| (name.to_owned(), copy.part(part)))
            .collect(),
    ))
}

impl System {
    /// Derive a system from named parts, analog lines and digital feedback wiring.
    pub fn from_parts(parts: Parts, lines: Vec<Line>, wires: Vec<Rc<Wire>>) -> Result<Self> {
        if parts.iter().any(|(name, _)| name.is_empty()) {
            return Err("every part needs a name".into());
        }
        let mut copy = CopyParts::new(&parts);
        for line in &lines {
            let hardware: Part = match line {
                Line::Drive { output, .. } | Line::Probe { output, .. } => output.clone().into(),
                Line::Return { input, .. } => input.clone().into(),
            };
            if !copy.names.contains_key(&hardware.address()) {
                return Err(format!(
                    "the {} line of element {} uses a part outside the system",
                    line.kind(),
                    line.element()
                )
                .into());
            }
        }
        let mut sequencers = Vec::new();
        let mut inputs = Vec::new();
        let mut all_wires = wires;
        for (_, part) in parts.walk() {
            match part {
                Part::Sequencer(sequencer) => sequencers.push(copy.pointer(&sequencer)),
                Part::Wire(wire) => all_wires.push(wire),
                Part::Input(input) => inputs.push(copy.pointer(&input)),
                _ => {}
            }
        }
        let all_wires = super::unique(all_wires)
            .iter()
            .map(|wire| copy.wire(wire))
            .collect();
        let lines = lines.into_iter().map(|line| copy.line(line)).collect();
        let mut system = Rack {
            sequencers,
            lines,
            wires: all_wires,
        }
        .derive_wiring([], &inputs)?;
        system.parts = parts;
        Ok(system)
    }

    #[doc = include_str!("../python_links/electronics/System/parts.md")]
    pub fn parts(&self) -> &Parts {
        &self.parts
    }

    #[doc = include_str!("../python_links/electronics/System/name_of.md")]
    pub fn name_of(&self, part: &Part) -> Option<String> {
        self.parts.name_of(part)
    }
}
