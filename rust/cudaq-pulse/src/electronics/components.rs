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
            $(
                #[doc = concat!("A handle to a shared [`", stringify!($kind), "`](crate::electronics::", stringify!($kind), ").")]
                $kind(Rc<$kind>)
            ),+
        }

        impl Part {
            fn address(&self) -> usize {
                match self { $(Self::$kind(part) => Rc::as_ptr(part) as usize),+ }
            }

            fn kind(&self) -> &'static str {
                match self {
                    $(Self::$kind(_) => match stringify!($kind) {
                        "Dac" => "DAC",
                        "Adc" => "ADC",
                        name => name,
                    }),+
                }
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

impl Part {
    fn children(&self, mut visit: impl FnMut(&str, Part, bool)) {
        match self {
            Self::Output(output) => {
                visit("sequencer", output.sequencer.clone().into(), true);
                for (index, dac) in output.dacs.iter().enumerate() {
                    visit(&format!("dacs[{index}]"), dac.clone().into(), true);
                }
                visit("tones", output.tones.clone().into(), true);
                visit("memory", output.memory.clone().into(), true);
                if let Some(delay) = &output.fine_delay {
                    visit("fine_delay", delay.clone().into(), true);
                }
            }
            Self::Input(input) => {
                visit("sequencer", input.sequencer.clone().into(), true);
                visit("adc", input.adc.clone().into(), true);
                visit("discriminator", input.discriminator.clone().into(), true);
                visit("tones", input.tones.clone().into(), true);
            }
            Self::Sequencer(sequencer) => {
                if let Some(reference) = &sequencer.reference {
                    visit("reference", reference.clone().into(), false);
                }
            }
            Self::Wire(wire) => {
                let source = match &wire.source {
                    WireSource::Input(input) => input.clone().into(),
                    WireSource::Discriminator(discriminator) => discriminator.clone().into(),
                };
                let target = match &wire.target {
                    WireTarget::Sequencer(sequencer) => sequencer.clone().into(),
                    WireTarget::Output(output) => output.clone().into(),
                };
                visit("source", source, false);
                visit("target", target, false);
                if let Some(link) = &wire.via {
                    visit("via", link.clone().into(), true);
                }
            }
            _ => {}
        }
    }

    fn owned_paths(&self, path: &str, found: &mut BTreeMap<String, Part>) {
        found.insert(path.to_owned(), self.clone());
        self.children(|name, part, owned| {
            if owned {
                part.owned_paths(&format!("{path}.{name}"), found);
            }
        });
    }
}

/// Named instrument parts in declaration order.
#[derive(Clone, Debug, Default)]
pub struct Parts {
    flat: Vec<(String, Part)>,
    declarations: Vec<PartDeclaration>,
}

#[derive(Clone, Debug)]
enum PartDeclaration {
    Direct(usize),
    Group(String),
}

impl Parts {
    /// Store a named part, replacing an earlier entry under the same name in place.
    pub fn insert(&mut self, name: impl Into<String>, part: impl Into<Part>) {
        let index = self.store(name.into(), part.into());
        if !self.declared_names().any(|name| name == self.flat[index].0) {
            self.declarations.push(PartDeclaration::Direct(index));
        }
    }

    fn store(&mut self, name: String, part: Part) -> usize {
        if let Some((index, (_, prior))) = self
            .flat
            .iter_mut()
            .enumerate()
            .find(|(_, (existing, _))| existing == &name)
        {
            *prior = part;
            index
        } else {
            let index = self.flat.len();
            self.flat.push((name, part));
            index
        }
    }

    pub(super) fn declared_names(&self) -> impl Iterator<Item = &str> {
        self.declarations
            .iter()
            .map(|declaration| match declaration {
                PartDeclaration::Direct(index) => self.flat[*index].0.as_str(),
                PartDeclaration::Group(name) => name.as_str(),
            })
    }

    /// Look up a part by its declared name or a path to a constituent part.
    pub fn get(&self, name: &str) -> Option<Part> {
        self.flat
            .iter()
            .find_map(|(path, part)| (path == name).then(|| part.clone()))
            .or_else(|| {
                self.walk()
                    .into_iter()
                    .find_map(|(path, part)| (path == name).then_some(part))
            })
    }

    /// Return the first declared or discovered path to this instance of a part.
    pub fn name_of(&self, part: &Part) -> Option<String> {
        self.walk()
            .into_iter()
            .find_map(|(path, item)| (item.address() == part.address()).then_some(path))
    }

    /// Iterate over stored names and parts in declaration order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Part)> {
        self.flat.iter().map(|(name, part)| (name.as_str(), part))
    }

    /// Store the component's parts under paths prefixed by the component name.
    pub fn add_component(&mut self, name: &str, component: &impl Component) {
        self.declare_group(name);
        for (field, part) in component.parts().flat {
            self.store(format!("{name}.{field}"), part);
        }
    }

    fn declare_group(&mut self, name: &str) {
        if !self.declared_names().any(|existing| existing == name) {
            self.declarations
                .push(PartDeclaration::Group(name.to_owned()));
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
            item.children(|name, part, owned| {
                if owned {
                    visit(format!("{path}.{name}"), &part, seen, parts);
                }
            });
        }

        let mut parts = Vec::new();
        let mut seen = BTreeSet::new();
        for (name, part) in &self.flat {
            visit(name.clone(), part, &mut seen, &mut parts);
        }
        parts
    }
}

/// An instrument made of named parts. Use `#[derive(Component)]` on a struct of parts.
pub trait Component {
    /// Return the named parts declared by this component.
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
        let previous = parts.declarations.len();
        for (index, item) in self.iter().enumerate() {
            item.append(&format!("{name}[{index}]"), parts);
        }
        parts.declarations.truncate(previous);
        if !self.is_empty() {
            parts.declare_group(name);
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
    dropped: BTreeMap<usize, String>,
    missing: BTreeMap<usize, String>,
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
            dropped: BTreeMap::new(),
            missing: BTreeMap::new(),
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
        let mut before = Parts::default();
        before.insert(selected_name.clone(), selected.clone());
        // Every replacement address matters. A new part can occupy more
        // than one address when, for example, two DAC slots share a device.
        let mut after = BTreeMap::new();
        replacement.owned_paths(&selected_name, &mut after);
        for (path, old) in before.walk() {
            if self.names.get(&old.address()) != Some(&path) {
                continue;
            }
            if let Some(prior) = self.dropped.insert(old.address(), selected_name.clone()) {
                if prior == selected_name {
                    return Err(
                        format!("the selector picked {path} twice; pick each part once").into(),
                    );
                }
                let (outer, inner) = if old.address() == selected.address() {
                    (&prior, &selected_name)
                } else {
                    (&selected_name, &prior)
                };
                return Err(format!(
                    "the selector picked {outer} and {inner}, a part inside it; replace the one, or the other inside the part given for the one"
                ).into());
            }
            if let Some(new) = after.get(&path)
                && std::mem::discriminant(&old) == std::mem::discriminant(new)
            {
                if new.address() != old.address() {
                    let key = *self.aliases.entry(new.address()).or_insert(old.address());
                    self.aliases.insert(old.address(), key);
                }
                self.replacements.insert(old.address(), new.clone());
            } else {
                self.missing.insert(old.address(), path);
            }
        }
        Ok(())
    }

    fn check_references(&self, parts: &Parts) -> Result {
        if self.missing.is_empty() {
            return Ok(());
        }
        let mut visit: Vec<_> = parts.iter().map(|(_, part)| part.clone()).collect();
        let mut seen = BTreeSet::new();
        while let Some(user) = visit.pop() {
            let address = user.address();
            if !seen.insert(address) {
                continue;
            }
            let mut dangling = None;
            user.children(|field, item, _| {
                if dangling.is_none()
                    && !self.dropped.contains_key(&address)
                    && let Some(path) = self.missing.get(&item.address())
                {
                    let swap = &self.dropped[&item.address()];
                    let relative = path.strip_prefix(swap).unwrap_or(path).trim_start_matches('.');
                    let field = field.split('[').next().unwrap_or(field);
                    let user = self.names.get(&address).map_or_else(
                        || user.kind().to_owned(),
                        |name| format!("{name}.{field}"),
                    );
                    dangling = Some(format!(
                        "replace: {user} uses {path}, which the swap of {swap} takes away: the new part has no {} at {relative}; swap that use too, or keep the part it uses",
                        item.kind(),
                    ));
                }
                visit.push(item);
            });
            if let Some(detail) = dangling {
                return Err(detail.into());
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
    copy.check_references(parts)?;
    Ok(Parts {
        flat: parts
            .iter()
            .map(|(name, part)| (name.to_owned(), copy.part(part)))
            .collect(),
        declarations: parts.declarations.clone(),
    })
}

impl System {
    /// Derive a system from named parts, analog lines and digital feedback wiring.
    pub fn from_parts(parts: Parts, lines: Vec<Line>, wires: Vec<Rc<Wire>>) -> Result<Self> {
        if parts.declared_names().any(str::is_empty) {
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
