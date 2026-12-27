// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, BinaryHeap},
};

use super::{
    QuantumSystem, ResidualZZ,
    dressing::{BareQudit, exchange_zz_hz, float_sum},
};

const MIN_ZZ_HZ: f64 = 1e-3;

pub(crate) struct Colours {
    pub(crate) carriers: BTreeMap<i64, usize>,
    pub(crate) count: usize,
}

pub(crate) fn colours(
    system: &QuantumSystem,
    allowed: &BTreeSet<i64>,
    groups: &[&[i64]],
) -> Result<Colours, &'static str> {
    let mut nodes = BTreeMap::new();
    let mut grouped = BTreeSet::new();
    let mut count = 0;
    for &group in groups {
        if group.is_empty() {
            return Err("staggered idle groups must contain at least one carrier");
        }
        for &qudit in group {
            if !system.qudits.contains_key(&qudit) {
                return Err("a staggered idle group names an unknown carrier");
            }
            if !grouped.insert(qudit) {
                return Err("a carrier can be named only once in staggered idle groups");
            }
            if allowed.contains(&qudit) {
                nodes.insert(qudit, count);
            }
        }
        count += usize::from(group.iter().any(|q| allowed.contains(q)));
    }
    for &qudit in allowed.difference(&grouped) {
        nodes.insert(qudit, count);
        count += 1;
    }

    let rates = pair_rates(system, allowed);
    let top = rates
        .values()
        .filter_map(|rate| rate.map(f64::abs))
        .fold(0.0, f64::max);
    let unknown_weight = if top >= MIN_ZZ_HZ { top } else { 1.0 };
    let mut edges = BTreeMap::new();
    for ([a, b], rate) in rates {
        let [a, b] = ordered_pair([nodes[&a], nodes[&b]]);
        let weight = rate.map_or(unknown_weight, f64::abs);
        if a != b && weight >= MIN_ZZ_HZ {
            *edges.entry([a, b]).or_insert(0.0) += weight;
        }
    }
    let mut neighbours = vec![Vec::new(); count];
    for ([a, b], w) in edges {
        neighbours[a].push((b, w));
        neighbours[b].push((a, w));
    }
    let colours = colour_graph(&neighbours);
    Ok(Colours {
        carriers: nodes
            .into_iter()
            .map(|(qudit, node)| (qudit, colours[node]))
            .collect(),
        count: colours.into_iter().max().unwrap_or(0) + 1,
    })
}

fn ordered_pair<T: Ord>([a, b]: [T; 2]) -> [T; 2] {
    if a <= b { [a, b] } else { [b, a] }
}

#[derive(Default)]
struct Pair<'a> {
    exchange: Vec<Option<f64>>,
    residual: Vec<&'a ResidualZZ>,
}

fn pair_rates(system: &QuantumSystem, allowed: &BTreeSet<i64>) -> BTreeMap<[i64; 2], Option<f64>> {
    let mut pairs = BTreeMap::<_, Pair<'_>>::new();
    for coupling in &system.couplings {
        let pair = ordered_pair(coupling.qudits);
        if pair.iter().all(|qudit| allowed.contains(qudit)) {
            pairs
                .entry(pair)
                .or_default()
                .exchange
                .push(coupling.strength_hz);
        }
    }
    for term in &system.residual_zz {
        let pair = ordered_pair(term.qudits);
        if pair.iter().all(|qudit| allowed.contains(qudit)) {
            pairs.entry(pair).or_default().residual.push(term);
        }
    }
    pairs
        .into_iter()
        .map(|(ids, pair)| (ids, pair_rate(system, ids, pair)))
        .collect()
}

fn pair_rate(system: &QuantumSystem, ids: [i64; 2], pair: Pair<'_>) -> Option<f64> {
    if pair.exchange.is_empty() {
        let rate = float_sum(pair.residual.into_iter().filter_map(|term| {
            (term.levels.is_none() || term.levels == Some([1, 1])).then_some(term.rate_hz)
        }));
        return rate.is_finite().then_some(rate);
    }
    let exchange = float_sum(pair.exchange.into_iter().collect::<Option<Vec<_>>>()?);
    let bare = |index| {
        let qudit = system.qudits.get(&index)?;
        Some(BareQudit {
            frequency: qudit.frequency,
            anharmonicity_hz: qudit.anharmonicity_hz,
            levels: 3,
        })
    };
    let mut residual = [[0.0; 3]; 3];
    for term in pair.residual {
        match term.levels {
            None => {
                for (i, row) in residual.iter_mut().enumerate() {
                    for (j, cell) in row.iter_mut().enumerate() {
                        *cell += term.rate_hz * (i * j) as f64;
                    }
                }
            }
            Some([i, j]) if i < 3 && j < 3 => {
                let [i, j] = if term.qudits == ids { [i, j] } else { [j, i] };
                residual[i][j] += term.rate_hz;
            }
            Some(_) => {}
        }
    }
    exchange_zz_hz(
        system.model.kind?,
        [bare(ids[0])?, bare(ids[1])?],
        exchange,
        residual,
    )
}

fn colour_graph(neighbours: &[Vec<(usize, f64)>]) -> Vec<usize> {
    let mut assigned = vec![None; neighbours.len()];
    let mut seen = vec![BTreeSet::new(); neighbours.len()];
    // Positive finite weights sort in numeric order by their float bits.
    let degree: Vec<_> = neighbours
        .iter()
        .map(|edges| float_sum(edges.iter().map(|&(_, weight)| weight)).to_bits())
        .collect();
    let mut pending: BinaryHeap<_> = degree
        .iter()
        .enumerate()
        .map(|(node, &degree)| (0, degree, Reverse(node)))
        .collect();
    while let Some((saturation, _, Reverse(node))) = pending.pop() {
        if assigned[node].is_some() || seen[node].len() != saturation {
            continue;
        }
        let colour = (0..).find(|colour| !seen[node].contains(colour)).unwrap();
        assigned[node] = Some(colour);
        for &(other, _) in &neighbours[node] {
            if assigned[other].is_none() && seen[other].insert(colour) {
                pending.push((seen[other].len(), degree[other], Reverse(other)));
            }
        }
    }
    assigned.into_iter().map(Option::unwrap).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct Case {
        system: serde_json::Value,
        rates: Vec<(i64, i64, Option<f64>)>,
    }

    #[test]
    fn zz_rates_match_python_for_supported_hamiltonians() {
        let cases: Vec<Case> =
            serde_json::from_str(include_str!("../../../../tests/parity/idle_stagger.json"))
                .unwrap();
        for case in cases {
            let system = QuantumSystem::from_dict(&case.system).unwrap();
            let qudits = system.qudits.keys().copied().collect();
            let rates = pair_rates(&system, &qudits);
            assert_eq!(rates.len(), case.rates.len());
            for (a, b, expected) in case.rates {
                match (rates[&[a, b]], expected) {
                    (Some(actual), Some(expected)) => assert!(
                        (actual - expected).abs() <= 1e-5,
                        "{}, pair {a}/{b}, Rust {actual} Hz and Python {expected} Hz",
                        system.name()
                    ),
                    (actual, expected) => assert_eq!(actual, expected),
                }
            }
        }
    }
}
