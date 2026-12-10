# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sites of a quantum system, the site each qudit starts at, and its
zones: plain data, checked when the system is built, carried by its
fingerprint, pickles and system files, and absent from the controller export."""

from __future__ import annotations

import json
import pickle
import re
from types import MappingProxyType

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse._errors import InvalidTypeError, QuantumSystemDefinitionError
from cudaq_pulse.controller import DriveLine
from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit, ResidualZZ

DRIVE = MicrowaveDrive(amplitude_scale_rad_per_ns=0.05)
SITES = [(4.0 * i, 0.0) for i in range(4)] + [(4.0 * i, 20.0) for i in range(4)]
ZONES = {"storage": range(0, 4), "entangling": range(4, 8)}


def _qudits(frequency_hz=None, sites=(0, 1, 2, 3)):
    return {
        i: PhysicalQudit(
            i,
            None if frequency_hz is None else frequency_hz + 1.0e7 * i,
            0.0,
            0.0,
            drive=DRIVE,
            site=site,
        )
        for i, site in enumerate(sites)
    }


def _system(frequency_hz=None, sites=SITES, zones=ZONES, starts=(0, 1, 2, 3), **more):
    return pulse.quantum_system(
        name="zoned",
        qudits=_qudits(frequency_hz, starts),
        sites=sites,
        zones=zones,
        clock_ghz=1.0,
        **more,
    )


def _problems(error):
    return [(p.path, p.message) for p in error.value.problems]


def test_a_system_holds_its_sites_zones_and_where_each_qudit_starts():
    qs = _system()
    assert qs.sites == tuple((float(x), float(y)) for x, y in SITES)
    assert qs.zones == {"storage": frozenset(range(4)), "entangling": frozenset(range(4, 8))}
    assert isinstance(qs.zones, MappingProxyType)
    assert [qs.physical_qudits[i].site for i in range(4)] == [0, 1, 2, 3]
    with pytest.raises(TypeError):
        qs.zones["readout"] = frozenset()  # type: ignore[index]


def test_a_system_without_sites_has_none_and_its_qudits_none():
    qs = pulse.quantum_system(name="plain", qudits=_qudits(5.0e9, (None,) * 4))
    assert qs.sites == () and dict(qs.zones) == {}
    assert all(q.site is None for q in qs.physical_qudits.values())
    assert type(qs._description).__name__ == "_Description"
    assert pulse.quantum_system("transmon_surface17").sites == ()


def test_zones_may_overlap_leave_sites_out_or_be_empty():
    qs = _system(zones={"left": [0, 4], "all": range(8), "none": [], "row": np.arange(2)})
    assert qs.zones["left"] == {0, 4} and qs.zones["none"] == frozenset()
    assert qs.zones["row"] == {0, 1}
    assert all(type(site) is int for zone in qs.zones.values() for site in zone)
    assert _system(zones=None).zones == {}


def test_a_qudit_may_have_no_site_in_a_system_with_sites():
    qs = _system(starts=(0, None, 5, None))
    assert {i: q.site for i, q in qs.physical_qudits.items()} == {0: 0, 1: None, 2: 5, 3: None}


def test_three_coordinates_are_a_site_too():
    qs = _system(sites=[(0, 0, 0), (0, 0, 5.5), (1, 2, 3), (4, 5, 6)], zones={"top": [1]})
    assert qs.sites[1] == (0.0, 0.0, 5.5)


@pytest.mark.parametrize(
    ("change", "path", "message"),
    [
        ({"sites": [(0.0, 0.0), (1.0,)]}, "sites[1]", "is not a position"),
        ({"sites": [(0.0, 0.0), (0.0, float("nan"))]}, "sites[1]", "is not a position"),
        ({"sites": [(0.0, 0.0), (True, 1.0)]}, "sites[1]", "is not a position"),
        ({"sites": [(0, 0), (0, 0, 1)]}, "sites[1]", "has 3 coordinates and the first site has 2"),
        ({"sites": [(0, 0), (1, 0), (0, 0)]}, "sites[2]", "where site 0 is"),
        ({"sites": []}, "sites", "is empty"),
        ({"sites": "abc"}, "sites", "must be a list of positions"),
        ({"zones": {"entangling": [8]}}, "zones.entangling", "site 8 is not a site"),
        ({"zones": {"entangling": [-1]}}, "zones.entangling", "site -1 is not a site"),
        ({"zones": {"entangling": [1.5]}}, "zones.entangling", "is not a site index"),
        ({"zones": {"entangling": [True]}}, "zones.entangling", "is not a site index"),
        ({"zones": {"entangling": "0123"}}, "zones.entangling", "must be the zone's sites"),
        ({"zones": {"": [0]}}, "zones", "is not a zone name"),
        ({"zones": {3: [0]}}, "zones", "is not a zone name"),
        ({"zones": [0, 1]}, "zones", "must map each zone's name"),
        ({"starts": (0, 0, 1, 2)}, "qudits[1].site", "site 0 is where qudit 0 starts"),
        ({"starts": (0, 1, 2, 8)}, "qudits[3].site", "site 8 is not a site"),
        ({"starts": (0, 1, 2, True)}, "qudits[3].site", "is not a site index, an int"),
        ({"starts": (0, 1, 2, np.int64(3))}, "qudits[3].site", r"site=int\("),
    ],
)
def test_wrong_sites_zones_and_starts_are_refused_at_their_paths(change, path, message):
    with pytest.raises(QuantumSystemDefinitionError) as error:
        _system(**change)
    assert any(
        p.path == path and re.search(message, f"{p.message} {p.fix}") for p in error.value.problems
    ), _problems(error)


def test_a_refused_site_keeps_its_number_for_the_zones_and_starts():
    with pytest.raises(QuantumSystemDefinitionError) as error:
        _system(sites=[(0.0, 0.0), "x", *SITES[2:]])
    assert [p for p, _ in _problems(error)] == ["sites[1]"]


def test_zones_and_starts_need_sites():
    with pytest.raises(QuantumSystemDefinitionError) as error:
        _system(sites=None)
    found = _problems(error)
    assert ("zones", "are sets of sites, and the system has none") in found
    assert [p for p, _ in found if p.endswith(".site")] == [f"qudits[{i}].site" for i in range(4)]
    with pytest.raises(QuantumSystemDefinitionError, match="has no sites"):
        pulse.quantum_system(name="x", qudits={0: PhysicalQudit(0, None, 0.0, 0.0, site=0)})


@pytest.mark.parametrize("keyword", ["sites", "zones"])
def test_a_registered_name_takes_no_sites_or_zones(keyword):
    with pytest.raises(InvalidTypeError, match=f"{keyword} builds a quantum system"):
        pulse.quantum_system("transmon_surface17", **{keyword: SITES if keyword == "sites" else {}})


def test_sites_zones_and_starts_make_systems_differ():
    qs = _system()
    assert qs == _system() and qs.fingerprint == _system().fingerprint
    others = [
        _system(sites=[*SITES[:-1], (99.0, 99.0)]),
        _system(zones={"storage": range(0, 4)}),
        _system(starts=(1, 0, 2, 3)),
        _system(zones=None),
    ]
    assert len({qs.fingerprint, *(o.fingerprint for o in others)}) == 5
    assert all(o != qs for o in others)
    assert qs._description != others[0]._description


def test_a_sited_system_pickles_and_writes_its_sites_and_zones():
    qs = _system()
    assert pickle.loads(pickle.dumps(qs)) == qs
    description = qs._description
    again = pickle.loads(pickle.dumps(description))
    assert again == description and again.sites == qs.sites and again.zones == qs.zones
    data = json.loads(json.dumps(qs.as_dict()))
    assert data["sites"] == [list(p) for p in qs.sites]
    assert data["zones"] == {"storage": [0, 1, 2, 3], "entangling": [4, 5, 6, 7]}
    assert [q["site"] for q in data["qudits"]] == [0, 1, 2, 3]
    read = pulse.QuantumSystem.from_dict(data)
    assert read == qs and read.zones == qs.zones


def test_a_system_without_sites_writes_what_it_wrote_before():
    data = pulse.quantum_system(name="plain", qudits=_qudits(5.0e9, (None,) * 4)).as_dict()
    assert "sites" not in data and "zones" not in data
    assert all("site" not in q for q in data["qudits"])


def test_a_system_file_reads_sites_and_zones_and_places_their_problems(tmp_path):
    data = _system().as_dict()
    data["zones"]["entangling"] = [4, 9]
    data["qudits"][2]["site"] = 1
    path = tmp_path / "zoned.json"
    path.write_text(json.dumps(data, indent=1))
    with pytest.raises(QuantumSystemDefinitionError) as error:
        pulse.QuantumSystem.load(path)
    found = {p.path: p for p in error.value.problems}
    assert set(found) == {"zones.entangling", "qudits[2].site"}
    assert found["zones.entangling"].line is not None
    assert "site 1 is where qudit 1 starts" in found["qudits[2].site"].message


def test_a_system_file_with_zones_and_no_sites_is_refused():
    data = _system().as_dict()
    del data["sites"]
    with pytest.raises(QuantumSystemDefinitionError) as error:
        pulse.QuantumSystem.from_dict(data)
    assert "zones" in [p.path for p in error.value.problems]


@pytest.mark.parametrize("key", ["moves", "transport"])
def test_how_qudits_move_stays_reserved_in_a_system_file(key):
    data = _system().as_dict()
    data[key] = {}
    with pytest.raises(QuantumSystemDefinitionError, match="is reserved"):
        pulse.QuantumSystem.from_dict(data)


def test_a_variant_of_the_description_keeps_its_sites_and_zones():
    qs = _system()
    description = qs._description
    renamed = description.replace(attribution="lab")
    assert renamed.sites == qs.sites and renamed.zones == qs.zones
    assert renamed.replace(zones={"a": [0]}).zones == {"a": frozenset({0})}
    assert description.replace(sites=SITES[:4], zones=None).sites == qs.sites[:4]
    crossed = _system(
        frequency_hz=5.0e9, residual_zz=[ResidualZZ((0, 1), rate_hz=1e5, levels=(1, 1))]
    )
    assert crossed.sites == qs.sites and crossed._description._levels_zz


def test_a_sited_system_driven_at_its_bare_frequencies_keeps_its_sites():
    qs = _system(frequency_hz=5.0e9, frames="bare")
    assert qs.sites == tuple((float(x), float(y)) for x, y in SITES)
    assert pickle.loads(pickle.dumps(qs)) == qs


def test_a_variant_of_a_system_without_sites_refuses_a_qudit_with_a_site():
    # As pulse.quantum_system(...) refuses it: otherwise the variant would
    # equal the system it came from and write a file that does not read.
    plain = pulse.quantum_system(name="plain", qudits=_qudits(5.0e9, (None, None)), clock_ghz=1.0)
    sited = plain.physical_qudits[0].replace(site=0)
    with pytest.raises(QuantumSystemDefinitionError) as error:
        plain.replace(qudits={**plain.physical_qudits, 0: sited})
    assert _problems(error) == [("qudits[0].site", "is 0, and the system has no sites")]
    with pytest.raises(QuantumSystemDefinitionError, match="has no sites"):
        plain._description.replace(qudits={**plain.physical_qudits, 0: sited})
    with pytest.raises(QuantumSystemDefinitionError, match="has no sites"):
        plain.replace(qudits={**plain.physical_qudits, 0: sited}, readout_crosstalk=[])


def test_a_variant_of_a_sited_system_without_readout_crosstalk_keeps_its_sites():
    qs = _system(frequency_hz=5.0e9)
    variant = qs.replace(readout_crosstalk=[])
    assert variant == qs and variant.sites == qs.sites and variant.zones == qs.zones


def test_a_numpy_array_of_sites_is_a_list_of_positions():
    qs = _system(sites=np.array(SITES))
    assert qs.sites == _system().sites
    assert all(type(c) is float for p in qs.sites for c in p)
    assert qs == _system()


def test_no_sites_with_zones_is_refused_once():
    with pytest.raises(QuantumSystemDefinitionError) as error:
        _system(sites=[], starts=(None,) * 4)
    assert _problems(error) == [("sites", "is empty")]


def test_a_qudit_prints_and_pickles_its_site_only_when_it_has_one():
    plain = PhysicalQudit(0, 5.0e9, 50.0, 30.0)
    sited = plain.replace(site=3)
    assert "site" not in repr(plain) and repr(sited).endswith("site=3)")
    assert sited != plain and sited.replace(label="a").site == 3
    assert pickle.loads(pickle.dumps(sited)) == sited
    assert pickle.dumps(plain) == pickle.dumps(PhysicalQudit(0, 5.0e9, 50.0, 30.0))
    with_metadata = PhysicalQudit(0, 5.0e9, 50.0, 30.0, metadata={"a": 1}, site=2)
    again = pickle.loads(pickle.dumps(with_metadata))
    assert again.site == 2 and again.metadata == {"a": 1}


@pulse.kernel
def x_on(q):
    drive(get_drive_line(q), square(40 * pulse.ns, 0.5))  # noqa: F821


def test_the_controller_export_of_a_sited_system_is_that_of_the_same_system_without():
    box = pulse.Controller(clock_ghz=1.0, drive_lines=[DriveLine(i) for i in range(4)])
    control = pulse.ControlSystem(controllers=[box])

    def exported(sites, zones, starts):
        qs = pulse.quantum_system(
            name="zoned",
            qudits=_qudits(5.0e9, starts),
            sites=sites,
            zones=zones,
            clock_ghz=1.0,
            control_system=control,
        )
        return pulse.compile(x_on, quantum_system=qs).lower(qs.qudits[1]).export_to_controller()

    sited = exported(SITES, ZONES, (0, 1, 2, 3))
    plain = exported(None, None, (None,) * 4)
    assert sited == plain
    assert sited["format"] == plain["format"]

    def keys(value):
        if isinstance(value, dict):
            return set(value) | {k for v in value.values() for k in keys(v)}
        if isinstance(value, list):
            return {k for v in value for k in keys(v)}
        return set()

    assert not keys(sited) & {"site", "sites", "zone", "zones"}
