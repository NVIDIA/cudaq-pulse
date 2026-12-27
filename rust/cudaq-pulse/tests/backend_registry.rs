// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::{
    Arc, Barrier,
    atomic::{AtomicUsize, Ordering},
};

use cudaq_pulse::{
    backends::{
        Backend, BackendError, BackendRegistry, FORMAT, FlatProgram, GROUP, STRUCTURED_FORMAT,
    },
    system::QuantumSystem,
};
use serde_json::Value;

#[derive(Clone)]
struct FixtureBackend(&'static str);

impl Backend for FixtureBackend {
    type Artifact = ();
    type Output = ();

    fn name(&self) -> &str {
        "fixture"
    }

    fn backend_id(&self) -> Option<&str> {
        Some(self.0)
    }

    fn control_system(&self) -> Value {
        Value::Null
    }

    fn formats(&self) -> &[&str] {
        match self.0 {
            "unsupported" => &["cudaq-pulse.controller/3"],
            "structured" => &[STRUCTURED_FORMAT],
            _ => &[FORMAT],
        }
    }

    fn emit(&self, _: &FlatProgram) -> Result<(), BackendError> {
        Ok(())
    }

    fn run(&self, _: &(), _: usize) -> Result<(), BackendError> {
        Ok(())
    }
}

#[test]
fn backend_group_and_format_checks_match_python() -> Result<(), BackendError> {
    assert_eq!(GROUP, "cudaq_pulse.backends");
    let registry = BackendRegistry::default();
    let calls = Arc::new(AtomicUsize::new(0));
    let factory_calls = calls.clone();
    registry.register("future", move || {
        factory_calls.fetch_add(1, Ordering::Relaxed);
        Ok(FixtureBackend("unsupported"))
    })?;
    registry.register("structured", || Ok(FixtureBackend("structured")))?;
    assert_eq!(registry.available(), ["future", "structured"]);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    for _ in 0..2 {
        assert_eq!(
            registry.get("future").err().unwrap().to_string(),
            "backend 'future' reads cudaq-pulse.controller/3; this cudaq-pulse exports cudaq-pulse.controller/1 and cudaq-pulse.controller/2"
        );
    }
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    assert_eq!(registry.get("structured")?.formats(), [STRUCTURED_FORMAT]);
    Ok(())
}

#[cfg(feature = "linked-backends")]
#[test]
fn linked_factories_preserve_python_lazy_lookup_and_override_precedence() -> Result<(), BackendError>
{
    use cudaq_pulse::backends::LinkedBackend;

    static INSTALLED_CALLS: AtomicUsize = AtomicUsize::new(0);
    fn installed() -> Result<FixtureBackend, BackendError> {
        INSTALLED_CALLS.fetch_add(1, Ordering::Relaxed);
        Ok(FixtureBackend("installed"))
    }

    const REGISTER: [LinkedBackend<FixtureBackend>; 3] = [
        LinkedBackend::new("fixture", || {
            Err(BackendError::Execution("shadowed factory".into()))
        }),
        LinkedBackend::new("vendor.fixture", || Ok(FixtureBackend("vendor"))),
        LinkedBackend::new("fixture", installed),
    ];
    let registry = BackendRegistry::from_linked(&REGISTER);
    assert_eq!(registry.available(), ["fixture", "vendor.fixture"]);
    assert_eq!(INSTALLED_CALLS.load(Ordering::Relaxed), 0);
    registry.register("fixture", || Ok(FixtureBackend("runtime")))?;
    let dynamic = registry.get("fixture")?;
    assert_eq!(dynamic.backend_id(), Some("runtime"));
    assert_eq!(INSTALLED_CALLS.load(Ordering::Relaxed), 0);
    registry.unregister("fixture");
    let linked = registry.get("fixture")?;
    assert_eq!(linked.backend_id(), Some("installed"));
    assert_eq!(registry.get("vendor.fixture")?.backend_id(), Some("vendor"));
    registry.register("fixture", || Ok(FixtureBackend("unsupported")))?;
    assert!(matches!(
        registry.get("fixture"),
        Err(BackendError::Incompatible(_))
    ));
    registry.unregister("fixture");
    assert!(Arc::ptr_eq(&linked, &registry.get("fixture")?));
    assert_eq!(INSTALLED_CALLS.load(Ordering::Relaxed), 1);
    assert_eq!(dynamic.backend_id(), Some("runtime"));
    Ok(())
}

#[test]
fn explicit_registration_matches_python_lookup_and_replacement() -> Result<(), BackendError> {
    let registry = Arc::new(BackendRegistry::default());
    let calls = Arc::new(AtomicUsize::new(0));
    let factory_calls = calls.clone();
    registry.register("fixture", move || {
        factory_calls.fetch_add(1, Ordering::Relaxed);
        Ok(FixtureBackend("first"))
    })?;
    let registry_ref = Arc::downgrade(&registry);
    registry.register("alias", move || {
        let registry = registry_ref.upgrade().unwrap();
        assert_eq!(registry.available(), ["alias", "fixture"]);
        Ok(registry.get("fixture")?.as_ref().clone())
    })?;

    assert_eq!(registry.available(), ["alias", "fixture"]);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(registry.get("alias")?.backend_id(), Some("first"));
    let original = registry.get("fixture")?;
    assert!(Arc::ptr_eq(&original, &registry.get("fixture")?));
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    let registry_ref = Arc::downgrade(&registry);
    registry.register("fixture", move || {
        registry_ref
            .upgrade()
            .unwrap()
            .register("fixture", || Ok(FixtureBackend("replacement")))?;
        Ok(FixtureBackend("in progress"))
    })?;
    assert_eq!(registry.get("fixture")?.backend_id(), Some("in progress"));
    assert_eq!(registry.get("fixture")?.backend_id(), Some("replacement"));
    assert!(matches!(
        registry.register("invalid name", || Ok(FixtureBackend("unused"))),
        Err(BackendError::Incompatible(message)) if message.contains("identifier")
    ));
    registry.unregister("fixture");
    registry.unregister("fixture");
    assert_eq!(registry.available(), ["alias"]);
    assert!(matches!(
        registry.get("fixture"),
        Err(BackendError::NotFound(_))
    ));
    assert_eq!(original.backend_id(), Some("first"));
    Ok(())
}

#[test]
fn concurrent_lookups_share_the_first_published_backend() -> Result<(), BackendError> {
    let registry = BackendRegistry::default();
    let start = Barrier::new(3);
    registry.register("fixture", || Ok(FixtureBackend("from factory")))?;
    std::thread::scope(|scope| -> Result<(), BackendError> {
        let lookup = || {
            start.wait();
            registry.get("fixture")
        };
        let left = scope.spawn(lookup);
        let right = scope.spawn(lookup);
        start.wait();
        let left = left.join().unwrap()?;
        let right = right.join().unwrap()?;
        assert!(Arc::ptr_eq(&left, &right));
        assert!(Arc::ptr_eq(&left, &registry.get("fixture")?));
        Ok(())
    })
}

#[test]
fn controller_lookup_preserves_named_and_bound_python_backend_identity()
-> Result<(), Box<dyn std::error::Error>> {
    let mut source: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/targets/bound_backend.json"
    ))?;
    let given = FixtureBackend("unit-test-1");
    let system = QuantumSystem::from_dict_with_backends(&source, &[&given])?;
    let registry = BackendRegistry::default();
    registry.register("fixture", || Ok(FixtureBackend("unit-test-2")))?;
    assert!(matches!(
        registry.of(&system, 0),
        Err(BackendError::Incompatible(_))
    ));
    registry.register("fixture", || Ok(FixtureBackend("unit-test-1")))?;
    let found = registry.of(&system, 0)?.unwrap();
    assert!(Arc::ptr_eq(&found, &registry.get("fixture")?));

    source["format"] = "cudaq-pulse.system/1".into();
    source.as_object_mut().unwrap().remove("calibrations");
    source["control_system"]["controllers"][0]["backend"] = "fixture".into();
    let named = QuantumSystem::from_dict(&source)?;
    assert!(Arc::ptr_eq(&registry.of(&named, 0)?.unwrap(), &found));
    registry.unregister("fixture");
    assert!(matches!(
        registry.of(&named, 0),
        Err(BackendError::NotFound(_))
    ));

    source["control_system"]["controllers"][0]["backend"] = Value::Null;
    let plain = QuantumSystem::from_dict(&source)?;
    assert!(registry.of(&plain, 0)?.is_none());
    assert!(registry.of(&named, 1)?.is_none());
    Ok(())
}
