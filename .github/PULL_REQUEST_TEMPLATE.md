## What this changes and why

<!-- One or two paragraphs. Link the issue it closes, if any. -->

## Checklist

- [ ] `cmake --build build/dev --target check-pulse` passes (lit and pytest).
- [ ] `pre-commit run --all-files` and `MYPYPATH=build/dev/python mypy -p cudaq_pulse` pass.
- [ ] New behavior has tests; GPU-only changes say how they were tested on a GPU.
- [ ] User-visible changes have an entry in a new file `changelog.d/<PR number>.<section>.md` (`changelog.d/README.md`); `CHANGELOG.md` itself is not edited.
- [ ] Breaking changes follow the versioning policy in `CONTRIBUTING.md`.
- [ ] Public Python API changes are listed in `rust/PARITY.toml`, and system-file key changes are listed in `rust/systems_subset.toml`, if applicable.
- [ ] Every commit is signed off with a `Signed-off-by:` line (Developer Certificate of Origin, `CONTRIBUTING.md`).

<!-- Thank you for contributing. If CUDA-Q Pulse is useful to you, a star on the repository helps others find it. -->
