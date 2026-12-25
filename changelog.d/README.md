# Changelog fragments

Each pull request with a user-visible change adds one file here instead of
editing `CHANGELOG.md`, so that two pull requests never conflict:

```text
changelog.d/<id>.<section>.md
```

- `<id>` is the pull request's number (`1342`). Before the pull request
  has one, a short slug in lower case, digits and hyphens
  (`doctor-system-names`) stands in: rename the file to the number once the
  pull request is open.
- `<section>` is one of `added`, `changed`, `deprecated`, `removed`,
  `fixed` and `security`: the `###` heading of `CHANGELOG.md` the entry
  goes under.

The file holds one or more entries written as `CHANGELOG.md` writes them:
each starts with `- `, its further lines are indented by two spaces, and
no line is blank. A change that belongs under two headings adds two files.
Files whose names start with `.` or end with `~` are not read.

```markdown
- **`doctor --system` accepts registered quantum system names.** Run
  `python -m cudaq_pulse.doctor --system transmon_lattice:4` to check a
  four-qudit lattice without writing a system file.
```

`python tools/changelog.py check` checks the files (pre-commit runs it). A
release folds them into the `## [X.Y.Z] - Unreleased` section of
`CHANGELOG.md` with `python tools/changelog.py fold --date YYYY-MM-DD`,
which deletes them (CONTRIBUTING.md, Releases).
