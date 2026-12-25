- **Changelog entries are files of their own.** A pull request adds
  `changelog.d/<id>.<section>.md` (for example `1342.fixed.md`) instead of
  editing `CHANGELOG.md`, so pull requests no longer conflict on it; a
  release folds the files into its section with `tools/changelog.py fold`.
