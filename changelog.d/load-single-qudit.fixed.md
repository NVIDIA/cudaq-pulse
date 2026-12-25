- **`pulse.load` suggests `qudits=[q]` for a single qudit.** Passing
  `qudits=q` now raises `InvalidTypeError` with that hint instead of
  Python's `TypeError` about a non-iterable object.
