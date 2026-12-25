- **`Controller` checks `detectors` and `supports` at construction.**
  Invalid qudit and detector indices now raise an error naming the bad
  entry. A non-mapping `detectors` or non-iterable `supports` now raises
  `InvalidTypeError` naming the field.
