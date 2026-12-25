- **A system file refuses two qudits with one index, and reports a bad
  index once.** The reader kept only the later of two qudits with one
  index, so a file without a layout or couplings read as a system with a
  qudit less. The later one is now a problem at its `qudits[i].index`, and
  so is every index that is negative. While a qudit's index is missing or
  wrong, a coupling, residual ZZ entry, layout entry or line that names an
  index no qudit has is not a second problem: it may name that qudit
  (#988, #990).
