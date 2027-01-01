// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// ── Python objects ────────────────────────────────────────────────────────

/// Builds the events of a walk as the dictionaries of the export format,
/// without reading the IR. `waveform` turns the nodes of a waveform into
/// (expression, amplitude); it is called once per distinct waveform, and
/// the events that play one share what it returns. Without it, the
/// expression and amplitude are built here. `parameters` names the numbers
/// of each waveform shape, and `amplitudes` holds the shapes with an
/// overall amplitude.
class ControllerEvents {
public:
  /// `compact` (format /2) leaves out what is derivable or the default: the
  /// index (an event's place in pre-order), the qudit (its line's), the end,
  /// an empty iteration, segment 0, empty conditions and lists, a sync's or
  /// call's line, a timeout that is none and a first iteration of 0; its
  /// `waveform` returns (index into the program's waveforms, None).
  ControllerEvents(const ControllerWalk &walk,
                   const ControllerWaveforms &waveforms, nb::object waveform,
                   nb::handle parameters, nb::handle amplitudes, bool compact,
                   bool exportable = true)
      : records(walk.result), walk(walk), waveforms(waveforms),
        waveform(std::move(waveform)), compact(compact), exportable(exportable),
        key(keys()), shapes(shapesOf(parameters, amplitudes)),
        made(waveforms.distinct.size()) {}

  nb::list build() {
    // Nothing built here is garbage until it is returned: a collection now
    // would only walk the heap.
    CollectorPause pause;
    // A detuned tone's phase is a float of its own at each read: the table
    // of floats is sized for those at once, rather than grown and moved
    // again and again on the way.
    floats.reserve(walk.detunedReads);
    size_t at = 0;
    return range(at, records.size());
  }

  /// The frame each tone ends the shot in (ControllerWalk::finalFrames),
  /// as the export's `frame_state`.
  nb::list frameState(const std::vector<ControllerWalk::FinalFrame> &all) {
    nb::list out = list(all.size());
    for (size_t i = 0; i < all.size(); ++i) {
      const ControllerWalk::FinalFrame &final = all[i];
      nb::dict item;
      put(item, key.line, integer(final.line));
      if (final.tone >= 0) {
        put(item, key.tone, integer(final.tone));
        put(item, key.frameUpdates, frameUpdates(final.updates));
      } else {
        put(item, key.frequency, number(final.frequencyHz));
        put(item, key.phase, number(final.phase));
      }
      set(out, i, std::move(item));
    }
    return out;
  }

  /// In format /2: the first drive or readout written, in the order of the
  /// events (a loop's body in place), on a tone whose frequency ([0]) or
  /// phase ([1]) is not known: its kind, line and start.
  struct Unknown {
    const char *kind;
    int64_t line;
    std::optional<int64_t> start;
  };
  std::array<std::optional<Unknown>, 2> firstUnknown;

private:
  using Expression = ControllerWalk::Expression;
  using Nodes = ControllerWaveforms::Nodes;
  using Operands = std::vector<std::tuple<int64_t, int64_t, int32_t>>;

  struct CollectorPause {
    int enabled = PyGC_Disable();
    ~CollectorPause() {
      if (enabled)
        PyGC_Enable();
    }
  };

  // The keys and names of an export, interned once for the life of the
  // process: an export sets them on every event.
  struct Keys {
    PyObject *amplitude = intern("amplitude"), *answer = intern("answer"),
             *answers = intern("answers"), *arm = intern("arm"),
             *body = intern("body"), *branch = intern("branch"),
             *conditions = intern("conditions"), *constant = intern("const"),
             *controller = intern("controller"),
             *duration = intern("duration_cycles"), *end = intern("end_cycles"),
             *segment = intern("segment"),
             *segmentStep = intern("segment_step"),
             *expression = intern("expression"),
             *first = intern("first_iteration"),
             *frameUpdates = intern("frame_updates"),
             *frequency = intern("frequency_hz"),
             *function = intern("function"), *id = intern("id"),
             *im = intern("im"), *index = intern("index"),
             *iteration = intern("iteration"), *kind = intern("kind"),
             *length = intern("length"), *line = intern("line"),
             *lines = intern("lines"), *link = intern("link"),
             *maxCycles = intern("max_cycles"),
             *measurements = intern("measurements"),
             *minCycles = intern("min_cycles"), *name = intern("name"),
             *of = intern("of"), *op = intern("op"),
             *operands = intern("operands"), *params = intern("params"),
             *path = intern("path"), *period = intern("period_cycles"),
             *phase = intern("phase_rad"),
             *phaseOffset = intern("phase_offset_rad"),
             *phaseStep = intern("phase_step_rad"), *qudit = intern("qudit"),
             *re = intern("re"), *readout = intern("readout"),
             *readouts = intern("readouts"), *result = intern("result"),
             *runtime = intern("runtime"), *samples = intern("samples"),
             *shape = intern("shape"), *start = intern("start_cycles"),
             *test = intern("test"), *timeout = intern("timeout_ns"),
             *term = intern("term"), *table = intern("terms"),
             *tone = intern("tone"), *tones = intern("tones"),
             *trips = intern("trips"), *type = intern("type"),
             *unknown = intern("unknown"), *value = intern("value"),
             *values = intern("values"), *wait = intern("wait"),
             *waveform = intern("waveform");
    std::array<PyObject *, Expression::Terms> terms;
    std::array<PyObject *, Expression::Types> types;

    Keys() {
      for (size_t i = 0; i < terms.size(); ++i)
        terms[i] = intern(Expression::names[i]);
      for (size_t i = 0; i < types.size(); ++i)
        types[i] = intern(Expression::typeNames[i]);
    }
    static PyObject *intern(const char *text) {
      PyObject *object = PyUnicode_InternFromString(text);
      if (!object)
        throw nb::python_error();
      return object;
    }
  };
  static const Keys &keys() {
    static const Keys *shared = new Keys();
    return *shared;
  }

  // The names of a waveform shape's numbers, where its amplitude and scale
  // factor are among them, and whether it has an overall amplitude.
  struct Shape {
    std::vector<nb::object> names;
    int real = -1, imag = -1, factor = -1;
    bool amplitude = false;
  };
  using Shapes = llvm::StringMap<Shape>;

  /// The shapes of `parameters` (each shape's parameter names) and
  /// `amplitudes` (the shapes with an overall amplitude). The exports pass
  /// the same read-only mappings every time, which are read once.
  static std::shared_ptr<const Shapes> shapesOf(nb::handle parameters,
                                                nb::handle amplitudes) {
    // Never destroyed: its names are Python objects, and static objects
    // are destroyed at exit, after the interpreter has freed them.
    struct Read {
      nb::ft_mutex mutex;
      PyObject *parameters = nullptr, *amplitudes = nullptr;
      std::shared_ptr<const Shapes> shapes;
    };
    static Read *read = new Read();
    {
      nb::ft_lock_guard guard(read->mutex);
      if (read->shapes && parameters.ptr() == read->parameters &&
          amplitudes.ptr() == read->amplitudes)
        return read->shapes;
    }
    auto shapes = std::make_shared<Shapes>();
    for (nb::handle shape : parameters) {
      Shape &info = (*shapes)[nb::cast<std::string>(shape)];
      info.amplitude = PySequence_Contains(amplitudes.ptr(), shape.ptr()) == 1;
      for (nb::handle name : parameters[shape]) {
        auto text = nb::cast<std::string>(name);
        int index = static_cast<int>(info.names.size());
        if (text == "amplitude")
          info.real = index;
        else if (text == "amplitude_imag")
          info.imag = index;
        else if (text == "factor")
          info.factor = index;
        info.names.push_back(nb::borrow(name));
      }
    }
    nb::ft_lock_guard guard(read->mutex);
    // Held while they are read, so that no other mapping takes their
    // addresses.
    Py_XDECREF(read->parameters);
    Py_XDECREF(read->amplitudes);
    read->parameters = Py_NewRef(parameters.ptr());
    read->amplitudes = Py_NewRef(amplitudes.ptr());
    read->shapes = shapes;
    return shapes;
  }

  const std::vector<ControllerRecord> &records;
  const ControllerWalk &walk;
  const ControllerWaveforms &waveforms;
  nb::object waveform;
  bool compact;
  /// Whether a value the export's vocabulary has no term for is an error
  /// (an export), or written as {"unknown": what it is computed from} (a
  /// check, which never computes it).
  bool exportable;
  const Keys &key;
  std::shared_ptr<const Shapes> shapes;
  std::vector<std::optional<std::pair<nb::object, nb::object>>> made;
  /// The kernel's number of each readout and acquisition of the program
  /// (pulse::measurementNumbers), made at the first probe.
  std::optional<llvm::DenseMap<mlir::Operation *, int64_t>> measured;
  // One object per string and per float: an export repeats few of them
  // many times.
  llvm::StringMap<nb::object> strings;
  /// A float's bits as a key. An export's floats differ in their low bits
  /// (phases) or in their high bits alone (round frequencies and times),
  /// so the two halves are mixed and then multiplied: the bits a table
  /// keeps of the hash depend on both.
  struct FloatBits : llvm::DenseMapInfo<uint64_t> {
    static unsigned getHashValue(uint64_t bits) {
      return static_cast<unsigned>(
          ((bits ^ (bits >> 32)) * 0x9e3779b97f4a7c15ULL) >> 32);
    }
  };
  llvm::DenseMap<uint64_t, nb::object, FloatBits> floats;

  static nb::object checked(PyObject *object) {
    if (!object)
      throw nb::python_error();
    return nb::steal(object);
  }
  static nb::object none() { return nb::none(); }
  static nb::list list(size_t size) {
    return nb::steal<nb::list>(
        checked(PyList_New(static_cast<Py_ssize_t>(size))).release());
  }
  /// Steals `value` into slot `index` of a new `list` of more items.
  static void set(nb::handle list, size_t index, nb::object value) {
#ifdef Py_LIMITED_API
    if (PyList_SetItem(list.ptr(), static_cast<Py_ssize_t>(index),
                       value.release().ptr()) != 0)
      throw nb::python_error();
#else
    PyList_SET_ITEM(list.ptr(), static_cast<Py_ssize_t>(index),
                    value.release().ptr());
#endif
  }
  static void put(nb::handle dict, PyObject *name, nb::handle value) {
    if (PyDict_SetItem(dict.ptr(), name, value.ptr()) != 0)
      throw nb::python_error();
  }
  static nb::object integer(int64_t value) {
    return checked(PyLong_FromLongLong(value));
  }
  static nb::object optional(const std::optional<int64_t> &v) {
    return v ? integer(*v) : none();
  }
  static nb::list ints(const std::vector<int64_t> &values) {
    nb::list out = list(values.size());
    for (size_t i = 0; i < values.size(); ++i)
      set(out, i, integer(values[i]));
    return out;
  }
  nb::object text(llvm::StringRef value) {
    auto [it, inserted] = strings.try_emplace(value);
    if (inserted)
      it->second = checked(PyUnicode_FromStringAndSize(
          value.data(), static_cast<Py_ssize_t>(value.size())));
    return it->second;
  }
  nb::object real(double value) {
    auto bits = std::bit_cast<uint64_t>(value);
    // Two NaNs are the map's own empty and erased keys.
    if (bits >= llvm::DenseMapInfo<uint64_t>::getTombstoneKey())
      return checked(PyFloat_FromDouble(value));
    auto [it, inserted] = floats.try_emplace(bits);
    if (inserted)
      it->second = checked(PyFloat_FromDouble(value));
    return it->second;
  }
  /// A number, None where it is NaN.
  nb::object number(double value) {
    return std::isnan(value) ? none() : real(value);
  }

  /// The names of a node's numbers, if its shape names them all.
  const Shape *named(llvm::StringRef shape, size_t numbers) const {
    auto found = shapes->find(shape);
    if (found == shapes->end() || found->second.names.size() != numbers)
      return nullptr;
    return &found->second;
  }

  /// The waveform expression from node `index` down.
  nb::object tree(const Nodes &nodes, int64_t index) {
    const auto &[name, numbers, children] = nodes[index];
    auto [shape, custom] = llvm::StringRef(name).split(':');
    nb::dict node;
    put(node, key.shape, text(shape));
    if (!custom.empty())
      put(node, key.name, text(custom));
    const Shape *names = named(shape, numbers.size());
    if (shape == "custom_samples") {
      nb::list samples = list(numbers.size());
      for (size_t i = 0; i < numbers.size(); ++i)
        set(samples, i, real(numbers[i]));
      put(node, key.samples, samples);
    } else if (names) {
      nb::dict params;
      for (size_t i = 0; i < numbers.size(); ++i)
        put(params, names->names[i].ptr(), number(numbers[i]));
      put(node, key.params, params);
    } else if (!numbers.empty()) {
      nb::list values = list(numbers.size());
      for (size_t i = 0; i < numbers.size(); ++i)
        set(values, i, number(numbers[i]));
      put(node, key.values, values);
    }
    if (!children.empty()) {
      nb::list of = list(children.size());
      for (size_t i = 0; i < children.size(); ++i)
        set(of, i, tree(nodes, children[i]));
      put(node, key.of, of);
    }
    return node;
  }

  /// The overall complex amplitude of node `index`, through scale and neg,
  /// in Python's complex arithmetic; None where it is unknown.
  nb::object complexAmplitude(const Nodes &nodes, int64_t index) {
    const auto &[name, numbers, children] = nodes[index];
    llvm::StringRef shape = llvm::StringRef(name).split(':').first;
    const Shape *names = named(shape, numbers.size());
    if (shape == "scale" || shape == "neg") {
      if (children.empty())
        return none();
      nb::object inner = complexAmplitude(nodes, children[0]);
      if (inner.is_none())
        return inner;
      if (shape == "neg")
        return checked(PyNumber_Negative(inner.ptr()));
      if (!names || names->factor < 0 || std::isnan(numbers[names->factor]))
        return none();
      return checked(
          PyNumber_Multiply(inner.ptr(), real(numbers[names->factor]).ptr()));
    }
    if (shape == "custom_samples") {
      if (numbers.empty())
        return none();
      double peak = numbers[0];
      for (double sample : numbers)
        if (std::fabs(sample) > std::fabs(peak))
          peak = sample;
      return checked(PyComplex_FromDoubles(peak, 0.0));
    }
    if (!names || !names->amplitude || names->real < 0)
      return none();
    double re = numbers[names->real];
    double im = names->imag < 0 ? 0.0 : numbers[names->imag];
    if (std::isnan(re) || std::isnan(im))
      return none();
    return checked(PyComplex_FromDoubles(re, im));
  }

  /// (expression, amplitude as {re, im}) of a waveform, as the export has
  /// them.
  std::pair<nb::object, nb::object> built(const Nodes &nodes) {
    if (nodes.empty())
      return {none(), none()};
    int64_t root = static_cast<int64_t>(nodes.size()) - 1;
    nb::object overall = complexAmplitude(nodes, root);
    if (overall.is_none())
      return {tree(nodes, root), none()};
    nb::dict parts;
    put(parts, key.re, real(PyComplex_RealAsDouble(overall.ptr())));
    put(parts, key.im, real(PyComplex_ImagAsDouble(overall.ptr())));
    return {tree(nodes, root), parts};
  }

  /// The records `at` to `stop`, a loop's body after it, as events.
  nb::list range(size_t &at, size_t stop) {
    size_t count = 0;
    for (size_t i = at; i < stop; ++i, ++count)
      if (isKind(records[i].kind, "loop"))
        i += static_cast<size_t>(records[i].size);
    nb::list out = list(count);
    for (size_t k = 0; k < count; ++k) {
      size_t index = at++;
      const ControllerRecord &r = records[index];
      nb::dict event = common(r, index);
      if (isKind(r.kind, "loop")) {
        put(event, key.trips, integer(r.trips));
        if (!compact || r.first)
          put(event, key.first, integer(r.first));
        put(event, key.period, integer(r.period));
        put(event, key.body, range(at, at + static_cast<size_t>(r.size)));
      } else {
        details(r, event);
        if (r.known >= 0)
          runTime(r, walk.known[r.known], event);
      }
      set(out, k, std::move(event));
    }
    return out;
  }

  // The kind of an event in format /2, named for what the controller does
  // rather than for a modality.
  static const char *structuredKind(const char *kind) {
    if (isKind(kind, "drive"))
      return "play";
    if (isKind(kind, "submit"))
      return "call";
    return kind;
  }

  nb::dict common(const ControllerRecord &r, size_t index) {
    nb::dict event;
#if PULSE_BINDINGS_LEAVES
    // A leave point ("leave", the one kind that starts with an l) meets its
    // lines as a sync does.
    bool sync = isKind(r.kind, "sync") || r.kind[0] == 'l';
#else
    bool sync = isKind(r.kind, "sync");
#endif
    bool loop = isKind(r.kind, "loop");
    bool call = (r.kind[0] == 's' && !sync) || r.kind[0] == 'a';
    if (!compact)
      put(event, key.index, integer(static_cast<int64_t>(index)));
    put(event, key.kind, text(compact ? structuredKind(r.kind) : r.kind));
    // A frame update on a tone that plays on no line has none.
    bool unplaced = r.kind[0] == 'f' && r.line < 0;
    if (!compact)
      put(event, key.line, sync || loop || unplaced ? none() : integer(r.line));
    else if (!sync && !loop && !call)
      put(event, key.line, unplaced ? none() : integer(r.line));
    if (!compact)
      put(event, key.qudit,
          sync || loop ? none() : integer(call ? -1 : r.qudit));
    put(event, key.start, optional(r.start));
    put(event, key.duration, optional(r.duration));
    if (!compact)
      put(event, key.end, optional(r.stop()));
    if (!compact || !r.iteration.empty()) {
      nb::list iteration = list(r.iteration.size());
      for (size_t i = 0; i < r.iteration.size(); ++i)
        set(iteration, i,
            r.iteration[i] < 0 ? none() : integer(r.iteration[i]));
      put(event, key.iteration, iteration);
    }
    int64_t segment = r.start ? r.segment : 0;
    if (!compact || segment)
      put(event, key.segment, integer(segment));
    if (r.start &&
        llvm::any_of(r.steps, [](const auto &s) { return s.segment; })) {
      nb::list steps = list(r.steps.size());
      for (size_t i = 0; i < r.steps.size(); ++i)
        set(steps, i, integer(r.steps[i].segment));
      put(event, key.segmentStep, steps);
    }
    if (!compact || !r.conditions.empty()) {
      nb::list conditions = list(r.conditions.size());
      for (size_t i = 0; i < r.conditions.size(); ++i) {
        const auto &[branch, arm, readouts, answers, test, computed, answer] =
            r.conditions[i];
        nb::dict condition;
        put(condition, key.branch, integer(branch));
        put(condition, key.arm, nb::bool_(arm != 0));
        if (!compact || !readouts.empty())
          put(condition, key.readouts, ints(readouts));
        if (!compact || !answers.empty())
          put(condition, key.answers, ints(answers));
        put(condition, key.test, text(test));
        if (answer >= 0)
          put(condition, key.result, integer(answer));
        if (computed >= 0)
          put(condition, key.expression,
              expression(computed, readouts, answers));
        if (!walk.measurementsOfBranch.empty()) [[unlikely]]
          measurements(branch, condition);
        set(conditions, i, std::move(condition));
      }
      put(event, key.conditions, conditions);
    }
#if PULSE_BINDINGS_LEAVES
    if (!r.waitsFor.empty()) [[unlikely]]
      put(event, nb::str("waits_for").ptr(), ints(r.waitsFor));
#endif
    return event;
  }

  /// The frame of the tone of a play, readout or frame update: in format /2
  /// as its `tones`.
  void frame(const ControllerRecord &r, nb::handle event) {
    if (!compact) {
      put(event, key.frequency, number(r.frequency));
      put(event, key.phase, number(r.phase));
      return;
    }
    // A list, so that an event may later play more than one carrier.
    nb::dict tone;
    put(tone, key.frequency, number(r.frequency));
    put(tone, key.phase, number(r.phase));
    if (!r.steps.empty()) {
      nb::list steps = list(r.steps.size());
      for (size_t i = 0; i < r.steps.size(); ++i)
        set(steps, i, number(r.steps[i].phase));
      put(tone, key.phaseStep, steps);
    }
    nb::list tones = list(1);
    set(tones, 0, std::move(tone));
    put(event, key.tones, tones);
  }

  /// The acquisitions anchored to `probe`, in the order of the kernel's
  /// numbers of them: each that number (`index`, as
  /// SimulationResult.measurements names it), its offset and window length
  /// in cycles, its weights as a waveform tree, and its discriminator's rows
  /// (a, b, c) per level. Only ScheduledKernel.detail() reads them: the
  /// exports refuse a probe.
  nb::list acquisitions(mlir::Operation *probe) {
    nb::list out;
    visitControllerAcquisitions(
        probe, measured, [&](int64_t measurement, pulse::AcquireOp acquire) {
          nb::dict entry;
          put(entry, nb::str("index").ptr(), integer(measurement));
          auto [from, to] = ControllerExpressions::windowCycles(acquire);
          put(entry, nb::str("offset_cycles").ptr(), optional(from));
          put(entry, nb::str("window_cycles").ptr(),
              from && to ? integer(*to - *from) : none());
          Nodes nodes;
          ControllerWalk::waveform(acquire.getWeights(), nodes);
          put(entry, nb::str("weights").ptr(), built(nodes).first);
          mlir::OperandRange levels = acquire.getLevels();
          nb::list rows;
          for (size_t row = 0; row + 2 < levels.size(); row += 3)
            rows.append(nb::make_tuple(
                number(ControllerWalk::numberOf(levels[row])),
                number(ControllerWalk::numberOf(levels[row + 1])),
                number(ControllerWalk::numberOf(levels[row + 2]))));
          put(entry, nb::str("levels").ptr(), rows);
          out.append(std::move(entry));
        });
    return out;
  }

  /// The kernel's numbers of the measurements branch `branch` reads, as
  /// the condition's `measurements`: in a program that holds a probe, where
  /// a condition's `readouts` name only the probe of the window it tests.
  /// Only ScheduledKernel.detail() reads them: the exports refuse a probe.
  [[gnu::cold, gnu::noinline]] void measurements(int64_t branch,
                                                 nb::dict &condition) {
    auto found = walk.measurementsOfBranch.find(branch);
    if (found != walk.measurementsOfBranch.end())
      put(condition, nb::str("measurements").ptr(), ints(found->second));
  }

  void details(const ControllerRecord &r, nb::handle event) {
    if (r.played()) {
      auto at = static_cast<size_t>(waveforms.of.lookup(r.op));
      auto &shape = made[at];
      if (!shape) {
        const Nodes &nodes = waveforms.distinct[at];
        if (waveform.is_none()) {
          shape.emplace(built(nodes));
        } else {
          nb::tuple pair = nb::cast<nb::tuple>(waveform(nodes));
          shape.emplace(pair[0], pair[1]);
        }
      }
      put(event, key.waveform, shape->first);
      if (!compact)
        put(event, key.amplitude, shape->second);
      frame(r, event);
      if (compact && (!firstUnknown[0] || !firstUnknown[1]) &&
          (std::isnan(r.frequency) || std::isnan(r.phase)) &&
          (isKind(r.kind, "drive") || isKind(r.kind, "readout"))) [[unlikely]] {
        if (!firstUnknown[0] && std::isnan(r.frequency))
          firstUnknown[0] = Unknown{r.kind, r.line, r.start};
        if (!firstUnknown[1] && std::isnan(r.phase))
          firstUnknown[1] = Unknown{r.kind, r.line, r.start};
      }
      if (r.kind[0] == 'p') [[unlikely]]
        put(event, nb::str("acquisitions").ptr(), acquisitions(r.op));
#if PULSE_BINDINGS_LEAVES
      // After a loop left at run time: the pulse's tone, how it follows.
      if (!r.tones.empty()) [[unlikely]] {
        const ControllerRecord::ToneFollows &tone = r.tones.front();
        put(event, nb::str("follows").ptr(),
            nb::make_tuple(integer(tone.tone), integer(tone.follows),
                           integer(tone.cycles), integer(r.leftLoop)));
      }
      // How much later it starts on each way out of the loops before it.
      if (!r.laterBy.empty()) [[unlikely]]
        put(event, nb::str("later").ptr(), ints(r.laterBy));
      if (r.turns >= 0) [[unlikely]] {
        const auto &all = walk.pulseTurns[r.turns];
        nb::list out = list(all.size());
        for (size_t i = 0; i < all.size(); ++i)
          set(out, i,
              nb::make_tuple(number(all[i].detuned), integer(all[i].follows),
                             integer(all[i].kind), integer(all[i].loop),
                             ints(all[i].later)));
        put(event, nb::str("turns").ptr(), out);
      }
#endif
    } else if (r.kind[0] == 'f') {
      put(event, key.op, text(r.update));
      put(event, key.value, expression(r.value));
      frame(r, event);
    } else if (isKind(r.kind, "sync")) {
      put(event, key.lines, ints(r.joined));
#if PULSE_BINDINGS_LEAVES
    } else if (r.kind[0] == 'l') [[unlikely]] {
      put(event, key.lines, ints(r.joined));
      put(event, nb::str("readouts").ptr(), ints(r.refs));
      // A loop compiled with loop_exit="run_out": the rounds after it is
      // left do nothing and take their time.
      if (!r.mode.empty())
        put(event, nb::str("runs_out").ptr(), nb::bool_(true));
      else
        put(event, nb::str("left").ptr(), integer(r.leftLoop));
      if (r.ranOutShift >= 0)
        put(event, nb::str("ran_out_cycles").ptr(), integer(r.ranOutShift));
      // Every tone where the loop is left, and where it runs out.
      for (auto [name, all] : {std::pair{"tones", &r.tones},
                               std::pair{"ran_out_tones", &r.ranOut}}) {
        if (all->empty())
          continue;
        nb::list out = list(all->size());
        for (size_t i = 0; i < all->size(); ++i) {
          const ControllerRecord::ToneFollows &tone = (*all)[i];
          set(out, i,
              nb::make_tuple(integer(tone.tone), number(tone.frequency),
                             number(tone.phase), integer(tone.follows),
                             integer(tone.cycles)));
        }
        put(event, nb::str(name).ptr(), out);
      }
#endif
    } else if (r.kind[0] == 's' || r.kind[0] == 'a') {
      put(event, key.link, integer(r.line));
      if (r.qudit >= 0)
        put(event, key.controller, integer(r.qudit));
      put(event, key.function, text(r.callee));
      if (r.kind[0] == 's') {
        put(event, key.measurements, ints(r.refs));
      } else {
        put(event, key.wait, text(r.mode));
        if (!compact || !std::isnan(r.timeout))
          put(event, key.timeout, number(r.timeout));
      }
    }
  }

  // ── Run-time values ──────────────────────────────────────────────────

  /// A number as the JSON text "%.17g" of it reads back: an int where that
  /// text has no fraction or exponent.
  nb::object textNumber(double value) {
    if (std::isfinite(value) && value == std::trunc(value) &&
        std::fabs(value) < 1e17)
      return integer(static_cast<int64_t>(value));
    return real(value);
  }

  /// A branch condition's expression (see conditionExpression), with the
  /// records its leaves' places in `readouts` and `answers` hold.
  LLVM_ATTRIBUTE_NOINLINE nb::object
  expression(int32_t index, const std::vector<int64_t> &readouts,
             const std::vector<int64_t> &answers) {
    return write(index, [&](int32_t at) {
      const Expression &e = walk.expressions[at];
      nb::object out = leaf(at);
      if (e.kind == Expression::Readout)
        put(out, key.readout, integer(readouts[e.event]));
      else if (e.kind == Expression::Answer)
        put(out, key.answer, integer(answers[e.event]));
      return out;
    });
  }

  /// Expression `index` over what `leaf` writes of what is no term: a term
  /// in place where one term uses it, else in the `terms` of the
  /// expression, by its place there where it is used (see namedTerms).
  template <typename Leaf>
  nb::object write(int32_t index, Leaf leaf) {
    return writeControllerExpression(
        walk, index, leaf,
        [&](int n) {
          nb::dict out;
          put(out, key.term, integer(n));
          return nb::object(out);
        },
        [&](const Expression &e, nb::handle of, nb::handle table) {
          nb::dict out;
          if (table.is_valid())
            put(out, key.table, table);
          put(out, key.op, key.terms[e.term]);
          put(out, key.type, key.types[e.type]);
          put(out, key.of, of);
          return nb::object(out);
        });
  }

  /// Expression `index` as the export gives it.
  nb::object expression(int32_t index) {
    return write(index, [&](int32_t at) { return leaf(at); });
  }

  /// What is no term, as the export gives it.
  nb::object leaf(int32_t index) {
    const Expression &e = walk.expressions[index];
    if (e.kind == Expression::Number)
      return textNumber(e.number);
    if (e.kind == Expression::Unknown) {
      if (exportable) {
        if (e.name == ControllerWalk::kLeftLoopValue) [[unlikely]]
          leftLoopValue(e.event, e.result != 0);
        unexportable(e.name);
      }
      nb::dict out;
      put(out, key.unknown, text(e.name));
      return out;
    }
    nb::dict out;
    switch (e.kind) {
    case Expression::Constant:
      if (e.type == Expression::Bool)
        put(out, key.constant, nb::bool_(e.number != 0.0));
      else
        put(out, key.constant, textNumber(e.number));
      break;
    case Expression::Readout:
      put(out, key.readout, integer(e.event));
      break;
    case Expression::Answer:
      put(out, key.answer, integer(e.event));
      put(out, key.result, integer(e.result));
      break;
    default:
      break;
    }
    return out;
  }

  /// Raises UnsupportedError for a value that a loop left at run time gives
  /// and a condition or an operand after it reads, which no one record of a
  /// readout is: the loop's break is at `line` of the kernel's file (0: not
  /// known), and it runs its rounds out (loop_exit="run_out"), or not.
  [[noreturn, gnu::cold]] static void leftLoopValue(int64_t line,
                                                    bool runsOut) {
    std::string message =
        "detail() cannot list what this program does with an outcome after "
        "the loop that is left at run time";
    if (line > 0)
      message += " (its break is at line " + std::to_string(line) + ")";
    message +=
        runsOut
            ? ": with loop_exit=\"run_out\" the loop runs every round, and the "
              "outcome it gives is that of the round a shot leaves it in, "
              "which no one readout record is. The program compiles and "
              "simulates; to list it, act on the outcome in the loop, before "
              "the break, or compile it for a controller that leaves the loop"
            : ": the round reads that outcome again after its break, so the "
              "loop gives the one read before the break where it is left and "
              "the one read after it where it runs out, which no one readout "
              "record is. The program compiles and simulates; to list it, give "
              "the outcome read after the break a name of its own";
    nb::object error =
        nb::module_::import_("cudaq_pulse._errors").attr("UnsupportedError");
    PyErr_SetString(error.ptr(), message.c_str());
    throw nb::python_error();
  }

  /// Raises UnsupportedError for a value computed at run time from `what`
  /// (an op's MLIR name, else what it is), which no expression names.
  [[noreturn]] static void unexportable(llvm::StringRef what) {
    std::string message =
        "cannot export a value the program computes at run time from ";
    if (what.contains('.'))
      message += "the operation '" + what.str() + "'";
    else
      message += what.str();
    message += ": a controller program computes only the terms of its "
               "expression vocabulary (see the controller backends guide); "
               "compute this value while the kernel compiles";
    nb::object error =
        nb::module_::import_("cudaq_pulse._errors").attr("UnsupportedError");
    PyErr_SetString(error.ptr(), message.c_str());
    throw nb::python_error();
  }

  /// The name of number `operand` of a node: its parameter's, where the
  /// shape names all its numbers, else its index.
  nb::object parameter(const std::string &name, size_t numbers,
                       int64_t operand) {
    if (const Shape *names =
            named(llvm::StringRef(name).split(':').first, numbers))
      return names->names[static_cast<size_t>(operand)];
    return text(std::to_string(operand));
  }

  /// The run-time operands of node `index`, by parameter name; none when it
  /// has none.
  nb::object computed(const Nodes &nodes, int64_t index,
                      const Operands &operands) {
    const auto &[name, numbers, children] = nodes[index];
    nb::dict out;
    for (const auto &[at, operand, expr] : operands)
      if (at == index)
        put(out, parameter(name, numbers.size(), operand).ptr(),
            expression(expr));
    return NB_DICT_GET_SIZE(out.ptr()) ? nb::object(out) : none();
  }

  /// A copy of waveform `tree` (node `index` of `nodes`) with its operands
  /// known only at run time in the `runtime` of their nodes.
  nb::object withRunTime(const Nodes &nodes, int64_t index, nb::handle tree,
                         const Operands &operands) {
    const auto &children = std::get<2>(nodes[index]);
    nb::object node = checked(PyDict_Copy(tree.ptr()));
    if (!children.empty()) {
      // Borrowed from `node`, a copy no other thread sees.
      PyObject *old = PyDict_GetItem(node.ptr(), key.of);
      nb::list of = list(children.size());
      for (size_t i = 0; i < children.size(); ++i)
        set(of, i, withRunTime(nodes, children[i], listItem(old, i), operands));
      put(node, key.of, of);
    }
    nb::object here = computed(nodes, index, operands);
    if (!here.is_none())
      put(node, key.runtime, here);
    return node;
  }

  /// Format /2: the run-time operands of a waveform as a list of the paths
  /// to their nodes (the index in `of` at each node from the root) with
  /// their operands by parameter name.
  void paths(const Nodes &nodes, int64_t index, nb::list &path, nb::list &out,
             const Operands &operands) {
    nb::object here = computed(nodes, index, operands);
    if (!here.is_none()) {
      nb::dict item;
      put(item, key.path,
          checked(PyList_GetSlice(path.ptr(), 0, PY_SSIZE_T_MAX)));
      put(item, key.params, here);
      out.append(item);
    }
    const auto &children = std::get<2>(nodes[index]);
    for (size_t i = 0; i < children.size(); ++i) {
      path.append(i);
      paths(nodes, children[i], path, out, operands);
      PyList_SetSlice(path.ptr(), nb::len(path) - 1, nb::len(path), nullptr);
    }
  }

  nb::list frameUpdates(const std::vector<ControllerWalk::FrameUpdate> &all) {
    nb::list out = list(all.size());
    for (size_t i = 0; i < all.size(); ++i) {
      const auto &update = all[i];
      nb::list conditions = list(update.conditions.size());
      for (size_t j = 0; j < update.conditions.size(); ++j) {
        const auto &[branch, arm, readouts, answers, test, computed, answer] =
            update.conditions[j];
        nb::dict condition;
        if (!compact || !answers.empty())
          put(condition, key.answers, ints(answers));
        put(condition, key.arm, nb::bool_(arm != 0));
        put(condition, key.branch, integer(branch));
        if (computed >= 0)
          put(condition, key.expression,
              expression(computed, readouts, answers));
        if (!compact || !readouts.empty())
          put(condition, key.readouts, ints(readouts));
        if (answer >= 0)
          put(condition, key.result, integer(answer));
        put(condition, key.test, text(test));
        if (!walk.measurementsOfBranch.empty()) [[unlikely]]
          measurements(branch, condition);
        set(conditions, j, std::move(condition));
      }
      nb::dict item;
      if (!compact || !update.conditions.empty())
        put(item, key.conditions, conditions);
      put(item, key.id, integer(static_cast<int64_t>(update.seq)));
      put(item, key.op, text(update.op));
      put(item, key.start, optional(update.start));
      put(item, key.value, expression(update.value));
      set(out, i, std::move(item));
    }
    return out;
  }

  /// What `r` has that is known only at run time, after the rest of
  /// `event`; format /1 adds the waveform's in place, in its nodes.
  void runTime(const ControllerRecord &r, const ControllerWalk::Known &known,
               nb::handle event) {
    if (!known.waveform.empty() && r.played()) {
      const Nodes &nodes = waveforms.distinct[waveforms.of.lookup(r.op)];
      Operands sorted = known.waveform;
      std::stable_sort(sorted.begin(), sorted.end(),
                       [](const auto &a, const auto &b) {
                         return std::make_pair(std::get<0>(a), std::get<1>(a)) <
                                std::make_pair(std::get<0>(b), std::get<1>(b));
                       });
      int64_t root = static_cast<int64_t>(nodes.size()) - 1;
      if (!compact) {
        put(event, key.waveform,
            withRunTime(nodes, root, PyDict_GetItem(event.ptr(), key.waveform),
                        sorted));
      } else {
        nb::list path, out;
        paths(nodes, root, path, out, sorted);
        put(event, key.runtime, out);
      }
    }
    if (known.tone >= 0) {
      put(event, key.tone, integer(known.tone));
      put(event, key.frameUpdates, frameUpdates(known.updates));
      if (known.offset)
        put(event, key.phaseOffset, textNumber(*known.offset));
    }
    if (known.length >= 0) {
      put(event, key.length, expression(known.length));
      if (!compact || known.minCycles)
        put(event, key.minCycles, optional(known.minCycles));
      if (!compact || known.maxCycles)
        put(event, key.maxCycles, optional(known.maxCycles));
    }
    if (known.operands) {
      nb::list operands = list(known.operands->size());
      for (size_t i = 0; i < known.operands->size(); ++i)
        set(operands, i, expression((*known.operands)[i]));
      put(event, key.operands, operands);
    }
  }
};
