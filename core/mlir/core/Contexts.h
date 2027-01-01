// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_CONTEXTS_H
#define CUDAQ_PULSE_CORE_CONTEXTS_H

#include "ContextDialects.h"
#include "InPlacePool.h"
#include "Schedule.h"
#include "cudaq-pulse/Dialect/Pulse/CouplingLines.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/ThreadPool.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Rewrite/FrozenRewritePatternSet.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#ifndef __EMSCRIPTEN__
#include <pthread.h>
#endif
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cudaq_pulse {

/// The discardable attributes the walks over a module read, by their
/// interned names: reading an attribute by its interned name compares
/// pointers, where reading it by its spelling compares strings with each
/// inherent and discardable name of the op, and interning a name is a
/// lookup in the context's uniquer. None of them is inherent on any op.
struct AttrNames {
  explicit AttrNames(mlir::MLIRContext *context);
  mlir::StringAttr timeline, variable, blocking, device, instance, budget,
      variableWait, minCycles, maxCycles, framePhaseOffset, phaseOffset;

  static bool has(mlir::Operation *op, mlir::StringAttr name) {
    return static_cast<bool>(op->getDiscardableAttr(name));
  }
};

/// The threads every context the bindings run passes in runs them on: one
/// pool for the process, of kMaxThreads threads, or fewer where the process
/// may run on fewer hardware threads. A pass manager's first run in a
/// context copies its nested passes once for each thread of the context's
/// pool; a context with a pool of its own would have one thread for each
/// hardware thread, so on a 128-thread machine every new context copied
/// each pass manager 128 times. Threads are started as work first needs
/// them and kept for the next contexts.
///
/// Never destroyed: a context may be freed during static destruction, and
/// destroying the pool would wait for its threads. A forked child has none
/// of the parent's threads, so it starts a pool of its own and moves the
/// contexts it kept onto it (ContextStore::handleForks); the parent's is
/// abandoned.
///
/// The contexts load() reads modules into run theirs on the thread that
/// asks for them (Pool::Load, InPlacePool.h): a loaded module holds its entry
/// and the functions its calls run, which MLIR verifies and schedules side by
/// side on a context's threads, and where those threads ran, and how long
/// the caller waited for them, decided what a load counted, which then
/// differed from run to run. Run where they are asked for, the tasks run in
/// order, and the context keeps its uniquers' locks, which a context made
/// without threading does not have, for the Python threads that share it.
class CompileThreads {
public:
  static constexpr unsigned kMaxThreads = 4;
  enum class Pool { Compile, Load };

  /// The pool, made on first use.
  static llvm::ThreadPoolInterface &pool(Pool which = Pool::Compile) {
    if (which == Pool::Load)
      return cudaq_pulse::inPlacePool();
    std::lock_guard<std::mutex> guard(lock());
    llvm::ThreadPoolInterface *&current = slot();
    if (!current) {
      llvm::ThreadPoolStrategy strategy;
      strategy.ThreadsRequested = kMaxThreads;
      strategy.Limit = true;
      current = new llvm::DefaultThreadPool(strategy);
    }
    return *current;
  }

  /// Install the pool before publishing the context. MLIR's setThreadPool
  /// enables multithreading and the shared type and attribute uniquer locks,
  /// even when the load pool executes passes on the caller's thread.
  static void share(mlir::MLIRContext &context, Pool which = Pool::Compile) {
#ifdef __EMSCRIPTEN__
    // Browser builds use LLVM_ENABLE_THREADS=OFF and keep passes on this
    // thread.
    (void)context;
    (void)which;
#else
    context.setThreadPool(pool(which));
#endif
  }

  /// In a forked child, where nothing else runs: the next pool() is a new
  /// pool. The parent's is left as it is.
  static void forgetInChild() { slot() = nullptr; }

  /// The lock is held across fork, so that a child inherits it unlocked.
  static void handleForks() {
#ifndef __EMSCRIPTEN__
    pthread_atfork([] { lock().lock(); }, [] { lock().unlock(); },
                   [] { lock().unlock(); });
#endif
  }

private:
  static std::mutex &lock() {
    static auto *mutex = new std::mutex();
    return *mutex;
  }
  static llvm::ThreadPoolInterface *&slot() {
    static llvm::ThreadPoolInterface *current = nullptr;
    return current;
  }
};

/// What each context made by makeContext keeps for its next modules.
///
/// Its scheduling pass managers, by the options that built them, for modules
/// scheduled alike, and its run_passes() pass managers, by their pipeline:
/// building one, and its first run on a multithreaded context, which copies
/// its nested passes for each thread, cost as much as scheduling a small
/// module. One being run is taken out, so that no two threads run it at
/// once.
///
/// Its AttrNames, interned once for the life of the context, and the latest
/// texts set_attributes() parsed in it.
class ContextStore {
public:
  using Options = SchedulePipelineOptions;
  using ParsedDefinition =
      std::shared_ptr<const mlir::OwningOpRef<mlir::ModuleOp>>;

  /// `pool` is the pool `context` runs its passes on (CompileThreads).
  explicit ContextStore(
      mlir::MLIRContext *context,
      CompileThreads::Pool pool = CompileThreads::Pool::Compile)
      : context(context), pool(pool) {
    std::lock_guard<std::mutex> guard(lock());
    contexts()[context] = this;
  }
  ~ContextStore() {
    std::lock_guard<std::mutex> guard(lock());
    contexts().erase(context);
  }
  ContextStore(const ContextStore &) = delete;
  ContextStore &operator=(const ContextStore &) = delete;

  /// The frozen pattern set of `context` kept under `key`, made by `make`
  /// the first time (outside the lock: two threads may both make it, and
  /// the first kept is the one every caller gets). A context without a
  /// store keeps none: each call makes the set anew.
  static std::shared_ptr<const mlir::FrozenRewritePatternSet>
  frozen(mlir::MLIRContext *context, const std::string &key,
         llvm::function_ref<mlir::RewritePatternSet()> make) {
    {
      std::lock_guard<std::mutex> guard(lock());
      auto found = contexts().find(context);
      if (found != contexts().end()) {
        auto &sets = found->second->patternSets;
        if (auto it = sets.find(key); it != sets.end())
          return it->second;
      }
    }
    auto made = std::make_shared<const mlir::FrozenRewritePatternSet>(make());
    std::lock_guard<std::mutex> guard(lock());
    auto found = contexts().find(context);
    if (found == contexts().end())
      return made;
    auto &sets = found->second->patternSets;
    if (sets.size() >= kMaxPatternSets && !sets.count(key))
      sets.clear();
    return sets.emplace(key, std::move(made)).first->second;
  }

  /// A kept pass manager of `context` built with `options`, or null.
  static std::unique_ptr<mlir::PassManager> take(mlir::MLIRContext *context,
                                                 const Options &options) {
    std::lock_guard<std::mutex> guard(lock());
    auto found = contexts().find(context);
    if (found == contexts().end())
      return nullptr;
    auto &kept = found->second->kept;
    for (auto it = kept.begin(); it != kept.end(); ++it)
      if (it->first == options) {
        std::unique_ptr<mlir::PassManager> passes = std::move(it->second);
        kept.erase(it);
        return passes;
      }
    return nullptr;
  }

  /// Keep `passes`, built with `options`, if `context` keeps pass managers:
  /// the latest few.
  static void keep(mlir::MLIRContext *context, Options options,
                   std::unique_ptr<mlir::PassManager> passes) {
    std::unique_ptr<mlir::PassManager> dropped; // destroyed unlocked
    std::lock_guard<std::mutex> guard(lock());
    auto found = contexts().find(context);
    if (found == contexts().end()) {
      dropped = std::move(passes);
      return;
    }
    auto &kept = found->second->kept;
    if (kept.size() == kMaxKept) {
      dropped = std::move(kept.front().second);
      kept.erase(kept.begin());
    }
    kept.emplace_back(std::move(options), std::move(passes));
  }

  /// A kept run_passes() pass manager of `context` for `pipeline`, or null.
  static std::unique_ptr<mlir::PassManager>
  takePipeline(mlir::MLIRContext *context,
               const std::vector<std::string> &pipeline) {
    std::lock_guard<std::mutex> guard(lock());
    auto found = contexts().find(context);
    if (found == contexts().end())
      return nullptr;
    auto &kept = found->second->pipelines;
    for (auto it = kept.begin(); it != kept.end(); ++it)
      if (it->first == pipeline) {
        std::unique_ptr<mlir::PassManager> passes = std::move(it->second);
        kept.erase(it);
        return passes;
      }
    return nullptr;
  }

  /// Keep `passes`, built for `pipeline`, if `context` keeps pass managers:
  /// the latest few.
  static void keepPipeline(mlir::MLIRContext *context,
                           std::vector<std::string> pipeline,
                           std::unique_ptr<mlir::PassManager> passes) {
    std::unique_ptr<mlir::PassManager> dropped; // destroyed unlocked
    std::lock_guard<std::mutex> guard(lock());
    auto found = contexts().find(context);
    if (found == contexts().end()) {
      dropped = std::move(passes);
      return;
    }
    auto &kept = found->second->pipelines;
    if (kept.size() == kMaxKept) {
      dropped = std::move(kept.front().second);
      kept.erase(kept.begin());
    }
    kept.emplace_back(std::move(pipeline), std::move(passes));
  }

  /// Take the default canonicalizer for a specialization exclusively.
  static std::unique_ptr<mlir::PassManager>
  takeSpecializationCanonicalizer(mlir::MLIRContext *context) {
    std::lock_guard<std::mutex> guard(lock());
    auto found = contexts().find(context);
    if (found == contexts().end())
      return nullptr;
    return std::move(found->second->specializationCanonicalizer);
  }

  /// Retain one successful canonicalizer for the next specialization.
  static void
  keepSpecializationCanonicalizer(mlir::MLIRContext *context,
                                  std::unique_ptr<mlir::PassManager> passes) {
    std::lock_guard<std::mutex> guard(lock());
    auto found = contexts().find(context);
    if (found != contexts().end())
      passes.swap(found->second->specializationCanonicalizer);
  }

  /// The AttrNames of `context`: those it keeps, or else interned in `own`.
  template <bool Keep = true>
  static const AttrNames &names(mlir::MLIRContext *context,
                                std::optional<AttrNames> &own) {
    // The coupled walk interns its own names.
    if constexpr (Keep) {
      std::lock_guard<std::mutex> guard(lock());
      auto found = contexts().find(context);
      if (found != contexts().end()) {
        auto &kept = found->second->attrNames;
        if (!kept)
          kept = std::make_unique<AttrNames>(context);
        return *kept;
      }
    }
    return own.emplace(context);
  }

  /// `text` parsed as an attribute of `context`: one of the latest texts
  /// parsed in it, when it keeps them, is not parsed again. An attribute is
  /// immutable, so the same text is the same attribute for the life of the
  /// context.
  static mlir::Attribute parsed(mlir::MLIRContext *context,
                                const std::string &text) {
    {
      std::lock_guard<std::mutex> guard(lock());
      auto found = contexts().find(context);
      if (found != contexts().end()) {
        auto &texts = found->second->texts;
        if (auto it = texts.find(text); it != texts.end())
          return it->second;
      }
    }
    mlir::Attribute attr = mlir::parseAttribute(text, context);
    if (!attr)
      return attr;
    std::lock_guard<std::mutex> guard(lock());
    auto found = contexts().find(context);
    if (found != contexts().end()) {
      auto &texts = found->second->texts;
      if (texts.size() >= kMaxTexts)
        texts.clear();
      texts.emplace(text, attr);
    }
    return attr;
  }

  /// Retain small parsed definitions in their load context. Exact source and
  /// name determine both the IR and its recorded diagnostic locations.
  static ParsedDefinition parsedDefinition(
      mlir::MLIRContext *context, llvm::StringRef name, llvm::StringRef text,
      llvm::function_ref<mlir::OwningOpRef<mlir::ModuleOp>()> parse) {
    const bool cacheable = text.size() <= kMaxDefinitionBytes;
    auto matches = [&](const DefinitionEntry &entry) {
      return name == entry.name && text == entry.text;
    };
    if (cacheable) {
      std::lock_guard<std::mutex> guard(lock());
      auto found = contexts().find(context);
      if (found != contexts().end() && found->second->definitions) {
        const auto &entries = *found->second->definitions;
        auto entry = std::find_if(entries.begin(), entries.end(), matches);
        if (entry != entries.end())
          return entry->module;
      }
    }
    auto module = parse();
    if (!module)
      return {};
    // Deleting an unavailable drive line can compare the source's syncs.
    // Assign operation order before publishing IR shared by concurrent loads,
    // since isBeforeInBlock can otherwise populate those indices lazily.
    if (cacheable)
      (*module)->walk([](mlir::Block *block) { block->recomputeOpOrder(); });
    auto made = std::make_shared<const mlir::OwningOpRef<mlir::ModuleOp>>(
        std::move(module));
    if (!cacheable)
      return made;
    ParsedDefinition evicted;
    {
      std::lock_guard<std::mutex> guard(lock());
      auto found = contexts().find(context);
      if (found == contexts().end())
        return made;
      auto &entries = found->second->definitions;
      if (!entries)
        entries = std::make_unique<std::vector<DefinitionEntry>>();
      auto entry = std::find_if(entries->begin(), entries->end(), matches);
      if (entry != entries->end())
        return entry->module;
      if (entries->size() == kMaxDefinitions) {
        evicted = std::move(entries->front().module);
        entries->erase(entries->begin());
      }
      entries->push_back({name.str(), text.str(), made});
    }
    return made;
  }

  /// The lock is held across fork, so that a child inherits it unlocked.
  /// The child runs every context's passes on a pool of its own, of the
  /// same kind: the parent's threads are not in it.
  static void handleForks() {
#ifndef __EMSCRIPTEN__
    pthread_atfork([] { lock().lock(); }, [] { lock().unlock(); },
                   [] {
                     CompileThreads::forgetInChild();
                     for (auto &entry : contexts()) {
                       entry.first->disableMultithreading();
                       CompileThreads::share(*entry.first, entry.second->pool);
                     }
                     lock().unlock();
                   });
#endif
  }

private:
  static constexpr size_t kMaxKept = 4;
  mlir::MLIRContext *context;
  CompileThreads::Pool pool;
  std::vector<std::pair<Options, std::unique_ptr<mlir::PassManager>>> kept;
  std::vector<
      std::pair<std::vector<std::string>, std::unique_ptr<mlir::PassManager>>>
      pipelines;
  std::unique_ptr<mlir::PassManager> specializationCanonicalizer;
  std::unique_ptr<AttrNames> attrNames;
  static constexpr size_t kMaxTexts = 64;
  std::unordered_map<std::string, mlir::Attribute> texts;
  struct DefinitionEntry {
    std::string name, text;
    ParsedDefinition module;
  };
  static constexpr size_t kMaxDefinitions = 8;
  static constexpr size_t kMaxDefinitionBytes = 16 * 1024;
  std::unique_ptr<std::vector<DefinitionEntry>> definitions;
  // Frozen pattern sets by key (canonicalPatternsFor, foldBinding).
  static constexpr size_t kMaxPatternSets = 64;
  std::unordered_map<std::string,
                     std::shared_ptr<const mlir::FrozenRewritePatternSet>>
      patternSets;

  // Never destroyed, as the shared pool's last context is not.
  static std::mutex &lock() {
    static auto *mutex = new std::mutex();
    return *mutex;
  }
  static llvm::DenseMap<mlir::MLIRContext *, ContextStore *> &contexts() {
    static auto *all =
        new llvm::DenseMap<mlir::MLIRContext *, ContextStore *>();
    return *all;
  }
};

/// A new context with `registry`'s dialects and its ContextStore, destroyed
/// before it, that runs its passes on CompileThreads' pool `pool`.
inline std::shared_ptr<mlir::MLIRContext>
makeContext(const mlir::DialectRegistry &registry,
            CompileThreads::Pool pool = CompileThreads::Pool::Compile) {
  struct Owner {
    Owner(const mlir::DialectRegistry &registry, CompileThreads::Pool pool)
        : context(registry, mlir::MLIRContext::Threading::DISABLED),
          store(&context, pool) {
      CompileThreads::share(context, pool);
#ifndef __EMSCRIPTEN__
      if (!context.isMultithreadingEnabled())
        throw std::runtime_error(
            "Pulse requires thread-safe pooled MLIR contexts");
#endif
    }
    mlir::MLIRContext context;
    ContextStore store;
  };
  auto owner = std::make_shared<Owner>(registry, pool);
  return std::shared_ptr<mlir::MLIRContext>(owner, &owner->context);
}

/// Loading the dialects into a new context takes a fraction of a millisecond,
/// so builders share a context, made with the dialects its modules can hold
/// (ContextDialects.h). A context keeps every attribute it ever uniqued (each
/// compile with new qubit frequencies, for instance, adds a few hundred bytes
/// per qubit), so it is retired after a number of builders or once the
/// programs built in it reach a number of packed words, whichever comes
/// first, and freed with its last module. Both limits can be set with
/// environment variables, read whenever a builder takes a context.
class SharedContextPool {
public:
  struct Budget {
    int64_t modules;
    int64_t words;
  };

  static constexpr const char *kModulesVariable =
      "CUDAQ_PULSE_CONTEXT_MAX_MODULES";
  static constexpr const char *kWordsVariable = "CUDAQ_PULSE_CONTEXT_MAX_WORDS";

  /// The limits in effect; throws std::invalid_argument for a malformed
  /// environment variable.
  static Budget budget() {
    return {limit(kModulesVariable, 256), limit(kWordsVariable, 1 << 20)};
  }

  static std::shared_ptr<mlir::MLIRContext> acquire() {
    const Budget limits = budget();
    std::lock_guard<std::mutex> guard(lock());
    auto &pool = state();
    if (!pool.current || ++pool.uses > limits.modules ||
        pool.words >= limits.words) {
      pool.current = makeContext(cudaq_pulse::sharedContextDialects());
      pool.current->loadAllAvailableDialects();
      if (pool.coupled)
        pulse::registerCouplingLines(*pool.current);
      pool.uses = 1;
      pool.words = 0;
      ++pool.created;
    }
    return pool.current;
  }

  /// acquire() for a program that holds a coupling line: a context that
  /// registers their ops (pulse/CouplingLines.h). A context is given them
  /// as it is made, before another thread can reach it, so the first such
  /// program makes a new one, and so does every context made after it.
  static std::shared_ptr<mlir::MLIRContext> acquireCoupled() {
    const Budget limits = budget();
    std::lock_guard<std::mutex> guard(lock());
    auto &pool = state();
    pool.coupled = true;
    if (!pool.current || !pulse::holdsCouplingLines(*pool.current) ||
        ++pool.uses > limits.modules || pool.words >= limits.words) {
      pool.current = makeContext(cudaq_pulse::sharedContextDialects());
      pool.current->loadAllAvailableDialects();
      pulse::registerCouplingLines(*pool.current);
      pool.uses = 1;
      pool.words = 0;
      ++pool.created;
    }
    return pool.current;
  }

  /// acquire() for a module load() reads: a context that runs its work on
  /// the thread that asks for it (CompileThreads::Pool::Load), retired at
  /// the same limits, with the ops of coupling lines for a module that holds
  /// one (as acquireCoupled gives them). An error in it does not print the
  /// operation it is on: that would print what another compiler wrote and a
  /// load drops unmeasured (a function's attributes), with recursion as deep
  /// as an affine expression in it.
  static std::shared_ptr<mlir::MLIRContext> acquireForLoad(bool coupled) {
    const Budget limits = budget();
    std::lock_guard<std::mutex> guard(lock());
    auto &pool = loadState();
    pool.coupled |= coupled;
    if (!pool.current ||
        (pool.coupled && !pulse::holdsCouplingLines(*pool.current)) ||
        ++pool.uses > limits.modules || pool.words >= limits.words) {
      pool.current = makeContext(cudaq_pulse::sharedContextDialects(),
                                 CompileThreads::Pool::Load);
      pool.current->printOpOnDiagnostic(false);
      pool.current->loadAllAvailableDialects();
      if (pool.coupled)
        pulse::registerCouplingLines(*pool.current);
      pool.uses = 1;
      pool.words = 0;
      ++pool.created;
    }
    return pool.current;
  }

  /// Count a program of `words` packed words against `context`'s budget.
  static void charge(const mlir::MLIRContext *context, int64_t words) {
    std::lock_guard<std::mutex> guard(lock());
    for (State *pool : {&state(), &loadState()})
      if (pool->current.get() == context)
        pool->words += words;
  }

  /// The current context, or null before the first; not counted as a use.
  static std::shared_ptr<mlir::MLIRContext> current() {
    std::lock_guard<std::mutex> guard(lock());
    return state().current;
  }

  /// (contexts created, builders on the current one, its packed words,
  /// contexts retired: those created but the current one).
  static std::tuple<int64_t, int64_t, int64_t, int64_t> stats() {
    std::lock_guard<std::mutex> guard(lock());
    return statsOf(state());
  }

  /// stats() of the contexts loads read their modules into (acquireForLoad).
  static std::tuple<int64_t, int64_t, int64_t, int64_t> loadStats() {
    std::lock_guard<std::mutex> guard(lock());
    return statsOf(loadState());
  }

  template <typename Pool>
  static std::tuple<int64_t, int64_t, int64_t, int64_t>
  statsOf(const Pool &pool) {
    return {pool.created, pool.current ? pool.uses : 0, pool.words,
            pool.created - (pool.current ? 1 : 0)};
  }

  /// A forked child has only the forking thread. The pool's lock is held
  /// across fork so the child inherits it unlocked, and the child starts a
  /// new context: another thread of the parent may have been using the
  /// current one when it forked. That context is abandoned rather than
  /// destroyed, for the same reason.
  static void handleForks() {
#ifndef __EMSCRIPTEN__
    pthread_atfork([] { lock().lock(); }, [] { lock().unlock(); },
                   [] {
                     for (State *pool : {&state(), &loadState()}) {
                       if (pool->current)
                         new std::shared_ptr<mlir::MLIRContext>(
                             std::move(pool->current));
                       pool->uses = 0;
                       pool->words = 0;
                     }
                     lock().unlock();
                   });
#endif
  }

private:
  struct State {
    std::shared_ptr<mlir::MLIRContext> current;
    int64_t uses = 0;
    int64_t words = 0;
    int64_t created = 0;
    // Whether a program with a coupling line asked for a context.
    bool coupled = false;
  };

  static int64_t limit(const char *variable, int64_t fallback) {
    constexpr int64_t kMaximum = int64_t{1} << 40;
    const char *text = std::getenv(variable);
    if (!text || !*text)
      return fallback;
    int64_t value = 0;
    const char *end = text + std::strlen(text);
    auto [stop, error] = std::from_chars(text, end, value);
    if (error != std::errc() || stop != end || value < 1 || value > kMaximum)
      throw std::invalid_argument(
          std::string(variable) + "=" + text +
          " is not valid; it must be a whole number from 1 to " +
          std::to_string(kMaximum) + " (default " + std::to_string(fallback) +
          ")");
    return value;
  }

  static std::mutex &lock() {
    static std::mutex mutex;
    return mutex;
  }
  // Never destroyed: the last context must not be torn down during static
  // destruction, after LLVM's own statics.
  static State &state() {
    static auto *pool = new State();
    return *pool;
  }
  // acquireForLoad's.
  static State &loadState() {
    static auto *pool = new State();
    return *pool;
  }
};

/// The shared contexts of the programs that take expectations: made as
/// SharedContextPool's, with the simulation dialect loaded as well, and
/// retired at the same limits. A builder takes one when the program it
/// builds or reads turns out to hold an expectation; no other program
/// reaches one, so the contexts every other program is built in never load
/// the dialect. Made on first use, as is its handling of forks (that of
/// SharedContextPool::handleForks). A module load() reads may be read into
/// one, so, as in a load's context (SharedContextPool::acquireForLoad), an
/// error in it does not print the operation it is on.
class SimulationContextPool {
public:
  /// A context with the simulation dialect, charged `words` packed words.
  static std::shared_ptr<mlir::MLIRContext> acquire(int64_t words) {
    const SharedContextPool::Budget limits = SharedContextPool::budget();
#ifndef __EMSCRIPTEN__
    static std::once_flag forks;
    std::call_once(forks, [] {
      pthread_atfork([] { lock().lock(); }, [] { lock().unlock(); },
                     [] {
                       State &pool = state();
                       if (pool.current)
                         new std::shared_ptr<mlir::MLIRContext>(
                             std::move(pool.current));
                       pool.uses = 0;
                       pool.words = 0;
                       lock().unlock();
                     });
    });
#endif
    std::lock_guard<std::mutex> guard(lock());
    State &pool = state();
    if (!pool.current || ++pool.uses > limits.modules ||
        pool.words >= limits.words) {
      pool.current = makeContext(cudaq_pulse::simulationContextDialects());
      pool.current->printOpOnDiagnostic(false);
      pool.current->loadAllAvailableDialects();
      // A program may hold a coupling line beside its statements.
      pulse::registerCouplingLines(*pool.current);
      pool.uses = 1;
      pool.words = 0;
    }
    pool.words += words;
    return pool.current;
  }

  /// The current context, or null before the first; not counted as a use.
  static std::shared_ptr<mlir::MLIRContext> current() {
    std::lock_guard<std::mutex> guard(lock());
    return state().current;
  }

private:
  struct State {
    std::shared_ptr<mlir::MLIRContext> current;
    int64_t uses = 0;
    int64_t words = 0;
  };
  static std::mutex &lock() {
    static std::mutex mutex;
    return mutex;
  }
  // Never destroyed, as SharedContextPool's.
  static State &state() {
    static auto *pool = new State();
    return *pool;
  }
};

/// Register the handlers before a frontend takes its first context lease.
void registerContextForkHandlers();

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_CONTEXTS_H
