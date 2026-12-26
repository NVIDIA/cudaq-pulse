- **A loop is left early at a `break` on a readout.** `if not m: break`
  directly in a `for _ in range(budget)` loop, on a measurement result or a
  boolean answer, now compiles to a loop that is left there while the
  program runs, on a control system whose controllers support the new
  capability `"loop_exit"` (a controller with `supports=None` does). No
  `loop_exit=` is needed: it stays for a controller that cannot leave a
  counted loop, which names it in the error. What follows the loop is
  placed for the loop left in its first round and starts later when it is
  left later: `program.timing` lists it as a break of cause `"loop_exit"`
  (its bounds are the shortest and the longest run), and
  `LoopTiming.leave_cycles` is where in a round it is left. The leave
  point waits for every line the loop holds and for the outcome on each
  of their controllers (feedback latency, and peer latency from another
  controller, which needs `"forward_outcome"`); `Controller.loop_exit_cycles`
  states what the controller takes from there to the next operation. The
  simulation leaves the loop on each shot's outcomes and starts what
  follows at its moved time; a readout of a round that did not run is -1
  in `records`. A loop short enough to be written out is kept one loop
  when its round holds such a `break`. Backends read the place a loop is
  left from the program tree (a `("leave", ...)` node) and from
  `detail()` (a `compiler.Leave` record); `export_to_controller()` refuses
  such a program by name, and format /2 is unchanged. `detail()` lists what
  follows the loop as a shot that leaves it in its first round plays it,
  and each `Leave` says how any other way out moves those starts:
  `round_cycles` (the later start per round) and `ran_out_cycles` (the
  later start where the loop runs its whole budget). A pulse after such
  loops whose tone differs on another way out says so itself:
  `tone_leaves` names the loops, and either `tone_steps_rad` (the phase
  steps by the same amount each round of each loop) or `tone_paths` (its
  frequency and phase for every way out, keyed by the round each loop is
  left in, the round count where it runs out) gives its tone there, for
  the tone it plays at, a line's second tone included, and with any change
  made after the loop. A loop kept this way needs no `"runtime_phase"`: the
  controller's phase register carries each round's change, while
  `loop_exit="run_out"` still needs it. Under `schedule="alap"` (the
  default), what follows the last such loop is placed as late as the
  rounds written out place it, for every way out, and loops left this way
  back to back are placed alap too. Such a loop holds every line of the
  controllers that play its lines, so what follows it on any of them
  starts no earlier than where the program knows whether it was left;
  where such a line is used before the loop, the loop starts once every
  line it holds is free.
  `schedule="rcp"` and
  `schedule="alap_rcp"`, and a loop left this way inside another loop that
  stays a loop, are refused at the `break` with a `CompilationError`
  (code `"unsupported_construct"`).
