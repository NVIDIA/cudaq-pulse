export interface GlossaryEntry {
  term: string;
  shortDefinition: string;
  deepDefinition: string;
  relatedConcepts: string[];
  keywords?: string;
  workflowTopics?: string[];
  labContext?: string;
  keyEquations?: string[];
  typicalValues?: string;
  commonPitfalls?: string;
  academicResources?: Array<{ label: string; url: string }>;
  references?: Array<{ label: string; url?: string }>;
}

const academic = {
  learningPaths: {
    label: "CUDA-Q Academic learning paths",
    url: "https://nvidia.github.io/cuda-q-academic/learningpath.html",
  },
  calibrationPath: {
    label: "Calibration learning path",
    url: "https://nvidia.github.io/cuda-q-academic/learningpath.html?track=track-calibration",
  },
  calibrationGuide: {
    label: "Calibration Resources Guide",
    url: "https://github.com/NVIDIA/cuda-q-academic/blob/main/calibration/Calibration_Resources_Guide.ipynb",
  },
  amplitudeRabi: {
    label: "Amplitude Rabi interactive",
    url: "https://nvidia.github.io/cuda-q-academic/interactive_widgets/rabi-oscillations.html",
  },
  qecPath: {
    label: "QEC 101 learning path",
    url: "https://nvidia.github.io/cuda-q-academic/learningpath.html?track=track-qec",
  },
  qecIntroduction: {
    label: "Introduction to quantum error correction notebook",
    url: "https://github.com/NVIDIA/cuda-q-academic/blob/main/qec101/01_QEC_Intro.ipynb",
  },
  qaoaPath: {
    label: "QAOA for Max-Cut learning path",
    url: "https://nvidia.github.io/cuda-q-academic/learningpath.html?track=track-qaoa",
  },
  qaoaMaxCut: {
    label: "Max-Cut with QAOA notebook",
    url: "https://github.com/NVIDIA/cuda-q-academic/blob/main/qaoa-for-max-cut/01_Max-Cut-with-QAOA.ipynb",
  },
  spectroscopy: {
    label: "Resonator Spectroscopy interactive",
    url: "https://nvidia.github.io/cuda-q-academic/interactive_widgets/resonator-spectroscopy.html",
  },
  sampling: {
    label: "Born’s Rule and Sampling interactive",
    url: "https://nvidia.github.io/cuda-q-academic/quick-start-to-quantum/interactive_widget/borns-rule-widget-sampling.html",
  },
  energyRelaxation: {
    label: "T₁ (Energy Relaxation) interactive",
    url: "https://nvidia.github.io/cuda-q-academic/interactive_widgets/t1-energy-lifetime.html",
  },
  drag: {
    label: "DRAG Pulse Calibration interactive",
    url: "https://nvidia.github.io/cuda-q-academic/interactive_widgets/drag-pulse-calibration.html",
  },
};

export const GLOSSARY: Record<string, GlossaryEntry> = {
  pulse_lab_workspaces: {
    term: "Pulse Lab workspaces",
    shortDefinition: "A workspace keeps your source files, device configuration, calibration records and runs together.",
    deepDefinition: "A **Simulated** workspace opens with a device model, example programs and an experiment you can run. Its results come from the selected simulation. Workspaces connected to the local service can also use an existing project and its configured hardware adapters.",
    labContext:
      "1. Choose a workspace by device family. A starter opens **Compiler** with an example experiment selected.\n2. Use **Open in Run** to review the experiment and execute it. Open **Device** to inspect its profile and physical qudits.\n3. Use **Switch workspace** in the header to change projects. Export a browser workspace to keep a copy of its files.",
    workflowTopics: ["pulse_lab_workspace_backups", "pulse_lab_profiles", "pulse_lab_compile_source", "pulse_lab_run_setup",
      "pulse_lab_academic"],
    relatedConcepts: ["pulse_lab_device", "pulse_lab_compiler", "pulse_lab_run"],
    academicResources: [academic.learningPaths],
  },
  pulse_lab_device: {
    term: "Device profiles and topology",
    shortDefinition: "The topology shows the physical qudits and couplings available to the selected experiment.",
    deepDefinition: "The device profile supplies identifiers, supported channels and device-specific parameters to compilation and simulation. A qudit label such as **D1** identifies a carrier in the hardware model. A coupling connects carriers that can interact.",
    labContext:
      "1. Open **Device → Quantum** and check **Device profile**. Confirm the target belongs to the working experiment.\n2. In **Topology**, select a qudit or coupling to scope the view. Follow **Qubit calibrations** to inspect values for that selection.\n3. From a run, use **View recorded device** to see the profile captured when that run was submitted.",
    workflowTopics: [
      "pulse_lab_profiles", "pulse_lab_topology", "pulse_lab_control",
      "pulse_lab_run_snapshot", "pulse_lab_simulation_scope",
    ],
    relatedConcepts: ["pulse_lab_workspaces", "pulse_lab_control", "pulse_lab_calibration", "transmon"],
  },
  pulse_lab_control: {
    term: "Control composition and wiring",
    shortDefinition: "A composition describes how controllers, signal paths and physical qudits are connected.",
    deepDefinition: "A drive path carries the programmed signal to a qudit. A probe and return path bring readout back through the acquisition chain. A discriminator can send a classical result to a sequencer over a feedback path. Component references attach supporting parts such as oscillators to the instrument that uses them.",
    labContext:
      "1. Open **Device → Control System** and load the single-qudit feedback or shared readout example.\n2. Use **Control unit constructor** to choose a part. Add it, select its card and fill in the parameters shown for that part. Connect compatible ports by selecting them in order or by dragging between them.\n3. Review the signal paths, choose **Save composition**, and use **Attach to experiment** when available. Recompile to inspect how the scheduler used the attached composition.",
    workflowTopics: [
      "pulse_lab_add_control_unit", "pulse_lab_wire_ports", "pulse_lab_readout_feedback",
      "pulse_lab_attach_composition", "pulse_lab_shared_outputs", "pulse_lab_diagnose_wiring",
      "pulse_lab_hardware_adapter",
    ],
    relatedConcepts: ["pulse_lab_device", "pulse_lab_compiler", "pulse_lab_iq"],
  },
  pulse_lab_compiler: {
    term: "Compiler source and artifacts",
    shortDefinition: "Compiler Explorer pairs your source with the outputs produced for the selected experiment.",
    deepDefinition: "The source defines the pulse operations. The experiment also supplies the target, parameter bindings and execution settings. Compiled Pulse MLIR records the lowered program, while the schedule shows when drives, delays and acquisitions are placed. The output depends on the selected experiment and sweep point.",
    labContext:
      "1. Open a starter source from **Files**, or create or import a source file. On a phone, use **Files**, **Source** and **Output** to switch panes.\n2. Check the experiment name under **Compiler Explorer**. Save your changes when prompted and select **Compile**. Available language and target options depend on the browser or local toolchain.\n3. Inspect the schedule, diagnostics and available MLIR artifacts. **Open in Run** takes the saved experiment to execution.",
    workflowTopics: [
      "pulse_lab_compile_source", "pulse_lab_python_capture", "pulse_lab_compiler_artifacts",
      "pulse_lab_code_links", "pulse_lab_visual_graph", "pulse_lab_compile_diagnostics", "pulse_lab_rabi_lesson",
    ],
    relatedConcepts: ["pulse_lab_control", "pulse_lab_calibration", "pulse_lab_run"],
  },
  pulse_lab_calibration: {
    term: "Calibration database and sweeps",
    shortDefinition: "Calibration connects a measured parameter to the qudit or coupling where it applies.",
    deepDefinition: "The database organizes device values by physical qudit, coupling or global scope. A calibration sweep varies one or more named inputs, records responses and can fit a model to estimate a parameter. A saved calibration revision records the result and can be reviewed before it is promoted.",
    labContext:
      "1. In **Calibration database**, check the selected calibration experiment and inspect the values for a qudit or coupling on its device graph.\n2. Use **Set up a calibration** to review the experiment, the selected qudit and the axis range. Run the sweep and select a point in **Calibration results**.\n3. Check the fit and its units before saving or promoting a revision. Use **Calibration history** to compare earlier runs.",
    workflowTopics: [
      "pulse_lab_calibration_entries", "pulse_lab_calibration_axes", "pulse_lab_calibration_revision",
      "pulse_lab_rabi_experiment", "pulse_lab_heatmap_slices", "pulse_lab_fit_method",
    ],
    relatedConcepts: ["pulse_lab_device", "parameter_sweep", "rabi_oscillation", "pulse_lab_run"],
    academicResources: [academic.calibrationPath],
  },
  pulse_lab_run: {
    term: "Experiment runs and results",
    shortDefinition: "A run records the executed experiment, parameters, backend and artifacts.",
    deepDefinition: "The working experiment can change after a run. A recorded run keeps the configuration used for its submitted job. A sweep also records separate parameter bindings and results for each point.",
    labContext:
      "1. Check the experiment and backend in **Run experiment**. Choose **Run experiment** for the simulator or **Review hardware run** when a hardware target is configured.\n2. In **Results**, choose a run and check which sweep point is selected. The plot and recorded outputs follow that point. Availability depends on what the program acquires and what the backend records.\n3. **View recorded device** opens the run’s device snapshot. Use **Back to recorded run** to return to the same point.",
    workflowTopics: ["pulse_lab_rabi_lesson", "pulse_lab_run_setup", "pulse_lab_run_points",
      "pulse_lab_run_snapshot", "pulse_lab_recorded_outputs", "pulse_lab_iq"],
    relatedConcepts: ["pulse_lab_compiler", "pulse_lab_calibration", "pulse_lab_academic_qec", "pulse_lab_academic_qaoa"],
  },
  pulse_lab_iq: {
    term: "Recorded I/Q measurements",
    keywords: "readout samples scatter plot",
    shortDefinition: "Each plotted sample pairs the in-phase (I) and quadrature (Q) components of a recorded acquisition.",
    deepDefinition: "Readout points often cluster by the state assigned by a discriminator. The spread and overlap of the clusters affect how reliably states can be distinguished. With several recorded acquisitions, each acquisition can have its own distribution.",
    labContext:
      "1. In **Run → Results**, select a point that recorded I/Q and choose the acquisition. The measurement panel counts recorded and skipped samples.\n2. Compare the location and spread of the plotted shot groups before choosing readout thresholds or calibration settings.\n3. Use **Open simulated I/Q recording** in the Transmons starter when you want an example to inspect before running a measurement.",
    relatedConcepts: ["iq_plane", "dispersive_readout", "pulse_lab_run", "pulse_lab_control"],
    academicResources: [academic.calibrationGuide],
  },
  pulse_lab_qec: {
    term: "Detector and decoder checks",
    shortDefinition: "A detector event marks a change in a stabilizer check between relevant measurement rounds.",
    deepDefinition: "Decoder health depends on patterns of detector events, the configured detector model and the outcome of the decoded logical observable. A selected example can show how injected faults change readings. SDK-backed checks and recorded experiments provide separate evidence.",
    labContext:
      "1. Inspect the **Simulated detector examples** when the workspace provides them. Pick a check and use the round controls to compare its previous and current syndrome.\n2. Inject a fault and observe the affected detectors. Open **CUDA-Q QEC detector definitions** to inspect the modeled check supports.\n3. Compare those patterns with **Recorded detector changes** in runs that capture QEC readouts. Use the SDK check when a CUDA-Q QEC environment is configured.",
    relatedConcepts: ["pulse_lab_device", "pulse_lab_run", "pulse_lab_iq", "pulse_lab_academic_qec"],
  },
  pulse_lab_academic: {
    term: "CUDA-Q Academic learning paths",
    keywords: "official documentation class curriculum tutorial",
    shortDefinition: "Find exercises and notebooks for pulse calibration, circuit algorithms, and quantum error correction.",
    deepDefinition: "Start with the Rabi exercise for a browser-based introduction to pulse calibration. CUDA-Q Academic also provides circuit notebooks and visualizations for algorithms and error correction.",
    workflowTopics: ["pulse_lab_rabi_lesson", "pulse_lab_academic_qec", "pulse_lab_academic_qaoa"],
    academicResources: [academic.learningPaths, academic.calibrationPath],
    relatedConcepts: ["pulse_lab_workspaces", "pulse_lab_run"],
  },
  pulse_lab_academic_qec: {
    term: "Quantum error correction (QEC) with CUDA-Q Academic",
    keywords: "qec 101 decoder decoding syndrome stabilizer fault tolerance circuit tutorial",
    shortDefinition: "Use QEC 101 for error correction circuits, stabilizers, and decoding.",
    deepDefinition: "Pulse Lab focuses on physical pulse experiments. A QEC circuit encodes information, measures checks and uses a decoder to interpret those outcomes. Start with QEC 101 for circuit examples and the CUDA-Q QEC workflow. Recorded Pulse Lab readouts can inform the readout assumptions for those circuits.",
    academicResources: [academic.qecPath, academic.qecIntroduction],
    relatedConcepts: ["pulse_lab_qec", "pulse_lab_iq"],
  },
  pulse_lab_academic_qaoa: {
    term: "QAOA and circuit algorithms with CUDA-Q Academic",
    keywords: "qaoa max cut variational optimization circuit algorithm tutorial",
    shortDefinition: "Follow the Max-Cut learning path to build and optimize a QAOA circuit.",
    deepDefinition: "Start with the QAOA for Max-Cut lessons to build the circuit, choose a cost function and optimize the angles. Pulse Lab can help you inspect the physical pulses and device parameters that underlie circuit operations.",
    academicResources: [academic.qaoaPath, academic.qaoaMaxCut],
    relatedConcepts: ["pulse_lab_compiler", "pulse_lab_run"],
  },
  pulse_lab_workspace_backups: {
    term: "Back up or share a workspace",
    shortDefinition: "Save a browser workspace so another browser can open its project files.",
    deepDefinition: "Browser workspaces are stored in the current browser. A workspace export can include source, configurations and recorded runs. A shared experiment is a smaller bundle for reproducing one setup.",
    labContext: "Use the workspace export when moving an entire project. Use a share or export action for an individual experiment when the recipient only needs that configuration. In the local Lab, keep your source and configuration in your project folder.",
    relatedConcepts: ["pulse_lab_workspaces", "pulse_lab_run_snapshot"],
  },
  pulse_lab_profiles: {
    term: "Check the active device profile",
    shortDefinition: "Find the model and physical qudits the current experiment is configured to use.",
    deepDefinition: "The selected experiment determines its device profile. The profile carries qudit frequencies, physical indices and couplings. The experiment can address a subset of that device.",
    labContext: "Open **Device → Quantum** and confirm the working experiment and its profile. In **Topology**, check the qudit labels against the program’s qudit bindings before comparing runs.",
    workflowTopics: ["pulse_lab_simulation_scope"],
    relatedConcepts: ["pulse_lab_device", "pulse_lab_topology", "pulse_lab_calibration_entries"],
  },
  pulse_lab_topology: {
    term: "Inspect a qudit or coupling",
    shortDefinition: "Use the topology graph to focus on one device element and find its calibration.",
    deepDefinition: "The qudit labels identify physical sites. An edge identifies a coupling in the device profile. Selecting a graph element changes the inspection scope.",
    labContext: "Select a qudit or coupling in **Topology**, then open **Qubit calibrations** for that selection. Check the calibration’s physical labels before applying the values to another experiment.",
    relatedConcepts: ["pulse_lab_device", "pulse_lab_calibration_entries"],
  },
  pulse_lab_add_control_unit: {
    term: "Add and configure a control unit",
    shortDefinition: "Choose a component and set the constructor values appropriate for that unit.",
    deepDefinition: "Each unit exposes parameters for its model. A clock sets a timing reference. A converter’s sample rate sets the interval between its samples. Units and supported ports are shown by the component editor.",
    labContext: "In **Device → Control System**, open **Control unit constructor**, select a unit type and add it. Select the unit’s card and fill in the fields. Then connect the ports that the experiment will use.",
    workflowTopics: ["pulse_lab_control_clock_grid"],
    relatedConcepts: ["pulse_lab_control", "pulse_lab_wire_ports", "pulse_lab_attach_composition"],
  },
  pulse_lab_wire_ports: {
    term: "Wire compatible ports",
    shortDefinition: "Connect a unit’s output to an input that accepts that signal.",
    deepDefinition: "Port direction and signal type determine the permitted connections. A drive path can pass through several units before it reaches its qudit. Readout adds a path from the device back to acquisition.",
    labContext: "In **Signal wiring**, drag from one port to the other, or select the two ports in order. Follow the resulting connection end to end in the diagram or connection list before saving.",
    workflowTopics: ["pulse_lab_wiring_compatibility", "pulse_lab_diagnose_wiring"],
    relatedConcepts: ["pulse_lab_control", "pulse_lab_add_control_unit", "pulse_lab_readout_feedback"],
  },
  pulse_lab_readout_feedback: {
    term: "Trace a readout and feedback path",
    shortDefinition: "Follow the probe, acquisition, discrimination and response through the rack.",
    deepDefinition: "The probe excites the readout path. The return signal goes to acquisition. A discriminator can convert the readout to a classical result that drives a sequencer decision.",
    labContext: "Open a feedback wiring example in **Control System**. Follow the path from the probe source to the qudit, then the return to the digitizer and the feedback connection. Use **I/Q scatter** from a run that records samples to inspect the acquired signal.",
    workflowTopics: ["pulse_lab_shared_outputs"],
    relatedConcepts: ["pulse_lab_control", "pulse_lab_wire_ports", "pulse_lab_iq"],
  },
  pulse_lab_attach_composition: {
    term: "Save and attach a control composition",
    shortDefinition: "Apply a saved rack to an experiment that can be scheduled with its wiring.",
    deepDefinition: "Saving writes the composition to the workspace. Attaching selects it for an experiment. A composition needs an experiment that still runs the scheduler to affect its generated schedule.",
    labContext: "Review the units and connections, then choose **Save composition** and **Attach to experiment** when offered. Recompile in **Compiler** and compare the schedule or controller output. Older runs retain their recorded device configuration.",
    workflowTopics: ["pulse_lab_diagnose_wiring", "pulse_lab_control_clock_grid"],
    relatedConcepts: ["pulse_lab_control", "pulse_lab_compiler_artifacts", "pulse_lab_run_snapshot"],
  },
  pulse_lab_compile_source: {
    term: "Compile a source or draft",
    shortDefinition: "Select the authored program, then inspect its output without changing the working experiment.",
    deepDefinition: "Compilation uses the source and selected parameters, target and toolchain. A draft can have its own compiled output. A run linked to a saved experiment uses the saved source.",
    labContext: "Open an example or your program from **Files**. Check the device and point, then select **Compile**, or leave **Auto compile** on. Save your source when you want the working experiment to use that revision.",
    workflowTopics: ["pulse_lab_workspace_files", "pulse_lab_experiment_recipe", "pulse_lab_waveform_controls"],
    relatedConcepts: ["pulse_lab_compiler", "pulse_lab_python_capture", "pulse_lab_code_links"],
  },
  pulse_lab_python_capture: {
    term: "Capture a Python pulse program",
    shortDefinition: "Compile a Python example to inspect the pulse program recorded by its kernel.",
    deepDefinition: "Capture records the supported pulse instructions produced by the Python kernel for the selected device and arguments. **Captured Pulse MLIR** shows that representation before scheduling. The compiler uses that capture to produce the scheduled program.",
    labContext: "Open a Python example in **Compiler**, confirm the device in its Python settings, then compile. Compare **Captured Pulse MLIR** with **Scheduled MLIR**. Use **Open Python experiment** when you want to run the captured browser program.",
    workflowTopics: ["pulse_lab_python_bindings", "pulse_lab_python_script"],
    relatedConcepts: ["pulse_lab_compiler", "pulse_lab_compiler_artifacts", "pulse_lab_code_links"],
  },
  pulse_lab_compiler_artifacts: {
    term: "Choose a compiler output",
    shortDefinition: "Use the artifact that answers your question about lowering, timing or the controller.",
    deepDefinition: "**Captured Pulse MLIR** shows the recorded Python kernel. **Scheduled MLIR** shows lowered operations with assigned timing. **Schedule trace** lists events in order, and **Controller JSON** contains the controller export when the toolchain produces one.",
    labContext: "Use the selector in **Output** to switch views. Select an instruction in the timeline to inspect its scheduled row or trace event. Use **Save MLIR source** to work from a scheduled artifact in the editor.",
    workflowTopics: ["pulse_lab_reuse_mlir", "pulse_lab_compile_diagnostics"],
    relatedConcepts: ["pulse_lab_compiler", "pulse_lab_python_capture", "pulse_lab_code_links"],
  },
  pulse_lab_code_links: {
    term: "Follow code links and source locations",
    shortDefinition: "Find which source line produced an operation in the compiled output.",
    deepDefinition: "Source locations connect mapped operations to their authored lines. A branch can link to a different line for each arm. A recorded compile can also link to the source revision it captured.",
    labContext: "With **Code links** on, point to a mapped line in either pane or select an instruction in the timeline. Use **Source line** in Output to jump directly to the authored line. The output view hides location annotations for readability. **Copy** and **Save MLIR source** preserve the location data.",
    relatedConcepts: ["pulse_lab_compiler", "pulse_lab_compiler_artifacts", "pulse_lab_run_snapshot"],
  },
  pulse_lab_workspace_files: {
    term: "Find or import source files",
    shortDefinition: "Open an example, find a file by name, or bring in your own source.",
    deepDefinition: "Files shows source programs and examples in the working workspace. Expand **Profiles, graphs and project files** to find device profiles and other inputs.",
    labContext: "Open **Files** and enter an example title or a path in **Filter files**. To bring in a UTF-8 source file, drag it onto the Files pane and review the project-relative path before importing. **New file** starts a source in the workspace.",
    relatedConcepts: ["pulse_lab_compile_source", "pulse_lab_workspace_backups", "pulse_lab_experiment_recipe"],
  },
  pulse_lab_experiment_recipe: {
    term: "Set up an experiment from source",
    shortDefinition: "Connect a routine to the device, arguments and backend it should use.",
    deepDefinition: "A recipe selects the routine adapter and entry point, plus the device, backend and inputs. Multiple experiments can use the same source with different bindings or targets.",
    labContext: "Select your source in **Files**, then choose **Set up run**. Confirm **Routine adapter** and **Entry point**, pick the supported system or profile, and review **Backend** and **Shots per point**. Open **Bindings, sweep axes, and adapter options** for additional inputs. Save the recipe, then compile a point before running it.",
    relatedConcepts: ["pulse_lab_compile_source", "pulse_lab_profiles", "pulse_lab_run_setup"],
  },
  pulse_lab_python_bindings: {
    term: "Set Python device and fixed values",
    shortDefinition: "Choose a capture device and override named numeric arguments.",
    deepDefinition: "**Python settings** applies to the browser capture of the open Python source. **Fixed values (JSON)** binds arguments by name. Arguments with defaults can use those defaults when a value is omitted.",
    labContext: "Open **Python settings** from **Files**. Check the **Python device profile** against the qudits the kernel needs, then enter a JSON object such as `{\"amplitude\": 0.15}` using the kernel’s parameter names and finite numbers. Compile to record that configuration. **Open Python experiment** opens the result in Run.",
    relatedConcepts: ["pulse_lab_python_capture", "pulse_lab_experiment_recipe", "pulse_lab_calibration_axes"],
  },
  pulse_lab_python_script: {
    term: "Run the Python script in the browser",
    shortDefinition: "Execute the editor draft and inspect printed output or any runs it creates.",
    deepDefinition: "**Run Python script** executes the current Python draft in the browser worker. **Compile** captures the pulse kernel and produces compiler artifacts for the selected configuration.",
    labContext: "Open a Python source and select **Run Python script**. In Output, read the printed results or traceback. If the script submitted a compilation or simulation, use **Inspect Python compile** or **Inspect Python simulation** to open its recorded result. Use **Cancel Python script** to stop an active script.",
    relatedConcepts: ["pulse_lab_python_capture", "pulse_lab_python_bindings", "pulse_lab_run_snapshot"],
  },
  pulse_lab_waveform_controls: {
    term: "Tune a waveform with Pulse controls",
    shortDefinition: "Edit supported square or Gaussian waveform constants in a Pulse MLIR draft.",
    deepDefinition: "**Pulse controls** edits the literal values in the open source. The waveform picker shows the waveform kind and corresponding source line. Values computed by the program may require editing the source directly.",
    labContext: "For an eligible Pulse MLIR file, open **Pulse controls** in **Files**. Choose a waveform and adjust a supported duration, amplitude or shape value. Review the updated draft, recompile to compare timing, then save the source to keep the change.",
    relatedConcepts: ["pulse_lab_compile_source", "pulse_lab_visual_graph", "pulse_lab_compiler_artifacts"],
  },
  pulse_lab_visual_graph: {
    term: "Edit a pulse graph or its timeline",
    shortDefinition: "Build the operation sequence, then adjust literal timing where the graph allows it.",
    deepDefinition: "**Builder** defines the channel lanes and operation order. **Timeline** shows a timing view of the graph draft. A compiled schedule is a separate result with timings assigned by the compiler.",
    labContext: "Open a pulse graph in **Files**. In **Builder**, select a block to inspect its operation and channel. In **Timeline**, choose a supported block and use the timing fields or drag handles. Save the graph to keep the draft, then compile and compare the result in **Output**.",
    relatedConcepts: ["pulse_lab_compiler", "pulse_lab_waveform_controls", "pulse_lab_compiler_artifacts"],
  },
  pulse_lab_compile_diagnostics: {
    term: "Read compiler diagnostics",
    shortDefinition: "Check which source, inputs and sweep point produced a diagnostic or earlier output.",
    deepDefinition: "The compiler checks the selected source against its adapter, device and inputs. After changing a sweep point, the Output pane can show an earlier compiled point until the new point is compiled.",
    labContext: "Read the compilation error or expand **Diagnostics** when offered. Check the active source, experiment, adapter and point. If the file is a draft, review its edits before compiling again. Compare the new output status and point with the inputs you intended to compile.",
    relatedConcepts: ["pulse_lab_compile_source", "pulse_lab_experiment_recipe", "pulse_lab_code_links"],
  },
  pulse_lab_reuse_mlir: {
    term: "Save and reuse scheduled MLIR",
    shortDefinition: "Save a scheduled output as a source file for a concrete Pulse MLIR experiment.",
    deepDefinition: "**Scheduled MLIR** contains timings and bindings for a compiled point. Saving it preserves the full artifact, including the source locations the viewer hides.",
    labContext: "Select **Scheduled MLIR** in **Output**, verify the recorded point, then choose **Save MLIR source**. To run that source in its recorded form, set up a **Pulse MLIR** experiment with concrete input enabled and review the target and clock.",
    relatedConcepts: ["pulse_lab_compiler_artifacts", "pulse_lab_experiment_recipe", "pulse_lab_run_snapshot"],
  },
  pulse_lab_calibration_entries: {
    term: "Find a stored calibration",
    shortDefinition: "Choose a source file and inspect the entries for a qudit or coupling.",
    deepDefinition: "The calibration database can show published gate calibrations, MLIR called by the selected experiment and definitions that are available as templates. The source and file revision identify the configuration your view is reading.",
    labContext: "In **Calibration database**, confirm **Calibration source**. Select a qudit on the graph or in the value chart. Choose a row under **Published gates** or **MLIR called by this experiment** to see its details.",
    relatedConcepts: ["pulse_lab_calibration", "pulse_lab_topology", "pulse_lab_calibration_axes"],
  },
  pulse_lab_calibration_axes: {
    term: "Set up a calibration sweep",
    shortDefinition: "Vary a parameter over a range that can reveal the response you want to fit.",
    deepDefinition: "An axis binds a named routine input to values. One axis gives a response curve. Two axes can expose a coupled response in a heatmap. Units and spacing determine which values are sampled.",
    labContext: "In **Run calibration**, confirm the experiment and qudit. Check each axis name, units and range, then run. Select a point in **Calibration results** to inspect its binding and recorded response.",
    workflowTopics: ["pulse_lab_sweep_spacing"],
    relatedConcepts: ["pulse_lab_calibration", "pulse_lab_calibration_revision", "parameter_sweep"],
  },
  pulse_lab_calibration_revision: {
    term: "Review a fit and promote a revision",
    shortDefinition: "Inspect the measured response and fitted value before promoting a saved calibration.",
    deepDefinition: "A calibration revision ties the estimated parameter to its source run, target, backend and units. The archived run lets you compare the estimate with the measured response.",
    labContext: "Check the fitted value against the sampled range and inspect the fit before saving it. Under **Calibration revisions**, use **Source run** to review the evidence and **Promote calibration** when the proposed value is ready.",
    relatedConcepts: ["pulse_lab_calibration", "pulse_lab_calibration_axes", "pulse_lab_run_snapshot"],
  },
  pulse_lab_run_setup: {
    term: "Run the experiment from Compiler",
    shortDefinition: "Check the working experiment and backend before submitting a run.",
    deepDefinition: "Run uses the selected experiment, including its source revision, target, parameter bindings and shot settings. The browser runs supported simulations. A local workspace may also offer configured hardware.",
    labContext: "Open the program in **Compiler**, save changes you want to execute, then open **Run**. Confirm the experiment and backend. Choose **Run experiment** or review the hardware job when that option is available.",
    workflowTopics: ["pulse_lab_run_backend"],
    relatedConcepts: ["pulse_lab_run", "pulse_lab_compile_source", "pulse_lab_run_points"],
  },
  pulse_lab_run_points: {
    term: "Select a sweep point and read its plot",
    shortDefinition: "Use the result plot to inspect the outputs for one parameter binding.",
    deepDefinition: "Each sweep point has its own input values and recorded response. One-dimensional sweeps are plotted as curves and two-dimensional sweeps as heatmaps. Available metrics depend on the experiment and backend.",
    labContext: "In **Results**, select a point on the curve or heatmap, or use **Recorded point** when available. Read the parameter values before comparing the selected metric or opening the point’s outputs.",
    workflowTopics: ["pulse_lab_compare_sweeps"],
    relatedConcepts: ["pulse_lab_run", "pulse_lab_recorded_outputs", "pulse_lab_calibration_axes"],
  },
  pulse_lab_run_snapshot: {
    term: "Reopen the exact inputs to a run",
    keywords: "recorded inputs captured source colleague result replay provenance",
    shortDefinition: "Inspect recorded source and device settings for a historical result.",
    deepDefinition: "Recorded inputs are a snapshot of the run’s configuration. This lets you check which source and device revisions were used after the working project has changed.",
    labContext: "Select a **Recorded run**. Use **Open captured source** or **View recorded device** when available. Compare these snapshots with the working versions to account for changed settings.",
    relatedConcepts: ["pulse_lab_run", "pulse_lab_profiles", "pulse_lab_code_links"],
  },
  pulse_lab_recorded_outputs: {
    term: "Find readout, waveforms and other recorded outputs",
    shortDefinition: "Open the view that corresponds to the data your experiment recorded.",
    deepDefinition: "**Readout** shows acquired results. **I/Q scatter** plots recorded complex samples. **Density matrix** shows a simulator state when recorded. **Waveform envelopes** shows the signal exported for a controller.",
    labContext: "Select a run and point under **Recorded outputs**, then choose a view from its navigation. If a view is unavailable, check the routine’s acquisition settings, export options and backend. Use **Downloads** for the files that were recorded.",
    workflowTopics: ["pulse_lab_readout_counts", "pulse_lab_download_results"],
    relatedConcepts: ["pulse_lab_run", "pulse_lab_run_points", "pulse_lab_iq"],
  },
  pulse_lab_simulation_scope: {
    term: "Choose qudits for CPU simulation",
    shortDefinition: "Keep the full device map visible while simulating the qudits involved in the experiment.",
    deepDefinition: "A device profile lists physical qudits and couplings. The simulator evolves the physical IDs selected for the experiment using the chosen level count for each. A logical index, when listed, is a position in the profile’s layout. Use the **Qudit ID** column when a field asks for a physical ID.",
    labContext: "1. In **Device → Quantum**, compare **Physical qudits** with **Simulated qudits** when both are shown. Confirm the drive or readout qudit in **Device topology**.\n2. In **CPU simulation scope**, when available, enter the physical ID and level count. Use **Include qudit** for other qudits whose dynamics the experiment needs.\n3. Choose **Save device setup**, then open **Run** and rerun the experiment. A local Rabi sweep can use one active qudit on a larger device model.",
    commonPitfalls: "Include both qudits when measuring a coupling between them. Expanding the scope increases the joint state space. Keep the scope aligned with the interactions you intend to measure.",
    relatedConcepts: ["pulse_lab_profiles", "pulse_lab_topology", "pulse_lab_run_setup"],
  },
  pulse_lab_wiring_compatibility: {
    term: "Find a compatible signal port",
    shortDefinition: "Use the highlighted ports to find which connections the current rack permits.",
    deepDefinition: "An **Output** can send a signal to a qudit’s **Drive** or **Probe** port. The qudit’s **Return** goes to an **Input**. The input or a discriminator can send **Feedback out** to a sequencer or output. **Provides component** and **Uses component** assign a part such as a DAC to a compatible field on another unit.",
    labContext: "1. In **Signal wiring**, select a port. Pick a highlighted destination or press **Escape** to cancel. On touch, tap the two ports.\n2. To assign a supporting part, choose **Show component references** and connect its reference ports. Look in **Parts** to confirm the corresponding field on the receiving unit.\n3. Select the new wire to inspect its route. **Signal paths as text** shows the endpoints and the ordered stages.",
    commonPitfalls: "If no port is highlighted, check the signal type and whether the qudit’s line already has an endpoint. For a readout pair, check that its probe output and return input use the same sequencer.",
    relatedConcepts: ["pulse_lab_wire_ports", "pulse_lab_diagnose_wiring", "pulse_lab_readout_feedback"],
  },
  pulse_lab_control_clock_grid: {
    term: "Set clock rates and the sample grid",
    shortDefinition: "Check the time step a converter can use and the rate at which its sequencer issues instructions.",
    deepDefinition: "A **Reference** supplies the shared clock source. A **Sequencer** uses its own clock and issue cycles to define instruction timing. Each **DAC** has a sample rate and a sample grid that groups samples into scheduling steps. A 2 GS/s DAC with a grid of two samples has a 1 ns grid step.",
    labContext: "1. Select the **Sequencer** and **DAC** in **Parts**. Enter the clock rate, sample rate and sample grid supported by the controller.\n2. Choose **Derive control system**. Compare **Reference clock**, **Sample rate / grid** and **Timing derivation** with the intended rack.\n3. Save and attach the composition. Compile the experiment and check the scheduled positions and durations of drives that use those converters.",
    commonPitfalls: "Check each controller’s rate in a mixed-rate rack. An expanded sampled export requires a whole-number ratio of DAC rate to the selected controller’s clock.",
    relatedConcepts: ["pulse_lab_add_control_unit", "pulse_lab_diagnose_wiring", "pulse_lab_attach_composition", "pulse_shaping"],
  },
  pulse_lab_shared_outputs: {
    term: "Route several tones on one output",
    shortDefinition: "See which qudits share an output and how many tones it can carry at once.",
    deepDefinition: "Several qudit drives can use the same **Output** and its tone bank and waveform memory. Shared readout can use one output for the probes and one input for the returns. The **Tone count** sets the number of simultaneous tones and the memory has a separate sample capacity.",
    labContext: "1. In **Device → Control System**, choose **Load shared readout example**. Follow the probe routes from the common output and return routes into the common input.\n2. Choose **Derive control system**. In **Shared readout outputs**, compare qudit IDs, simultaneous-tone capacity and each return delay. Open the output in **Parts** to check its tone bank and waveform memory.\n3. Attach the composition to a schedulable experiment and compile. Inspect overlapping drives or acquisitions in the schedule.",
    commonPitfalls: "The number of qudits assigned to an output can exceed the number of tones available at one instant. If a compile reports a conflict, check frequency separation, concurrent tone count and waveform memory.",
    relatedConcepts: ["pulse_lab_readout_feedback", "pulse_lab_compiler_artifacts", "pulse_lab_diagnose_wiring"],
  },
  pulse_lab_diagnose_wiring: {
    term: "Diagnose an incomplete signal path",
    shortDefinition: "Trace the path from each qudit to its controller before attaching the rack.",
    deepDefinition: "The diagram lets you place parts and draw links while building a draft. Deriving the control system checks the assembled paths and calculates timing. Compilation checks how the selected experiment uses the resulting resources.",
    labContext: "1. Open **Signal paths as text** and look for **Choose input**, **Choose output** or **Choose qudit**. Reconnect the missing endpoint in the diagram or in **Analog lines**.\n2. In **Parts**, check endpoint component fields, including their sequencers, converters and tone banks. For feedback, inspect **Feedback wires** and confirm that each measured delay refers to the intended wire or qudit.\n3. Choose **Derive control system** and use the diagnostic to identify the part or line to edit. When derivation succeeds, review **Timing derivation**, then save, attach and compile the experiment.",
    relatedConcepts: ["pulse_lab_wiring_compatibility", "pulse_lab_control_clock_grid", "pulse_lab_shared_outputs", "pulse_lab_attach_composition"],
  },
  pulse_lab_hardware_adapter: {
    term: "Connect an existing hardware adapter",
    shortDefinition: "Register the command that hands a reviewed Pulse Lab run to your existing control integration.",
    deepDefinition: "The local Lab passes an approved run request to the adapter and records its returned point results. The adapter owns instrument access, transport and cleanup. **Check adapter setup** checks the command and its workspace script when applicable. Verify instrument readiness with your site’s control integration.",
    labContext: "1. In the local Lab’s **Device → Control System → Hardware adapters**, choose **Add adapter**. Enter the executable and one argument per field, or select a workspace Python script. Enter its allowed targets and run limits.\n2. Add any files the adapter reads. If it uses host environment variables, enter their names and set the values on the Lab host. Save the adapter and choose **Check adapter setup**.\n3. Choose **Use for this experiment** for an allowed target. Open execution review and inspect the target, point count, shot budget and adapter request preview before confirming the run.",
    commonPitfalls: "For a new Python wrapper, use **Create Python adapter script** and wire its `acquire_point()` to your integration before attempting hardware execution.",
    relatedConcepts: ["pulse_lab_control", "pulse_lab_run_setup", "pulse_lab_run_snapshot"],
  },
  pulse_lab_sweep_spacing: {
    term: "Choose sweep spacing and fixed inputs",
    shortDefinition: "Decide which inputs vary from point to point and which stay constant.",
    deepDefinition: "A sweep axis varies one named routine input. Fixed parameters supply values that stay constant throughout the run. Each combination of axis values adds a point, so adding points on any axis increases the total work.",
    labContext: "Use **Edit axes** in **Calibration setup** and match each axis name and unit to the routine. Select **Linear** for equal increments, **Logarithmic** for equal ratios between positive values, or **Explicit** for a JSON list such as `[0.05, 0.1, 0.2]`. Set values that should stay constant in **Compiler → Edit experiment → Fixed parameters**. Review **Total points** and save the recipe before running.",
    relatedConcepts: ["pulse_lab_calibration_axes", "pulse_lab_heatmap_slices", "pulse_lab_fit_method"],
  },
  pulse_lab_heatmap_slices: {
    term: "Read a heatmap slice",
    shortDefinition: "Know which parameters the heatmap shows and which are held at selected values.",
    deepDefinition: "The axes give the two plotted coordinates and the color represents the current metric. In a sweep with three or more axes, the **Fixed slice** selects one value for every axis that is off the plot.",
    labContext: "Choose **Metric**, then set **X axis** and **Y axis** if the sweep has more than two parameters. Review the **Fixed slice** controls before comparing colors. Select a cell to check its parameters and recorded metrics. A cell with no metric value has no result to compare.",
    relatedConcepts: ["pulse_lab_calibration_axes", "pulse_lab_run_points", "pulse_lab_compare_sweeps"],
  },
  pulse_lab_rabi_lesson: {
    term: "Read a Rabi chevron in class",
    keywords: "academic lesson classroom teaching first experiment rabi chevron exercise worksheet beginner",
    shortDefinition: "In about 10 minutes, predict and measure how drive strength and frequency affect one simulated qubit.",
    deepDefinition: "Before starting, open the **Transmons** starter in a browser and review the ground and excited states of a qubit. The exercise uses the starter simulator with its saved settings.\n\nYou’ll explain what amplitude and detuning change, compare two points in a sweep, and interpret their populations as probabilities.",
    labContext: "1. In **Compiler**, select **Surface-17 Rabi chevron · D1** and choose **Open in Run**. Drive amplitude is the strength of the pulse. Detuning is the difference between the drive frequency and D1’s transition frequency. Zero detuning means the drive is on resonance.\n2. Compare amplitude **0.20** at **0 MHz** detuning with the same amplitude at **+20 MHz**. Predict which will excite D1 more. Choose **Run experiment** once, then select the two cells at amplitude **0.20** in **Results**. Record the detuning and population for each.\n3. With the starter settings, the simulated excited-state population is about **0.87** on resonance and **0.38** at +20 MHz. Compare with a cell at amplitude **0**. Follow the cells at zero detuning to see how the probability changes across the amplitude range.",
    academicResources: [academic.amplitudeRabi, academic.calibrationPath, academic.calibrationGuide],
    relatedConcepts: ["pulse_lab_rabi_experiment", "pulse_lab_heatmap_slices", "pulse_lab_run_snapshot"],
  },
  pulse_lab_rabi_experiment: {
    term: "Run a Rabi experiment",
    shortDefinition: "Sweep a qubit drive to find the pulse amplitude or duration that transfers population to the excited state.",
    deepDefinition: "A resonant drive rotates the qubit state. Starting from the ground state, a π pulse gives half a rotation of the full Rabi cycle and ideally transfers all population to the excited state. For an amplitude Rabi experiment, keep the frequency and duration fixed while changing the drive amplitude.",
    labContext: "In **Transmons**, open **Rabi sweep** from **Files → Examples**. Check the selected qudit and amplitude axis, then run the sweep and look for the first population maximum. In **Calibration Analysis**, use **Fit Rabi** with the amplitude axis when available. Inspect the fitted curve and the recorded points before using the estimate.",
    academicResources: [academic.amplitudeRabi, academic.calibrationPath],
    relatedConcepts: ["pulse_lab_rabi_lesson", "pulse_lab_fit_method", "rabi_oscillation", "pi_pulse"],
  },
  pulse_lab_fit_method: {
    term: "Choose a peak or Rabi fit",
    shortDefinition: "Use the recorded maximum or estimate a π amplitude from a drive sweep.",
    deepDefinition: "**Find peak** returns the coordinate of the largest recorded metric in the active slice. **Fit Rabi** uses a drive amplitude axis and estimates the π amplitude from the oscillatory response.",
    labContext: "In **Calibration Analysis**, confirm the metric, **Fit axis**, and **Fixed slice**. Run the method that matches your measurement. For a Rabi fit, compare the fitted curve with the observed points and check its RMSE before using **Propose calibration**. Use **Inspect recorded peak** to examine the closest recorded evidence.",
    academicResources: [academic.amplitudeRabi],
    relatedConcepts: ["pulse_lab_rabi_experiment", "pulse_lab_sweep_spacing", "pulse_lab_calibration_revision", "rabi_oscillation"],
  },
  pulse_lab_run_backend: {
    term: "Choose and review an execution backend",
    shortDefinition: "Check where a job will run and which target and shot settings it will use.",
    deepDefinition: "The backend is saved with the experiment. The simulator uses the configured device model. A hardware backend requires an adapter configured in the local Lab.",
    labContext: "Use **Open in Compiler** and set **Backend** in **Edit experiment**. Save the experiment, then check **Backend**, **Total points**, and **Shots per point** in Run. For hardware, open **Review hardware run** and check the target, total shots, and **Adapter request preview** where available before confirming.",
    relatedConcepts: ["pulse_lab_run_setup", "pulse_lab_profiles", "pulse_lab_run_snapshot"],
  },
  pulse_lab_compare_sweeps: {
    term: "Compare two recorded sweeps",
    shortDefinition: "Subtract a reference run at matching sweep coordinates.",
    deepDefinition: "The comparison pairs recorded points with the same sweep parameter names and values. Where both points have the selected numeric metric, Δ is the selected run’s value minus the reference run’s value.",
    labContext: "Open **Results**, choose **Metric**, and pick a completed reference under **Compare run**. Check the matching point count and the fixed slice. If points are missing, compare the recorded parameter values and confirm both runs recorded the same metric.",
    relatedConcepts: ["pulse_lab_run_points", "pulse_lab_heatmap_slices", "pulse_lab_run_snapshot"],
  },
  pulse_lab_readout_counts: {
    term: "Read acquisition windows and shot counts",
    shortDefinition: "Distinguish the timing, modeled outcomes, and retained measurement samples.",
    deepDefinition: "**Acquisition windows** show scheduled timing. **Branch outcomes** can report probabilities. **Shot counts** group the retained shots by their ordered sequence of readout levels. The share is calculated from the retained samples.",
    labContext: "Choose a run and point, then open **Readout**. Check the qudit and timing for the acquisition of interest. Use **Show shot counts** when the run retained shots, and **Download shot records** to inspect individual samples.",
    relatedConcepts: ["pulse_lab_recorded_outputs", "pulse_lab_iq", "pulse_lab_download_results"],
    academicResources: [academic.sampling],
  },
  pulse_lab_download_results: {
    term: "Download point and run artifacts",
    shortDefinition: "Take the recorded data at the right scope for offline inspection.",
    deepDefinition: "A point artifact belongs to the selected sweep point. A download marked **whole run** belongs to the run itself. Several result views also have their own downloads, including I/Q samples and shot records.",
    labContext: "Select **Recorded run** and the point you need. Open **Output downloads** and check the artifact scope. Use **Download browser experiment** or **Download browser point** when offered to transfer a replayable setup from the local Lab.",
    relatedConcepts: ["pulse_lab_recorded_outputs", "pulse_lab_run_snapshot", "pulse_lab_readout_counts"],
  },
  t1: {
    term: "T1",
    shortDefinition: "Energy relaxation time",
    deepDefinition:
      "T1 (energy relaxation time) measures how long a qubit maintains its excited state before decaying to ground state via spontaneous emission. It sets the fundamental timescale for quantum computation — all gate operations must complete within a fraction of T1. Typical values: 50–200 μs for transmons, 0.1–100 s for trapped ions.",
    relatedConcepts: ["t2", "decoherence", "fidelity"],
    academicResources: [academic.energyRelaxation],
    labContext:
      `To measure $T_1$ in the lab, **prepare the qubit in the excited state $|1\\rangle$** using a calibrated $\\pi$-pulse, then introduce a variable wait time before readout. You will observe an exponential decay of the excited-state population.

* **Plot $P(|1\\rangle)$** against the delay and fit it to a decaying exponential.
* If $T_1$ suddenly drops, check for TLS defects by detuning the qubit slightly (e.g., $\\pm 50$ MHz).
* Verify that the dilution refrigerator temperature is stable, as a noisy, fluctuating $T_1$ is a classic hallmark of TLS interactions.`,
    keyEquations: [
      "P(|1\\rangle, t) = e^{-t/T_1}",
      "\\Gamma_1 = 1/T_1",
      "T_2 \\leq 2 T_1",
    ],
    typicalValues:
      `These values depend heavily on the hardware modality. For superconducting transmons, $T_1$ typically ranges between 50 and 500 $\\mu$s. In contrast, trapped ion systems exhibit far longer relaxation times, often spanning from 0.1 to 100 seconds due to their excellent isolation. Silicon spin qubits typically show 1 to 30 seconds, while NV centers achieve 1 to 10 ms even at room temperature.`,
    commonPitfalls:
      `**Common pitfalls** include temporal fluctuations—$T_1$ can vary by a factor of 2 to 5 over several hours due to coupling with strongly interacting **two-level-system (TLS) defects**. Furthermore, readout-induced transitions can masquerade as a short $T_1$, so it is crucial to measure with readout power well below the Quantum Non-Demolition (QND) limit. Finally, insufficient thermalization after cycling a dilution refrigerator can artificially suppress $T_1$ for days.`,
    references: [
      { label: "Krantz et al., Applied Physics Reviews (2019)", url: "https://doi.org/10.1063/1.5089550" },
      { label: "Müller et al., Rep. Prog. Phys. (2019)", url: "https://doi.org/10.1088/1361-6633/ab3a7e" },
      { label: "Wang et al., npj Quantum Information (2022)", url: "https://doi.org/10.1038/s41534-022-00527-1" },
    ],
  },
  t2: {
    term: "T2",
    shortDefinition: "Dephasing time",
    deepDefinition:
      "T2 (dephasing time) measures how long a qubit maintains phase coherence between |0⟩ and |1⟩. T2 ≤ 2·T1 by definition. Ramsey experiments measure T2*, while echo experiments measure T2 (echo). Dephasing is caused by fluctuating fields, charge noise, or flux noise.",
    relatedConcepts: ["t1", "ramsey", "decoherence"],
    labContext:
      `**Measuring $T_2^*$** is done via a Ramsey experiment: apply a $\\pi/2$ pulse, wait a delay $\\tau$, apply another $\\pi/2$ pulse, and sweep $\\tau$. The resulting decay envelope directly yields $T_2^*$.

* To measure $T_2^{(\\text{echo})}$, insert a refocusing $\\pi$-pulse at the midpoint (a Hahn echo).
* If $T_2^*$ is vastly shorter than $2 T_1$, investigate significant low-frequency noise sources by checking flux line filtering and magnetic shielding.
* A clean Ramsey fringe should oscillate; a Gaussian rather than exponential envelope strongly indicates $1/f$ noise.`,
    keyEquations: [
      "P(|1\\rangle, \\tau) = \\frac{1}{2}[1 + \\cos(\\delta\\omega \\tau) e^{-(\\tau/T_2^*)^n}]",
      "1/T_2 = 1/(2T_1) + 1/T_\\phi",
      "T_2 \\leq 2 T_1",
    ],
    typicalValues:
      `For fixed-frequency transmons, both $T_2^*$ and $T_2$ are typically bounded between 50 and 200 $\\mu$s. Tunable transmons suffer more from flux noise, bringing $T_2^*$ down to 5–50 $\\mu$s, though $T_2^{(\\text{echo})}$ can recover to 50–200 $\\mu$s. Trapped ions are highly coherent with $T_2$ extending from 0.1 to 10 seconds. Spin qubits in $^{28}$Si range broadly from 10 $\\mu$s to 10 ms.`,
    commonPitfalls:
      `A frequent error is **confusing $T_2^*$ with $T_2^{(\\text{echo})}$**—always specify the experimental protocol used. Low-frequency flux noise typically manifests as a Gaussian decay in $T_2^*$ but is effectively refocused by a spin echo, yielding echo times up to $10\\times$ longer. Additionally, beware of **photon shot noise**: residual photon population in the readout resonator severely causes dephasing. Ensure all tones are off and the resonator rings down before starting a Ramsey sequence.`,
    references: [
      { label: "Krantz et al., Applied Physics Reviews (2019)", url: "https://doi.org/10.1063/1.5089550" },
      { label: "Ithier et al., Phys. Rev. B (2005)", url: "https://doi.org/10.1103/PhysRevB.72.134519" },
    ],
  },
  rabi_frequency: {
    term: "Rabi Frequency",
    shortDefinition: "Qubit drive strength",
    deepDefinition:
      "The Rabi frequency Ω characterizes the rate at which a qubit oscillates between |0⟩ and |1⟩ under a resonant drive. A π-pulse (duration = π/Ω) performs a complete bit flip. Calibrating the Rabi frequency is the first step in single-qubit gate calibration.",
    relatedConcepts: ["pi_pulse", "amplitude", "rabi_oscillation"],
    labContext:
      `To calibrate the Rabi frequency:

1. **Drive the qubit at resonance** and sweep either the pulse amplitude (power Rabi) or the pulse duration (time Rabi).
2. **Measure $P(|1\\rangle)$**—you should observe clean, sinusoidal oscillations where the first maximum precisely identifies the $\\pi$-pulse.
3. **Troubleshoot rapid decay**: If the oscillations damp out quickly, verify you are strictly on resonance. Even a 1 MHz detuning will induce a visible tilt.
4. For a power Rabi, confirm a strict linear relationship between the DAC amplitude and the extracted Rabi frequency to guarantee the drive chain remains in its linear regime.`,
    keyEquations: [
      "\\Omega_R = \\sqrt{\\Omega^2 + \\delta^2}",
      "P(|1\\rangle, t) = (\\Omega/\\Omega_R)^2 \\sin^2(\\Omega_R t/2)",
      "t_\\pi = \\pi/\\Omega",
    ],
    typicalValues:
      `In superconducting transmons, Rabi frequencies typically range from **10 to 200 MHz**, translating to $\\pi$-pulses completed in a brisk 10–50 ns. Trapped ions are slower, with Rabi frequencies of 10–500 kHz, yielding $\\pi$-pulses in 1–50 $\\mu$s. Spin qubits lie in the middle, generally operating between 1 and 50 MHz.`,
    commonPitfalls:
      `A common mistake is **driving the qubit too hard**, which induces leakage into the non-computational $|2\\rangle$ state. If the Rabi oscillation appears distorted or exhibits a beat frequency, immediately reduce the drive amplitude or introduce **DRAG** corrections. Furthermore, non-linearities in the microwave mixer or amplifier chain can cause the Rabi frequency to saturate at high DAC amplitudes. Always manually verify the $\\pi$-pulse amplitude by directly measuring $P(|1\\rangle)$ at the empirical peak rather than blindly trusting the fit.`,
    references: [
      { label: "Krantz et al., Applied Physics Reviews (2019)", url: "https://doi.org/10.1063/1.5089550" },
      { label: "Koch et al., Phys. Rev. A (2007)", url: "https://doi.org/10.1103/PhysRevA.76.042319" },
    ],
  },
  anharmonicity: {
    term: "Anharmonicity",
    shortDefinition: "Energy level spacing asymmetry",
    deepDefinition:
      "Anharmonicity α is the difference between the 0→1 and 1→2 transition frequencies: α = ω₁₂ − ω₀₁. For transmons, α ≈ −200 to −300 MHz. Sufficient anharmonicity is needed to avoid leakage to non-computational states during fast gates.",
    relatedConcepts: ["transmon", "leakage", "drag"],
    labContext:
      `To measure anharmonicity in the lab:

* **Locate $\\omega_{01}$** using standard single-tone spectroscopy.
* **Execute a two-tone experiment**: Prepare the qubit in the $|1\\rangle$ state using a $\\pi$-pulse, then sweep a second microwave tone to pinpoint the $|1\\rangle \\rightarrow |2\\rangle$ transition at $\\omega_{12}$.
* The anharmonicity is then simply $\\alpha = \\omega_{12} - \\omega_{01}$ (which is negative for a transmon).
* Alternatively, $\\alpha$ can be extracted by analyzing the distortion in high-power Rabi oscillations. Beware: if $|\\alpha|$ is below 150 MHz, fast gate operations will inevitably suffer from severe leakage.`,
    keyEquations: [
      "\\alpha = \\omega_{12} - \\omega_{01} \\approx -E_C/\\hbar",
      "E_C = e^2/(2C_\\Sigma)",
      "\\omega_{01} \\approx \\sqrt{8 E_J E_C}/\\hbar - E_C/\\hbar",
    ],
    typicalValues:
      `For standard transmons, the anharmonicity is characteristically negative, ranging from **$-200$ to $-300$ MHz**. Xmon geometries share a similar negative profile ($-200$ to $-250$ MHz). In contrast, Fluxonium qubits exhibit a positive anharmonicity, typically spanning **$+100$ to $+500$ MHz**.`,
    commonPitfalls:
      `A major trap is **underestimating state leakage**. Researchers often assume anharmonicity is 'large enough,' but for rapid 20 ns gates, one strictly needs $|\\alpha| > 200$ MHz to suppress leakage below 0.1%. Additionally, temperature-dependent frequency shifts triggered by quasiparticle poisoning can falsely mimic drifts in anharmonicity. When running two-tone spectroscopy, if the signal is weak, ensure your initial $|1\\rangle$ state preparation fidelity is near perfect; a flawed $\\pi$-pulse will severely dilute the transition signal.`,
    references: [
      { label: "Koch et al., Phys. Rev. A (2007)", url: "https://doi.org/10.1103/PhysRevA.76.042319" },
      { label: "Krantz et al., Applied Physics Reviews (2019)", url: "https://doi.org/10.1063/1.5089550" },
    ],
  },
  drag: {
    term: "DRAG",
    shortDefinition: "Derivative Removal by Adiabatic Gate",
    deepDefinition:
      "DRAG is a pulse-shaping technique that adds a derivative component to the quadrature (Q) channel to suppress leakage to the |2⟩ state during single-qubit gates. The DRAG parameter β controls the strength of the correction. Optimal β is found via calibration sweeps.",
    relatedConcepts: ["anharmonicity", "leakage", "pulse_shaping"],
    academicResources: [academic.drag],
    labContext:
      `To implement DRAG in practice:

1. **Calibrate a basic Gaussian $\\pi$-pulse** first.
2. **Sweep the DRAG coefficient $\\beta$** from $-2$ to $+2$ while measuring the $|1\\rangle$ population after applying leakage-sensitive pulse pairs (such as an $X$ gate followed immediately by another $X$ gate).
3. **Use the AllXY sequence** as a rapid diagnostic tool; uncalibrated DRAG errors will manifest as distinct, recognizable deviations from the ideal AllXY staircase pattern.
4. If the optimal $\\beta$ appears to drift over time, immediately check for drifts in the fundamental qubit frequency or the $|1\\rangle \\rightarrow |2\\rangle$ transition.`,
    keyEquations: [
      "Q(t) = -\\beta \\frac{dI(t)}{dt} (\\alpha_q \\Delta t)^{-1}",
      "\\beta_{opt} \\approx -\\lambda_1/(\\alpha \\sigma^2)",
      "I(t) = A e^{-t^2/(2\\sigma^2)}",
    ],
    typicalValues:
      `The optimal DRAG coefficient $\\beta$ is a dimensionless parameter that typically falls between **0.2 and 2.0**, heavily dependent on the chosen mathematical convention. Applying DRAG dramatically improves gate fidelity; for instance, a 20 ns Gaussian gate might see its leakage plummet from an unacceptable $\\sim 0.5\\%$ down to **$<0.05\\%$**.`,
    commonPitfalls:
      `Be incredibly cautious with the **sign and normalization convention for $\\beta$**, as it varies between different quantum control frameworks. Furthermore, over-optimizing $\\beta$ at a specific detuning is fragile; if the qubit frequency drifts, the DRAG tuning becomes invalid. Remember that DRAG only suppresses **first-order leakage**. If you are pushing gates faster than 15 ns, higher-order derivative corrections or fully numerical optimal control algorithms will be necessary.`,
    references: [
      { label: "Motzoi et al., Phys. Rev. Lett. (2009)", url: "https://doi.org/10.1103/PhysRevLett.103.110501" },
      { label: "Gambetta et al., Phys. Rev. A (2011)", url: "https://doi.org/10.1103/PhysRevA.83.012308" },
    ],
  },
  dispersive_readout: {
    term: "Dispersive Readout",
    shortDefinition: "Qubit state measurement via resonator",
    deepDefinition:
      "In dispersive readout, a qubit is coupled to a resonator whose frequency shifts by ±χ depending on the qubit state. Probing the resonator at its bare frequency produces distinct I/Q signals for |0⟩ and |1⟩, enabling state discrimination without directly measuring the qubit.",
    relatedConcepts: ["iq_plane", "fidelity", "resonator"],
    academicResources: [academic.spectroscopy, academic.calibrationGuide],
    labContext:
      `To configure dispersive readout:

* **Perform resonator spectroscopy** to locate the bare resonator frequency.
* **Measure the dispersive shift $2\\chi$** by repeating the spectroscopy with the qubit prepared sequentially in $|0\\rangle$ and $|1\\rangle$. This will yield two distinct transmission dips.
* **Select a readout frequency** positioned strategically between these two dips to maximize phase contrast.
* **Optimize readout power** by maximizing I/Q blob separation. Sweep the power and verify that assignment fidelity plateaus; if fidelity drops at higher powers, you are likely driving unwanted qubit transitions.`,
    keyEquations: [
      "\\chi = g^2/\\Delta",
      "\\omega_r^{|0\\rangle} = \\omega_r - \\chi, \\quad \\omega_r^{|1\\rangle} = \\omega_r + \\chi",
      "\\bar{n}_{crit} \\approx \\Delta^2/(4g^2)",
    ],
    typicalValues:
      `Typical dispersive shifts ($2\\chi$) range from **0.5 to 10 MHz**. Readout resonators generally operate in the **6 to 8 GHz** microwave band, requiring an integration time of roughly **300 to 2000 ns**. When fully optimized, standard assignment fidelities achieve between **95% and 99.5%**.`,
    commonPitfalls:
      `A critical failure mode is **driving the readout above the critical photon number $\\bar{n}_{crit}$**, which forces the dispersive approximation to violently break down and causes state mixing mid-measurement. Additionally, strong coupling can induce **Purcell decay**, where the qubit loses energy through the resonator, artificially lowering $T_1$; this often necessitates a dedicated Purcell filter if the resonator bandwidth $\\kappa$ is large. Finally, a weak dispersive shift ($\\chi < \\kappa/2$) will cause the $|0\\rangle$ and $|1\\rangle$ responses to overlap, fundamentally capping your maximum readout fidelity.`,
    references: [
      { label: "Blais et al., Phys. Rev. A (2004)", url: "https://doi.org/10.1103/PhysRevA.69.062320" },
      { label: "Walter et al., PRApplied 7, 054020 (2017)", url: "https://doi.org/10.1103/PhysRevApplied.7.054020" },
      { label: "Krantz et al., Applied Physics Reviews (2019)", url: "https://doi.org/10.1063/1.5089550" },
    ],
  },
  fidelity: {
    term: "Fidelity",
    shortDefinition: "Gate or measurement accuracy",
    deepDefinition:
      "Fidelity quantifies how close an operation is to ideal. Gate fidelity F = 1 − ε, where ε is the error rate. Measured via randomized benchmarking (single-qubit) or interleaved RB (two-qubit). State-of-the-art: >99.9% for single-qubit, >99.5% for two-qubit gates.",
    relatedConcepts: ["randomized_benchmarking", "error_rate"],
    labContext:
      `To rigorously measure fidelity in the lab:

1. **Run single-qubit RB** using sequence lengths spanning from 1 to roughly 1000 Cliffords. Aim for 50–100 distinct random sequences at each length.
2. **Fit the exponential decay** of the ground-state survival probability to extract the average error per Clifford.
3. **For two-qubit gates**, employ interleaved RB by strategically inserting the target gate between completely random Cliffords.
4. If the resulting decay curve is non-exponential or excessively noisy, either increase your shot count or actively check for leakage to $|2\\rangle$, which manifests as a rapid, separate decay component.`,
    keyEquations: [
      "F = 1 - \\varepsilon_{avg}",
      "P(m) = A p^m + B",
      "\\varepsilon_{avg} = (1 - p) \\frac{d - 1}{d}",
      "F_{interleaved} = 1 - (1 - p_{int}/p_{ref}) \\frac{d - 1}{d}",
    ],
    typicalValues:
      `State-of-the-art single-qubit gate fidelities reliably reach **99.9% to 99.99%**. Two-qubit gates are more challenging, generally achieving **99.0% to 99.8%** in transmons and **>99.5%** in trapped ions. Measurement fidelity typically lags slightly behind, clustering in the **95% to 99.5%** range.`,
    commonPitfalls:
      `It is crucial to remember that **Randomized Benchmarking (RB) only reports an average error rate**, often masking severe coherent errors that will devastate specific algorithmic circuits. While State Preparation and Measurement (SPAM) errors do not skew the RB decay rate, they do alter the fit offsets ($A$ and $B$).

If you observe a distinct bump or kink in your RB decay curve, you are likely suffering from **state leakage or non-Markovian noise**. Furthermore, interleaved RB can dangerously underestimate gate errors if the target gate introduces different noise correlations than the surrounding reference Cliffords.`,
    references: [
      { label: "Magesan et al., Phys. Rev. Lett. (2012)", url: "https://doi.org/10.1103/PhysRevLett.109.080505" },
      { label: "Knill et al., Phys. Rev. A (2008)", url: "https://doi.org/10.1103/PhysRevA.77.012307" },
    ],
  },
  iq_plane: {
    term: "I/Q Plane",
    shortDefinition: "Measurement signal space",
    deepDefinition:
      "The I/Q plane represents the two quadratures (in-phase and quadrature) of a microwave measurement signal. Qubit states |0⟩ and |1⟩ map to distinct clusters in this plane. The separation between clusters determines measurement fidelity.",
    relatedConcepts: ["dispersive_readout", "fidelity"],
    labContext:
      `To calibrate and analyze the I/Q plane:

* **Gather Data**: Collect thousands of single-shot I/Q points by preparing the qubit strictly in $|0\rangle$, followed by preparing it in $|1\rangle$ using a calibrated $\pi$-pulse.
* **Plot and Fit**: Plot the raw demodulated signals as a 2D scatter plot. Fit each state's distinct blob to a 2D Gaussian distribution.
* **Discriminate**: Calculate and draw the optimal linear discriminator boundary (or utilize an SVM/neural network for multi-state readout).
* **Optimize**: The geometrical separation-to-width ratio (SNR) directly dictates your fidelity. If the Gaussian tails overlap excessively, carefully increase the readout power or lengthen the integration time, but monitor closely for QND limit violations.`,
    keyEquations: [
      "\\text{SNR} = \\frac{|\\mu_1 - \\mu_0|}{\\sqrt{\\sigma_0^2 + \\sigma_1^2}}",
      "F_{assign} = 1 - P(0|1)/2 - P(1|0)/2",
      "I + iQ = \\int_0^T s(t) e^{-i\\omega_r t} dt",
    ],
    typicalValues:
      `At optimal calibration, the I/Q plane exhibits a clean cluster separation of **2 to 10 standard deviations ($\sigma$)**. This spatial separation drives single-shot assignment fidelities of **95% to 99.5%**. The readout integration time typically spans 300 to 2000 ns, while the dispersive phase shift yields an effective rotation angle in the IQ plane of 30 to 180 degrees between the $|0\rangle$ and $|1\rangle$ states.`,
    commonPitfalls:
      `A highly disruptive pitfall is the appearance of a **third cluster** in the I/Q plane caused by $|2\rangle$ state leakage or anomalous thermal population. If unaccounted for, this cluster will heavily bias your linear discriminator; always inspect your scatter plots and exclude severe outliers. Because optimal readout frequency and power drift directly with the bare qubit frequency, you must immediately re-optimize readout after any frequency tune-up. Finally, remember that raw assignment fidelity artificially convolutes pure measurement errors with mid-readout $T_1$ decay events.`,
    references: [
      { label: "Walter et al., PRApplied 7, 054020 (2017)", url: "https://doi.org/10.1103/PhysRevApplied.7.054020" },
      { label: "Magesan et al., Phys. Rev. Lett. (2015)", url: "https://doi.org/10.1103/PhysRevLett.114.200501" },
    ],
  },
  pi_pulse: {
    term: "π-Pulse",
    shortDefinition: "Single-qubit bit flip",
    deepDefinition:
      "A π-pulse rotates the qubit state by 180° on the Bloch sphere, implementing a bit flip (|0⟩ → |1⟩). Its duration and amplitude are determined by the Rabi frequency: t_\\pi = \\pi/\\Omega. Precise calibration of the π-pulse is essential for all quantum gate operations.",
    relatedConcepts: ["rabi_frequency", "bloch_sphere"],
    labContext:
      `To achieve high-precision $\pi$-pulse calibration:

1. **Coarse Tune**: Execute a standard Rabi sequence, sweeping the microwave amplitude at a fixed duration. Locate the first absolute population inversion peak to find the rough $\pi$-amplitude.
2. **Verification**: Prepare $|0\rangle$, apply the new pulse, and instantly verify that $P(|1\rangle)$ exceeds 99%.
3. **Error Amplification**: For fine-tuning, apply a sequence of $N$ consecutive $\pi$-pulses ($N=1, 3, 5, 7\dots$). Small rotational errors will accumulate linearly with $N$.
4. **Optimization**: Plot $P(|1\rangle)$ against $N$. Fine-tune the DAC amplitude until the state oscillates immaculately between $|0\rangle$ and $|1\rangle$ with zero visible amplitude decay across deep sequences.`,
    keyEquations: [
      "t_\\pi = \\pi/\\Omega",
      "A_\\pi = \\pi\\hbar\\Omega/(\\mu V_{rms})",
      "\\varepsilon_N \\approx N \\frac{\\delta\\Omega}{\\Omega}",
    ],
    typicalValues:
      `For superconducting transmons, a standard $\pi$-pulse operates at a brisk **20 to 50 ns** duration, requiring a DAC amplitude of roughly 50 to 200 mV. Trapped ions are considerably slower, executing $\pi$-pulses in 1 to 50 $\mu$s, while spin qubits fall in the 50 to 500 ns range. Across all modalities, high-fidelity operations require an exceptionally tight calibration precision of $\Delta\Omega/\Omega < 0.1\%$.`,
    commonPitfalls:
      `Experimentalists often forget that $\pi$-pulse amplitudes drift significantly over a matter of hours due to analog mixer gain fluctuations or DAC thermal cycling—**recalibrate at least daily**. Furthermore, amplitude errors and detuning errors are perfectly degenerate in a simple Rabi experiment. You must utilize a Ramsey sequence to lock in the exact frequency *before* sweeping the Rabi amplitude. Even a microscopic over- or under-rotation constitutes a systematic coherent error that will disastrously compound across deep multi-gate circuits.`,
    references: [
      { label: "Krantz et al., Applied Physics Reviews (2019)", url: "https://doi.org/10.1063/1.5089550" },
      { label: "Rol et al., Phys. Rev. A (2017)", url: "https://doi.org/10.1103/PhysRevA.96.022330" },
    ],
  },
  bloch_sphere: {
    term: "Bloch Sphere",
    shortDefinition: "Qubit state visualization",
    deepDefinition:
      "The Bloch sphere is a geometric representation of a single qubit state. The north pole is |0⟩, south pole is |1⟩, and points on the equator are superposition states. Rotations on the Bloch sphere correspond to single-qubit gates.",
    relatedConcepts: ["pi_pulse", "rabi_frequency"],
    labContext:
      `To visualize a state via the Bloch sphere:

* **Run Quantum State Tomography (QST)**: Systematically measure the expectation values of the $X$, $Y$, and $Z$ Pauli operators by applying specific pre-readout rotations (e.g., $Y/2$ to measure $X$).
* **Reconstruct the Vector**: Assemble the coordinates $(\langle X \rangle, \langle Y \rangle, \langle Z \rangle)$. This vector perfectly defines the $2\times 2$ density matrix.
* **Diagnose Errors**: Use the visualization to hunt down specific calibration flaws. For instance, a perfect $\pi/2$ pulse must terminate exactly on the equator. A Ramsey experiment should trace a beautiful, spiraling great circle that slowly decays inward toward the $Z$-axis.`,
    keyEquations: [
      "|\\psi\\rangle = \\cos(\\theta/2)|0\\rangle + e^{i\\phi}\\sin(\\theta/2)|1\\rangle",
      "\\vec{r} = (\\sin\\theta\\cos\\phi, \\sin\\theta\\sin\\phi, \\cos\\theta)",
      "\\rho = \\frac{I + \\vec{r}\\cdot\\vec{\\sigma}}{2}",
    ],
    typicalValues:
      `On the Bloch sphere, a perfectly pure quantum state possesses a radius vector length of **$|r| = 1$**, resting exactly on the surface. A fully mixed, completely classical state collapses to the origin ($|r| = 0$). Driven by environmental noise, $T_1$ energy decay forcefully drags the state vector toward the north pole: $\vec{r} \rightarrow (0, 0, +1)$. Conversely, pure $T_2$ dephasing shrinks the equatorial components ($r_x, r_y \rightarrow 0$) while leaving the longitudinal $r_z$ component entirely untouched.`,
    commonPitfalls:
      `A common conceptual trap is trying to apply the Bloch sphere to multi-qubit systems. **The Bloch sphere strictly represents single, unentangled qubits**; it possesses zero mathematical capacity to visualize entanglement or non-local correlations. If experimental tomography places your state deep inside the sphere ($|r| < 1$), it could be a genuinely mixed state, *or* it could simply reflect severe readout infidelity. Always vigorously correct for SPAM (State Preparation and Measurement) errors before attempting to interpret reconstructed Bloch vectors.`,
    references: [
      { label: "Nielsen & Chuang, Quantum Computation and Quantum Information (2010)", url: "https://doi.org/10.1017/CBO9780511976667" },
      { label: "Krantz et al., Applied Physics Reviews (2019)", url: "https://doi.org/10.1063/1.5089550" },
    ],
  },
  decoherence: {
    term: "Decoherence",
    shortDefinition: "Loss of quantum information",
    deepDefinition:
      "Decoherence is the process by which a qubit loses its quantum properties through interaction with the environment. It encompasses both energy relaxation (T1) and dephasing (T2). Minimizing decoherence is the central challenge in building quantum computers.",
    relatedConcepts: ["t1", "t2"],
    labContext:
      `To build a comprehensive decoherence profile:

1. **Measure Both Axes**: Continuously run $T_1$ (relaxation) and Ramsey/echo $T_2$ (dephasing) sequences back-to-back over a multi-hour window.
2. **Analyze the Ratio**: If your measured $T_2$ is dramatically shorter than $2 T_1$, pure dephasing is your dominant error source. Immediately investigate local flux noise, charge noise, or resonator photon shot noise.
3. **Statistical Tracking**: Plot the extracted coherence times as long-term histograms rather than single point-estimates.
4. **Identify Defects**: A distinctly bimodal $T_1$ histogram strongly suggests the qubit is interacting with a fluctuating Two-Level System (TLS) defect.`,
    keyEquations: [
      "1/T_2 = 1/(2T_1) + 1/T_\\phi",
      "\\Gamma_\\phi = 1/T_\\phi",
      "\\rho_{10}(t) = \\rho_{10}(0) e^{-t/T_2}",
    ],
    typicalValues:
      `Decoherence profiles are highly platform specific. Modern transmons exhibit $T_1$ times of 50–500 $\mu$s and $T_2$ times of 50–200 $\mu$s. Trapped ions are vastly more isolated, with $T_1 > 1$ s and $T_2$ ranging from 0.1 to 10 seconds. Isotopically pure silicon spin qubits show immense $T_1$ times (1–30 s) with broad $T_2^*$ distributions (10 $\mu$s to 10 ms). Remarkably, NV centers maintain macroscopic coherence at room temperature, with $T_1 \approx 6$ ms and $T_2 \approx 1$ ms.`,
    commonPitfalls:
      `Never treat 'decoherence' as a singular, monolithic metric. **$T_1$, $T_2^*$, $T_2^{(\text{echo})}$, and $T_2^{(\text{CPMG})}$ probe completely different frequency bands of the environmental noise spectrum.** Furthermore, simple exponential decay models fail spectacularly in the presence of strong non-Markovian effects like $1/f$ charge noise; you must utilize stretched exponentials or Gaussian fits instead. Finally, if you observe a sudden, massive drop in coherence that spontaneously recovers hours later, you are almost certainly witnessing a TLS defect thermally coupling and decoupling from your qubit.`,
    references: [
      { label: "Krantz et al., Applied Physics Reviews (2019)", url: "https://doi.org/10.1063/1.5089550" },
      { label: "Müller et al., Rep. Prog. Phys. (2019)", url: "https://doi.org/10.1088/1361-6633/ab3a7e" },
      { label: "Bylander et al., Nature Physics (2011)", url: "https://doi.org/10.1038/nphys1994" },
    ],
  },
  pulse_shaping: {
    term: "Pulse Shaping",
    shortDefinition: "Waveform engineering",
    deepDefinition:
      "Pulse shaping tailors the time-domain envelope of control signals to optimize gate fidelity, minimize leakage, and reduce spectral bandwidth. Common shapes: Gaussian, DRAG, flat-top with cosine edges, Slepian sequences. The choice of pulse shape affects both speed and accuracy.",
    relatedConcepts: ["drag", "gaussian", "bandwidth"],
    labContext:
      `To engineer high-fidelity waveforms:

* **A/B Testing**: Directly substitute different digital envelopes (square, Gaussian, cosine-edge) into the exact same gate schedule, then benchmark fidelity changes using RB or AllXY.
* **Leakage Control**: Rely on pure Gaussian pulses for tight spectral containment, but immediately apply DRAG derivative corrections to nullify the resulting $|1\rangle \rightarrow |2\rangle$ leakage.
* **Two-Qubit Optimization**: For slow entangling gates, deploy flat-top pulses with gentle cosine-squared edges to fiercely minimize spectral splatter onto neighboring, spectator qubits.
* **Hardware Verification**: Never trust the Python array. Always verify the actual physical output on an analog oscilloscope to check for severe DAC quantization or filter distortion.`,
    keyEquations: [
      "\\text{Gaussian: } A e^{-t^2/(2\\sigma^2)}",
      "\\text{Cosine edge: } A \\frac{1 - \\cos(\\pi t/t_{rise})}{2}",
      "\\Delta f \\approx 1/(2\\pi\\sigma)",
      "\\text{DRAG: } I(t) + i\\beta \\frac{dI(t)}{dt}",
    ],
    typicalValues:
      `For Gaussian single-qubit pulses, the standard deviation $\sigma$ is usually set to **4 to 10 ns** within a total gate envelope of 20 to 40 ns. For square flat-top pulses used in two-qubit gates, cosine-edge rise times are smoothed to **4 to 8 ns** to prevent high-frequency transients, enclosing a flat plateau of 20 to 100 ns. This careful shaping restricts the spectral bandwidth to a clean 30–80 MHz.`,
    commonPitfalls:
      `A common mistake is programming perfectly square pulses. **Infinitely sharp pulse edges generate massive high-frequency spectral splatter**, forcefully driving leakage to $|2\rangle$ and bleeding crosstalk into adjacent qubits. Furthermore, your DAC's sample rate places a hard limit on waveform fidelity—at 1 GS/s, a 4 ns rise time is constructed from a pitiful 4 digital samples. Be intensely aware that physical cable reflections and cryogenic filter roll-off will violently distort the wave before it hits the chip; advanced digital **predistortion calibration** is mandatory.`,
    references: [
      { label: "Motzoi et al., Phys. Rev. Lett. (2009)", url: "https://doi.org/10.1103/PhysRevLett.103.110501" },
      { label: "Krantz et al., Applied Physics Reviews (2019)", url: "https://doi.org/10.1063/1.5089550" },
      { label: "Werninghaus et al., npj Quantum Information (2021)", url: "https://doi.org/10.1038/s41534-020-00346-2" },
    ],
  },
  randomized_benchmarking: {
    term: "Randomized Benchmarking",
    shortDefinition: "Gate error characterization",
    deepDefinition:
      "Randomized benchmarking (RB) measures average gate error rates by applying random sequences of Clifford gates and measuring the decay of the ground state population. It is insensitive to state preparation and measurement errors, providing a robust fidelity estimate.",
    relatedConcepts: ["fidelity", "clifford"],
    labContext:
      `To execute a rigorous RB protocol:

1. **Sequence Compilation**: Generate arrays of purely random Clifford gates at logarithmically spaced sequence lengths $m$. Pre-calculate and append a final inverse Clifford gate to deterministically map the ideal sequence back to $|0\rangle$.
2. **Execution**: Run 30 to 100 uniquely seeded random sequences for every length $m$, executing at least 1000 shots per sequence to suppress shot noise.
3. **Fitting**: Plot the ground state survival $P(|0\rangle)$ against $m$, fitting the data to the decay model $A \cdot p^m + B$. Extract the average error using $\varepsilon = (1-p)(d-1)/d$.
4. **Interleaved RB**: To benchmark a specific two-qubit gate, strictly interleave it between every single random Clifford and compare the new decay parameter to the reference curve.`,
    keyEquations: [
      "P(|0⟩, m) = A · p^m + B",
      "\\varepsilon_{avg} = (1 - p)\\frac{d - 1}{d} \\quad (d = 2^n)",
      "\\varepsilon_{gate} = (1 - p_{int}/p_{ref})\\frac{d - 1}{d}",
    ],
    typicalValues:
      `In highly calibrated systems, single-qubit RB yields a depolarizing parameter $p \approx 0.9999$, corresponding to an average gate error $\varepsilon \approx 0.01\%$. Two-qubit interleaved RB is tougher, generally achieving $p \approx 0.995$ ($\varepsilon \approx 0.3\%$). Standard experimental protocols sweep sequence lengths $m$ from 1 to 1000 for single-qubit, and 1 to 200 for two-qubit operations, utilizing $\geq 50$ randomized sequences per length.`,
    commonPitfalls:
      `It is vital to understand that **RB intrinsically averages errors across the entire Clifford group**, effectively masking specific, highly destructive gate-dependent coherent errors. If your qubit is leaking into the $|2\rangle$ state, the RB decay will exhibit a severe non-exponential initial drop, completely biasing standard fits. Furthermore, non-Markovian noise (like slow TLS fluctuators) induces deep context-dependent errors. Always mandate the calculation of fit uncertainty on $\varepsilon$; if you execute too few random seeds, the statistical error bars will dwarf any physical calibration improvements.`,
    references: [
      { label: "Magesan et al., Phys. Rev. Lett. (2012)", url: "https://doi.org/10.1103/PhysRevLett.109.080505" },
      { label: "Knill et al., Phys. Rev. A (2008)", url: "https://doi.org/10.1103/PhysRevA.77.012307" },
      { label: "Epstein et al., Phys. Rev. A (2014)", url: "https://doi.org/10.1103/PhysRevA.89.062321" },
    ],
  },
  resonator: {
    term: "Resonator",
    shortDefinition: "Microwave cavity for readout",
    deepDefinition:
      "A superconducting resonator is a microwave cavity coupled to the qubit for readout. In the dispersive regime, the resonator frequency shifts depending on the qubit state. Resonator spectroscopy — sweeping the probe frequency — is a standard calibration step.",
    relatedConcepts: ["dispersive_readout", "spectroscopy"],
    labContext:
      `To characterize a microwave readout resonator:

* **Room Temperature Screen**: Perform a wideband $S_{21}$ VNA sweep at 300 K to confirm the fabricated resonance frequency roughly aligns with CAD predictions, though the $Q$ will be abysmal.
* **Cryogenic Sweep**: After reaching base temperature (10 mK), repeat the sweep. The superconducting transition will cause the $Q$ to improve by orders of magnitude.
* **Parameter Extraction**: Identify the sharp transmission dip. The exact center defines $\omega_r$, and the Full-Width Half-Maximum (FWHM) dictates $\kappa$ (and thus $Q$).
* **Power Discipline**: Strictly attenuate the VNA output to deliver $-30$ to $-50$ dBm at the chip plane to strictly prevent power broadening.`,
    keyEquations: [
      "\\omega_r = \\frac{1}{\\sqrt{LC}}",
      "Q = \\frac{\\omega_r}{\\Delta\\omega}",
      "\\chi = \\frac{g^2}{\\Delta}",
    ],
    typicalValues:
      `Superconducting coplanar waveguide resonators typically target a bare resonance between **5 and 8 GHz**. For fast readout, they are engineered with a low loaded quality factor ($Q$) of **1,000 to 10,000**, resulting in a broad linewidth $\kappa/2\pi$ of 0.5–10 MHz. Conversely, memory storage resonators require extreme isolation, pushing $Q$ to $10^5\text{--}10^6$. The engineered dispersive shift $\chi/2\pi$ generally falls between 0.5 and 5 MHz.`,
    commonPitfalls:
      `The most frequent calibration error is **probing the resonator with excessive microwave power**. High power fundamentally non-linearizes the system, aggressively dressing the resonator states and causing the transmission profile to artificially bifurcate. This provides highly misleading bare frequency estimates. You must rigorously verify that your VNA probe power remains strictly in the single-photon regime; drop the power in 5 dB steps and ensure the resonance frequency and lineshape remain completely invariant.`,
    references: [
      {
        label:
          "Göppl et al., 'Coplanar waveguide resonators for cQED', J. Appl. Phys. 104, 113904 (2008)",
        url: "https://doi.org/10.1063/1.3010859",
      },
      { label: "Pozar, Microwave Engineering, 4th ed., Wiley (2011)" },
    ],
  },
  leakage: {
    term: "Leakage",
    shortDefinition: "Population outside qubit subspace",
    deepDefinition:
      "Leakage occurs when population transfers from the computational subspace {|0⟩, |1⟩} to higher energy levels (|2⟩, |3⟩, ...). It is a major error source for fast gates in weakly anharmonic systems like transmons. DRAG pulses and optimal control help mitigate leakage.",
    relatedConcepts: ["anharmonicity", "drag"],
    labContext:
      `To actively detect and mitigate leakage:

1. **Calibrate 3-Level Readout**: Configure your discriminator to uniquely identify the $|2\rangle$ state. This often requires two-frequency multiplexed probing or an specific $e\rightarrow f$ sideband readout.
2. **Leakage Benchmarking**: Run 'Leakage RB'—a modified benchmarking protocol that tracks the total non-computational population as a function of sequence depth—in parallel with standard RB.
3. **Speed Limits**: Understand the fundamental speed limits of your hardware. Leakage exponentially worsens the moment you push gate durations faster than $4\times$ the inverse anharmonicity period ($4/\alpha$).`,
    keyEquations: [
      "L_1 = P(|2\\rangle | \\text{start in } \\{|0\\rangle,|1\\rangle\\})",
      "\\Gamma_{leak} \\propto (\\Omega/\\alpha)^2",
      "\\beta = -\\alpha/(4\\Delta)",
    ],
    typicalValues:
      `In state-of-the-art transmons driven at 20–40 ns speeds, the leakage per gate typically hovers between $10^{-4}$ and $10^{-3}$. This limitation is hard-coded by the relatively weak transmon anharmonicity ($|\alpha|/2\pi \approx 200\text{--}300$ MHz). Once a qubit leaks into $|2\rangle$, passively waiting for $T_1$ decay is too slow; modern architectures require active reset protocols, successfully flushing leakage in 0.5 to 5 $\mu$s.`,
    commonPitfalls:
      `Leakage is arguably the most insidious error in quantum computing because **it silently accumulates over circuit depth** and is entirely invisible to standard binary $|0\rangle$/$|1\rangle$ measurements. To quantify it, you must deploy a custom three-state discriminator targeting $|2\rangle$. Ignoring leakage dangerously inflates your apparent algorithmic fidelity, as high-energy leaked population can sporadically and randomly relax back into the 'correct' computational state right before readout, creating false positives.`,
    references: [
      {
        label:
          "Wood & Gambetta, 'Quantification and characterization of leakage errors', PRA 97, 032306 (2018)",
        url: "https://doi.org/10.1103/PhysRevA.97.032306",
      },
      {
        label:
          "Motzoi et al., 'Simple pulses for elimination of leakage', PRL 103, 110501 (2009)",
        url: "https://doi.org/10.1103/PhysRevLett.103.110501",
      },
    ],
  },
  spectroscopy: {
    term: "Spectroscopy",
    shortDefinition: "Frequency characterization",
    deepDefinition:
      "Spectroscopy sweeps the drive or readout frequency to locate resonances. Qubit spectroscopy finds the qubit transition frequency; resonator spectroscopy finds the readout cavity frequency. Two-tone spectroscopy uses a fixed readout tone while sweeping the qubit drive.",
    relatedConcepts: ["resonator", "frequency"],
    labContext:
      `To execute a full spectroscopic chip tune-up:

1. **Resonator Mapping**: Initiate a coarse, wide-range VNA sweep (4–8 GHz) to identify and index all multiplexed readout resonators.
2. **Two-Tone Setup**: Park a continuous readout tone exactly on the center of a identified resonator dip.
3. **Qubit Hunting**: Sweep a second, independent microwave tone across the 3–6 GHz range to hunt for the qubit.
4. **Detection**: The qubit resonance will physically manifest as a sudden dispersive shift in the fixed readout tone's transmission amplitude or phase.
5. **Refinement**: Maintain absolute minimal qubit drive power to ensure the extracted linewidth $\Delta\omega$ is not artificially widened by power broadening.`,
    keyEquations: [
      "\\omega_{probe} = \\omega_r \\pm \\chi",
      "\\Delta\\omega \\approx \\frac{1}{\\pi T_2}",
      "\\Delta\\omega_{eff} = \\Delta\\omega \\sqrt{1 + \\Omega^2 T_1 T_2}",
    ],
    typicalValues:
      `Wideband resonator spectroscopy typically sweeps across the entire **4 to 8 GHz** microwave band, whereas targeted qubit spectroscopy narrows in on the **3 to 6 GHz** regime. Depending on the desired precision, frequency step resolution ranges from a coarse 1 MHz down to a hyper-fine 10 kHz. Probe powers are kept exceedingly low, arriving at the chip between $-40$ and $-20$ dBm.`,
    commonPitfalls:
      `The cardinal sin of spectroscopy is **deploying excessive drive power**. Over-driving aggressively power-broadens the spectral line, smearing out the precise resonance and completely obscuring critical nearby transitions (such as the two-photon $|0\rangle \rightarrow |2\rangle$ dip). Always initiate sweeps at the noise floor and increase power in small increments. If a qubit is entirely 'missing,' it is highly probable that your readout tone has drifted off resonance, or a trapped magnetic flux vortex has violently shifted the qubit out of your sweep window.`,
    references: [
      {
        label:
          "Wallraff et al., 'Strong coupling of a single photon to a superconducting qubit', Nature 431, 162 (2004)",
        url: "https://doi.org/10.1038/nature02851",
      },
      {
        label:
          "Blais et al., 'Circuit quantum electrodynamics', RMP 93, 025005 (2021)",
        url: "https://doi.org/10.1103/RevModPhys.93.025005",
      },
    ],
  },
  ramsey: {
    term: "Ramsey",
    shortDefinition: "Dephasing measurement protocol",
    deepDefinition:
      "A Ramsey experiment applies two π/2 pulses separated by a variable delay, measuring the decay of coherence (T2*). Ramsey fringes appear when the drive is slightly detuned from the qubit frequency, enabling precise frequency calibration.",
    relatedConcepts: ["t2", "decoherence", "frequency"],
    labContext:
      `To execute a high-precision Ramsey calibration:

* **Apply Detuning**: Deliberately offset your microwave drive by exactly $1.0$ MHz from the rough qubit frequency previously identified via spectroscopy.
* **Execute the Pulse Sequence**: Apply a sharp $\pi/2$ pulse, idle for a variable wait time $\tau$, and apply a final $\pi/2$ pulse. Sweep $\tau$ from 0 out to roughly $5\times T_2^*$.
* **Fit the Data**: Extract the resulting oscillating population data and fit it to a decaying sinusoid. The decay envelope directly yields $T_2^*$, while the fitted oscillation frequency $\Delta f$ represents your exact detuning.
* **Feedback**: Subtract the mathematical difference between your programmed detuning and $\Delta f$ to permanently correct the baseline qubit frequency for all subsequent gate operations.`,
    keyEquations: [
      "P(|1\\rangle) = \\frac{1}{2}[1 - \\cos(2\\pi\\Delta f \\tau) e^{-\\tau/T_2^*}]",
      "\\Delta f = f_{drive} - f_{qubit}",
      "T_2^* \\leq T_2^{\\text{echo}} \\leq 2T_1",
    ],
    typicalValues:
      `In a standard Ramsey sequence, the intentional artificial detuning is usually set between **0.5 and 5 MHz**. The idle delay range $\tau$ is swept from 0 to $\sim 20$ $\mu$s to fully capture the envelope. With transmon $T_2^*$ times typically ranging from 10 to 100 $\mu$s, fitting the resulting oscillatory fringes using just 1000 shots routinely yields an exceptional frequency calibration precision of $\sim 10$ kHz.`,
    commonPitfalls:
      `Ramsey experiments require a 'Goldilocks' detuning. **If your artificial detuning is too large**, the high-frequency fringes will oscillate faster than your discrete delay step $\Delta\tau$, triggering severe digital aliasing. **If the detuning is too small**, the fringe period becomes so long that the entire signal completely decays via $T_2^*$ before a single oscillation completes. Always engineer your detuning to guarantee exactly 3 to 10 clean oscillation periods within the bounds of the expected $T_2^*$ envelope.`,
    references: [
      {
        label:
          "Ramsey, 'A molecular beam resonance method with separated oscillating fields', Phys. Rev. 78, 695 (1950)",
        url: "https://doi.org/10.1103/PhysRev.78.695",
      },
      {
        label:
          "Krantz et al., 'A quantum engineer's guide to superconducting qubits', Appl. Phys. Rev. 6, 021318 (2019)",
        url: "https://doi.org/10.1063/1.5089550",
      },
    ],
  },
  qubit_frequency: {
    term: "Qubit Frequency",
    shortDefinition: "Transition frequency between |0⟩ and |1⟩",
    deepDefinition:
      "The qubit frequency ω₀₁ is the energy splitting between the ground and first excited states, typically 4–6 GHz for transmons. It is determined by the Josephson energy and charging energy, and can be tuned in situ via a flux line for frequency-tunable designs. Accurate knowledge of ω₀₁ is essential for resonant control.",
    relatedConcepts: ["spectroscopy", "anharmonicity", "transmon"],
    labContext:
      `To precisely locate and lock a qubit's frequency:

* **Coarse Search**: Perform standard two-tone continuous-wave spectroscopy. Park a probe tone rigidly on the readout resonator and forcefully sweep a second, naked drive tone across the 3–6 GHz spectrum to find the rough transition.
* **Flux Mapping**: If the device is tunable, systematically sweep the external DC magnetic flux bias while repeating the spectroscopy to trace out the complete, parabolic flux-to-frequency tuning arc.
* **Fine Tuning**: Switch from CW to time-domain pulsed control. Execute a Ramsey fringe experiment with an intentional 1 MHz detuning, then mathematically fit the resulting oscillations to extract the true frequency down to sub-kHz precision.`,
    keyEquations: [
      "\\omega_{01} \\approx \\sqrt{8E_J E_C} - E_C",
      "E_J(\\Phi) = E_{J,max} |\\cos(\\pi\\Phi/\\Phi_0)|",
      "\\nu_{01} = (E_1 - E_0)/h",
    ],
    typicalValues:
      `Superconducting qubits operate in vastly different frequency regimes. A standard transmon sits cleanly in the **4 to 6 GHz** band, whereas a flux-tunable variant can be dynamically swept across a massive $\pm 0.5\text{--}1.5$ GHz range. Charge qubits reside higher up (5–10 GHz), while heavy Fluxonium devices operate down in the 0.5–1.5 GHz range. For high-fidelity algorithms, the frequency must remain absolutely rock solid, demanding a total drift of **$< 50$ kHz** over multi-hour runs.`,
    commonPitfalls:
      `The central paradox of tunable architectures is that **tuning introduces vulnerability**. When parked at their upper 'sweet spot' (an integer flux quantum $\Phi_0$), qubits are first-order insensitive to ambient $1/f$ flux noise. However, the moment you detune them away from the sweet spot to execute a gate, they become violently sensitive to environmental magnetic fluctuations. Furthermore, cooling a chip too rapidly through the superconducting transition temperature $T_c$ frequently traps stray magnetic flux vortices, randomly shifting the baseline qubit frequency by tens of MHz.`,
    references: [
      {
        label:
          "Koch et al., 'Charge-insensitive qubit design derived from the Cooper pair box', PRA 76, 042319 (2007)",
        url: "https://doi.org/10.1103/PhysRevA.76.042319",
      },
      {
        label:
          "Krantz et al., 'A quantum engineer's guide to superconducting qubits', Appl. Phys. Rev. 6, 021318 (2019)",
        url: "https://doi.org/10.1063/1.5089550",
      },
    ],
  },
  transmon: {
    term: "Transmon",
    shortDefinition: "Charge-insensitive superconducting qubit",
    deepDefinition:
      "The transmon is a superconducting qubit design that operates in the regime E_J/E_C ≫ 1, making it exponentially insensitive to charge noise at the cost of reduced anharmonicity (~−200 to −300 MHz). It is the dominant qubit modality for superconducting quantum processors due to long coherence times (50–500 μs T1) and established fabrication.",
    relatedConcepts: ["anharmonicity", "qubit_frequency", "dispersive_readout"],
    labContext:
      `Transmons are generally fabricated using **electron-beam lithography** followed by double-angle shadow evaporation (the Dolan bridge technique) to form Al/AlO$_x$/Al Josephson junctions.

* **Room Temperature Check**: Characterize the junction's normal-state resistance to ensure it hits the target $R_n \\approx 5\\text{--}15$ k$\\Omega$.
* **Cryogenic Calibration**: After cooling down to $\\sim 10$ mK, verify the precise qubit frequency via standard single-tone spectroscopy.
* **Performance Mapping**: Sequentially measure $T_1$ (energy decay), $T_2$ (Ramsey fringes), and directly extract the anharmonicity using two-tone spectroscopy on the $|1\\rangle \\rightarrow |2\\rangle$ transition.`,
    keyEquations: [
      `\\text{E}_J/\\text{E}_C \\approx 50\\text{--}100 \\quad \\text{(transmon regime)}`,
      `\\alpha \\approx -E_C \\quad \\text{(anharmonicity)}`,
      `\\omega_{01} \\approx \\sqrt{8E_J E_C} - E_C`,
    ],
    typicalValues:
      `Superconducting transmons typically operate with a transition frequency $\\omega_{01}/2\\pi$ between **4 and 6 GHz** and an anharmonicity $\\alpha/2\\pi$ ranging from **$-200$ to $-300$ MHz**. The crucial $E_J/E_C$ ratio is kept high (30–100) to ensure charge insensitivity. State-of-the-art $T_1$ times span 50–500 $\\mu$s, with $T_2$ following closely at 20–300 $\\mu$s. The typical Josephson junction normal-state resistance ($R_n$) is 5–15 k$\\Omega$, and full chip dimensions span 5–10 mm.`,
    commonPitfalls:
      `A notorious issue is **junction aging**, where exposure to ambient conditions slowly increases $R_n$. This inherently reduces $E_J$ and shifts the qubit frequency downwards—always re-characterize chips after extended storage. Furthermore, strongly coupled **Two-Level System (TLS) defects** embedded in the junction oxide or substrate cause sporadic, day-to-day $T_1$ fluctuations. If you accidentally park the transmon on a resonant TLS, coherence will be decimated; slightly retune the flux bias to avoid it.`,
    references: [
      {
        label:
          "Koch et al., 'Charge-insensitive qubit design derived from the Cooper pair box', PRA 76, 042319 (2007)",
        url: "https://doi.org/10.1103/PhysRevA.76.042319",
      },
      {
        label:
          "Place et al., 'New material platform for superconducting transmon qubits with coherence times exceeding 0.3 ms', Nature Comm. 12, 1779 (2021)",
        url: "https://doi.org/10.1038/s41467-021-22030-5",
      },
    ],
  },
  rabi_oscillation: {
    term: "Rabi Oscillation",
    shortDefinition: "Oscillation between |0⟩ and |1⟩ under resonant drive",
    deepDefinition:
      "Rabi oscillations are the periodic exchange of population between |0⟩ and |1⟩ as a function of drive amplitude or pulse duration at the qubit resonance frequency. The oscillation period yields the Rabi frequency Ω, from which the π-pulse amplitude and duration are extracted. Decay of the oscillation envelope reveals driven-decoherence rates.",
    relatedConcepts: ["pulse_lab_rabi_experiment", "rabi_frequency", "pi_pulse", "pulse_shaping"],
    academicResources: [academic.amplitudeRabi],
    labContext:
      `To execute a rigorous Rabi calibration:

1. **Configure the Drive**: Ensure the microwave generator is locked strictly on resonance with the target qubit.
2. **Execute the Sweep**: Systematically sweep the digital amplitude of the drive pulse (Power Rabi) while holding the duration rigidly fixed, or sweep the temporal duration (Time Rabi) at a constant amplitude.
3. **Analyze the Curve**: Plot the averaged $P(|1\rangle)$ outcome against the swept variable. The curve must trace a mathematically pure sinusoid.
4. **Extract the Pulse**: The precise x-coordinate of the first maximum entirely defines your optimal $\pi$-pulse. The first minimum defines the $2\pi$-pulse.
5. **Troubleshoot**: If the oscillations damp out rapidly after only a few periods, strongly suspect heavy detuning or aggressive amplitude noise from the room-temperature amplifiers.`,
    keyEquations: [
      `P(|1\\rangle) = \\sin^2(\\Omega t/2) \\quad \\text{(resonant drive)}`,
      `\\Omega = dE/\\hbar \\quad \\text{(drive amplitude } \\times \\text{ dipole moment)}`,
      "t_\\pi = \\pi/\\Omega, \\quad t_{\\pi/2} = \\pi/(2\\Omega)",
    ],
    typicalValues:
      `Driving a quantum state yields classic Rabi oscillations. The drive strength, parameterized by $\Omega/2\pi$, typically operates between **5 and 100 MHz**, locking the precise $\pi$-pulse duration between 10 and 100 ns. A standard tune-up sweep involves collecting 50 to 200 granular amplitude points, averaging 1000 shots each. A healthy, well-thermalized qubit will exhibit a crisp oscillation visibility strictly exceeding **95%**.`,
    commonPitfalls:
      `A classic symptom of a poorly tuned setup is a **crushed Rabi envelope**. If the microwave drive is even fractionally off-resonance, the physical rotation axis tilts away from the equator; mathematically, the population $P(|1\rangle)$ will physically never reach 1.0, flattening the curve. Always lock the frequency via Ramsey first. Additionally, violently fast drives (where $\Omega > |\alpha|/4$) forcibly excite the $|1\rangle \rightarrow |2\rangle$ transition. This severe leakage warps the pristine sinusoid into a chaotic, beating waveform.`,
    references: [
      {
        label:
          "Krantz et al., 'A quantum engineer's guide to superconducting qubits', Appl. Phys. Rev. 6, 021318 (2019)",
        url: "https://doi.org/10.1063/1.5089550",
      },
      {
        label:
          "Rabi, 'Space quantization in a gyrating magnetic field', Phys. Rev. 51, 652 (1937)",
        url: "https://doi.org/10.1103/PhysRev.51.652",
      },
    ],
  },
  ramsey_fringe: {
    term: "Ramsey Fringe",
    shortDefinition: "Interference pattern measuring qubit frequency and T2*",
    deepDefinition:
      "Ramsey fringes are oscillatory signals in a Ramsey experiment caused by a deliberate detuning between the drive and qubit frequencies. Fitting the fringe frequency gives the detuning, and the exponential decay envelope yields T2*. This is the standard method for fine-tuning qubit frequency calibration after initial spectroscopy.",
    relatedConcepts: ["ramsey", "t2", "qubit_frequency"],
    academicResources: [academic.calibrationGuide],
    labContext:
      `To orchestrate a Ramsey frequency tune-up:

* **Preparation**: Relying on a previously calibrated $\pi/2$ pulse, intentionally program the microwave generator to be off-resonance by exactly $1.0$ MHz.
* **The Sequence**: Fire the first $\pi/2$ pulse to drop the state onto the equator. Allow it to precess freely for a swept duration $\tau$. Fire the second $\pi/2$ pulse to project the accumulated phase onto the Z-axis for readout.
* **Curve Fitting**: Fit the resulting data to a decaying cosine function. The exponential decay envelope mathematically defines $T_2^*$.
* **Frequency Lock**: Subtract the fitted oscillation frequency from your deliberate 1.0 MHz offset. The difference is exactly how far your baseline frequency drifted, allowing for a permanent, sub-kHz software correction.`,
    keyEquations: [
      "P(|1\\rangle) = \\frac{1}{2}[1 - \\cos(2\\pi\\Delta f \\tau) e^{-\\tau/T_2^*}]",
      `f_{qubit} = f_{drive} - \\Delta f_{measured}`,
      `T_2^* = \\frac{1}{\\pi\\Delta\\nu} \\quad \\text{where } \\Delta\\nu \\text{ is FWHM Lorentzian dephasing linewidth}`,
    ],
    typicalValues:
      `Ramsey fringe experiments demand highly specific parameterization. The deliberate software detuning is typically bounded between **0.5 and 5 MHz**. The idle delay $\tau$ is swept from zero out to roughly **$5 \times T_2^*$**. Because transmon $T_2^*$ times hover between 10 and 100 $\mu$s, fitting the resulting 3 to 20 discrete oscillation fringes reliably yields a remarkable frequency estimation precision of 10 to 100 kHz.`,
    commonPitfalls:
      `Failure to adhere to the Nyquist theorem ruins Ramsey data. **Severe digital aliasing occurs** if the programmed detuning $\Delta f$ oscillates faster than the discrete delay step $1/(2\Delta\tau)$. Always mandate a bare minimum of 4 to 5 data points per single oscillation period. Furthermore, if the extracted $T_2^*$ is catastrophically shorter than the $T_1$ limit, the qubit is being hammered by severe low-frequency $1/f$ noise. You must instantly run a spin-echo sequence to quantify how much of that dephasing is actually reversible.`,
    references: [
      {
        label:
          "Ramsey, 'A molecular beam resonance method with separated oscillating fields', Phys. Rev. 78, 695 (1950)",
        url: "https://doi.org/10.1103/PhysRev.78.695",
      },
      {
        label:
          "Bylander et al., 'Noise spectroscopy through dynamical decoupling with a superconducting flux qubit', Nature Physics 7, 565 (2011)",
        url: "https://doi.org/10.1038/nphys1994",
      },
    ],
  },
  parameter_sweep: {
    term: "Parameter Sweep",
    shortDefinition: "Systematic variation of experimental parameters",
    deepDefinition:
      "A parameter sweep systematically varies one or more experimental parameters (e.g., pulse amplitude, frequency, delay) across a defined grid while recording a figure of merit at each point. Sweeps are the primary tool for calibration, characterization, and landscape exploration. Multi-dimensional sweeps grow exponentially in cost, motivating adaptive and Bayesian optimization strategies.",
    relatedConcepts: ["cost_function", "rabi_oscillation", "ramsey_fringe"],
    labContext:
      `To execute an efficient multi-parameter scan:

1. **Grid Definition**: In your control software, strictly define the swept parameters (e.g., DAC amplitude vs. frequency), the absolute boundaries, and the specific observable (e.g., $P(|1\rangle)$).
2. **Spacing Logic**: Utilize linear arrays for simple responses, but heavily lean on logarithmic spacing for parameters spanning multiple orders of magnitude (like $T_1$ delays).
3. **Iterative Zooming**: Never start with a $200\times 200$ high-resolution grid. Run a rapid $20\times 20$ coarse scan to roughly identify the region of interest, then violently narrow the boundaries and increase the density.
4. **Decorrelation**: Always program the sequencer to evaluate the coordinates in a totally random order, ensuring low-frequency thermal drifts are evenly distributed as white noise across the entire dataset.`,
    keyEquations: [
      `\\text{Grid points: } N = \\prod \\frac{\\text{stop}_i - \\text{start}_i}{\\text{step}_i} \\quad \\text{(each dimension } i \\text{)}`,
      `\\text{Total shots: } N_{total} = N_{points} \\times \\text{shots\\_per\\_point}`,
      `\\text{Measurement time: } T = N_{total} \\times (\\text{circuit\\_time} + \\text{overhead})`,
    ],
    typicalValues:
      `Calibration relies entirely on sweeping parameters across wide landscapes. A typical 1D optimization sweep evaluates **50 to 500 discrete points**, while a comprehensive 2D sweep requires a massive grid spanning $50\times 50$ to $200\times 200$ pixels. At 500 to 5000 shots per coordinate, a 1D sweep typically resolves in roughly 1 minute, whereas a dense 2D sweep can easily lock up the hardware for over an hour.`,
    commonPitfalls:
      `Choosing the wrong sweep resolution is a ubiquitous failure mode. **Sweeping too coarsely** guarantees you will entirely step over ultra-narrow quantum features, such as sharp avoided crossings or localized TLS resonances. Conversely, **sweeping too finely** across massive flat plateaus wastes hours of expensive cryostat time. More critically, slow environmental drift during a 2-hour 2D sweep ensures that data recorded at the beginning is fundamentally inconsistent with data at the end. You must combat this by aggressively randomizing the sweep order or injecting periodic, drift-tracking reference pulses.`,
    references: [
      {
        label:
          "Kelly et al., 'Optimal quantum control using randomized benchmarking', PRL 112, 240504 (2014)",
        url: "https://doi.org/10.1103/PhysRevLett.112.240504",
      },
      {
        label:
          "Wittler et al., 'Integrated tool set for control, calibration, and characterization of quantum devices', PRA 104, 032612 (2021)",
        url: "https://doi.org/10.1103/PhysRevA.104.032612",
      },
    ],
  },
  cost_function: {
    term: "Cost Function",
    shortDefinition: "Scalar metric being optimized in a sweep",
    deepDefinition:
      "A cost function maps experimental outcomes to a single scalar value that an optimizer seeks to minimize (or maximize). Common examples: gate infidelity (1 − F), leakage population, or residual ZZ coupling strength. The choice of cost function and its noise properties determine which optimization algorithm (Nelder-Mead, COBYLA, Bayesian) is most effective.",
    relatedConcepts: ["parameter_sweep", "fidelity", "leakage"],
    labContext:
      `To engineer an unbreakable automated optimization loop:

* **Metric Alignment**: Ensure the cost function mathematically mirrors your actual physical goal. For single-qubit gates, the objective must be the strict $\varepsilon$ extracted from RB. For measurement, it must be $(1 - \text{Assignment Fidelity})$.
* **Noise Suppression**: Actively smooth the cost function landscape. If the topology is jagged due to finite sampling, standard gradient-descent will instantly fail; you must pivot to gradient-free methods like COBYLA or advanced Bayesian optimization.
* **Sanity Checks**: Never blindly trust the optimizer's final report. Always execute an entirely independent, deep algorithmic benchmark to physically verify that minimizing the artificial cost function actually improved the real-world quantum performance.`,
    keyEquations: [
      `\\text{Gate infidelity: } C = 1 - F_{RB}`,
      `\\text{Leakage cost: } C = L_1 \\quad \\text{(leakage per gate)}`,
      `\\text{Composite: } C = w_1(1-F) + w_2 L_1 + w_3 |ZZ| \\quad \\text{(weighted sum)}`,
    ],
    typicalValues:
      `Automated calibration algorithms chase highly specific numeric targets. An acceptable cost function minimum for single-qubit gate infidelity is strictly **$< 10^{-3}$**, while two-qubit gates aim for $< 10^{-2}$. The inherent statistical noise floor of the cost evaluation is strictly bounded by $1/\sqrt{N_{\text{shots}}}$. To navigate this noisy terrain, optimization loops typically require 20 to 200 physical iterations, heavily relying on resilient algorithms like Nelder-Mead, CMA-ES, or Gaussian Process-based Bayesian optimizers.`,
    commonPitfalls:
      `The most dangerous aspect of automated tune-up is a **poorly designed cost function**. If your mathematical objective relies purely on standard $|0\rangle$/$|1\rangle$ benchmarking without explicitly penalizing leakage, the optimizer will 'succeed' by violently driving the qubit into the $|2\rangle$ state, declaring a false victory. Always forcefully append a weighted leakage penalty term. Furthermore, feeding an optimizer highly stochastic, low-shot data causes it to catastrophically overshoot local minima. It is far better to run fewer iterations with massive shot counts than to let an optimizer wander blindly through shot noise.`,
    references: [
      {
        label:
          "Kelly et al., 'Optimal quantum control using randomized benchmarking', PRL 112, 240504 (2014)",
        url: "https://doi.org/10.1103/PhysRevLett.112.240504",
      },
      {
        label:
          "Werninghaus et al., 'Leakage reduction in fast superconducting qubit gates via optimal control', npj Quantum Inf 7, 14 (2021)",
        url: "https://doi.org/10.1038/s41534-020-00346-2",
      },
    ],
  },
};

export function getGlossaryEntry(term: string): GlossaryEntry | undefined {
  const key = term.toLowerCase().replace(/[^a-z0-9]/g, "_");
  return GLOSSARY[key];
}
