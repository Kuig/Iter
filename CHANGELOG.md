# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.1] - 2026-12-04

### Fixed

- UnifiedAiClient is pinned to v0.12.1. With `spare_gpu` on Ollama, a call that finds the model
  Iter loaded itself (by the warm-up, or by an earlier node) now reuses it with the load options
  it was loaded with, instead of reloading it onto the GPU beside the caller's model. An Ollama
  embedding input that fits the context but not the batch is now reported as an over-long input.

## [0.4.0] - 2026-12-04

### Added

- `spare_gpu` in `config.json` (default `false`) leaves the local GPU to the models already on
  it, for a run started by a model on the same Ollama server. Every AI call, embedding and
  warm-up then uses a model already in memory where it is, and loads one that is not on the CPU
  while another model holds the GPU. The GUI has a **Spare the GPU** toggle, which warns when the
  selected provider cannot honour it (LM Studio, llama.cpp); `iter run` takes
  `--gpu-policy spare|normal` and the MCP tools a `spare_gpu` argument, both overriding the
  configuration only when given. The log marks the calls that ran on the CPU or on a model
  already loaded.

### Changed

- UnifiedAiClient is pinned to v0.12.0. With `thinking: false` it now asks each model for its
  lowest reasoning level, instead of a value that some providers (GPT-6, Mistral Large 4, Grok)
  refused, and on Anthropic it uploads image attachments once through the Files API.
- The GUI help for **Thinking / reasoning mode** describes what each position asks of the model,
  instead of naming retired models as examples.
- The GUI shows a spinner, with the elapsed time, while it looks for the available providers and
  lists a provider's models, instead of sitting still until they arrive.

## [0.3.1] - 2026-11-12

### Fixed

- Thematic breaks (`---`, `***`, `___`) are no longer sent to the AI as text nodes, where the
  model answered with requests such as "please provide the text". They are a new `rule` node type:
  a section boundary, always passed through unchanged whatever the handling fields say.
- A node with no letter or digit (and no attached image) is never sent to the AI; it is passed
  through unchanged.
- Setext headings (lines underlined with `===` or `---`) are recognised as headings and follow
  `heading_handling`; before, they were sent to the AI as text.
- A UTF-8 byte order mark at the start of an input file, of raw input text or of the context file
  is dropped on load; before, it made the first heading of the file a text node.

## [0.3.0] - 2026-11-11

### Added

- **A folder can be the input.** Its Markdown files (`.md`, `.markdown`) directly inside it are
  processed in natural order of their names; subfolders are not read. Each file is parsed on its
  own, so no node, section, `merge_next` or `part_of_section` spans two files, and each file gets
  its own Phase 1. An output that is the input folder, or lies directly inside it, is refused
  before any AI call.
- `postprocessing_scope` preset field: for a folder, one Phase 3 call per file (`file`, the
  default) or one for the whole folder (`corpus`), whose attachments join every file under a
  `# File: <name>` header. Attaching the input with `corpus` logs a warning.
- `output_layout` preset field: for a folder, one output file per input file in an output folder
  (`mirror`, the default) or a single file with each input under its header (`merged`). In the
  merged layout a per-file Phase 3 result follows that file's node results.
- `node_mode="file"`: each input file is sent whole, as one node.
- Reference context: `run_iter()` takes a `context_file` whose text is appended to the system
  prompt of every AI call, under `=== REFERENCE CONTEXT ===`. A changed context counts as a
  change of the run on resume.
- `ProcessingResult.files` holds the results of each input file, and
  `itertool.output.default_output_path()` names the output of an input.
- CLI: `iter run --input` accepts a folder, `--context FILE` sets the reference context,
  `--node-mode` accepts `file`, and `--output` is optional: it defaults to
  `<name>_processed<ext>` next to a file, and for a folder to `<folder>_processed` beside it
  (mirror layout) or `<folder>_processed.md` (merged layout).
- MCP: both tools take an optional `context_file`.
- GUI: the input takes a file (📁) or a folder (🗂️), and `iter gui` a folder too; the output
  asks for a folder when the input is a folder in the mirror layout; a **Reference context**
  field sets the context file. Phase 2 offers **📄 File** granularity, which hides the three
  handling menus; Phase 3 has a **Scope** choice and warns when the whole folder's input would
  be attached to one call; Output Settings has a **Layout** choice.
- The Explorer context menu entries **Process with Iter...** and **Open with Iter** also appear
  on folders. Rerun `generate_registry_files.ps1` and merge `register.reg` to get them.
- **Open with Iter** in the Explorer context menu of `.md` and `.markdown` files: it opens the
  GUI with the file already set as the input. `iter gui` takes an optional input file for the
  same purpose, and so does `Windows Integration/launch_gui.bat`.
- `image_handling` preset field, with an **Image handling** menu in the GUI: images are no longer
  governed by `non_text_handling`. With `standalone_nodes` the image file is attached to the AI
  call: a relative path is resolved from the input file's folder, an `http(s)` URL is downloaded
  first, and a missing image stops the run at the start of Phase 2. With `compute_similarity`,
  the image is embedded together with its Markdown on the original side. A changed image file is
  sent again when a run resumes.

### Changed

- `run_iter()` takes `input_path` instead of `input_file` and `output_path` instead of
  `output_file`, since either can be a folder. The MCP tool `iter_process_file` is renamed
  `iter_process_path`, and its `input_file` parameter `input_path`; both MCP tools take
  `output_path` instead of `output_file`.
- Output composition and writing moved from `itertool/processor.py` to a new
  `itertool/output.py` module.
- On resume, a document edited since the progress file was written gets a new Phase 1, instead
  of reusing the saved one.
- The progress file format changed. A progress file written by an earlier version is discarded
  with a warning and the run starts over, without asking.
- `non_text_handling` now covers only tables and code blocks. Presets that relied on it for
  images get the `image_handling` default, `report_unprocessed`.
- A block holding only a link, `[text](url)`, is now text instead of an image node.
- Re-merging `register.reg` replaces the whole preset submenu, so the entries of deleted or
  renamed presets disappear. The script stops with an error above 16 presets, the most Explorer
  shows in a submenu.
- The console window of a preset run from the Explorer menu stays open only when the run fails.
- `run_preset.cmd` no longer names the output itself: it uses the CLI default, so the output of
  a file is still `<name>_processed<ext>`, and a folder gets the default of its layout.

### Fixed

- The preset entries of the Explorer menu did not work: they ran outside the project folder, so
  the preset was not found, and passed an unexpanded output path. They now run through
  `Windows Integration/run_preset.cmd`, from the project folder, and write
  `<name>_processed<ext>` next to the file.
- The 📁 and 💾 buttons of the GUI no longer fail with "main thread is not in main loop": the
  file dialog runs in a separate process.

## [0.2.0] - 2026-10-25

### Added

- **The GUI offers the available providers and models as menus**, listed by UnifiedAiClient:
  local servers that answer and cloud providers with a key. The embedding menus show only
  what can embed. A saved value that is not available stays selected, with a warning. A
  provider that cannot list its models falls back to a text field, and a refresh button
  reloads the lists.
- **Runs are resumable.** Every completed AI call is saved at once to a progress file
  (`<output>.iter-progress.jsonl`, or a file in the working directory when there is no
  output), so a run that stops early resumes where it left off. The file is deleted when the
  run completes. If the input, the preset or the model settings changed in between, Iter asks
  whether to continue, redoing only the nodes whose content changed, or to restart. The CLI
  asks in the console, the GUI in a dialog. The MCP tools take a new `on_mismatch` parameter,
  and `run_iter()` takes the same one. `CheckpointMismatchError` is exported from the package.
- Every AI call logs how long it took, retries included, and the token counts when the
  provider reports them. Phase 2 ends with the total and the average time per node, and the
  run ends with its overall duration.
- `keep_alive_minutes` (default 20) sets how long Ollama keeps the model loaded once idle;
  `-1` keeps it loaded forever, `0` unloads it after each request.

### Changed

- **`ollama_url` is removed from `config.json`.** Ollama is always reached at the
  UnifiedAiClient default address; an old key is reported as unknown and ignored.
- The default `timeout` is 600 seconds, and it now applies to every provider in use,
  including the embedding provider. It was previously registered for Ollama only.
- `temperature` can be `null`, which leaves it to the provider (for Ollama, the Modelfile).
  The GUI has a **Force temperature** toggle.
- The model warm-up runs for every provider and no longer stops the GUI or the CLI when it
  fails: it logs a warning, and the first AI call reports the error.
- UnifiedAiClient is pinned to v0.8.0.
- The per-node log lines no longer repeat the node number, which the progress line above
  them already shows, together with the node's `§` index.
- Ctrl+C in `iter run` ends with a short "Interrupted." message instead of a traceback.

### Fixed

- Setting the context size back to 0 in the GUI now restores the model default. The earlier
  value used to stay in effect until the process restarted.
- The Phase 2 progress counter counts the nodes actually sent, after headings are merged and
  non-text blocks absorbed into sections. It used to show the original block index over the
  merged total, for example `Node 3/2`.
- An unreachable embedding server no longer stalls every node. The first failure is
  reported once and turns cosine similarity off for the rest of the run; previously each
  node waited through the retries twice.

## [0.1.2] - 2026-08-30

### Added

- Save the model settings from the GUI. A **Save as default** button in the sidebar writes the
  current provider, model, embedding, temperature, timeout and context size to `./config.json`
  and reports the path it wrote to. Previously those settings lived only for the browser session.
- `timeout` and `context_size` settings, registered with the provider rather than passed per
  call. `context_size` maps to the Ollama context window; leaving it unset keeps the model
  default.
- The Ollama model is now pre-loaded before the first node, so the model-load latency no longer
  lands on the first AI call of a run.
- `config_file` and `preset_file` parameters on both MCP tools. The MCP server previously had no
  way to reach the presets that the CLI and GUI share.
- `Preset`, `AppConfig` and `ProcessingResult` are re-exported from the package root, so a
  library caller needs one import rather than three.
- A test suite under `tests/`, standard library `unittest` only, runnable with
  `python -m unittest discover -s tests`. Every AI call is stubbed, so it needs no network.
- `Windows Integration/launch_gui.bat`, a GUI launcher that starts from the project folder.
- `ARCHITECTURE.md`, `docs/configuration.md`, `docs/presets.md`, `CONTRIBUTING.md` and this file.

### Changed

- **The Phase 2 node separator now uses a plain hyphen** instead of an em dash:
  `# §3 - Cosine similarity: 0.842`, where the hyphen used to be an em dash. Documents
  produced before this release are unaffected, but any tool that parses the separator needs
  updating. GUI labels changed the same way.
- **`part_of_section` no longer fails silently in paragraph mode.** It absorbs a non-text block
  into the section before it, which cannot work where there are no sections, so the GUI now hides
  the option outside section mode and the processor warns when a preset asks for it anyway.
  Previously the option was selectable everywhere and quietly behaved like "pass through".
- Provider settings are registered by `AppConfig.apply_to_client()`, called by each interface
  when its settings become effective, instead of from inside `run_iter()` on every call. The call
  is idempotent, so changing the provider in the GUI between two runs now takes effect while an
  unchanged run re-registers nothing.
- The MCP tool prompt parameters are typed `str | None = None` instead of defaulting to `""`, and
  `node_mode` and `compute_similarity` likewise. An argument left unset no longer overrides the
  value from a preset file.
- `README.md` is now an overview and usage guide; the internal design moved to `ARCHITECTURE.md`
  and the exhaustive field tables to `docs/`.

### Fixed

- **The MCP server no longer runs against the wrong model without saying so.** It resolved
  `config.json` against the working directory of its client, which is rarely the project folder,
  and silently fell back to the built-in defaults when it found nothing. It now logs the
  configuration path it resolved, warns when there is none, and accepts an explicit one.
- **The logger had drifted from the shared reference implementation** in a way that routed
  compliant calls to stdout: the `mcp` backend had been renamed `stderr` and the `silent` backend
  deleted, so `set_backend("mcp")` and `set_backend("silent")` both fell through to the console
  backend. Under `iter mcp`, stdout carries the JSON-RPC framing. All four backends are restored.
- `AppConfig.load()` and `Preset.load()` warn about the JSON keys they ignore instead of dropping
  them silently, so a stale preset losing a field is now visible.
- The GUI process never called `silence_sdks()`, because `iter gui` spawns a separate process
  that does not go through `main()`. Verbose `google_genai` and `httpx` logging leaked into the
  GUI console for the whole session.
- `iter gui` no longer exits with a raw traceback when the launch fails; it reports the error and
  exits with status 1, like `iter run` already did.
- The CLI writes its fatal errors through the logger, so they carry the same prefix as every
  other message.

### Removed

- Three unused fragments in `gui/app.py`: an unused `json` import, an assignment whose value was
  never read, and a Streamlit placeholder that was never written to.

## [0.1.1] - 2026-06-27

### Fixed

- Resolve paths against the workspace folder, so the CLI and the Windows Explorer integration
  agree on where `Presets/` and `config.json` live.
- Refine the preflight step of the translation presets.
- Update the pinned UnifiedAiClient dependency.

### Changed

- README layout corrections.

## [0.1.0] - 2026-06-27

### Added

- First release: apply an LLM prompt to every paragraph or section node of a Markdown document,
  in three optional phases (preprocessing, node processing, postprocessing).
- Four interfaces over one pipeline: `iter run` (CLI), `iter mcp` (MCP server on stdio),
  `iter gui` (Streamlit), and direct library import.
- Presets saved as JSON in `Presets/`.
- Windows File Explorer context menu integration, generated from the available presets.
- Packaging metadata and the `iter` console script.

[Unreleased]: https://github.com/Kuig/Iter/compare/v0.4.1...HEAD
[0.4.1]: https://github.com/Kuig/Iter/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/Kuig/Iter/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/Kuig/Iter/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/Kuig/Iter/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Kuig/Iter/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/Kuig/Iter/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/Kuig/Iter/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/Kuig/Iter/releases/tag/v0.1.0
