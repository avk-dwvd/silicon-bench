<img width="1476" height="757" alt="example TFLOPS report" src="https://github.com/user-attachments/assets/dc252979-4603-4810-97de-c3211f36e95f" />


# Apple Silicon Benchmarker

Apple Silicon Benchmarker runs bounded, sequential CPU, memory-copy, MLX/Metal, synthetic transformer, quantization, and optional Core ML measurements. It writes machine-readable JSONL plus human-readable JSON and standalone HTML reports. It does not upload results.

## Install with pip

```sh
python -m pip install silicon-bench
silicon-bench-setup  # Apple Silicon macOS: prepare MLX and Core ML
silicon-bench --profile quick --only cpu memory
silicon-bench-report benchmark_raw.jsonl --json summary.json --html summary.html
```

Python 3.12 or newer is required. On Apple Silicon macOS, pip installs NumPy, MLX and Core ML Tools into the selected Python environment. Run `silicon-bench-setup` from that environment before benchmarking: it checks the backends and, if necessary, installs CMake and setuptools and builds missing Core ML native bindings for that Python. The build needs Git, Xcode Command Line Tools, and network access. It can take time. The `apple` extra remains available for compatibility. On other platforms, install the base package and omit the setup command; unavailable hardware workloads are skipped. The package release version is separate from the benchmark suite measurement version recorded in results.

## Run from a fresh clone

On an Apple Silicon Mac, install Homebrew and Xcode Command Line Tools first. Then clone the repo and run `make run`:

```sh
git clone https://github.com/avk-dwvd/silicon-bench.git
cd silicon-bench
make run
```

`make run` installs Homebrew Python 3.14 if needed, creates `.venv314`, installs the package and prepares the same Apple backends for that exact Python, then runs the full standard profile. Each run gets timestamped output paths so existing measurements are not overwritten:

- `results/run-<timestamp>.jsonl`: detailed raw benchmark events
- `results/summary-<timestamp>.json`: parsed human-readable summary
- `results/summary-<timestamp>.html`: standalone HTML summary

When Core ML native bindings are unavailable, setup compiles them locally in a temporary directory and removes the build files afterward. Later `make run` calls reuse the environment. PyTorch is not needed. Core ML is asked to use all compute units, but its public prediction API does not confirm that operations ran on the ANE.

To change output paths, pass Make variables, for example `make run RAW=results/m4pro.jsonl SUMMARY=results/m4pro.json HTML=results/m4pro.html`. The direct CLI supports `--profile quick|standard|thorough`, `--only cpu memory precision`, and `--skip-memory`; `--help` lists all choices. It refuses to replace an existing raw JSONL file unless `--overwrite` is supplied. `make setup` prepares the environment and Core ML bindings without running benchmarks.

The Makefile expects Apple Silicon macOS, Homebrew, Xcode Command Line Tools, Git, and network access for dependency/source downloads. Python dependencies are declared in `pyproject.toml`. No PyTorch, model download, administrator access, account connection, or telemetry is required.

To parse an existing raw file independently:

```sh
silicon-bench-report results/run.jsonl --json results/summary.json --html results/summary.html
```

The benchmark program runs each selected benchmark to completion before starting the next. It flushes each JSONL event immediately. A benchmark failure is recorded and later benchmarks continue; execution status and numerical correctness are separate fields. The raw file contains machine/software metadata, adaptive configuration, timings/statistics, correctness checks, skip reasons, and bounded tracebacks. Known local home and package path prefixes are scrubbed from exported data. Input and output paths must refer to distinct files, including through hard links. Existing JSON and HTML summaries are replaced. The generated Core ML model is stored in a temporary directory and removed after the benchmark.

## Example runs

Browse the [examples directory](https://github.com/avk-dwvd/silicon-bench/tree/main/examples) for sanitized runs, including raw JSONL, JSON summaries, and standalone HTML reports. Directory names identify the chip, memory in GB, and profile, for example `M3pro18thorough`. Download an HTML file and open it locally to view it. Run identifiers and timestamps were replaced with placeholders; benchmark measurements and hardware details were retained. These are workload-specific results, not hardware peak claims.

## Included measurements

- CPU-bound square-root loops in a process pool; throughput includes Python execution, process scheduling, and IPC.
- A multithreaded NumPy byte-copy workload. It reports copy throughput separately from estimated read-plus-write traffic. Buffers are reused, so cache effects may influence the rate; it is not a physical DRAM bandwidth measurement.
- Accelerated CPU/BLAS matrix multiplication through NumPy, using seeded random FP32 inputs and an FP64 sample reference. The active BLAS provider is recorded (NumPy 2.5.4 used Apple Accelerate in the reference environment); thread policy can remain runtime-controlled. This measures the installed BLAS path, not isolated scalar CPU-core FLOPS.
- MLX GPU matrix multiplication, explicitly synchronized with `mx.eval`; `mx.compile` records a lazy cold first call and warm timings. Timings include Python call overhead and device synchronization, rather than kernel-only duration.
- Observed MLX matrix throughput at FP32, FP16, BF16, MXFP8, MXFP4, and affine Q4. Each path is warmed and timed on a large adaptive matrix. FP32 reduced-precision math is disabled. The report gives median, p95, min, max, and standard deviation of synchronized end-to-end samples. The fastest sample is labeled as an observation, never as theoretical hardware peak. A four-result batch timing separately amortizes synchronization while retaining Python and runtime overhead. FP8, FP4, and Q4 use quantized weights with FP32 activations; their dense-equivalent operation counts are not conventional floating-point TFLOPS.
- A small synthetic transformer: full-sequence prefill, a sequential single-token recurrent proxy, and gradient plus SGD update steps. **Decode does not grow an attention context or use a KV cache**, and it is not real LLM decoding. The model uses random weights and is not downloaded; these are workload indicators, not production LLM performance or model quality.
- MLX 4-bit layer quantization with a small inference and output-error measurement. It uses `QuantizedLinear.from_linear` and records the quantized layer type and its weight plus scale/bias storage.
- Core ML generation and prediction of a tiny 128×128 dense-plus-ReLU model. It asks Core ML for `ComputeUnit.ALL`, reports end-to-end prediction latency, and checks output against a NumPy reference. ANE placement remains **unverified** because the public prediction call does not reveal per-operation placement.

## Adaptive sizing and interpretation

`--all` detects OS, architecture, CPU and Apple GPU core counts, installed memory, a best-effort available-memory estimate, and macOS power-source, Low Power Mode, and thermal-state snapshots when available. Missing information remains unavailable. Copy buffer sizes are determined by installed memory and capped at 256 MiB each; the workload skips if the available-memory estimate indicates insufficient headroom. Model sizes may fall back under severe memory pressure. These are safe starting settings, not a thermal guarantee. Close other demanding workloads and keep the Mac ventilated for repeatable results. Activity, power mode, temperature, OS version, package builds, and BLAS thread settings can change results.

MLX/Metal hardware benchmarks require a compatible Apple Silicon Mac and a working MLX install. Other platforms may skip unsupported backends. [The methodology guide](https://avk-dwvd.github.io/silicon-bench/methodology/) documents formulas, timing, validation, cache effects, and comparison limits.

## Privacy

The program runs locally and does not send results anywhere. JSONL, JSON, and HTML outputs omit serial numbers, hardware UUIDs, and environment secrets. Known home and package path prefixes are scrubbed; outputs identify the raw file by its basename. Review local benchmark files before publishing them.

## Troubleshooting

- If `silicon-bench-setup` is not found, check the installed version with `python -m pip show silicon-bench` and check that your virtual environment is active. Setup was added in 1.1.0. Upgrade with `python -m pip install --upgrade silicon-bench`; if pip still cannot see the latest release, try `python -m pip install --no-cache-dir --index-url https://pypi.org/simple/ --upgrade silicon-bench`. Run `python -m silicon_bench.setup` to use that interpreter directly.
- If a Core ML build reports `No module named 'setuptools'`, upgrade to silicon-bench 1.1.1 or newer and rerun `silicon-bench-setup`. The setup command installs this build dependency when needed.

- If make run reports missing Xcode tools, run xcode-select --install, finish the installation, then retry.
- Setup needs network access to install Python packages and, if necessary, fetch Core ML Tools source. If a download fails, rerun `silicon-bench-setup` or `make setup`.
- Core ML native modules are built for the Python environment running setup. Do not copy them between Python versions or architectures.
- If memory is constrained, use --skip-memory and/or select fewer categories with --only. The suite records unsupported or unavailable measurements with a reason.
- Repeated runs use new timestamped raw and report files. Direct CLI use refuses to overwrite an existing raw file unless --overwrite is explicitly selected.

## Tests and contributions

Run portable tests from the repository root:

    python -m unittest discover -s tests

Most unit tests do not require MLX or a GPU. Hardware integration smoke tests automatically run the MLX GPU and Core ML prediction paths when those backends are available, and skip when they are not. They use small workloads and do not assert performance scores. Please include the tested macOS, Python, MLX version, benchmark profile, and sanitized JSONL when reporting a measurement issue. Do not submit unsanitized machine output.

## License

This project is licensed under the [GNU General Public License, version 3](https://github.com/avk-dwvd/silicon-bench/blob/main/LICENSE).

### Documentation

Read the [Silicon Bench documentation](https://avk-dwvd.github.io/silicon-bench/) for the [setup guide](https://avk-dwvd.github.io/silicon-bench/setup/), [benchmark usage](https://avk-dwvd.github.io/silicon-bench/running/), [methodology](https://avk-dwvd.github.io/silicon-bench/methodology/), and contribution guidance.

### Contributing to Documentation

Documentation source files live under `docs/`, and navigation and site configuration live in `mkdocs.yml`. Install MkDocs locally with Homebrew:

```bash
brew install mkdocs
```

Preview changes with `mkdocs serve` and validate them with `mkdocs build --strict`. Submit documentation changes through pull requests. GitHub Actions validates documentation changes on PRs and publishes them automatically when merged into the default branch.

Copyright © 2026 [avk-dwvd](https://github.com/avk-dwvd).

<a href="https://github.com/avk-dwvd"><img width="120" height="120" alt="avk-dwvd" src="https://github.com/user-attachments/assets/49e2d072-c322-42e1-ba2f-fc36fe8724c4" /></a>
