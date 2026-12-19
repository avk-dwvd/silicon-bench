# Running Benchmarks

## Run the suite

After [installing the package](setup.md), run:

```sh
silicon-bench --profile quick --only cpu memory
```

Use `silicon-bench --help` and `silicon-bench-report --help` for the current options. The package requires Python 3.12 or newer. On Apple Silicon, run `silicon-bench-setup` in the same environment to prepare MLX and Core ML Tools.

For the source checkout's full native setup and timestamped outputs, run `make run` from the repository root; `make setup` prepares that environment without benchmarking.

## Workloads and options

`--only` accepts one or more of these categories:

- `cpu`: square-root work in a process pool.
- `memory`: multithreaded NumPy byte copying.
- `cpu-matmul`: NumPy/BLAS matrix multiplication.
- `mlx-matmul`: MLX/Metal matrix multiplication and compile timing.
- `precision`: MLX dense and quantized precision paths.
- `transformer`: a small synthetic transformer’s prefill, recurrent decode proxy, and training/update work.
- `quantization`: MLX 4-bit layer quantization and output-error measurement.
- `coreml`: generated Core ML model prediction.

Options supported by `silicon-bench`:

| Option | Purpose |
| --- | --- |
| `--all` | Run every supported benchmark (the default). Cannot be combined with `--only`. |
| `--only CATEGORY [CATEGORY ...]` | Select categories listed above. |
| `--profile quick\|standard\|thorough` | Set measurement duration; default is `standard`. |
| `--output PATH` | Write detailed JSONL; default `benchmark_raw.jsonl`. Existing files are protected unless `--overwrite` is used. |
| `--report PATH` | Write JSON summary; default `benchmark_report.json`. |
| `--html PATH` | Also write a standalone HTML summary. |
| `--skip-ane` | Skip the Core ML prediction attempt. |
| `--skip-memory` | Skip the memory-copy benchmark. |
| `--overwrite` | Replace an existing raw JSONL output. |
| `--verbose` | Print progress as benchmarks start. |
| `--version` | Print the benchmark suite version. |

Examples:

```sh
# Short CPU and memory run
silicon-bench --profile quick --only cpu memory

# Standard run excluding MLX and Core ML categories
silicon-bench --only cpu memory cpu-matmul

# Save to explicitly named files
silicon-bench --only cpu --output results/cpu.jsonl \
  --report results/cpu-summary.json --html results/cpu-summary.html

# Summarize an existing raw run independently
silicon-bench-report results/run.jsonl \
  --json results/summary.json --html results/summary.html
```

The Makefile supports output overrides too, for example:

```sh
make run RAW=results/m4pro.jsonl SUMMARY=results/m4pro.json HTML=results/m4pro.html
```

## Example output

See the [sanitized example runs](examples.md) for raw JSONL files and matching JSON and HTML reports.

## Results and interpretation

Input, JSON, and HTML paths must refer to different files, including hard links. Existing raw JSONL is protected unless `--overwrite` is supplied; JSON and HTML output files are replaced. A generated Core ML model is held in a temporary directory and removed after its benchmark.

Raw JSONL records machine and software metadata, configuration, per-benchmark timings and statistics, correctness results, skip reasons, and bounded tracebacks. JSON and optional HTML are summaries of those events. A benchmark error is recorded and later benchmarks continue; execution status and numerical correctness are separate. The command returns a failure status if any benchmark has an error or failed correctness.

On macOS, the run-start metadata records an unambiguous Apple GPU core count, AC/battery source, Low Power Mode, and thermal state when available. These are snapshots; unavailable readings remain null. Memory-copy buffer sizes are based on installed RAM and the workload skips if its available-memory preflight indicates insufficient headroom.

Treat measurements as workload-specific observations. They include framework, Python, scheduling, and synchronization overhead as described in the [methodology](methodology.md). They are not hardware peak ratings.

## Limitations and troubleshooting

- MLX/Metal workloads need Apple Silicon with a working MLX installation; unsupported backends may be skipped elsewhere.
- The transformer uses random weights; decode is a recurrent single-token proxy without growing attention context or a KV cache. It is not real LLM decoding or a model-quality test.
- Core ML requests `ComputeUnit.ALL`, but per-operation ANE placement remains unverified.
- Memory buffers are reused and may benefit from cache effects; reported traffic is not a physical DRAM bandwidth measurement.
- If memory is constrained, use `--skip-memory` or select fewer categories with `--only`.
- Use a new `--output` path for repeated direct CLI runs, or deliberately pass `--overwrite`.
