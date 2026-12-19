# Silicon Bench

Silicon Bench is a local, bounded benchmark suite for Apple Silicon. It runs workloads sequentially and produces detailed JSONL data plus JSON and optional standalone HTML summaries.

The suite measures CPU process-pool math, memory copying, accelerated CPU matrix multiplication, MLX/Metal matrix and precision throughput, synthetic transformer work, MLX 4-bit quantization, and optional Core ML prediction. These measurements help compare workload-specific behavior across runs; they are not theoretical hardware peak claims.

For a quick start with Python 3.12 or newer:

```sh
python -m pip install silicon-bench
silicon-bench --profile quick --only cpu memory
```

On Apple Silicon, run `silicon-bench-setup` after installation to prepare MLX and Core ML in that Python environment. See the [setup guide](setup.md) for prerequisites. Unsupported hardware workloads are skipped with a reason.

Choose a guide to get started:

- [Setup](setup.md)
- [Running Benchmarks](running.md)
- [Methodology](methodology.md)
- [Example runs](examples.md)
- [Contributing](contributing.md)

[View the source on GitHub](https://github.com/avk-dwvd/silicon-bench).

The project is distributed under the [GNU General Public License, version 3](https://github.com/avk-dwvd/silicon-bench/blob/main/LICENSE).
