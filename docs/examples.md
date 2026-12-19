# Example runs

Browse the [examples directory](https://github.com/avk-dwvd/silicon-bench/tree/main/examples) for sanitized benchmark runs. Each subdirectory is named `<chip-name><memory-in-GB><profile>`, such as `M4pro24standard` or `M4pro24thorough`, and contains the raw JSONL events and matching JSON and HTML summaries. Download an HTML file and open it locally in a browser to view the report.

## Comparison of recorded runs

These are historical **measurement suite 1.1.0** results from the checked-in examples. Values are medians from one run each, not peak specifications. The CPU matrix size is 768 × 768; the precision matrix size is 4096 × 4096. CPU values use the older all-ones workload, and MLX values use the older per-call synchronized timing. They should not be directly compared with newly generated runs using the updated workloads.

| Machine and profile | CPU BLAS (GFLOPS) | MLX FP32 (TFLOPS) | MLX FP16 (TFLOPS) | MLX BF16 (TFLOPS) | MLX affine Q4 (dense-equivalent TFLOPS) |
| --- | ---: | ---: | ---: | ---: | ---: |
| M3 Pro 18 GB, standard | 1,737.1 | 5.15 | 5.91 | 5.91 | 4.82 |
| M3 Pro 18 GB, thorough | 1,729.2 | 5.13 | 5.91 | 5.91 | 4.82 |
| M4 Pro 24 GB, standard | 3,394.7 | 5.36 | 6.04 | 6.04 | 4.86 |
| M4 Pro 24 GB, thorough | 3,289.5 | 5.36 | 6.05 | 6.05 | 4.87 |

The Q4 path uses quantized weights with FP32 activations; its operation count is dense-equivalent. Dequantization, kernel choice, and dispatch/synchronization overhead may outweigh reduced weight traffic at this matrix size. These runs alone do not establish which factor caused the difference. The older memory-copy buffers also differed between runs, so their memory rates are not included in this comparison.

Run identifiers and timestamps were replaced with placeholders; benchmark measurements and hardware/software details were retained. Treat the results as workload-specific observations, not theoretical hardware peak claims. See the [methodology](methodology.md) for timing, correctness checks, and comparison limits.

To generate your own summaries from a downloaded raw example:

```sh
silicon-bench-report benchmark_raw.jsonl --json summary.json --html summary.html
```
