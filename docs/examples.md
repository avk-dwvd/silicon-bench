# Example runs

Browse the [examples directory](https://github.com/avk-dwvd/silicon-bench/tree/main/examples) for sanitized benchmark runs. Each machine has its own subdirectory with the raw JSONL events and matching JSON and HTML summaries. Download an HTML file and open it locally in a browser to view the report.

Run identifiers and timestamps were replaced with placeholders; benchmark measurements and hardware/software details were retained. Treat the results as workload-specific observations, not theoretical hardware peak claims. See the [methodology](methodology.md) for timing, correctness checks, and comparison limits.

To generate your own summaries from a downloaded raw example:

```sh
silicon-bench-report benchmark_raw.jsonl --json summary.json --html summary.html
```
