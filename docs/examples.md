# Example run: M4 Pro with 24 GB memory

This sanitized standard-profile run contains all eight benchmark categories. It is an example of the suite's output and does not represent a theoretical hardware peak or guarantee results on another machine.

- [Raw benchmark events (JSONL)](https://github.com/avk-dwvd/silicon-bench/blob/main/examples/M4pro24/benchmark_raw.jsonl)
- [JSON summary](https://github.com/avk-dwvd/silicon-bench/blob/main/examples/M4pro24/benchmark_report.json)
- [Standalone HTML report](https://github.com/avk-dwvd/silicon-bench/blob/main/examples/M4pro24/report.html) — download the file from GitHub and open it locally in a browser.

The JSON and HTML reports were regenerated from the sanitized JSONL. Run identifiers and timestamps were replaced with placeholders; the workload measurements and hardware/software details were retained. The results include synthetic transformer workloads, and Core ML execution on the ANE was not verified. See the [methodology](methodology.md) for timing, correctness checks, and comparison limits.

To generate your own summaries from the raw example after downloading it:

```sh
silicon-bench-report benchmark_raw.jsonl --json summary.json --html summary.html
```
