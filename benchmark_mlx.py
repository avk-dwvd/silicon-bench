"""Compatibility entry point; the implementation lives in silicon_bench."""

from silicon_bench.benchmark_mlx import main

if __name__ == "__main__":
    raise SystemExit(main())
