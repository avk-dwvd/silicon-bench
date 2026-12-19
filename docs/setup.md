# Setup

## Supported platform

The project’s full `make setup` and `make run` workflow expects an Apple Silicon Mac running macOS. It requires Homebrew, Xcode Command Line Tools, Git, and network access to download dependencies and Core ML Tools source. The benchmark script itself can run on other systems; unsupported MLX or Core ML workloads are skipped when their backends are unavailable.

## Install from PyPI

Python 3.12 or newer is required. On Apple Silicon macOS, install the package and prepare its backends in the same Python environment:

```sh
python -m pip install silicon-bench
silicon-bench-setup
silicon-bench --profile quick --only cpu
```

Pip installs NumPy, MLX and Core ML Tools on Apple Silicon. The setup command checks their imports and builds missing Core ML native bindings for the interpreter that runs the command. When a build is needed it installs CMake and setuptools into that environment and requires Git, Xcode Command Line Tools, Python headers and library, and network access. The temporary source and build files are removed afterward. Setup can take time and can be rerun; it skips the build if native bindings already work.

Use an activated virtual environment so `python`, `pip` and `silicon-bench-setup` refer to the same installation. To choose an interpreter explicitly, run `python -m silicon_bench.setup` with that interpreter. The `apple` extra is retained for compatibility. On other platforms install the base package and skip Apple setup; unavailable hardware workloads are reported as skipped. `silicon-bench --help` and `silicon-bench-report --help` list the installed commands.

## Source setup with native Core ML bindings

1. Install [Homebrew](https://brew.sh/) and Xcode Command Line Tools. If the latter are missing, run:

   ```sh
   xcode-select --install
   ```

2. Clone the repository:

   ```sh
   git clone https://github.com/avk-dwvd/silicon-bench.git
   cd silicon-bench
   ```

3. Prepare the benchmark environment:

   ```sh
   make setup
   ```

   The Makefile installs Homebrew Python 3.14 if needed, creates `.venv314`, installs the project into it, and invokes the same setup command as the pip workflow. It builds Core ML native bindings for that Python if needed.

4. Run a short benchmark as a functional check:

   ```sh
   .venv314/bin/python benchmark_mlx.py --profile quick --only cpu
   ```

   This creates `benchmark_raw.jsonl` and `benchmark_report.json` in the current directory. Choose a different `--output` path if that raw file already exists.

No PyTorch installation, model download, administrator access, account connection, or telemetry is required. Core ML Tools’ public prediction API does not confirm that operations ran on the ANE.

## Troubleshooting

- If `silicon-bench-setup` is not found, first activate the intended virtual environment and run `python -m pip show silicon-bench`. The setup command was introduced in version 1.1.0. Upgrade with `python -m pip install --upgrade silicon-bench`. If pip does not see the latest release, retry without its cached index using `python -m pip install --no-cache-dir --index-url https://pypi.org/simple/ --upgrade silicon-bench`. Alternatively, run `python -m silicon_bench.setup` with the intended interpreter once it is upgraded.
- If the Core ML build reports `No module named 'setuptools'`, upgrade to silicon-bench 1.1.1 or newer and rerun `silicon-bench-setup`. The command installs setuptools and CMake before building missing bindings.

- If setup reports missing Xcode tools, run `xcode-select --install`, finish installation, then retry.
- Setup needs network access to install Python packages and fetch the Core ML Tools 9.0 source. Retry `silicon-bench-setup` or `make setup` if a download fails.
- Native Core ML modules are built for the interpreter running setup and the current architecture; do not copy them between Python versions or architectures.
- The Makefile stops on non-Apple-Silicon or non-macOS systems. You can use the installed commands there, but hardware-specific backends may be skipped.
