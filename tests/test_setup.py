import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from silicon_bench import setup


class SetupTests(unittest.TestCase):
    def test_other_platforms_stop_before_installing(self):
        with (
            mock.patch.object(setup.sys, "platform", "linux"),
            mock.patch.object(setup, "run") as run,
        ):
            with self.assertRaisesRegex(RuntimeError, "Apple Silicon"):
                setup.setup()
            run.assert_not_called()

    def test_installs_in_active_environment_before_checking_bindings(self):
        with (
            mock.patch.object(setup.sys, "platform", "darwin"),
            mock.patch.object(setup.platform, "machine", return_value="arm64"),
            mock.patch.object(setup, "run") as run,
            mock.patch.object(setup, "native_bindings_work", return_value=True),
            mock.patch.object(setup, "build_native_bindings") as build,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            setup.setup()
        self.assertEqual(
            run.call_args_list[0].args[0][:4], [sys.executable, "-m", "pip", "install"]
        )
        self.assertIn("coremltools==9.0", run.call_args_list[0].args[0])
        self.assertEqual(run.call_args_list[1].args[0][:2], [sys.executable, "-c"])
        build.assert_not_called()

    def test_missing_bindings_install_build_tools_then_build(self):
        with (
            mock.patch.object(setup.sys, "platform", "darwin"),
            mock.patch.object(setup.platform, "machine", return_value="arm64"),
            mock.patch.object(setup, "run") as run,
            mock.patch.object(setup, "native_bindings_work", return_value=False),
            mock.patch.object(setup, "build_native_bindings") as build,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            setup.setup()
        self.assertEqual(
            run.call_args_list[-1].args[0],
            [sys.executable, "-m", "pip", "install", "cmake", "setuptools"],
        )
        build.assert_called_once_with()

    def test_native_build_uses_active_python_and_removes_temporary_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "site-packages" / "coremltools"
            package.mkdir(parents=True)
            (package / "__init__.py").touch()
            include = root / "include"
            include.mkdir()
            libdir = root / "lib"
            libdir.mkdir()
            (
                libdir
                / f"libpython{sys.version_info.major}.{sys.version_info.minor}.dylib"
            ).touch()
            python = root / "bin" / "python"
            python.parent.mkdir()
            (python.parent / "cmake").touch()
            commands = []

            def fake_run(args, **kwargs):
                commands.append(args)
                if args[:2] == ["git", "clone"]:
                    source = Path(args[-1])
                    (source / "coremltools").mkdir(parents=True)
                    for name in setup.NATIVE_MODULES:
                        (source / "coremltools" / name).write_text("built")

            spec = mock.Mock(origin=str(package / "__init__.py"))
            with (
                mock.patch.object(setup.sys, "executable", str(python)),
                mock.patch.object(setup.shutil, "which", return_value="/usr/bin/tool"),
                mock.patch.object(setup.importlib.util, "find_spec", return_value=spec),
                mock.patch.object(
                    setup.sysconfig, "get_path", return_value=str(include)
                ),
                mock.patch.object(
                    setup.sysconfig, "get_config_var", return_value=str(libdir)
                ),
                mock.patch.object(setup, "native_bindings_work", return_value=True),
                mock.patch.object(setup, "run", side_effect=fake_run),
            ):
                setup.build_native_bindings()
            self.assertIn(f"-DPYTHON_EXECUTABLE={python}", commands[2])
            self.assertTrue(
                all(
                    (package / name).read_text() == "built"
                    for name in setup.NATIVE_MODULES
                )
            )
            self.assertFalse(Path(commands[1][-1]).exists())

    def test_setup_failure_has_nonzero_cli_status(self):
        with (
            mock.patch.object(sys, "argv", ["silicon-bench-setup"]),
            mock.patch.object(
                setup, "setup", side_effect=subprocess.CalledProcessError(1, "pip")
            ),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(setup.main(), 1)


if __name__ == "__main__":
    unittest.main()
