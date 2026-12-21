"""Unit tests for PyInstaller and NSIS installer build scripts."""

from __future__ import annotations

from pathlib import Path

import pytest
from build import nsis_build, pyinstaller_build, version_info


@pytest.mark.unit
def test_pyinstaller_version_file_contains_metadata(tmp_path: Path) -> None:
    target = pyinstaller_build.write_version_file(tmp_path / "ver.txt")
    text = target.read_text(encoding="utf-8")
    assert version_info.APP_NAME in text
    assert version_info.VERSION in text
    assert version_info.EXECUTABLE_NAME in text


@pytest.mark.unit
def test_pyinstaller_command_includes_required_flags(tmp_path: Path) -> None:
    opts = pyinstaller_build.PyInstallerOptions(output_dir=tmp_path / "out")
    ver_file = pyinstaller_build.write_version_file(tmp_path / "ver.txt")
    cmd = pyinstaller_build.build_pyinstaller_command(opts, version_file=ver_file)
    assert "--onedir" in cmd
    assert "--windowed" in cmd
    assert "--name=ayris" in cmd
    assert "--contents-directory=_internal" in cmd
    assert "--collect-submodules=ayris" in cmd
    assert "--hidden-import=sounddevice" in cmd
    assert "--exclude-module=pytest" in cmd


@pytest.mark.unit
def test_prune_dist_removes_dev_artifacts_and_keeps_runtime(tmp_path: Path) -> None:
    dist_dir = tmp_path / "ayris"
    internal = dist_dir / "_internal"
    (internal / "torch" / "include").mkdir(parents=True)
    (internal / "torch" / "include" / "foo.h").write_bytes(b"x" * 100)
    (internal / "torch" / "lib").mkdir(parents=True)
    (internal / "torch" / "lib" / "torch_cpu.lib").write_bytes(b"y" * 200)
    (internal / "torch" / "lib" / "torch_cpu.dll").write_bytes(b"z" * 300)
    (internal / "rnnoise.dll").write_bytes(b"r" * 50)
    (internal / "pyrnnoise").mkdir(parents=True)
    (internal / "pyrnnoise" / "rnnoise.dll").write_bytes(b"r" * 50)
    (internal / "PySide6" / "translations" / "qtwebengine_locales").mkdir(parents=True)
    (internal / "PySide6" / "translations" / "qtwebengine_locales" / "ru.pak").write_bytes(b"ru")
    (internal / "PySide6" / "translations" / "qtwebengine_locales" / "ml.pak").write_bytes(b"ml")

    freed = pyinstaller_build.prune_dist(dist_dir)
    assert freed >= 352
    assert not (internal / "torch" / "include").exists()
    assert not (internal / "torch" / "lib" / "torch_cpu.lib").exists()
    assert (internal / "torch" / "lib" / "torch_cpu.dll").is_file()
    assert not (internal / "rnnoise.dll").exists()
    assert (internal / "pyrnnoise" / "rnnoise.dll").is_file()
    assert (internal / "PySide6" / "translations" / "qtwebengine_locales" / "ru.pak").is_file()
    assert not (internal / "PySide6" / "translations" / "qtwebengine_locales" / "ml.pak").exists()


@pytest.mark.unit
def test_nsis_command_embeds_version_and_paths(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / version_info.EXECUTABLE_NAME).write_bytes(b"MZ")
    out_file = tmp_path / "setup.exe"
    opts = nsis_build.NsisOptions(dist_dir=dist_dir, output_file=out_file)
    cmd = nsis_build.build_makensis_command(opts, makensis_exe=Path("makensis.exe"))
    joined = " ".join(cmd)
    assert f"/DAPP_VERSION={version_info.VERSION}" in joined
    assert f"/DPRODUCT_VERSION={version_info.numeric_version()}" in joined
    assert f"/DOUT_FILE={out_file.resolve()}" in joined
    assert "/DESTIMATED_SIZE_KB=" in joined
