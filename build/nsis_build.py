"""Compile the Windows NSIS installer from the built standalone distribution."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from build import version_info

__all__ = [
    "NsisOptions",
    "build_makensis_command",
    "find_makensis",
    "main",
    "run_nsis_build",
]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NSIS_SCRIPT = PROJECT_ROOT / "build" / "nsis_installer.nsi"
DEFAULT_ICON = PROJECT_ROOT / "resources" / "icons" / "ayris.ico"
DEFAULT_LICENSE = PROJECT_ROOT / "LICENSE"

_MAKENSIS_CANDIDATES: tuple[Path, ...] = (
    Path(r"C:\Program Files (x86)\NSIS\makensis.exe"),
    Path(r"C:\Program Files\NSIS\makensis.exe"),
)


@dataclass(frozen=True, slots=True)
class NsisOptions:
    """Parameters for building the NSIS setup executable."""

    dist_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "dist" / "ayris")
    output_file: Path = field(
        default_factory=lambda: PROJECT_ROOT
        / "dist"
        / f"Ayris-Setup-{version_info.VERSION}-windows-x64.exe"
    )
    script: Path = field(default_factory=lambda: NSIS_SCRIPT)
    icon: Path = field(default_factory=lambda: DEFAULT_ICON)
    license_file: Path = field(default_factory=lambda: DEFAULT_LICENSE)
    makensis: Path | None = None


def find_makensis(explicit: Path | None = None) -> Path:
    """Locate ``makensis.exe`` on PATH or in standard NSIS installation folders."""
    if explicit is not None:
        if explicit.is_file():
            return explicit
        raise RuntimeError(f"makensis.exe не найден по указанному пути: {explicit}")

    from_path = shutil.which("makensis") or shutil.which("makensis.exe")
    if from_path:
        return Path(from_path)

    for candidate in _MAKENSIS_CANDIDATES:
        if candidate.is_file():
            return candidate

    raise RuntimeError(
        "NSIS (makensis.exe) не найден. Установите NSIS: winget install --id NSIS.NSIS"
    )


def _dir_size_kb(folder: Path) -> int:
    total_bytes = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
    return max(1, total_bytes // 1024)


def build_makensis_command(options: NsisOptions, *, makensis_exe: Path) -> list[str]:
    """Compose the ``makensis.exe`` CLI invocation with metadata defines."""
    size_kb = _dir_size_kb(options.dist_dir)
    return [
        str(makensis_exe),
        "/INPUTCHARSET",
        "UTF8",
        f"/DAPP_NAME={version_info.APP_NAME}",
        f"/DAPP_VERSION={version_info.VERSION}",
        f"/DPRODUCT_VERSION={version_info.numeric_version()}",
        f"/DCOMPANY={version_info.COMPANY}",
        f"/DCOPYRIGHT={version_info.COPYRIGHT}",
        f"/DDESCRIPTION={version_info.DESCRIPTION}",
        f"/DDIST_DIR={options.dist_dir.resolve()}",
        f"/DOUT_FILE={options.output_file.resolve()}",
        f"/DICON_FILE={options.icon.resolve()}",
        f"/DLICENSE_FILE={options.license_file.resolve()}",
        f"/DESTIMATED_SIZE_KB={size_kb}",
        str(options.script.resolve()),
    ]


def run_nsis_build(options: NsisOptions) -> Path:
    """Compile the NSIS installer and verify the resulting ``.exe`` exists."""
    if not options.dist_dir.is_dir():
        raise RuntimeError(f"Каталог сборки не найден: {options.dist_dir}")
    if not (options.dist_dir / version_info.EXECUTABLE_NAME).is_file():
        raise RuntimeError(
            f"Исполняемый файл не найден в {options.dist_dir}: {version_info.EXECUTABLE_NAME}"
        )
    if not options.script.is_file():
        raise RuntimeError(f"Скрипт NSIS не найден: {options.script}")
    if not options.icon.is_file():
        raise RuntimeError(f"Иконка не найдена: {options.icon}")
    if not options.license_file.is_file():
        raise RuntimeError(f"Файл лицензии не найден: {options.license_file}")

    makensis_exe = find_makensis(options.makensis)
    options.output_file.parent.mkdir(parents=True, exist_ok=True)
    if options.output_file.exists():
        options.output_file.unlink()

    cmd = build_makensis_command(options, makensis_exe=makensis_exe)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run(cmd, check=False, env=env)
    if result.returncode != 0:
        raise RuntimeError(f"makensis завершился с кодом {result.returncode}")
    if not options.output_file.is_file():
        raise RuntimeError(f"Установщик не создан: {options.output_file}")
    return options.output_file


def _parse_args(argv: list[str] | None = None) -> NsisOptions:
    parser = argparse.ArgumentParser(
        prog="build.nsis_build",
        description="Сборка NSIS-установщика Ayris для Windows x64.",
    )
    parser.add_argument(
        "--dist-dir",
        type=Path,
        default=PROJECT_ROOT / "dist" / "ayris",
        help="Каталог готовой сборки dist/ayris",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "dist" / f"Ayris-Setup-{version_info.VERSION}-windows-x64.exe",
        help="Путь к выходному установщику .exe",
    )
    parser.add_argument(
        "--makensis",
        type=Path,
        default=None,
        help="Явный путь к makensis.exe",
    )
    ns = parser.parse_args(argv)
    return NsisOptions(
        dist_dir=ns.dist_dir,
        output_file=ns.output,
        makensis=ns.makensis,
    )


def main(argv: list[str] | None = None) -> int:
    options = _parse_args(argv)
    try:
        installer = run_nsis_build(options)
    except RuntimeError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    size_mb = installer.stat().st_size / (1024 * 1024)
    sys.stdout.write(f"NSIS-установщик готов: {installer} ({size_mb:.1f} MiB)\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
