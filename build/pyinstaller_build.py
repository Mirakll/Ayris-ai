"""PyInstaller standalone Windows build for Ayris (full runtime + all engines).

Produces ``dist/ayris/ayris.exe`` with ``_internal/`` and beside-exe ``resources/``
and ``design/mockups/`` (plus optional pre-bundled ``models/``) so that
``ayris.core.paths.executable_dir()`` resolves every resource, WebGL UI page,
native AEC DLL, and bundled model directory directly next to the executable.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from build import build_report, nuitka_build, portable_spec, version_info

__all__ = [
    "COLLECT_ALL_PACKAGES",
    "COLLECT_SUBMODULES_PACKAGES",
    "EXCLUDE_MODULES",
    "HIDDEN_IMPORTS",
    "PyInstallerOptions",
    "build_pyinstaller_command",
    "copy_runtime_assets",
    "main",
    "prune_dist",
    "run_build",
    "write_version_file",
]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT_ROOT / "build" / "ayris.manifest"
DEFAULT_ICON = PROJECT_ROOT / "resources" / "icons" / "ayris.ico"

#: Packages whose code, submodules, binaries, and data files must all be bundled.
COLLECT_ALL_PACKAGES: tuple[str, ...] = (
    "PySide6",
    "_sounddevice_data",
    "vosk",
    "openwakeword",
    "onnxruntime",
    "onnx_asr",
    "ctranslate2",
    "faster_whisper",
    "av",
    "piper",
    "llama_cpp",
    "torch",
    "yandex_music",
    "winrt",
    "tzdata",
    "certifi",
    "pycaw",
    "comtypes",
    "pywinauto",
    "uiautomation",
    "keyboard",
    "mss",
    "PIL",
    "psutil",
    "httpx",
    "openai",
    "anthropic",
    "ollama",
    "requests",
    "rapidfuzz",
    "pluggy",
    "pathvalidate",
    "send2trash",
    "screeninfo",
    "tomlkit",
    "pydantic",
    "pydantic_settings",
)

#: Packages where all Python submodules must be discovered despite dynamic imports.
COLLECT_SUBMODULES_PACKAGES: tuple[str, ...] = (
    "ayris",
    "keyring",
    "keyring.backends",
    "win32ctypes",
    "jaraco",
)

#: Additional hidden imports PyInstaller static analysis may miss.
HIDDEN_IMPORTS: tuple[str, ...] = (
    "sqlite3",
    "ctypes.wintypes",
    "multiprocessing",
    "multiprocessing.spawn",
    "multiprocessing.shared_memory",
    "sounddevice",
    "_sounddevice",
    "webrtcvad",
    "_webrtcvad",
    "keyring.backends.Windows",
    "win32ctypes.core",
    "win32ctypes.core.ctypes",
    "win32ctypes.pywin32",
)

#: Dev/test/unrelated tools excluded from the shipped distribution.
EXCLUDE_MODULES: tuple[str, ...] = (
    "pytest",
    "_pytest",
    "mypy",
    "ruff",
    "black",
    "coverage",
    "pre_commit",
    "graphifyy",
    "pptx",
    "rembg",
    "skimage",
    "numba",
    "llvmlite",
    "PyMatting",
    "imageio",
    "tifffile",
    "tree_sitter",
    "IPython",
    "tkinter",
    "playwright",
    "paddle",
    "paddleocr",
    "matplotlib",
    "scipy",
    "sklearn",
)


@dataclass(frozen=True, slots=True)
class PyInstallerOptions:
    """Configuration for a PyInstaller standalone build."""

    project_root: Path = field(default_factory=lambda: PROJECT_ROOT)
    output_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "dist")
    icon: Path | None = field(default_factory=lambda: DEFAULT_ICON)
    manifest: Path = field(default_factory=lambda: MANIFEST)
    models_dir: Path | None = None
    portable: bool = False
    clean: bool = True
    smoke_test: bool = True

    @property
    def entry(self) -> Path:
        return self.project_root / "build" / "ayris.py"

    @property
    def dist_dir(self) -> Path:
        return self.output_dir / "ayris"

    @property
    def exe_path(self) -> Path:
        return self.dist_dir / version_info.EXECUTABLE_NAME

    @property
    def work_dir(self) -> Path:
        return self.output_dir / "pyi_build"


def write_version_file(destination: Path) -> Path:
    """Write a PyInstaller Windows version-resource script from ``build.version_info``."""
    v1, v2, v3, v4 = version_info.version_tuple()
    meta = version_info.metadata()
    content = (
        "# UTF-8\n"
        "VSVersionInfo(\n"
        "  ffi=FixedFileInfo(\n"
        f"    filevers=({v1}, {v2}, {v3}, {v4}),\n"
        f"    prodvers=({v1}, {v2}, {v3}, {v4}),\n"
        "    mask=0x3f,\n"
        "    flags=0x0,\n"
        "    OS=0x40004,\n"
        "    fileType=0x1,\n"
        "    subtype=0x0,\n"
        "    date=(0, 0)\n"
        "  ),\n"
        "  kids=[\n"
        "    StringFileInfo([\n"
        "      StringTable(\n"
        "        '040904B0',\n"
        "        [\n"
        f"          StringStruct('CompanyName', {meta['company']!r}),\n"
        f"          StringStruct('FileDescription', {meta['description']!r}),\n"
        f"          StringStruct('FileVersion', {meta['file_version']!r}),\n"
        "          StringStruct('InternalName', 'ayris'),\n"
        f"          StringStruct('LegalCopyright', {meta['copyright']!r}),\n"
        f"          StringStruct('OriginalFilename', {version_info.EXECUTABLE_NAME!r}),\n"
        f"          StringStruct('ProductName', {meta['app_name']!r}),\n"
        f"          StringStruct('ProductVersion', {meta['product_version']!r}),\n"
        "        ]\n"
        "      )\n"
        "    ]),\n"
        "    VarFileInfo([VarStruct('Translation', [1033, 1200])])\n"
        "  ]\n"
        ")\n"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8")
    return destination


def _rnnoise_binary_args() -> list[str]:
    """Bundle ``rnnoise.dll`` from ``pyrnnoise`` without importing its CLI wrapper."""
    spec = importlib.util.find_spec("pyrnnoise")
    if spec is None or not spec.submodule_search_locations:
        return []
    args: list[str] = []
    for root in spec.submodule_search_locations:
        dll = Path(root) / "rnnoise.dll"
        if dll.is_file():
            args.append(f"--add-binary={dll};.")
            args.append(f"--add-binary={dll};pyrnnoise")
            break
    return args


def build_pyinstaller_command(
    options: PyInstallerOptions,
    *,
    version_file: Path,
) -> list[str]:
    """Build the full ``python -m PyInstaller`` argument list."""
    output_dir = options.output_dir.resolve()
    work_dir = options.work_dir.resolve()
    project_root = options.project_root.resolve()
    args: list[str] = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--onedir",
        "--windowed",
        "--name=ayris",
        "--contents-directory=_internal",
        f"--distpath={output_dir}",
        f"--workpath={work_dir}",
        f"--specpath={work_dir}",
        f"--paths={project_root / 'src'}",
        f"--paths={project_root}",
        f"--version-file={version_file.resolve()}",
    ]
    if options.clean:
        args.append("--clean")
    if options.manifest.is_file():
        args.append(f"--manifest={options.manifest.resolve()}")
    if options.icon is not None and options.icon.is_file():
        args.append(f"--icon={options.icon.resolve()}")

    for pkg in COLLECT_ALL_PACKAGES:
        if importlib.util.find_spec(pkg) is not None:
            args.append(f"--collect-all={pkg}")
    for pkg in COLLECT_SUBMODULES_PACKAGES:
        if importlib.util.find_spec(pkg) is not None:
            args.append(f"--collect-submodules={pkg}")
    for mod in HIDDEN_IMPORTS:
        args.append(f"--hidden-import={mod}")
    for mod in EXCLUDE_MODULES:
        args.append(f"--exclude-module={mod}")

    args.extend(_rnnoise_binary_args())
    args.append(str(options.entry.resolve()))
    return args


def copy_runtime_assets(options: PyInstallerOptions) -> None:
    """Copy beside-exe ``resources/``, Obsidian ``design/mockups/`` and optional ``models/``."""
    dist_dir = options.dist_dir

    # 1. Resources (themes, sounds, prompts, certs, examples, nlu, models catalog, icons, native)
    src_resources = options.project_root / "resources"
    dst_resources = dist_dir / "resources"
    if dst_resources.exists():
        shutil.rmtree(dst_resources)
    shutil.copytree(
        src_resources,
        dst_resources,
        ignore=shutil.ignore_patterns("__pycache__", "benchmarks"),
    )

    # Verify native AEC DLLs inside dist_dir/resources/native
    _verify_and_copy_aec(options.project_root, dist_dir)

    # 2. Design mockups required by Obsidian 2c and WebGL sphere/icosahedron
    mockups_rel = Path("design/mockups")
    for page in (
        "redesign2/2c-obsidian-chat.html",
        "redesign2/_icosa-app.html",
        "home/_sphere.html",
    ):
        src_file = options.project_root / mockups_rel / page
        dst_file = dist_dir / mockups_rel / page
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)

    three_rel = mockups_rel / "redesign" / "sphere" / "vendor"
    src_three = options.project_root / three_rel
    dst_three = dist_dir / three_rel
    if dst_three.exists():
        shutil.rmtree(dst_three)
    shutil.copytree(src_three, dst_three)

    # 3. Pre-bundled offline speech models (optional)
    if options.models_dir is not None and options.models_dir.is_dir():
        dst_models = dist_dir / "models"
        if dst_models.exists():
            shutil.rmtree(dst_models)
        shutil.copytree(
            options.models_dir,
            dst_models,
            ignore=shutil.ignore_patterns("__pycache__", "*.part", "*.part.json"),
        )


def prune_dist(dist_dir: Path) -> int:
    """Remove build-time headers, static ``.lib`` files, type stubs, and unused Qt tools.

    Returns the number of bytes freed.
    """
    internal = dist_dir / "_internal"
    if not internal.is_dir():
        return 0

    freed = 0

    def _drop_path(target: Path) -> None:
        nonlocal freed
        if target.is_dir():
            freed += sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
            shutil.rmtree(target, ignore_errors=True)
        elif target.is_file():
            freed += target.stat().st_size
            target.unlink(missing_ok=True)

    # Static libraries, C++ headers, type stubs, and duplicate root rnnoise.dll
    _drop_path(internal / "rnnoise.dll")
    for rel_dir in (
        "torch/include",
        "torch/testing",
        "torch/_inductor",
        "torch/_dynamo",
        "torch/distributed",
        "torch/onnx",
        "torch/ao",
        "PySide6/metatypes",
        "PySide6/typesystems",
        "PySide6/glue",
        "PySide6/include",
        "PySide6/qml",
        "PySide6/plugins/assetimporters",
        "PySide6/plugins/sceneparsers",
        "piper/hebrew",
    ):
        _drop_path(internal / rel_dir)

    for ext in ("*.lib", "*.pyi"):
        for item in internal.rglob(ext):
            _drop_path(item)

    # Unused Qt6 developer tools and non-Ayris 3D/Charts/Designer modules
    pyside = internal / "PySide6"
    if pyside.is_dir():
        for exe_name in (
            "assistant.exe",
            "designer.exe",
            "linguist.exe",
            "lrelease.exe",
            "lupdate.exe",
            "qmlls.exe",
            "qmlformat.exe",
            "qmllint.exe",
            "pyside6-lupdate.exe",
            "shiboken6.exe",
        ):
            _drop_path(pyside / exe_name)
        # Keep the 6 minimal QML/Quick DLLs required by Qt6WebEngineCore/Widgets.
        _webengine_keep = {
            "Qt6Qml.dll",
            "Qt6QmlMeta.dll",
            "Qt6QmlModels.dll",
            "Qt6QmlWorkerScript.dll",
            "Qt6Quick.dll",
            "Qt6QuickWidgets.dll",
        }
        for pattern in (
            "Qt6Designer*",
            "QtDesigner*",
            "Qt63D*",
            "Qt3D*",
            "Qt6Quick3D*",
            "QtQuick3D*",
            "Qt6Quick*",
            "QtQuick*",
            "Qt6Qml*",
            "QtQml*",
            "Qt6Pdf*",
            "QtPdf*",
            "Qt6Charts*",
            "QtCharts*",
            "Qt6DataVisualization*",
            "QtDataVisualization*",
            "Qt6Graphs*",
            "QtGraphs*",
        ):
            for item in pyside.glob(pattern):
                if item.name in _webengine_keep:
                    continue
                _drop_path(item)

        # Keep only Russian and English translations/WebEngine locales
        translations = pyside / "translations"
        if translations.is_dir():
            for child in translations.iterdir():
                if child.is_file() and not (child.name.endswith(("_ru.qm", "_en.qm", "_en_US.qm"))):
                    _drop_path(child)
            locales = translations / "qtwebengine_locales"
            if locales.is_dir():
                for pak in locales.iterdir():
                    if pak.is_file() and pak.name not in {"ru.pak", "en-US.pak", "en-GB.pak"}:
                        _drop_path(pak)

    return freed


def _verify_and_copy_aec(project_root: Path, dist_dir: Path) -> None:
    """Copy and SHA256-verify SpeexDSP & WebRTC AEC3 DLLs into ``dist_dir/resources/native``."""
    import hashlib
    import json

    from ayris.audio.aec_webrtc import validate_runtime

    speex_rel = Path("resources/native/speexdsp")
    speex_src = project_root / speex_rel
    speex_dst = dist_dir / speex_rel
    manifest = json.loads((speex_src / "manifest.json").read_text(encoding="utf-8"))
    expected = manifest["files"]
    if set(expected) != {"libspeexdsp-1.dll", "LICENSE"}:
        raise RuntimeError("Неверный список SpeexDSP native runtime")
    speex_dst.mkdir(parents=True, exist_ok=True)
    for name in (*expected, "manifest.json"):
        shutil.copy2(speex_src / name, speex_dst / name)
    for name, digest in expected.items():
        if hashlib.sha256((speex_dst / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Не совпадает SHA256 SpeexDSP: {name}")

    webrtc_rel = Path("resources/native/webrtc")
    webrtc_src = project_root / webrtc_rel
    webrtc_dst = dist_dir / webrtc_rel
    webrtc_files = validate_runtime(webrtc_src)
    webrtc_dst.mkdir(parents=True, exist_ok=True)
    for name in (*webrtc_files, "manifest.json"):
        shutil.copy2(webrtc_src / name, webrtc_dst / name)
    validate_runtime(webrtc_dst)


def run_build(options: PyInstallerOptions) -> Path:
    """Execute PyInstaller build, copy assets, write report, and run smoke checks."""
    if importlib.util.find_spec("PyInstaller") is None:
        raise RuntimeError("PyInstaller не установлен в активном окружении.")

    if options.clean:
        for stale in (options.dist_dir, options.work_dir):
            if stale.exists():
                shutil.rmtree(stale)

    options.output_dir.mkdir(parents=True, exist_ok=True)
    version_file = write_version_file(options.output_dir / "ayris_version_info.txt")

    cmd = build_pyinstaller_command(options, version_file=version_file)
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"PyInstaller завершился с кодом {result.returncode}")
    if not options.exe_path.is_file():
        raise RuntimeError(f"Исполняемый файл не найден: {options.exe_path}")

    copy_runtime_assets(options)
    freed = prune_dist(options.dist_dir)
    if freed:
        sys.stdout.write(f"Удалено лишних dev/qt файлов: {build_report.human_size(freed)}\n")
    if options.portable:
        portable_spec.make_portable(options.dist_dir)

    report = build_report.make_report(options.dist_dir)
    build_report.write_report(report, options.output_dir / "build-report.json")
    sys.stdout.write(build_report.render_report(report) + "\n")

    if options.smoke_test:
        ver_res = subprocess.run(
            [str(options.exe_path), "--version"],
            check=False,
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        if ver_res.returncode != 0:
            raise RuntimeError(f"--version завершился с кодом {ver_res.returncode}")

        aec_ok, aec_msg = nuitka_build.aec_smoke_test(
            options.exe_path,
            lambda args, **kw: subprocess.run(args, **kw),  # type: ignore[arg-type,call-overload]
        )
        if not aec_ok:
            raise RuntimeError(aec_msg)
        sys.stdout.write(f"Smoke OK: {aec_msg}\n")

    return options.exe_path


def _parse_args(argv: list[str] | None = None) -> PyInstallerOptions:
    parser = argparse.ArgumentParser(
        prog="build.pyinstaller_build",
        description="Сборка standalone ayris.exe через PyInstaller.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "dist",
        help="Каталог вывода (по умолчанию dist/)",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Каталог предзагруженных моделей для включения рядом с exe",
    )
    parser.add_argument("--portable", action="store_true", help="создать маркер portable-режима")
    parser.add_argument("--no-clean", action="store_true", help="не очищать прошлую сборку")
    parser.add_argument("--skip-smoke-test", action="store_true", help="пропустить smoke-тесты")
    ns = parser.parse_args(argv)
    return PyInstallerOptions(
        output_dir=ns.output_dir,
        models_dir=ns.models_dir,
        portable=ns.portable,
        clean=not ns.no_clean,
        smoke_test=not ns.skip_smoke_test,
    )


def main(argv: list[str] | None = None) -> int:
    options = _parse_args(argv)
    try:
        exe = run_build(options)
    except RuntimeError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    sys.stdout.write(f"Готово: {exe}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
