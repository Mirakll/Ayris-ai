"""Tests for GitHub Releases updater helpers and cleanup script generation."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from ayris.gui.tabs.updates import (
    build_update_cleanup_script,
    parse_github_release,
    verify_file_sha256,
)

pytestmark = pytest.mark.unit


def test_parse_github_release_picks_setup_exe_and_sha256() -> None:
    payload = {
        "tag_name": "v0.2.0",
        "name": "Ayris 0.2.0",
        "body": "Bug fixes",
        "html_url": "https://github.com/Mirakll/Ayris-ai/releases/tag/v0.2.0",
        "published_at": "2026-12-22T10:00:00Z",
        "prerelease": False,
        "assets": [
            {
                "name": "Ayris-Setup-0.2.0-windows-x64.exe.sha256",
                "size": 101,
                "browser_download_url": (
                    "https://github.com/Mirakll/Ayris-ai/releases/download/v0.2.0/"
                    "Ayris-Setup-0.2.0-windows-x64.exe.sha256"
                ),
            },
            {
                "name": "Ayris-Setup-0.2.0-windows-x64.exe",
                "size": 700_000_000,
                "browser_download_url": (
                    "https://github.com/Mirakll/Ayris-ai/releases/download/v0.2.0/"
                    "Ayris-Setup-0.2.0-windows-x64.exe"
                ),
            },
        ],
    }
    release = parse_github_release(payload)
    assert release.version == "0.2.0"
    assert release.asset_name == "Ayris-Setup-0.2.0-windows-x64.exe"
    assert release.asset_size == 700_000_000
    assert release.sha256_url.endswith(".exe.sha256")
    assert release.download_url.endswith(".exe")


def test_verify_file_sha256(tmp_path: Path) -> None:
    sample = tmp_path / "setup.exe"
    data = b"ayris-installer-bytes"
    sample.write_bytes(data)
    good = hashlib.sha256(data).hexdigest()
    assert verify_file_sha256(sample, good) is True
    assert verify_file_sha256(sample, good.upper()) is True
    assert verify_file_sha256(sample, "0" * 64) is False


def test_build_update_cleanup_script_runs_silent_and_cleans_temp(tmp_path: Path) -> None:
    inst = tmp_path / "ayris-update" / "0.2.0" / "Ayris-Setup-0.2.0.exe"
    relaunch = Path(r"C:\Program Files\Ayris\ayris.exe")
    script = build_update_cleanup_script(inst, relaunch_exe=relaunch)
    assert f'start "" /wait "{inst}" /S' in script
    assert f'if exist "{relaunch}" start "" "{relaunch}"' in script
    assert f'del /f /q "{inst}"' in script
    assert f'rmdir /s /q "{inst.parent}"' in script
    assert 'del /f /q "%~f0"' in script
