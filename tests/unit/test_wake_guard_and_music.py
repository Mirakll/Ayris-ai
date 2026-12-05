from types import SimpleNamespace

import pytest

from ayris.actions.media.ym_player import handle_music_command
from ayris.core.events import EventBus, TtsFinished, TtsStarted, WakeWordDetected
from ayris.core.pipeline import _WAKE_PREFIX_RE, Pipeline

pytestmark = pytest.mark.unit


def test_wake_prefix_regex():
    assert (
        _WAKE_PREFIX_RE.sub("", "айрис создай папку на рабочем столе").strip()
        == "создай папку на рабочем столе"
    )
    assert _WAKE_PREFIX_RE.sub("", "айрист открой телеграм").strip() == "открой телеграм"
    assert _WAKE_PREFIX_RE.sub("", "эй айрис, какая погода").strip() == "какая погода"
    assert _WAKE_PREFIX_RE.sub("", "привет айрис включи музыку").strip() == "включи музыку"
    assert _WAKE_PREFIX_RE.sub("", "айрис").strip() == ""
    assert _WAKE_PREFIX_RE.sub("", "айрист").strip() == ""


@pytest.mark.parametrize("address", ["айрет", "айри", "айрит", "айрист", "айрыс", "Ayris"])
def test_misheard_address_before_wave_is_removed(address):
    assert _WAKE_PREFIX_RE.sub("", f"{address}, включи мою волну").strip() == "включи мою волну"


def test_pipeline_tts_acoustic_echo_guard(request):
    bus = EventBus()
    p = Pipeline(bus)
    request.addfinalizer(p.close)
    p.attach()

    # 1. Initially not playing
    assert not p._is_tts_playing

    # 2. TTS starts
    bus.publish(TtsStarted(text="Привет", engine="mock", duration_estimate_ms=1000, request_id="1"))
    assert p._is_tts_playing

    # 3. Wake word during TTS should be suppressed
    p._on_wake_word(WakeWordDetected(phrase="айрис", confidence=0.9, engine="porcupine"))
    # Pipeline should NOT have entered listening/active
    assert p.state.value == "idle"

    # 4. PTT should NOT be suppressed
    p._on_wake_word(WakeWordDetected(phrase="<ptt>", confidence=1.0, engine="keyboard"))
    assert p.state.value == "listening"
    p.cancel()

    # 5. TTS finishes
    bus.publish(TtsFinished(reason="completed", text="Привет", request_id="1"))
    assert not p._is_tts_playing

    # 6. Wake word immediately (<0.6s) is suppressed by cooldown
    p._on_wake_word(WakeWordDetected(phrase="айрис", confidence=0.9, engine="porcupine"))
    assert p.state.value == "idle"


def test_music_wave_vs_song_distinction(monkeypatch):
    from ayris.actions.media import ym_player

    calls = []
    track = SimpleNamespace(label="Тест — Волна")
    player = SimpleNamespace(
        play_wave=lambda preset: calls.append(("wave", preset)) or track,
        play_track=lambda query, **_kwargs: calls.append(("track", query)) or track,
    )
    monkeypatch.setattr(ym_player, "get_ym_player", lambda: player)
    # Wave command
    matched_wave, _, _, _ = handle_music_command("включи мою волну")
    assert matched_wave

    # Song command named 'волна'
    matched_song, text, _, _ = handle_music_command("включи песню волна")
    assert matched_song
    # Should say 'Включаю: ...' rather than starting generic wave
    assert "Включаю:" in text
    assert calls == [("wave", ""), ("track", "волна")]
