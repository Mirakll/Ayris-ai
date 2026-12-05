"""Tests for instant local quick replies."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ayris.core.events import EventBus
from ayris.core.pipeline import Pipeline
from ayris.nlu.quick_replies import QuickReplies, clean_quick_phrase


def test_clean_quick_phrase() -> None:
    assert clean_quick_phrase("Привет!") == "привет"
    assert clean_quick_phrase("Привет, Айрис!") == "привет"
    assert clean_quick_phrase("Айрис, привет") == "привет"
    assert clean_quick_phrase("Как дела?") == "как дела"
    assert clean_quick_phrase("Ты тут, Айрис?") == "ты тут"
    assert clean_quick_phrase("Спасибо большое!") == "спасибо большое"


@pytest.mark.parametrize("address", ["Айлис", "Хайрис", "Хайлис", "Айлиса"])
def test_purr_with_transcribed_address_does_not_call_the_model(address: str) -> None:
    replies = QuickReplies(entries={"помурчи": "Мур-мур-мур."})
    model = MagicMock()
    pipeline = Pipeline(EventBus(), quick_replies=replies, llm=model)
    result = pipeline.run_text(f"{address}, помурчи!")
    assert result.ok
    assert result.intent == "quick_reply"
    assert result.spoken == "Мур-мур-мур."
    model.complete.assert_not_called()


def test_profile_overrides_and_disables_defaults_without_hiding_new_phrases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resources = tmp_path / "resources"
    resources.mkdir()
    (resources / "quick_replies.json").write_text(
        json.dumps({"привет | здравствуй": "Привет!", "помурчи": "Мур-мур-мур."}),
        encoding="utf-8",
    )
    profile = tmp_path / "profile"
    profile.mkdir()
    target = profile / "quick_replies.json"
    target.write_text(
        json.dumps({"привет": "Привет из профиля!", "здравствуй": ""}), encoding="utf-8"
    )
    monkeypatch.setattr("ayris.nlu.quick_replies.executable_dir", lambda: tmp_path)
    monkeypatch.setattr("ayris.nlu.quick_replies.get_paths", lambda: SimpleNamespace(root=profile))

    replies = QuickReplies()
    assert replies.match("помурчи") == "Мур-мур-мур."
    assert replies.match("привет") == "Привет из профиля!"
    assert replies.match("здравствуй") is None
    assert QuickReplies(path=target).match("помурчи") is None
    assert QuickReplies(entries={}).match("помурчи") is None

    target.write_text(json.dumps({"помурчи": []}), encoding="utf-8")
    replies.reload()
    assert replies.match("помурчи") is None
    assert replies.match("привет") == "Привет!"


def test_quick_replies_matching_single_answer() -> None:
    replies = QuickReplies(
        entries={
            "привет": "Привет!",
            "как дела": "Все отлично!",
        }
    )
    assert replies.match("привет") == "Привет!"
    assert replies.match("Привет, Айрис!") == "Привет!"
    assert replies.match("Айрис, как дела?") == "Все отлично!"
    assert replies.match("неизвестная фраза") is None


def test_quick_replies_synonyms_pipe() -> None:
    replies = QuickReplies(
        entries={
            "привет | здравствуй | добрый день": "Привет!",
            "пока | до свидания": "Пока-пока!",
        }
    )
    assert replies.match("здравствуй") == "Привет!"
    assert replies.match("добрый день, айрис") == "Привет!"
    assert replies.match("до свидания") == "Пока-пока!"
    assert replies.match("пока") == "Пока-пока!"


def test_quick_replies_random_variant() -> None:
    variants = ["Вариант 1", "Вариант 2", "Вариант 3"]
    replies = QuickReplies(entries={"тест": variants})
    answers = {replies.match("тест") for _ in range(50)}
    assert answers.issubset(set(variants))
    assert len(answers) > 1


def test_quick_replies_empty_answers_ignored() -> None:
    replies = QuickReplies(
        entries={
            "привет": "",
            "как дела": [],
            "кто ты": None,
            "спасибо": "Пожалуйста!",
        }
    )
    assert replies.match("привет") is None
    assert replies.match("как дела") is None
    assert replies.match("кто ты") is None
    assert replies.match("спасибо") == "Пожалуйста!"


def test_quick_replies_file_loading_and_reloading(tmp_path: Path) -> None:
    file = tmp_path / "quick_replies.json"
    file.write_text('{"привет": "Привет из файла!"}', encoding="utf-8")

    replies = QuickReplies(path=file)
    assert replies.match("привет") == "Привет из файла!"

    # Update file
    file.write_text('{"привет": "Обновленный ответ!"}', encoding="utf-8")
    replies.reload()
    assert replies.match("привет") == "Обновленный ответ!"


def test_quick_replies_weighted_mapping() -> None:
    replies = QuickReplies(
        entries={
            "привет": {
                "Частый": 90,
                "Редкий": 10,
            }
        }
    )
    samples = [replies.match("привет") for _ in range(500)]
    count_often = samples.count("Частый")
    count_rare = samples.count("Редкий")
    assert count_often > count_rare * 3
    assert count_rare > 0


def test_quick_replies_weighted_percentage_and_objects() -> None:
    replies = QuickReplies(
        entries={
            "пока": {"До свидания": "80%", "Пока": "20%"},
            "как дела": [
                {"text": "Отлично!", "weight": 70},
                {"text": "Потихоньку", "weight": 30},
            ],
        }
    )
    assert replies.match("пока") in {"До свидания", "Пока"}
    assert replies.match("как дела") in {"Отлично!", "Потихоньку"}


def test_pipeline_quick_replies_integration() -> None:
    bus = EventBus()
    replies = QuickReplies(entries={"привет": "Привет! Рада слышать."})
    pipeline = Pipeline(bus, quick_replies=replies)

    result = pipeline.run_text("Привет, Айрис!")
    assert result.ok is True
    assert result.spoken == "Привет! Рада слышать."
    assert result.intent == "quick_reply"


def test_quick_replies_sound_matching() -> None:
    replies = QuickReplies(
        entries={
            "джингл": "sound:wake_word.wav",
            "комбо": {"text": "Лови трек!", "sound": "beat.ogg"},
        }
    )
    item_sound = replies.match_item("джингл")
    assert item_sound is not None
    assert item_sound.sound == "wake_word.wav"
    assert item_sound.text == ""
    assert replies.match("джингл") == "sound:wake_word.wav"

    item_combo = replies.match_item("комбо")
    assert item_combo is not None
    assert item_combo.text == "Лови трек!"
    assert item_combo.sound == "beat.ogg"
    assert replies.match("комбо") == "Лови трек!"


def test_quick_replies_weighted_sound_and_text() -> None:
    replies = QuickReplies(
        entries={
            "монетка": {
                "Орёл": 50,
                "Решка": 40,
                "sound:coin.ogg": 10,
            }
        }
    )
    samples = [replies.match_item("монетка") for _ in range(500)]
    sounds = [s for s in samples if s and s.sound == "coin.ogg"]
    texts = [s for s in samples if s and s.text in {"Орёл", "Решка"}]
    assert len(sounds) > 0
    assert len(texts) > len(sounds) * 3


def test_pipeline_quick_replies_sound_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_lib = MagicMock()
    monkeypatch.setattr(
        "ayris.actions.macros.sounds.runtime.active_sound_library",
        lambda: mock_lib,
    )

    bus = EventBus()
    replies = QuickReplies(
        entries={
            "звук": "sound:wake_word.wav",
            "секрет": {"text": "Вот тебе звук!", "sound": "easter.ogg"},
        }
    )
    pipeline = Pipeline(bus, quick_replies=replies)

    res1 = pipeline.run_text("звук")
    assert res1.ok is True
    assert res1.spoken == ""
    assert res1.intent == "quick_reply"
    mock_lib.preview.assert_called_with("custom:wake_word.wav")

    res2 = pipeline.run_text("секрет")
    assert res2.ok is True
    assert res2.spoken == "Вот тебе звук!"
    assert res2.intent == "quick_reply"
    mock_lib.preview.assert_called_with("custom:easter.ogg")


def test_quick_replies_chat_only() -> None:
    replies = QuickReplies(
        entries={
            "шепот": "chat:Ш-ш-ш, я не буду это озвучивать.",
            "выстрел": {"chat": "*Выстрел*", "sound": "shot.ogg"},
            "тихий": {"text": "Тихий ответ", "silent": True},
        }
    )
    item_whisper = replies.match_item("шепот")
    assert item_whisper is not None
    assert item_whisper.text == "Ш-ш-ш, я не буду это озвучивать."
    assert item_whisper.speak is False

    item_shot = replies.match_item("выстрел")
    assert item_shot is not None
    assert item_shot.text == "*Выстрел*"
    assert item_shot.sound == "shot.ogg"
    assert item_shot.speak is False

    item_silent = replies.match_item("тихий")
    assert item_silent is not None
    assert item_silent.text == "Тихий ответ"
    assert item_silent.speak is False


def test_pipeline_quick_replies_sound_and_chat_only(monkeypatch: pytest.MonkeyPatch) -> None:
    from ayris.core.events import AssistantReplied

    mock_lib = MagicMock()
    monkeypatch.setattr(
        "ayris.actions.macros.sounds.runtime.active_sound_library",
        lambda: mock_lib,
    )

    mock_tts = MagicMock()
    bus = EventBus()
    replies = QuickReplies(
        entries={
            "выстрели": {"chat": "*Выстрел в воздух*", "sound": "shot.ogg"},
        }
    )
    pipeline = Pipeline(bus, tts=mock_tts, quick_replies=replies)

    events: list[AssistantReplied] = []
    bus.subscribe(AssistantReplied, events.append)

    res = pipeline.run_text("выстрели")
    assert res.ok is True
    assert res.spoken == "*Выстрел в воздух*"
    mock_lib.preview.assert_called_with("custom:shot.ogg")
    # Verify TTS was NOT called!
    mock_tts.say.assert_not_called()
    # Verify chat event was announced with spoken=False
    assert len(events) == 1
    assert events[0].text == "*Выстрел в воздух*"
    assert events[0].spoken is False
