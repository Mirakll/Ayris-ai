# Ayris

[![CI](https://github.com/Mirakll/Ayris-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Mirakll/Ayris-ai/actions/workflows/ci.yml)
[![Nightly](https://github.com/Mirakll/Ayris-ai/actions/workflows/nightly.yml/badge.svg)](https://github.com/Mirakll/Ayris-ai/actions/workflows/nightly.yml)
[![Release](https://img.shields.io/github/v/release/Mirakll/Ayris-ai?label=release)](https://github.com/Mirakll/Ayris-ai/releases/latest)
[![coverage](https://img.shields.io/badge/coverage-84%25-brightgreen)](https://github.com/Mirakll/Ayris-ai/actions/workflows/nightly.yml)

**Ayris** — русскоязычный голосовой помощник для Windows 10/11 с современным
интерфейсом **Obsidian**, локальным распознаванием и синтезом речи (офлайн-first
с облачными резервами), движком макросов и нодовым редактором команд,
интеграцией LLM (облачные провайдеры и локальные модели) и 3D-аватаром.

## Установка готового приложения

1. Перейдите в раздел [GitHub Releases](https://github.com/Mirakll/Ayris-ai/releases/latest).
2. Скачайте **`Ayris-Setup-0.1.0-windows-x64.exe`** (файл `.sha256` рядом нужен только для проверки целостности).
3. Запустите установщик — он распакует приложение со всеми зависимостями и предустановленными офлайн-моделями речи.
4. При выходе новых версий Ayris сам проверяет обновления в разделе **Настройки → Обновления**, проверяет SHA-256, чисто ставит новую версию поверх старой (профиль, команды и ключи сохраняются) и удаляет временные файлы установки.

## Возможности

- **Интерфейс Obsidian** — перетаскиваемое окно без системной рамки, кнопки свернуть/развернуть/закрыть на главном экране и в настройках, защита элементов UI от случайного выделения мышкой.
- **Темы оформления** — «Тёмная (фиолетовая)», строгая монохромная «Тёмная (чёрно-белая)» с перекраской фона и 3D-икосаэдра, и системная тема.
- **Мастер первого запуска** — компактный frameless-мастер с карточками тем, выбором режима, калибровкой микрофона и обзором возможностей.
- **Голос и звук** — активация по слову (`openWakeWord`, фраза «Айрис»), офлайн-распознавание (`GigaAM v3`, `Vosk`, `faster-whisper`), синтез (`Silero`, `Piper`), шумоподавление (`RNNoise`), эхокомпенсация (`WebRTC AEC3` / `SpeexDSP`) и облачные фоллбеки (Яндекс SpeechKit и др.).
- **ИИ / LLM** — режимы «Команды», «Гибрид» и «ИИ»; поддержка облачных провайдеров (Gemini, YandexGPT, OpenAI, Anthropic, OpenRouter, DeepSeek, GigaChat), локальных движков (`llama.cpp`, `Ollama`, `LM Studio`) и **своего OpenAI-совместимого сервера** (`custom`). Локальные и LAN-серверы (`127.0.0.1`, `localhost`, `::1`, `192.168.*`, `10.*`) работают **без API-ключа**.
- **Команды и автоматизация** — библиотека команд, визуальный нодовый редактор, работа с файлами/приложениями/браузером/буфером/экраном/OCR, таймеры и профили.
- **Яндекс Музыка** — прямое потоковое воспроизведение, управление «Моей волной» и виджет плеера.

## Требования

- Windows 10 (64-bit) или Windows 11 (22H2+)
- 4 ГБ RAM минимум (16 ГБ для локальных языковых моделей)
- Для запуска из исходников: Python 3.11 или 3.12

## Установка для разработки

```powershell
git clone https://github.com/Mirakll/Ayris-ai.git
cd Ayris-ai
py -3.12 -m venv _tools\venv
_tools\venv\Scripts\activate
pip install -e ".[dev]"
bash scripts/install_hooks.sh
```

> Хуки git зовут `scripts/check.sh` — `pre-commit` запускает `--lint`, `pre-push` весь набор.
> Не используйте `pre-commit install` на путях с кириллицей: он вписывает абсолютный путь
> к Python в кодировке консоли.

Дополнительные группы зависимостей (`pip install -e ".[dev,<group>]"`):

| Группа | Что даёт |
| --- | --- |
| `cuda` | GPU-ускорение faster-whisper и llama.cpp |
| `ocr` | дополнительное распознавание текста (PaddleOCR) |
| `games` | глобальные хоткеи в полноэкранных играх (драйвер Interception) |
| `web` | браузерная автоматизация |
| `llm-local` | встроенный движок `llama.cpp` |
| `tts-extra` | клонирование голоса Coqui XTTS v2 |
| `wake-extra` | слово активации через Porcupine |
| `build` | сборка дистрибутива |

## Запуск

```powershell
python -m ayris
```

| Аргумент | Назначение |
| --- | --- |
| `--minimized` | запуск без показа окна настроек |
| `--profile PATH` | папка профиля вместо `%APPDATA%\Ayris` (также через переменную `AYRIS_PROFILE`) |
| `--log-level LEVEL` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` |
| `--portable` | хранить профиль рядом с исполняемым файлом |
| `--no-console-log` | не дублировать логи в консоль |

Данные пользователя лежат в `%APPDATA%\Ayris` (или в `AYRIS_PROFILE`): `config.toml`, `ayris.db`, `logs/`, `models/`.

## Проверки

```bash
bash scripts/check.sh                        # все проверки: линтеры + тесты + окружение
bash scripts/check.sh --lint                 # ruff / black / mypy / пины / smoke / секреты
bash scripts/check.sh tests/unit/test_x.py   # линтеры и один тест-файл
bash scripts/check.sh --fmt                  # автоформатирование black
```

## Сборка дистрибутива и NSIS-установщика

Standalone-приложение собирается через PyInstaller, установщик — через NSIS 3.x:

```powershell
python -m build.pyinstaller_build --output-dir dist --models-dir _tools\models-ci
python -m build.nsis_build --dist-dir dist\ayris --output dist\Ayris-Setup-0.1.0-windows-x64.exe
```

Полное описание архитектуры — в `AYRIS_SPEC.md`, история и карта работ — в `AYRIS_ROADMAP.md`.

## Лицензия

MIT — см. `LICENSE`.
