# Сборка Windows

`ayris.manifest` фиксирует безопасный запуск `asInvoker`, `uiAccess=false` и
Per-Monitor DPI Awareness v2. При сборке Nuitka его нужно передать линкеру как
ресурс приложения (resource type `RT_MANIFEST`, id `1`), либо внедрить в готовый
`ayris.exe` штатным `mt.exe -manifest build\ayris.manifest
-outputresource:dist\ayris.exe;#1`. Задача 71 должна выполнять этот шаг после
Nuitka и до подписи бинарника; `utils/dpi.py` остаётся страховкой запуска из исходников.

## Локальная сборка

Движок llama.cpp вшивается в дистрибутив — локальная модель работает из коробки,
без Ollama и отдельного `llama-server.exe`. Значит, сборочное окружение обязано
его нести. CPU-колеса `llama-cpp-python` нет на PyPI (там только sdist, который
пришлось бы компилировать), поэтому ставим его с готового индекса:

```
pip install -e ".[build]" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python -m build.nuitka_build --output-dir dist
```

`build.nuitka_build` до запуска Nuitka проверяет, что и Nuitka, и движок
`llama_cpp` на месте, и без них останавливается с понятным сообщением (коды
возврата 2 и 3). Веса моделей (GGUF) в сборку не входят — они всегда качаются по
требованию через менеджер моделей. То же самое делает `.github/workflows/release.yml`.

## Экспериментальный SpeexDSP AEC

`resources/native/speexdsp/` содержит Windows x64 UCRT DLL SpeexDSP 1.2.1,
BSD-3-Clause LICENSE и manifest с происхождением и SHA256. `copy_aec_runtime()`
явно копирует все три файла в этот же относительный каталог дистрибутива:
копирование data-dir в Nuitka само по себе не гарантирует включение DLL.
Неверный хэш, отсутствие runtime или повреждённая копия останавливают сборку.

После сборки выполняются `--version` и `--aec-self-test`. Второй действительно
обрабатывает PCM, проверяет подавление эха и сохранность double-talk, пишет JSON
во временный каталог и не открывает устройства/профиль. Smoke удаляет
`AYRIS_SPEEXDSP_LIB` из окружения и проверяет, что DLL загружена именно из dist,
а её хэш совпадает. Одного успешного импорта для приёмки недостаточно.

Проверка из исходников, PowerShell:

```powershell
$env:PYTHONIOENCODING='utf-8'
& '_tools/venv/Scripts/python.exe' -m ayris --aec-self-test `
  --aec-self-test-report '.ai/aec-self-test.json'
```

Ограничения и измерения: [docs/aec.md](../docs/aec.md). На 08.11.2026 исходный
DSP smoke пройден, реальный frozen smoke не выполнен: отсутствуют Nuitka и C++
workload. AEC по умолчанию выключен, акустическая приёмка остаётся открытой.

## Размер runtime WebRTC AEC3

`resources/native/webrtc/` содержит AEC3 с C ABI 1. Версии исходника и
тулчейна, параметры сборки и SHA256 зафиксированы в его `manifest.json`.
Для подготовленного исходника WebRTC и native-файла Zig локальная пересборка
выполняется так:

```powershell
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONPATH=(Resolve-Path -LiteralPath '_tools/aec-research/toolchain/meson').Path
$env:NINJA=(Resolve-Path -LiteralPath '_tools/aec-research/toolchain/ninja/ninja-1.13.0.data/scripts/ninja.exe').Path
& '_tools/venv/Scripts/python.exe' -c "from mesonbuild.mesonmain import main; raise SystemExit(main())" `
  configure '_tools/aec-research/webrtc-build' -Dbuildtype=minsize -Db_lto=true -Dstrip=true
& $env:NINJA -C '_tools/aec-research/webrtc-build' -j 3 libayris-aec3.dll
```

Meson `minsize` использует `-Oz`; LTO убирает лишний код при линковке.
Debug остаётся включён в конфигурации Meson, но в поставляемой DLL нет
отладочных секций. Сборка 11.11.2026 уменьшила DLL с 1 658 880 до 778 752 байт,
сохранила все 50 имён экспортов и ABI 1. Проверены 24 допустимые геометрии
`create/process/reset/destroy`, отбрасывание неверных размеров и настоящий
`--aec-self-test` для обоих DSP. Ограничение репозитория 1 MiB сохранено.

После замены DLL обновить её SHA256 в manifest и повторить DSP smoke командой
выше. Новый хэш runtime отменяет прежний акустический допуск; синтетический
smoke не заменяет проверку на микрофоне пользователя.
