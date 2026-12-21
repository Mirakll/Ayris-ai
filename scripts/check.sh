#!/usr/bin/env bash
# Ayris — все проверки одним вызовом, на любой из двух машин.
#
# Что здесь происходит и почему именно так:
#
# * Тесты уходят в фон, линтеры идут поверх них. Полный прогон — самая долгая
#   часть, и ждёт он не процессор, а порождённые процессы и таймеры, поэтому
#   ruff, black и mypy успевают закончиться внутри него бесплатно.
# * Тесты про время (маркер `slow`, 14 штук) идут вторым вызовом и
#   последовательно, когда всё остальное уже стихло. Под `-n` они делят ядро с
#   пятью процессами, и «уложился в N мс» становится броском монеты — красный
#   цвет должен означать баг, а не занятую машину.
# * Кроме тестов проверяется то, что тесты проверить не могут: окружение
#   совпадает с пинами (`verify_pins.py`), приложение отвечает на `--version`,
#   в коде нет секретов. Первые два ловят ровно те поломки, которые тесты
#   проходят молча: подмену версии библиотеки и упавший импорт в `__main__`.
# * Вывод сжат до строки на проверку; разворачивается только упавшая.
# * Проверяется рабочее дерево трекаемых файлов, а не staged-снимок: ruff, black,
#   mypy и pytest читают файлы с диска. Untracked .py (недописанный модуль
#   соседнего чата) исключаются — скрипт называет их отдельной строкой, иначе
#   они не дают запушить чужую готовую работу. Свой новый файл попадает под
#   проверку ровно на `git add` (перестаёт быть untracked), то есть раньше, чем
#   из него получится коммит. Если файл застейджен, а в рабочем дереве иная
#   правка — судится рабочая версия; это редкое расхождение со staged-снимком.
#
# Использование:
#   scripts/check.sh                        всё: линтеры + тесты + окружение
#   scripts/check.sh tests/unit/test_x.py   линтеры + только эти тесты
#   scripts/check.sh -k "wake word"         любые аргументы уходят в pytest
#   scripts/check.sh --lint                 только ruff/black/mypy и окружение
#   scripts/check.sh --tests                только pytest
#   scripts/check.sh --fmt                  переформатировать black-ом на месте
#   scripts/check.sh --seq                  тесты последовательно, как в CI
#
# Параллель и разделение на два прогона включаются только на полном прогоне: на
# одном тест-файле старт воркеров дороже самих тестов.
#
# Переменные: AYRIS_PY (питон проекта, если он не там, где скрипт его ищет),
# AYRIS_CHECK_JOBS (процессов pytest, по умолчанию ядра минус одно),
# AYRIS_CHECK_DIST (loadgroup, load или loadfile, по умолчанию loadgroup),
# AYRIS_CHECK_TAIL (строк от упавшей проверки, 120).
#
# Про маркеры: не запускаются только `models` (веса). `hardware` идёт:
# микрофон, экран и Диспетчер учётных данных отвечают сами, а на Windows полный
# прогон также включает короткий писк из настоящего устройства вывода. Если звук
# сейчас недопустим, его можно явно отключить через AYRIS_TEST_SPEAKERS=0.
# Если устройства
# нет — тест говорит «скип» и почему, а не красит прогон. `network` тоже идёт:
# сеть на этой машине есть, а в CI network не идёт нигде, чтобы падение чужого
# сайта не красило четыре джоба. То есть единственный прогон тестов, которые
# правда ходят в интернет, — вот этот.
# Чего прогон не покрыл, он говорит в конце сам, а не оставляет это в «skipped».
#
# Живых облачных запросов здесь нет и быть не должно: тесты облачных STT/TTS
# работают на httpx.MockTransport, ключи им не нужны. Настоящие ключи проверяет
# scripts/check-keys.ps1 на машине пользователя, и в этот скрипт он не входит.

set -uo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT" || exit 1

# Windows под Git Bash или linux-песочница: отличаются они не только питоном, а
# и тем, нужны ли обходные пути для временных каталогов (см. pt_common).
case "$(uname -s)" in
    MINGW* | MSYS* | CYGWIN*) WINDOWS=1 ;;
    *) WINDOWS=0 ;;
esac

# Проверка колонок раньше требовала ручного AYRIS_TEST_SPEAKERS=1 и поэтому
# обычный полный прогон и pre-push её честно объявляли непроверенной. На машине
# Windows звук является частью доступного железа, поэтому полный прогон включает
# его по умолчанию. Явный 0 остаётся аварийным выключателем для тихой среды.
if ((WINDOWS)) && [[ -z ${AYRIS_TEST_SPEAKERS+x} ]]; then
    export AYRIS_TEST_SPEAKERS=1
fi

# Питон проекта, в порядке «задан руками → venv машины → портативный из
# песочницы». Системный питон не берётся: в нём нет ни PySide6, ни движков, и
# прогон в нём проверяет не то окружение, в котором работает приложение.
PY=""
for candidate in \
    ${AYRIS_PY:+"$AYRIS_PY"} \
    "$ROOT/_tools/venv/Scripts/python.exe" \
    "$ROOT/_tools/venv/bin/python3" \
    "$ROOT/_tools/python/bin/python3"; do
    if [[ -x $candidate ]]; then
        PY=$candidate
        break
    fi
done
if [[ -z $PY ]]; then
    echo "не нашёл питон проекта. Искал:" >&2
    echo "  _tools/venv/Scripts/python.exe   (машина разработчика)" >&2
    echo "  _tools/python/bin/python3        (песочница)" >&2
    echo "Задай свой: AYRIS_PY=/путь/к/python scripts/check.sh" >&2
    exit 2
fi

# Кириллица в выводе: без этого python на windows пишет в cp1251 и падает с
# UnicodeEncodeError на первом же сообщении об ошибке вместо того, чтобы его
# показать.
export PYTHONIOENCODING=utf-8
export PYTHONUTF8=1
# Ни одного настоящего окна, как и в CI: иначе прогон разбрасывает по экрану
# окна Qt и крадёт фокус посреди работы.
export QT_QPA_PLATFORM=${QT_QPA_PLATFORM:-offscreen}

RNNOISE="$ROOT/_tools/rnnoise/librnnoise.so"
# Наследие песочницы: там библиотеку приходилось показывать переменной. На
# windows её находит сам `rnnoise_library()` внутри пакета pyrnnoise, и файла по
# этому пути просто нет.
[[ -f $RNNOISE ]] && export AYRIS_RNNOISE_LIB="$RNNOISE"

cpus=$(nproc 2>/dev/null || echo 4)
JOBS=${AYRIS_CHECK_JOBS:-$((cpus > 2 ? cpus - 1 : 1))}
# loadgroup, а не load: раскладка по тестам та же, но тесты с маркером
# `xdist_group` уходят на один воркер. Этим держатся тесты настоящего буфера
# обмена — буфер один на весь рабочий стол, и на двух воркерах сразу они
# отбирают его друг у друга (`OpenClipboard [5]`).
DIST=${AYRIS_CHECK_DIST:-loadgroup}
TAIL=${AYRIS_CHECK_TAIL:-120}
RUN_LINT=1
RUN_TESTS=1
FMT=0
PYTEST_ARGS=()

for arg in "$@"; do
    case $arg in
        --lint) RUN_TESTS=0 ;;
        --tests) RUN_LINT=0 ;;
        --fmt) FMT=1 ;;
        --seq) JOBS=1 ;;
        -h | --help)
            sed -n '19,29p' "$0" | sed 's/^# \?//'
            exit 0
            ;;
        *) PYTEST_ARGS+=("$arg") ;;
    esac
done

# Полный прогон — это прогон без аргументов. Только на нём имеет смысл и
# параллель, и отдельный последовательный проход по тестам про время.
FULL=$((${#PYTEST_ARGS[@]} == 0 ? 1 : 0))
((FULL)) || JOBS=1

# Чужая незакрытая работа прогон не красит. Над проектом работает несколько
# чатов в одной рабочей копии, и питоний файл, который соседний чат пишет прямо
# сейчас, в индексе ещё не лежит: в коммит и в пуш он не уйдёт, а ruff, mypy и
# pytest его уже видят. Проверено 05.09.2026 на первом же пуше — три F822 в
# чужом недописанном модуле не пустили коммит, к которому не имели отношения.
# Поэтому судится то, что уходит: индекс и трекаемые файлы, как и git grep по
# секретам ниже. Свой новый файл попадает под проверку ровно на `git add` —
# то есть раньше, чем появится коммит, и хук перед коммитом его уже увидит.
mapfile -t OUTSIDE < <(git ls-files --others --exclude-standard -- src tests 2>/dev/null | grep -E '\.py$')
RUFF_X=()
BLACK_X=()
MYPY_X=()
PT_X=()
if ((${#OUTSIDE[@]})); then
    RUFF_X=(--extend-exclude "$(
        IFS=,
        echo "${OUTSIDE[*]}"
    )")
    # black и mypy принимают не список путей, а регулярное выражение поверх
    # пути. Разделитель делаем любым: у mypy он зависит от платформы.
    rx=$(printf '%s\n' "${OUTSIDE[@]}" | sed -e 's/\./\\./g' -e 's#/#[/\\\\]#g')
    # Минимальный Git Bash (например, встроенный в Codex) не содержит paste.
    rx=${rx//$'\n'/|}
    BLACK_X=(--extend-exclude "$rx")
    MYPY_X=(--exclude "$rx")
    for f in "${OUTSIDE[@]}"; do
        [[ $f == tests/* ]] && PT_X+=("--ignore=$f")
    done
    echo "вне прогона (нет в индексе, чужая работа): ${OUTSIDE[*]}"
fi

LOGDIR=$(mktemp -d) || exit 2
trap 'rm -rf "$LOGDIR"' EXIT

FAILED=()
STARTED=$(date +%s)

# Прогнать проверку, показать одну строку при успехе и хвост лога при падении.
# Последняя строка вывода у всех инструментов — это как раз итог ("All checks
# passed!", "Success: no issues...", "4907 passed, 12 skipped", "окружение то,
# что заявлено").
#
# Имена проверок латиницей не из вкусовщины: printf выравнивает по байтам, и
# любое русское имя в этой колонке съезжает на длину своей кириллицы.
STAGE_N=0
stage() {
    local name=$1
    shift
    local log t0 spent
    STAGE_N=$((STAGE_N + 1))
    log="$LOGDIR/stage-$STAGE_N.log"
    t0=$(date +%s)
    if "$@" >"$log" 2>&1; then
        spent=$(($(date +%s) - t0))
        printf '%-8s ok      %4ds  %s\n' "$name" "$spent" "$(tail -n 1 "$log")"
    else
        spent=$(($(date +%s) - t0))
        printf '%-8s ПАДАЕТ  %4ds\n' "$name" "$spent"
        tail -n "$TAIL" "$log" | sed 's/^/  | /'
        FAILED+=("$name")
    fi
}

# Общие флаги pytest. Функцией, а не переменной: `--basetemp` нельзя
# переиспользовать между вызовами (второй падает с FileExistsError), поэтому
# каждому прогону нужен свой.
pt_common() {
    PT=(-q --tb=short -p no:cacheprovider)
    ((${#PT_X[@]})) && PT+=("${PT_X[@]}")
    # Только для песочницы: там pytest падает в RecursionError на удалении
    # tmp_path в смонтированной папке проекта. На windows каталог по умолчанию
    # нормальный, и подсовывать ему msys-путь — только портить.
    ((WINDOWS)) || PT+=("--basetemp=/tmp/pt_${RANDOM}${RANDOM}_$$")
}

# Главный прогон уходит в фон: пока он идёт, линтеры успевают закончиться.
PYTEST_LOG=""
PYTEST_PID=""
PYTEST_START=0
pytest_start() {
    pt_common
    if ((FULL)); then
        # hardware — микрофон, колонки, экран, реальный keyring. Идут ниже,
        # своей стадией в тишине: устройство либо отвечает, либо тест сам
        # говорит «скип» и почему. До 05.09.2026 они были исключены совсем,
        # потому что отсутствующий эндпоинт вылезал сырым COMError-ом (см.
        # COM_ERRORS в utils/winapi.py) и был неотличим от настоящей поломки.
        # slow — тесты про время, там же ниже.
        PT+=(-m "not hardware and not slow")
        if ((JOBS > 1)); then
            if "$PY" -c 'import xdist' 2>/dev/null; then
                PT+=(-n "$JOBS" "--dist=$DIST")
            else
                echo "pytest-xdist не установлен, прогон последовательный:"
                echo "  $PY -m pip install pytest-xdist==3.8.0"
            fi
        fi
    fi
    PYTEST_LOG="$LOGDIR/pytest.log"
    PYTEST_START=$(date +%s)
    "$PY" -m pytest "${PT[@]}" "${PYTEST_ARGS[@]}" >"$PYTEST_LOG" 2>&1 &
    PYTEST_PID=$!
}

pytest_wait() {
    local spent code
    wait "$PYTEST_PID"
    code=$?
    spent=$(($(date +%s) - PYTEST_START))
    if ((code == 0)); then
        printf '%-8s ok      %4ds  %s\n' pytest "$spent" "$(tail -n 1 "$PYTEST_LOG")"
    else
        printf '%-8s ПАДАЕТ  %4ds\n' pytest "$spent"
        tail -n "$TAIL" "$PYTEST_LOG" | sed 's/^/  | /'
        FAILED+=(pytest)
    fi
}

((RUN_TESTS)) && pytest_start

if ((RUN_LINT)); then
    # Ровно те же цели, что в CI: src и tests. Расширять список нельзя, иначе
    # локальный прогон краснеет там, где CI зелёный, и наоборот.
    stage ruff "$PY" -m ruff check "${RUFF_X[@]}" src tests
    if ((FMT)); then
        stage black "$PY" -m black "${BLACK_X[@]}" src tests
    else
        stage black "$PY" -m black --check "${BLACK_X[@]}" src tests
    fi
    if ((WINDOWS)); then
        stage mypy "$PY" -m mypy "${MYPY_X[@]}" src
    else
        # Вне windows `.mypy_cache` в смонтированной папке не пишется:
        # PermissionError вместо проверки типов.
        stage mypy "$PY" -m mypy --cache-dir=/tmp/mypycache "${MYPY_X[@]}" src
    fi
fi

((RUN_TESTS)) && pytest_wait

# Тесты про время — отдельно и в тишине: к этому моменту ни линтеров, ни
# воркеров pytest уже нет, поэтому их таймингам никто не мешает. Следом, тоже
# последовательно и по той же причине, идёт железо: микрофону, который две
# секунды слушает комнату, тишина нужна ровно так же.
if ((RUN_TESTS)) && ((FULL)); then
    pt_common
    stage slow "$PY" -m pytest "${PT[@]}" -m slow
    pt_common
    stage hardware "$PY" -m pytest "${PT[@]}" -m hardware
fi

if ((RUN_LINT)); then
    # Что установлено — то, что заявлено в requirements-ci*.txt. Тесты этого не
    # видят: они одинаково зелены и на numpy 1.26, и на 2.3, а приложение — нет.
    stage pins "$PY" scripts/verify_pins.py
    # `--version` — argparse action=version: печатает и делает SystemExit внутри
    # parse_args, ДО ленивых импортов Qt/GUI. Поэтому smoke проверяет только
    # жадную цепочку импортов __main__ (core.app, errors, paths, utils.dpi,
    # utils.logger). PYTHONPATH — чтобы работало и без editable-установки.
    stage smoke env PYTHONPATH=src "$PY" -m ayris --version
    # Ленивый слой, который --version не грузит: GUI, воркеры, пайплайн, триггеры,
    # таймеры. Сломанный импорт во вкладке или воркере иначе виден только
    # pytest-у. QApplication тут не создаётся, окон нет (offscreen выставлен выше).
    stage gui-imp env PYTHONPATH=src "$PY" -c \
        'import ayris.gui.main_window, ayris.core.pipeline_app, ayris.workers, ayris.triggers, ayris.actions.timers; print("импорт GUI/воркеров ок")'
fi

# Куски склеены, чтобы git grep не нашёл сам этот файл. Ветки без завязки на
# длину (sk-ant-/sk-proj-/AKIA/AIza/xox, а также gho_/ghu_/ghs_/ghr_) ловят
# современные ключи Anthropic, OpenAI-project, AWS, Google, Slack и все префиксы
# GitHub. Старая версия знала только ghp_ и legacy-sk-, а проект тянет и
# anthropic, и openai — их формат sk-ant-/sk-proj- дефис рвёт серию {20} и мимо.
SECRET_PAT='githu''b_pat_[A-Za-z0-9_]{20,}|gh[oprsu]_[A-Za-z0-9]{36}|sk-[A-Za-z0-9]{20}|sk-ant-[A-Za-z0-9-]{20,}|sk-proj-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|xox[baprs]-[0-9A-Za-z-]{10,}|BEGIN( [A-Z0-9]+)? PRIVATE KEY'
FOUND=$(git grep -nIE "$SECRET_PAT" 2>/dev/null)
# Файл с секрет-именем в индексе — промах `git add` независимо от содержимого:
# grep по паттернам не увидит произвольный DB_PASSWORD= в .env, а сам факт
# трекаемого .env/credentials/приватного ключа почти всегда ошибка.
mapfile -t SECRET_FILES < <(git ls-files 2>/dev/null | grep -iE '(^|/)(\.env(\.|$)|.*credentials?.*\.(json|ya?ml|toml)|id_(rsa|dsa|ecdsa|ed25519)|.*\.(pem|pfx|p12|key))')
if [[ -n $FOUND ]] || ((${#SECRET_FILES[@]})); then
    printf '%-8s ПАДАЕТ        похоже на секрет в коде\n' secrets
    [[ -n $FOUND ]] && echo "$FOUND" | sed 's/^/  | /'
    ((${#SECRET_FILES[@]})) && printf '  | секрет-файл в индексе: %s\n' "${SECRET_FILES[@]}"
    FAILED+=(secrets)
else
    printf '%-8s ok         0s  секретов в трекаемых файлах нет\n' secrets
fi

# Оставленный lock-файл не даст пользователю сделать коммит.
mapfile -t LOCKS < <(find .git -name '*.lock' 2>/dev/null)
if ((${#LOCKS[@]})); then
    rm -f "${LOCKS[@]}"
    echo "убрано lock-файлов git: ${#LOCKS[@]}"
fi

TOTAL=$(($(date +%s) - STARTED))

# Что просит переменную в AYRIS_TEST_*, без неё тихо пропускается: настоящие
# веса. Колонки на Windows включены выше по умолчанию. Сказать об этом один раз
# честнее, чем
# показывать «12 skipped» и оставлять человека гадать, что именно не проверено.
# Сам скрипт весов не качает: он ходит на huggingface за faster-whisper при
# каждом запуске и стоит полторы минуты, а в CI эти тесты идут отдельным джобом.
if ((RUN_TESTS)) && ((FULL)); then
    if [[ ${AYRIS_TEST_MICROPHONE:-} == 0 ]]; then
        echo "не проверено здесь: AYRIS_TEST_MICROPHONE=0 — запись с микрофона явно отключена"
    fi
    if [[ ${AYRIS_TEST_SPEAKERS:-} != 1 ]]; then
        echo "не проверено здесь: колонки явно отключены — включить:"
        echo "  AYRIS_TEST_SPEAKERS=1 scripts/check.sh   # будет короткий писк"
    fi
    if [[ -z ${AYRIS_TEST_STT_MODEL:-} ]]; then
        echo "не проверено здесь: models (веса) — включить в этой оболочке:"
        echo "  eval \"\$($PY scripts/fetch_models.py --root _tools/models-ci --quiet)\""
    fi
fi

if ((${#FAILED[@]})); then
    echo "красное: ${FAILED[*]} (всего ${TOTAL}s)"
    [[ " ${FAILED[*]} " == *" black "* ]] && echo "форматирование чинится само: scripts/check.sh --fmt"
    [[ " ${FAILED[*]} " == *" pins "* ]] &&
        echo "окружение чинится так: $PY -m pip install -r requirements-ci.txt"
    exit 1
fi
echo "всё зелёное за ${TOTAL}s"
