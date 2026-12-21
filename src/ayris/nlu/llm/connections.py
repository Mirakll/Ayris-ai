"""Persist model choices and reusable cloud connections in the active profile."""

from __future__ import annotations

from hashlib import sha256
from urllib.parse import urlsplit

from ayris.core.config import AiConfig, CloudLlmConnection, ConfigManager, Settings
from ayris.core.errors import ConfigError
from ayris.core.secrets import SecretsStore, is_valid_ref
from ayris.nlu.llm.cloud import is_local_base_url
from ayris.nlu.llm.factory import is_cloud_provider

CONNECTION_FIELDS = frozenset({"provider", "model", "host", "credential_ref"})


def requires_api_key(provider: str, host: str = "") -> bool:
    """Whether ``provider`` at ``host`` needs a stored API key to be usable."""
    if provider == "custom" and is_local_base_url(host):
        return False
    return is_cloud_provider(provider)


def _connection_available(item: CloudLlmConnection, store: SecretsStore) -> bool:
    if not requires_api_key(item.provider, item.host):
        return True
    return store.has(item.credential_ref)


def remember_model(
    history: dict[str, list[str]], provider: str, model: str
) -> dict[str, list[str]]:
    """Remember all explicitly selected models, independently for each provider."""
    others = [item for item in history.get(provider, ()) if item != model]
    return {**history, provider: [model, *others]}


def _selection(ai: AiConfig, store: SecretsStore | None = None) -> CloudLlmConnection | None:
    ref = ai.credential_ref or ai.provider
    if not is_cloud_provider(ai.provider) or not ai.model.strip() or not is_valid_ref(ref):
        return None
    if not ai.saved_connections and store is not None and ref != ai.provider and not store.has(ref):
        # Older profiles can still work via resolve_api_key's provider-name fallback.
        ref = ai.provider
    host = ai.host.strip() if ai.provider in {"custom", "gemini"} else ""
    if ai.provider == "custom" and not host:
        return None
    if host:
        try:
            url = urlsplit(host)
            if (
                url.scheme not in {"http", "https"}
                or not url.hostname
                or url.username is not None
                or url.query
                or url.fragment
            ):
                return None
        except ValueError:
            return None
    return CloudLlmConnection.model_validate(
        {"provider": ai.provider, "model": ai.model, "host": host, "credential_ref": ref}
    )


def _identifier(connection: CloudLlmConnection) -> str:
    return sha256(connection.model_dump_json().encode()).hexdigest()


def _remember(
    saved: list[CloudLlmConnection], ai: AiConfig, store: SecretsStore, *, recent: bool = False
) -> None:
    current = _selection(ai, store)
    if current is None:
        return
    if current in saved:
        if not recent or saved[0] == current:
            return
        saved.remove(current)
    elif not _connection_available(current, store):
        return
    saved.insert(0, current)


def connection_options(ai: AiConfig, store: SecretsStore) -> list[dict[str, object]]:
    """Include the current legacy selection. Only key names and presence reach the UI."""
    current = _selection(ai, store)
    saved = list(ai.saved_connections)
    refs = {item.credential_ref for item in saved}
    if current is not None:
        refs.add(current.credential_ref)
    stored = {ref: store.has(ref) for ref in refs}

    def is_available(item: CloudLlmConnection) -> bool:
        return not requires_api_key(item.provider, item.host) or stored[item.credential_ref]

    if current is not None and current not in saved and is_available(current):
        saved.insert(0, current)
    return [
        {
            **item.model_dump(),
            "id": _identifier(item),
            "active": item == current,
            "available": is_available(item),
            "key_required": requires_api_key(item.provider, item.host),
        }
        for item in saved
    ]


def _config_updates(
    ai: AiConfig,
    fields: dict[str, str],
    store: SecretsStore,
    *,
    leaving: bool = False,
    save_current: bool = False,
) -> dict[str, object]:
    saved = list(ai.saved_connections)
    # Capture a legacy profile before its first edit and the outgoing selection
    # before a provider change. A host edit alone may still be a draft.
    if leaving or not saved:
        _remember(saved, ai, store, recent=leaving)
    after = ai.model_copy(update=fields)
    if save_current:
        _remember(saved, after, store, recent=True)
    updates: dict[str, object] = {f"ai.{key}": value for key, value in fields.items()}
    if tuple(saved) != ai.saved_connections:
        updates["ai.saved_connections"] = [item.model_dump() for item in saved]
    history = ai.model_history
    if is_cloud_provider(ai.provider) and ai.model and ai.model not in history.get(ai.provider, ()):
        history = remember_model(history, ai.provider, ai.model)
    if after.model and ("model" in fields or save_current):
        history = remember_model(history, after.provider, after.model)
    if history != ai.model_history:
        updates["ai.model_history"] = history
    return updates


def edit_connection(
    manager: ConfigManager, field: str, value: str, store: SecretsStore, *, default_model: str = ""
) -> None:
    """Apply a model choice or a provider transition in a single validated write."""
    if field not in CONNECTION_FIELDS:
        raise ValueError(field)
    value = value.strip()

    def build(settings: Settings) -> dict[str, object]:
        ai = settings.ai
        if field == "provider":
            if value == ai.provider:
                return {}
            for item in ai.saved_connections:
                if item.provider == value and _connection_available(item, store):
                    return _config_updates(ai, item.model_dump(), store, leaving=True)
            history = ai.model_history.get(value, [])
            fields = {
                "provider": value,
                "model": history[0] if history else default_model,
                "host": "",
                "credential_ref": value if is_cloud_provider(value) else "",
            }
            return _config_updates(ai, fields, store, leaving=True)
        selected = field == "model" or (field == "credential_ref" and bool(value))
        first_host = field == "host" and ai.provider == "custom" and not ai.host
        return _config_updates(ai, {field: value}, store, save_current=selected or first_host)

    manager.apply(build)


def activate_connection(manager: ConfigManager, identifier: str, store: SecretsStore) -> None:
    def build(settings: Settings) -> dict[str, object]:
        ai = settings.ai
        saved = list(ai.saved_connections)
        _remember(saved, ai, store)
        for item in saved:
            if _identifier(item) == identifier:
                if not _connection_available(item, store):
                    raise ConfigError(
                        "LLM credential missing",
                        user_message=f"В хранилище Windows нет ключа «{item.credential_ref}».",
                    )
                return _config_updates(
                    ai, item.model_dump(), store, leaving=True, save_current=True
                )
        raise ConfigError("LLM connection missing", user_message="Подключение не найдено.")

    manager.apply(build)


def remember_working_connection(
    manager: ConfigManager, used: AiConfig, store: SecretsStore
) -> None:
    """Keep the connection that answered, even if the user edited the form meanwhile."""

    def build(settings: Settings) -> dict[str, object]:
        saved = list(settings.ai.saved_connections)
        _remember(saved, used, store)
        if tuple(saved) == settings.ai.saved_connections:
            return {}
        history = settings.ai.model_history
        if used.model not in history.get(used.provider, ()):
            history = remember_model(history, used.provider, used.model)
        return {
            "ai.saved_connections": [item.model_dump() for item in saved],
            "ai.model_history": history,
        }

    manager.apply(build)


def credentials_changed(manager: ConfigManager, refs: tuple[str, ...]) -> None:
    """Make an already running LLM client read its updated key on the next call."""
    manager.apply(
        lambda s: (
            {"ai.credential_revision": s.ai.credential_revision + 1}
            if s.ai.credential_ref in refs or s.ai.provider in refs
            else {}
        )
    )


def save_connection_key(manager: ConfigManager, ref: str, value: str, store: SecretsStore) -> str:
    """Keep earlier keys addressable even when the user reuses a credential name."""
    assigned = ref
    created = False

    def build(settings: Settings) -> dict[str, object]:
        nonlocal assigned, created
        # SecretsStore validates the name and reports a locked vault on get().
        existing = store.get(ref)
        reserved = {item.credential_ref for item in settings.ai.saved_connections}
        number = 1
        while existing is not None and existing != value:
            number += 1
            suffix = f"-{number}"
            assigned = f"{ref[:32 - len(suffix)]}{suffix}"
            existing = store.get(assigned)
            if existing is None and assigned in reserved:
                existing = ""  # An older saved connection still owns this name.
        if existing is None:
            store.save(assigned, value)
            created = True
        updates = _config_updates(
            settings.ai,
            {"credential_ref": assigned},
            store,
            save_current=True,
        )
        updates["ai.credential_revision"] = settings.ai.credential_revision + 1
        return updates

    try:
        manager.apply(build)
    except ConfigError:
        # A concurrent successful save may already have adopted this entry.
        def rollback(settings: Settings) -> dict[str, object]:
            if (
                created
                and not any(
                    item.credential_ref == assigned for item in settings.ai.saved_connections
                )
                and store.get(assigned) == value
            ):
                store.delete(assigned)
            return {}

        manager.apply(rollback)
        raise
    return assigned
