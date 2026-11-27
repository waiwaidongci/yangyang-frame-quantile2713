"""Application source package."""

try:  # The compatibility layer is stdlib-only and must never break startup.
    from ._oracle_compat import install as _install_oracle_compat

    _install_oracle_compat()
except Exception:  # pragma: no cover - import fallback must be inert
    pass
