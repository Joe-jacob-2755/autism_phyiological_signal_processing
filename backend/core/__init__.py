"""Shared utilities used by every M-module package.

This package collects helpers that were previously duplicated across the
notebook builders (`_atomic_write_*`, `_pick_torch_device`, etc). The
modules `paths`, `device`, and `helpers` are imported from `backend.m<N>.run`
modules and from the CLI / pipeline / deploy runners.

The notebook builders are NOT yet rewired to import from here — they keep
their inline copies so the headless 12-notebook check stays green during
the migration window.
"""
