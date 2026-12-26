"""Tests for the VRAM Manager (models.vram_manager).

All loaders/unload callbacks are fakes; no GPU or nvidia-smi is required.
"""

import pytest

from models.vram_manager import (
    VRAMManager,
    ModelInfo,
    ModelSize,
    ModelPriority,
)


def make_model(name, vram_mb=500, priority=ModelPriority.HIGH,
                size=ModelSize.SMALL, loader=None, unload=None):
    return ModelInfo(
        name=name,
        model_id=name,
        size=size,
        priority=priority,
        estimated_vram_mb=vram_mb,
        loader=loader,
        unload_callback=unload,
    )


def make_manager(**kwargs):
    defaults = {"idle_timeout": 60.0, "cleanup_interval": 1.0}
    defaults.update(kwargs)
    return VRAMManager(**defaults)


def test_register_model_requires_callable_loader():
    manager = make_manager()
    with pytest.raises(ValueError):
        manager.register_model(make_model("m", loader=None))


def test_lazy_load_and_cache_hit():
    loads = []

    def loader():
        loads.append(1)
        return {"id": len(loads)}

    manager = make_manager()
    manager.register_model(make_model("m", loader=loader))

    assert manager.get_model("m") is not None
    assert len(loads) == 1

    first = manager.get_model("m")
    second = manager.get_model("m")
    assert first is second
    stats = manager.get_stats()
    assert stats["total_cache_hits"] >= 1


def test_unknown_model_returns_none():
    manager = make_manager()
    assert manager.get_model("missing") is None


def test_release_unloads_model_with_callback():
    unloaded = []

    def loader():
        return {"x": 1}

    def unload_cb(instance):
        unloaded.append(instance)

    manager = make_manager()
    manager.register_model(make_model("m", loader=loader, unload=unload_cb))

    assert manager.get_model("m") is not None
    status_before = manager.list_models()[0]
    assert status_before["loaded"] is True

    assert manager.release_model("m") is True
    status_after = manager.list_models()[0]
    assert status_after["loaded"] is False
    assert unloaded == [{"x": 1}]


def test_load_failure_returns_none():
    def bad_loader():
        raise RuntimeError("boom")

    manager = make_manager()
    manager.register_model(make_model("m", loader=bad_loader))
    assert manager.get_model("m") is None


def test_medium_model_limit(monkeypatch):
    manager = make_manager(max_medium_models=1)
    manager._get_free_vram_mb = lambda: 100000.0

    def loader():
        return {"id": 1}

    manager.register_model(make_model("m1", vram_mb=500, size=ModelSize.MEDIUM, loader=loader))
    manager.register_model(make_model("m2", vram_mb=500, size=ModelSize.MEDIUM, loader=loader))

    assert manager.get_model("m1") is not None
    # second MEDIUM model blocked by max_medium_models=1
    assert manager.get_model("m2") is None


def test_eviction_only_idle_models():
    manager = make_manager(idle_timeout=60.0)

    def fake_free_vram_mb():
        total = sum(
            s.info.estimated_vram_mb
            for s in manager._registry.values()
            if s.loaded
        )
        return 6000.0 - total

    manager._get_free_vram_mb = fake_free_vram_mb

    def loader_small():
        return {"id": "small"}

    def loader_big():
        return {"id": "big"}

    manager.register_model(make_model("small", vram_mb=2000, loader=loader_small))
    manager.register_model(make_model("big", vram_mb=5000, loader=loader_big))

    # small fits (2000 <= 6000), big does not (5000 > 4000)
    assert manager.get_model("small") is not None
    assert manager.get_model("big") is None

    # simulate "small" being idle
    with manager._lock:
        status = manager._registry["small"]
        status.last_used = status.last_used - 120.0

    assert manager.get_model("big") is not None
    names = [s["name"] for s in manager.list_models() if s["loaded"]]
    assert "small" not in names
    assert "big" in names
