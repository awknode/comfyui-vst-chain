"""The read-only routes, served by a stand-in for ComfyUI's PromptServer (skipped without aiohttp)."""
import asyncio
import importlib.util
import sys
import types
from pathlib import Path

import pytest

web = pytest.importorskip("aiohttp.web")
HERE = Path(__file__).resolve().parent.parent


def serve(monkeypatch, tmp_path):
    monkeypatch.setenv("VST_CHAIN_HOME", str(tmp_path))
    monkeypatch.setenv("VST_CHAIN_NO_RELAY", "1")
    routes = web.RouteTableDef()
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(routes=routes))
    monkeypatch.setitem(sys.modules, "server", server)
    spec = importlib.util.spec_from_file_location("vst_chain_node_routes", HERE / "__init__.py")
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    app = web.Application()
    app.add_routes(routes)
    return app


def get(app, path):
    from aiohttp.test_utils import TestClient, TestServer

    async def go():
        async with TestClient(TestServer(app)) as c:
            r = await c.get(path)
            return r.status, await r.json()
    return asyncio.run(go())


def test_chains_route(monkeypatch, tmp_path):
    status, body = get(serve(monkeypatch, tmp_path), "/vst_chain/chains")
    assert status == 200
    rows = {c["name"]: c for c in body["chains"]}
    assert rows["warm-master"]["runnable"] and rows["warm-master"]["revision"].startswith("r1-")
    assert rows["plugin-example"]["runnable"] is False


def test_health_route(monkeypatch, tmp_path):
    status, body = get(serve(monkeypatch, tmp_path), "/vst_chain/health")
    assert status == 200 and body["ok"] is True and body["pack_version"] == body["engine"]["pack"]
