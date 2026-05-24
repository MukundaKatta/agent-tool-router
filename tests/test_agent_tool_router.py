"""Tests for agent-tool-router."""

from __future__ import annotations

import pytest

from agent_tool_router import ToolNotFoundError, ToolRouter

# ---------------------------------------------------------------------------
# ToolNotFoundError
# ---------------------------------------------------------------------------


def test_tool_not_found_error_str():
    err = ToolNotFoundError("search", ["calc", "greet"])
    assert "search" in str(err)
    assert "calc" in str(err)


def test_tool_not_found_error_attrs():
    err = ToolNotFoundError("x", ["a", "b"])
    assert err.tool_name == "x"
    assert err.registered == ["a", "b"]


def test_tool_not_found_error_is_key_error():
    err = ToolNotFoundError("x", [])
    assert isinstance(err, KeyError)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_empty_router():
    router = ToolRouter()
    assert len(router) == 0
    assert router.list_tools() == []


def test_repr():
    router = ToolRouter()
    assert "ToolRouter" in repr(router)


# ---------------------------------------------------------------------------
# register
# ---------------------------------------------------------------------------


def test_register_fn():
    router = ToolRouter()
    router.register("add", lambda x, y: x + y)
    assert router.has_tool("add")


def test_register_bad_name_raises():
    router = ToolRouter()
    with pytest.raises(TypeError):
        router.register("", lambda: None)


def test_register_non_string_raises():
    router = ToolRouter()
    with pytest.raises(TypeError):
        router.register(123, lambda: None)  # type: ignore[arg-type]


def test_register_overwrites():
    router = ToolRouter()
    router.register("f", lambda: 1)
    router.register("f", lambda: 2)
    assert router.dispatch("f") == 2


# ---------------------------------------------------------------------------
# @router.tool decorator
# ---------------------------------------------------------------------------


def test_decorator_registers():
    router = ToolRouter()

    @router.tool("greet")
    def greet(name: str) -> str:
        return f"Hello, {name}!"

    assert router.has_tool("greet")


def test_decorator_returns_original():
    router = ToolRouter()

    @router.tool("echo")
    def echo(x: int) -> int:
        return x

    assert echo(5) == 5


# ---------------------------------------------------------------------------
# unregister
# ---------------------------------------------------------------------------


def test_unregister():
    router = ToolRouter()
    router.register("f", lambda: None)
    router.unregister("f")
    assert not router.has_tool("f")


def test_unregister_unknown_raises():
    router = ToolRouter()
    with pytest.raises(ToolNotFoundError):
        router.unregister("nope")


# ---------------------------------------------------------------------------
# has_tool / list_tools / __contains__ / __len__
# ---------------------------------------------------------------------------


def test_has_tool_true():
    router = ToolRouter()
    router.register("f", lambda: None)
    assert router.has_tool("f") is True


def test_has_tool_false():
    router = ToolRouter()
    assert router.has_tool("missing") is False


def test_contains_operator():
    router = ToolRouter()
    router.register("f", lambda: None)
    assert "f" in router
    assert "g" not in router


def test_list_tools_sorted():
    router = ToolRouter()
    router.register("z", lambda: None)
    router.register("a", lambda: None)
    router.register("m", lambda: None)
    assert router.list_tools() == ["a", "m", "z"]


def test_len():
    router = ToolRouter()
    assert len(router) == 0
    router.register("f", lambda: None)
    assert len(router) == 1


# ---------------------------------------------------------------------------
# handler_for
# ---------------------------------------------------------------------------


def test_handler_for_returns_fn():
    router = ToolRouter()
    fn = lambda: 42  # noqa: E731
    router.register("x", fn)
    assert router.handler_for("x") is fn


def test_handler_for_unknown_raises():
    router = ToolRouter()
    with pytest.raises(ToolNotFoundError) as exc_info:
        router.handler_for("nope")
    assert exc_info.value.tool_name == "nope"


# ---------------------------------------------------------------------------
# dispatch
# ---------------------------------------------------------------------------


def test_dispatch_no_args():
    router = ToolRouter()
    router.register("ping", lambda: "pong")
    assert router.dispatch("ping") == "pong"


def test_dispatch_with_args():
    router = ToolRouter()
    router.register("add", lambda x, y: x + y)
    assert router.dispatch("add", {"x": 3, "y": 4}) == 7


def test_dispatch_none_args():
    router = ToolRouter()
    router.register("ping", lambda: "pong")
    assert router.dispatch("ping", None) == "pong"


def test_dispatch_unknown_raises():
    router = ToolRouter()
    with pytest.raises(ToolNotFoundError):
        router.dispatch("nope")


def test_dispatch_propagates_exception():
    router = ToolRouter()
    router.register("boom", lambda: (_ for _ in ()).throw(ValueError("bad")))
    with pytest.raises(ValueError, match="bad"):
        router.dispatch("boom")


def test_dispatch_returns_value():
    router = ToolRouter()
    router.register("square", lambda n: n * n)
    assert router.dispatch("square", {"n": 5}) == 25


# ---------------------------------------------------------------------------
# dispatch_async — sync handler
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dispatch_async_sync_handler():
    router = ToolRouter()
    router.register("add", lambda x, y: x + y)
    result = await router.dispatch_async("add", {"x": 1, "y": 2})
    assert result == 3


@pytest.mark.asyncio
async def test_dispatch_async_no_args():
    router = ToolRouter()
    router.register("ping", lambda: "pong")
    assert await router.dispatch_async("ping") == "pong"


# ---------------------------------------------------------------------------
# dispatch_async — async handler
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dispatch_async_async_handler():
    router = ToolRouter()

    @router.tool("greet")
    async def greet(name: str) -> str:
        return f"Hi, {name}!"

    result = await router.dispatch_async("greet", {"name": "Bob"})
    assert result == "Hi, Bob!"


@pytest.mark.asyncio
async def test_dispatch_async_unknown_raises():
    router = ToolRouter()
    with pytest.raises(ToolNotFoundError):
        await router.dispatch_async("nope")


@pytest.mark.asyncio
async def test_dispatch_async_propagates_exception():
    router = ToolRouter()

    @router.tool("fail")
    async def fail() -> None:
        raise RuntimeError("async fail")

    with pytest.raises(RuntimeError, match="async fail"):
        await router.dispatch_async("fail")


# ---------------------------------------------------------------------------
# merge
# ---------------------------------------------------------------------------


def test_merge_imports_handlers():
    a = ToolRouter()
    a.register("f", lambda: 1)

    b = ToolRouter()
    b.register("g", lambda: 2)

    a.merge(b)
    assert a.has_tool("g")
    assert a.dispatch("g") == 2


def test_merge_no_overwrite_by_default():
    a = ToolRouter()
    a.register("f", lambda: 1)

    b = ToolRouter()
    b.register("f", lambda: 99)

    a.merge(b)
    assert a.dispatch("f") == 1  # original kept


def test_merge_overwrite():
    a = ToolRouter()
    a.register("f", lambda: 1)

    b = ToolRouter()
    b.register("f", lambda: 99)

    a.merge(b, overwrite=True)
    assert a.dispatch("f") == 99


def test_merge_does_not_modify_other():
    a = ToolRouter()
    b = ToolRouter()
    b.register("g", lambda: 2)
    a.merge(b)
    assert len(b) == 1


# ---------------------------------------------------------------------------
# Multiple tools end-to-end
# ---------------------------------------------------------------------------


def test_multiple_tools():
    router = ToolRouter()

    @router.tool("add")
    def add(x: int, y: int) -> int:
        return x + y

    @router.tool("upper")
    def upper(s: str) -> str:
        return s.upper()

    assert router.dispatch("add", {"x": 2, "y": 3}) == 5
    assert router.dispatch("upper", {"s": "hello"}) == "HELLO"
    assert sorted(router.list_tools()) == ["add", "upper"]
