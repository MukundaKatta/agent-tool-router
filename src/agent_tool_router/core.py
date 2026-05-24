"""Dispatch AI agent tool calls to registered handler functions.

:class:`ToolRouter` maps tool names to sync or async callables and dispatches
incoming tool-call dicts from an LLM.  It provides a ``@router.tool`` decorator
for ergonomic registration and a :meth:`dispatch` / :meth:`dispatch_async`
pair that routes by name and raises :exc:`ToolNotFoundError` for unknown tools.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable


class ToolNotFoundError(KeyError):
    """Raised when a tool name has no registered handler.

    Attributes:
        tool_name: The name that was not found.
        registered: List of registered tool names at the time of the error.
    """

    def __init__(self, tool_name: str, registered: list[str]) -> None:
        self.tool_name = tool_name
        self.registered = list(registered)
        super().__init__(tool_name)

    def __str__(self) -> str:
        return (
            f"No handler registered for tool {self.tool_name!r}. "
            f"Registered tools: {self.registered}"
        )


class ToolRouter:
    """Registry that maps tool names to handler callables.

    Handlers can be ordinary synchronous functions **or** ``async`` coroutine
    functions.  Use :meth:`dispatch` for sync handlers and :meth:`dispatch_async`
    for either (it awaits coroutines automatically).

    Example::

        router = ToolRouter()

        @router.tool("add")
        def add(x: int, y: int) -> int:
            return x + y

        result = router.dispatch("add", {"x": 1, "y": 2})  # 3

        @router.tool("greet")
        async def greet(name: str) -> str:
            return f"Hello, {name}!"

        import asyncio
        result = asyncio.run(router.dispatch_async("greet", {"name": "Alice"}))
    """

    def __init__(self) -> None:
        self._handlers: dict[str, Callable[..., Any]] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, tool_name: str, fn: Callable[..., Any]) -> None:
        """Register *fn* as the handler for *tool_name*.

        Args:
            tool_name: The tool name exactly as it appears in LLM tool calls.
            fn: A sync or async callable.  Called with ``**args`` when dispatched.

        Raises:
            TypeError: If *tool_name* is not a non-empty string.
        """
        if not isinstance(tool_name, str) or not tool_name:
            raise TypeError("tool_name must be a non-empty string.")
        self._handlers[tool_name] = fn

    def tool(
        self, tool_name: str
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator that registers the decorated function under *tool_name*.

        Args:
            tool_name: The tool name to register under.

        Returns:
            The original function (unchanged).

        Example::

            @router.tool("search")
            def search(query: str) -> list[str]:
                ...
        """

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.register(tool_name, fn)
            return fn

        return decorator

    def unregister(self, tool_name: str) -> None:
        """Remove the handler for *tool_name*.

        Args:
            tool_name: The tool name to remove.

        Raises:
            ToolNotFoundError: If *tool_name* is not registered.
        """
        if tool_name not in self._handlers:
            raise ToolNotFoundError(tool_name, self.list_tools())
        del self._handlers[tool_name]

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def has_tool(self, tool_name: str) -> bool:
        """Return ``True`` if *tool_name* has a registered handler."""
        return tool_name in self._handlers

    def list_tools(self) -> list[str]:
        """Return a sorted list of registered tool names."""
        return sorted(self._handlers)

    def handler_for(self, tool_name: str) -> Callable[..., Any]:
        """Return the handler callable for *tool_name*.

        Args:
            tool_name: The registered tool name.

        Raises:
            ToolNotFoundError: If *tool_name* is not registered.
        """
        if tool_name not in self._handlers:
            raise ToolNotFoundError(tool_name, self.list_tools())
        return self._handlers[tool_name]

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def dispatch(self, tool_name: str, args: dict[str, Any] | None = None) -> Any:
        """Call the handler for *tool_name* with *args* and return the result.

        This is a **synchronous** call.  If the handler is a coroutine function,
        a :class:`TypeError` will bubble up from Python's call machinery.
        Use :meth:`dispatch_async` when the handler may be async.

        Args:
            tool_name: The tool to invoke.
            args: Keyword arguments forwarded to the handler.  ``None`` is
                treated as an empty dict.

        Returns:
            Whatever the handler returns.

        Raises:
            ToolNotFoundError: If *tool_name* is not registered.
        """
        fn = self.handler_for(tool_name)
        return fn(**(args or {}))

    async def dispatch_async(
        self, tool_name: str, args: dict[str, Any] | None = None
    ) -> Any:
        """Await the handler for *tool_name* if it is async, else call it directly.

        Args:
            tool_name: The tool to invoke.
            args: Keyword arguments forwarded to the handler.

        Returns:
            The handler's return value (awaited if coroutine).

        Raises:
            ToolNotFoundError: If *tool_name* is not registered.
        """
        fn = self.handler_for(tool_name)
        result = fn(**(args or {}))
        if inspect.iscoroutine(result):
            return await result
        return result

    # ------------------------------------------------------------------
    # Merge
    # ------------------------------------------------------------------

    def merge(self, other: ToolRouter, *, overwrite: bool = False) -> None:
        """Import all handlers from *other* into this router.

        Args:
            other: Another :class:`ToolRouter` whose handlers to import.
            overwrite: If ``True``, existing handlers are replaced.  If
                ``False`` (default), existing names are skipped.
        """
        for name, fn in other._handlers.items():
            if overwrite or name not in self._handlers:
                self._handlers[name] = fn

    def __len__(self) -> int:
        return len(self._handlers)

    def __contains__(self, tool_name: str) -> bool:
        return tool_name in self._handlers

    def __repr__(self) -> str:
        return f"ToolRouter(tools={self.list_tools()!r})"
