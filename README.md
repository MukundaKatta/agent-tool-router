# agent-tool-router

Dispatch AI agent tool calls to registered handler functions.

Maps tool names to sync or async callables. Provides a `@router.tool` decorator and a `dispatch` / `dispatch_async` pair so your agent loop can route incoming tool-call dicts without a big `if/elif` chain.

## Install

```bash
pip install agent-tool-router
```

## Quick start

```python
from agent_tool_router import ToolRouter

router = ToolRouter()

@router.tool("add")
def add(x: int, y: int) -> int:
    return x + y

@router.tool("greet")
async def greet(name: str) -> str:
    return f"Hello, {name}!"

# sync dispatch
result = router.dispatch("add", {"x": 3, "y": 4})  # 7

# async dispatch — works for both sync and async handlers
import asyncio
result = asyncio.run(router.dispatch_async("greet", {"name": "Alice"}))
# "Hello, Alice!"
```

## API

### `ToolRouter()`

Create an empty router.

### Registration

```python
router.register("name", fn)               # explicit
router.tool("name")(fn)                   # decorator form
@router.tool("name")                      # decorator usage
def my_handler(**kwargs): ...
```

### Dispatch

```python
router.dispatch("name", {"x": 1})         # sync — returns result
await router.dispatch_async("name", args) # async — awaits coroutines
```

Both raise `ToolNotFoundError` for unknown tool names.

### Introspection

```python
router.has_tool("name")    # bool
router.list_tools()        # sorted list of names
router.handler_for("name") # the callable
"name" in router           # bool
len(router)                # count
```

### `unregister(tool_name)`

Removes the handler; raises `ToolNotFoundError` if not registered.

### `merge(other, *, overwrite=False)`

Import all handlers from another `ToolRouter`. Existing names are skipped unless `overwrite=True`.

### `ToolNotFoundError`

`KeyError` subclass with `.tool_name` and `.registered` attributes.

## License

MIT
