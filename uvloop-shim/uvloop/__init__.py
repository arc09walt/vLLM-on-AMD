"""uvloop, answered by asyncio - a Windows shim for the vLLM-on-AMD road.

uvloop is a libuv-backed event loop that does not build on Windows.
vLLM 0.34 imports it at the top of vllm/v1/utils.py and calls it in
exactly the places an event loop is started - uvloop.run(...) around
the API server worker, uvloop.install() in the serve/launch paths.
On Windows, asyncio's own proactor loop is the standing loop and
uvicorn already knows how to live on it, so this shim answers
uvloop's surface from asyncio: same contract, the platform's loop
underneath. It is not a port of libuv and claims no speed over
asyncio; it exists so the import and the calls have honest answers.

Part of vLLM made Windows on the RX 6800 (Road B, off the
KTransformers brick). Packaging by Songwright.
"""

import asyncio

__version__ = "0.21.0+brick"


class EventLoopPolicy(asyncio.DefaultEventLoopPolicy):
    """uvloop's policy, answered by the platform default policy."""


def new_event_loop():
    return asyncio.new_event_loop()


def install():
    asyncio.set_event_loop_policy(EventLoopPolicy())


def run(main, *, loop_factory=None, debug=None):
    """uvloop.run: run a coroutine to completion on a fresh loop."""
    if loop_factory is not None:
        loop = loop_factory()
        asyncio.set_event_loop(loop)
        try:
            if debug is not None and hasattr(loop, "set_debug"):
                loop.set_debug(debug)
            return loop.run_until_complete(main)
        finally:
            loop.close()
            asyncio.set_event_loop(None)
    return asyncio.run(main, debug=debug)
