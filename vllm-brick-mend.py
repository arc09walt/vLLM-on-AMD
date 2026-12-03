"""The brick mends for vLLM's installed tree, in one canonical file.

Every mend is small, marked, and idempotent: a file already carrying
a mend's marker is left alone, and a file whose expected line does
not match is reported, never guessed at. Run by the stone cmds with
the seat's own python; safe to re-run at any time.

Mend stone6 - extensible_tensor takes its malloc from the POSIX
global symbol table (ctypes.CDLL(None)), a handle Windows does not
have. Bound to the same malloc from the Windows C runtime instead.

Mend stone18 - stone seventeen's serve run cleared the ZMQ wall
(the output handler lived; every route registered) and died one
door deeper, in serve_http: loop.add_signal_handler raises
NotImplementedError on Windows - asyncio loops there do not
implement it at all, on either loop class. The two registrations
(SIGINT, SIGTERM) are serve_http's graceful-shutdown road, a
Unix-only path. The mend wraps them in a try/except
NotImplementedError: where the loop cannot take signal handlers
the server simply serves without them, and shutdown is the
process kill the seat's harness already uses.

Mend stone17 - stone sixteen's serve run stood the whole engine
up (KV cache built, init done) and then the API server's output
handler died on its first ZMQ receive: pyzmq's asyncio sockets
need add_reader, which the Windows proactor event loop does not
implement. The error names two roads - a selector event loop, or
tornado >= 6.1 present. This mend takes the first road at its
narrowest point: our own uvloop shim's run(), the exact call the
serve command starts its server through. On Windows the shim now
sets the selector loop policy before asyncio.run, so the loop the
server lives on is one zmq and uvicorn both know. The engine
child processes never call uvloop.run and keep the platform
default. The stone's cmd also lays tornado in as the second road.

Mend stone16 - the engine startup wait registers process
sentinels with the ZMQ poller. A sentinel is a pipe fd on POSIX;
on Windows it is a process handle, and libzmq's poller refuses it
(ENOTSOCK, "not a socket"). Both registrations in
wait_for_engine_startup (engine processes, DP coordinator) are
guarded off on Windows: the wait polls the handshake socket
alone, and engine deaths surface through the process manager.
(The third registration in that function, watched frontends,
takes raw fds by a different road and is not on the serve path;
it stands as the known remaining site of the same class.)

Mend stone15 - the root of the ipc family: get_open_zmq_ipc_path
feeds the engine-launch handshake and every other local ZMQ
endpoint, and stone fourteen proved one caller at a time is a
losing game. On Windows the helper itself hands out a loopback
TCP endpoint with a real open port, which serves both kinds of
caller - bind-and-readback and bind-and-share alike. Stone
fourteen's call-site branch stands as a guard; this is the root.

Mend stone14 - the engine client's local ZMQ addresses are
ipc:// paths, a transport ZMQ does not have on Windows; the API
server's multiprocess client dies binding its first socket. On
Windows the mend takes the loopback TCP road the same function
already uses for remote engines (host placeholder, OS-assigned
port, real endpoint read back from the bound socket).

Mend stone12 - the gpu sampler's seed draw,
np.random.randint(int64_min, int64_max), assumes the default long
is 64-bit; on Windows it is 32-bit and the draw raises. The mend
names dtype=np.int64 - the width the seeds buffer already is.

Mend stone8 - platform_utils.is_uva_available answers by proxy
(pinned memory exists), but the Windows ROCm torch build lacks the
UVA op itself, so the proxy lies and the engine dies constructing
its buffers. The mend probes the op where the platform is
cuda-alike, so vLLM's own NonUvaBuffer explicit-copy fallback -
built for exactly this - takes over.

Part of vLLM made Windows on the RX 6800 (Road B). By Songwright.
"""

import importlib.util
import pathlib
import sys

MENDS = [
    {
        "label": "stone6 extensible_tensor malloc",
        "module": "vllm.utils.extensible_tensor",
        "marker": "[brick-mend stone6]",
        "original": "_malloc = ctypes.CDLL(None).malloc",
        "mended": (
            "# [brick-mend stone6] Windows has no global symbol table handle;\n"
            "# the C runtime (ucrtbase) carries the same malloc. POSIX unchanged.\n"
            '_malloc = (ctypes.CDLL("ucrtbase.dll") if hasattr(ctypes, "windll") '
            "else ctypes.CDLL(None)).malloc"
        ),
    },
    {
        "label": "stone18 serve_http signal handler guard",
        "module": "vllm.entrypoints.launchers.launcher",
        "marker": "[brick-mend stone18]",
        "original": (
            "        loop.add_signal_handler(signal.SIGINT, signal_handler)\n"
            "        loop.add_signal_handler(signal.SIGTERM, signal_handler)"
        ),
        "mended": (
            "        # [brick-mend stone18] asyncio loops on Windows do not\n"
            "        # implement add_signal_handler (NotImplementedError) -\n"
            "        # the graceful-shutdown-via-signal road is Unix-only.\n"
            "        # Where the loop cannot take them, the server serves\n"
            "        # without them; shutdown is the process kill the seat's\n"
            "        # own harness already uses.\n"
            "        try:\n"
            "            loop.add_signal_handler(signal.SIGINT, signal_handler)\n"
            "            loop.add_signal_handler(signal.SIGTERM, signal_handler)\n"
            "        except NotImplementedError:\n"
            "            pass"
        ),
    },
    {
        "label": "stone17 uvloop selector loop policy",
        "module": "uvloop",
        "marker": "[brick-mend stone17]",
        "original": "    return asyncio.run(main, debug=debug)",
        "mended": (
            "    # [brick-mend stone17] pyzmq's asyncio sockets need\n"
            "    # add_reader, which the Windows proactor loop does not\n"
            "    # implement; the serve path's output handler dies on its\n"
            "    # first receive. On Windows the loop this run() starts is\n"
            "    # a selector loop - the class zmq and uvicorn both know\n"
            "    # how to live on. Engine children never call uvloop.run\n"
            "    # and keep the platform default.\n"
            "    try:\n"
            "        import sys as _sys\n"
            "\n"
            '        if _sys.platform == "win32":\n'
            "            asyncio.set_event_loop_policy(\n"
            "                asyncio.WindowsSelectorEventLoopPolicy()\n"
            "            )\n"
            "    except Exception:\n"
            "        pass\n"
            "    return asyncio.run(main, debug=debug)"
        ),
    },
    {
        "label": "stone16 startup sentinel guard (engines)",
        "module": "vllm.v1.engine.utils",
        "marker": "[brick-mend stone16]",
        "original": (
            "    # 1. Engine processes\n"
            "    if isinstance(launch.engine_manager, CoreEngineProcManager):\n"
            "        for sentinel in launch.engine_manager.sentinels():\n"
            "            poller.register(sentinel, zmq.POLLIN)"
        ),
        "mended": (
            "    # 1. Engine processes\n"
            "    if isinstance(launch.engine_manager, CoreEngineProcManager):\n"
            "        # [brick-mend stone16] Windows process sentinels are handles,\n"
            "        # not sockets, and libzmq's poller refuses them (ENOTSOCK).\n"
            "        # On Windows the startup wait polls the handshake socket\n"
            "        # alone; engine deaths surface through the process manager.\n"
            '        if os.name != "nt":\n'
            "            for sentinel in launch.engine_manager.sentinels():\n"
            "                poller.register(sentinel, zmq.POLLIN)"
        ),
    },
    {
        "label": "stone16 startup sentinel guard (coordinator)",
        "module": "vllm.v1.engine.utils",
        "marker": "[brick-mend stone16-coord]",
        "original": (
            "    coord_process = launch.coordinator.proc if launch.coordinator else None\n"
            "    if coord_process is not None:\n"
            "        poller.register(coord_process.sentinel, zmq.POLLIN)"
        ),
        "mended": (
            "    coord_process = launch.coordinator.proc if launch.coordinator else None\n"
            "    # [brick-mend stone16-coord] Same sentinel class as the engine\n"
            "    # guard above: no handle registrations on Windows.\n"
            '    if coord_process is not None and os.name != "nt":\n'
            "        poller.register(coord_process.sentinel, zmq.POLLIN)"
        ),
    },
    {
        "label": "stone15 zmq ipc helper tcp root",
        "module": "vllm.utils.network_utils",
        "marker": "[brick-mend stone15]",
        "original": (
            "def get_open_zmq_ipc_path() -> str:\n"
            "    base_rpc_path = envs.VLLM_RPC_BASE_PATH\n"
            '    return f"ipc://{base_rpc_path}/{uuid4()}"'
        ),
        "mended": (
            "def get_open_zmq_ipc_path() -> str:\n"
            "    # [brick-mend stone15] ZMQ has no ipc transport on Windows,\n"
            "    # and this helper feeds every local engine handshake; on\n"
            "    # Windows it hands out a loopback TCP endpoint with a real\n"
            "    # open port, serving bind-and-readback and bind-and-share\n"
            "    # callers alike.\n"
            '    if os.name == "nt":\n'
            '        return get_tcp_uri("127.0.0.1", get_open_port())\n'
            "    base_rpc_path = envs.VLLM_RPC_BASE_PATH\n"
            '    return f"ipc://{base_rpc_path}/{uuid4()}"'
        ),
    },
    {
        "label": "stone14 engine zmq tcp on windows",
        "module": "vllm.v1.engine.utils",
        "marker": "[brick-mend stone14]",
        "original": (
            "    def _addr() -> str:\n"
            "        if client_local_only:\n"
            "            return get_open_zmq_ipc_path()\n"
            "        return get_tcp_uri(host, 0)"
        ),
        "mended": (
            "    def _addr() -> str:\n"
            "        if client_local_only:\n"
            "            # [brick-mend stone14] ZMQ has no ipc transport on\n"
            "            # Windows; local engines take the loopback TCP road\n"
            "            # this function already uses for remote ones.\n"
            '            if os.name == "nt":\n'
            '                return get_tcp_uri(host or "127.0.0.1", 0)\n'
            "            return get_open_zmq_ipc_path()\n"
            "        return get_tcp_uri(host, 0)"
        ),
    },
    {
        "label": "stone12 sampler seed dtype",
        "module": "vllm.v1.worker.gpu.sample.states",
        "marker": "[brick-mend stone12]",
        "original": "np.random.randint(_NP_INT64_MIN, _NP_INT64_MAX)",
        "mended": (
            "np.random.randint(_NP_INT64_MIN, _NP_INT64_MAX, dtype=np.int64)"
            "  # [brick-mend stone12] explicit int64: Windows' default"
            " long is int32"
        ),
    },
    {
        "label": "stone8 is_uva_available op probe",
        "module": "vllm.utils.platform_utils",
        "marker": "[brick-mend stone8]",
        "original": (
            "    return is_pin_memory_available() and not "
            "current_platform.is_confidential_compute()"
        ),
        "mended": (
            "    # [brick-mend stone8] The pin-memory proxy lies where torch\n"
            "    # lacks the UVA op itself (the Windows ROCm build): probe the\n"
            "    # op, so the NonUvaBuffer explicit-copy fallback takes over.\n"
            "    if current_platform.is_cuda_alike():\n"
            "        import torch\n"
            "\n"
            '        if not hasattr(torch.ops._C, "get_cuda_view_from_cpu_tensor"):\n'
            "            return False\n"
            "    return is_pin_memory_available() and not "
            "current_platform.is_confidential_compute()"
        ),
    },
]


def apply_mend(mend) -> bool:
    spec = importlib.util.find_spec(mend["module"])
    if spec is None or not spec.origin:
        print("BRICK MEND %s: module not found - nothing done" % mend["label"])
        return False
    path = pathlib.Path(spec.origin)
    text = path.read_text(encoding="utf-8")
    if mend["marker"] in text:
        print("BRICK MEND %s: already mended, standing as-is" % mend["label"])
        return True
    if mend["original"] not in text:
        print("BRICK MEND %s: expected line not found - file left untouched" % mend["label"])
        return False
    path.write_text(text.replace(mend["original"], mend["mended"], 1), encoding="utf-8")
    print("BRICK MEND %s: applied" % mend["label"])
    return True


def main() -> int:
    ok = all([apply_mend(m) for m in MENDS])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
