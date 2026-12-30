"""Verify singleton masks for named workers of a fresh Windows benchmark child."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess as sp
from threading import Timer
import psutil
from parallel_study import placements


def bind(process, cpus):
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    handle = ct.c_void_p
    word = ct.c_size_t
    def api(name, result, *args):
        fn = getattr(kernel, name)
        fn.restype, fn.argtypes = result, args
        return fn
    open_thread = api("OpenThread", handle, ct.c_uint, ct.c_int, ct.c_uint)
    close = api("CloseHandle", ct.c_int, handle)
    describe = api("GetThreadDescription", ct.c_long, handle, ct.POINTER(handle))
    free = api("LocalFree", handle, handle)
    assign = api("SetThreadAffinityMask", word, handle, word)
    found = {}
    for thread in process.threads():
        # THREAD_SET_INFORMATION and THREAD_QUERY_LIMITED_INFORMATION
        h = open_thread(0x0820, 0, thread.id)
        if not h:
            raise ct.WinError(ct.get_last_error())
        try:
            ptr = handle()
            if describe(h, ct.byref(ptr)) < 0:
                raise RuntimeError("worker name unavailable")
            try:
                name = ct.wstring_at(ptr) if ptr else ""
            finally:
                free(ptr)
            if name.startswith("nova-"):
                index = int(name[5:])
                if not 0 <= index < len(cpus) or index in found:
                    raise RuntimeError("ambiguous worker index")
                mask = 1 << cpus[index]
                if not assign(h, mask) or assign(h, mask) != mask:
                    raise RuntimeError("thread affinity not verified")
                found[index] = cpus[index]
        finally:
            close(h)
    if len(found) != len(cpus):
        raise RuntimeError("unidentified worker threads")
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    classes, masks = placements()
    cpus, count = masks["physical"]
    args.directory.mkdir(parents=True, exist_ok=False)
    for i in range(6):
        with sp.Popen(["target/release/examples/assigned.exe", str(count)],
                      env=dict(os.environ, NOVA_WAIT="1"), stdin=sp.PIPE, stdout=sp.PIPE,
                      text=True, creationflags=sp.CREATE_NO_WINDOW) as child:
            watchdog = Timer(120, child.kill)
            watchdog.start()
            try:
                if child.stdout.readline().strip() != "ready":
                    raise RuntimeError("worker startup failed")
                assignment = bind(psutil.Process(child.pid), cpus)
                out, _ = child.communicate("go\n", timeout=120)
                if child.returncode:
                    raise RuntimeError("assignment run failed")
                data = {"classes": classes, "assignment": assignment,
                        "rows": [json.loads(row) for row in out.splitlines()]}
                (args.directory/f"{i}.json").write_text(json.dumps(data))
            finally:
                watchdog.cancel()
                if child.poll() is None:
                    child.kill()


if __name__ == "__main__":
    main()
