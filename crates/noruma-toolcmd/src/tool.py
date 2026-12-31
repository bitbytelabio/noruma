"""The agent's tools for a program of its shell.

    import tool
    text = tool.traffic_get(ids=["1798673768-638c247b"])
    data = tool.json("traffic_get", {"ids": ["1798673768-638c247b"]})
    texts = tool.all([["traffic_get", {"ids": [i]}] for i in ids])

A tool that fails raises tool.ToolError with its message.
"""

import json as _json
import os as _os
import subprocess as _subprocess
import sys as _sys
from concurrent.futures import ThreadPoolExecutor as _Pool


class ToolError(Exception):
    pass


def _call(name, args=None, /, **kw):
    given = _json.dumps({**(args or {}), **kw}).encode("utf-8")
    command = [_os.path.join(_os.environ["NORUMA_TOOLS"], "bin", "tool"), str(name), "-j", "-"]
    done = _subprocess.run(command, input=given, capture_output=True)
    if done.returncode:
        raise ToolError(done.stderr.decode("utf-8", "replace").strip() or f"{name} failed")
    return done.stdout.decode("utf-8", "replace")


def json(name, args=None, /, **kw):
    """The answer of a tool that answers in JSON, read."""
    return _json.loads(_call(name, args, **kw))


def all(calls):
    """The answers to several [name, args], asked for at the same time."""
    calls = list(calls)
    with _Pool(16) as pool:
        return list(pool.map(lambda call: _call(*call), calls))


class _Tools(type(_sys)):
    def __call__(self, name, args=None, /, **kw):
        return _call(name, args, **kw)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda args=None, /, **kw: _call(name, args, **kw)


_sys.modules[__name__].__class__ = _Tools
