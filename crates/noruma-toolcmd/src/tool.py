"""The agent's tools for a program of its shell.

    import tool
    text = tool.traffic_get(ids=["1798673768-638c247b"])
    data = tool.json("traffic_get", {"ids": ["1798673768-638c247b"]})
    texts = tool.all([["traffic_get", {"ids": [i]}] for i in ids])

A tool that fails raises tool.ToolError with its message.
"""

import json as _json
import os as _os
import socket as _socket
import struct as _struct
import sys as _sys
from concurrent.futures import ThreadPoolExecutor as _Pool
from contextlib import suppress as _suppress

# The frames of frame.rs: payload length, kind, call; then the payload.
_HEAD = _struct.Struct(">IBI")
_INPUT, _RUN, _ACK = 1, 2, 3
_OUT, _ERR, _EXIT, _IMAGE, _SAVE = 17, 18, 19, 21, 22
_MAX_CHUNK = 64 * 1024
_MAX_INPUT = 16 * 1024 * 1024
_LOST = "tool: the call that started this command has ended; tools answer only while it runs"


class ToolError(Exception):
    pass


def _call(name, args=None, /, **kw):
    name = str(name)
    given = {"origin": "-", "text": _json.dumps({**(args or {}), **kw})}
    request = {"name": "tool", "args": [name, "-j", given], "cwd": _cwd()}
    request = _json.dumps(request).encode("ascii")
    if len(request) > _MAX_INPUT:
        raise ToolError(f"tool: the input of a call is limited to {_MAX_INPUT >> 20} MiB")
    with _socket.socket(_socket.AF_UNIX) as sock:
        # The program may have set a default; a tool takes as long as it takes.
        sock.settimeout(None)
        try:
            sock.connect(_os.path.join(_os.environ.get("NORUMA_TOOLS", ""), "sock"))
        except OSError:
            raise ToolError(_LOST) from None
        try:
            # A supervisor that refuses the call does not read it, but says why.
            with _suppress(ConnectionError):
                for at in range(0, len(request), _MAX_CHUNK):
                    _send(sock, _INPUT, request[at : at + _MAX_CHUNK])
                _send(sock, _RUN)
            status, out, err = _answer(sock, name)
        except ConnectionError:
            raise ToolError(_LOST) from None
        finally:
            # A forked child has a copy of the socket, and a close here would not end the call.
            with _suppress(OSError):
                sock.shutdown(_socket.SHUT_RDWR)
    if status:
        raise ToolError(err.decode("utf-8", "replace").strip() or f"{name} failed")
    return out.decode("utf-8", "replace")


def _cwd():
    try:
        return _os.fsencode(_os.getcwd()).decode("utf-8", "replace")
    except OSError:
        return ""


def _send(sock, kind, payload=b""):
    # Without the flag a program that resets SIGPIPE would die of a lost supervisor.
    sock.sendall(_HEAD.pack(len(payload), kind, 0) + payload, _socket.MSG_NOSIGNAL)


def _read(stream, size):
    data = stream.read(size)
    if len(data) < size:
        raise ConnectionError("the supervisor is gone")
    return data


def _answer(sock, name):
    """The exit status, the output and the errors of the call."""
    out, err, image = bytearray(), bytearray(), bytearray()
    parts = {_OUT: out, _ERR: err, _IMAGE: image}
    has_text = False
    with sock.makefile("rb") as stream:
        while True:
            size, kind, _ = _HEAD.unpack(_read(stream, _HEAD.size))
            payload = _read(stream, size)
            if kind in parts:
                parts[kind].extend(payload)
                has_text = has_text or kind == _OUT
                # The host sends no more than a window ahead of these.
                with _suppress(ConnectionError):
                    _send(sock, _ACK, _struct.pack(">I", size))
            elif kind == _SAVE:
                try:
                    line = _save(name.replace("/", "_"), payload.decode("utf-8"), image)
                except OSError as error:
                    line = f"[image not saved: {error}]"
                image.clear()
                # Next to an answer in text, which the program may read, it is a remark.
                if has_text:
                    with _suppress(OSError):
                        print(line, file=_sys.stderr, flush=True)
                else:
                    out += _os.fsencode(line) + b"\n"
            elif kind == _EXIT:
                return payload[0], out, err
            else:
                raise ConnectionError("no answer to a call")


def _save(tool, extension, image):
    """Puts an image into a new file of the working directory, or of the temporary one."""
    temporary = _os.environ.get("TMPDIR") or "/tmp"
    try:
        here = _os.getcwd()
    except OSError:
        here = temporary
    last = FileExistsError("every name is taken")
    for place in (here, temporary):
        for n in range(1, 10_000):
            path = _os.path.join(place, f"{tool}-{n}.{extension}")
            try:
                file = open(path, "xb")
            except FileExistsError:
                continue
            except OSError as error:
                last = error
                break
            with file:
                file.write(image)
            return path
    raise last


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
