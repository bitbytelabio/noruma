import ast
import asyncio
import contextlib
import inspect
import io
import json
import os
import subprocess
import sys
import traceback

# Protocol replies go to a private copy of fd 1; stray fd-1 writes (C extensions,
# subprocesses) land on stderr, which the host drains separately.
proto_fd = os.dup(1)
os.dup2(2, 1)

FLAGS = ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
CELL = "<cell>"

loop = asyncio.new_event_loop()
asyncio.set_event_loop(loop)


def __noruma_sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.stdout:
        print(r.stdout, end="")
    if r.stderr:
        print(r.stderr, end="", file=sys.stderr)


g = {"__name__": "__main__", "__noruma_sh": __noruma_sh}


def run_code(co):
    v = eval(co, g)
    if co.co_flags & inspect.CO_COROUTINE:
        v = loop.run_until_complete(v)
    return v


def run(code):
    tree = ast.parse(code, CELL, "exec")
    tail = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        tail = ast.Expression(tree.body.pop().value)
    run_code(compile(tree, CELL, "exec", flags=FLAGS))
    if tail is None:
        return None
    return run_code(compile(tail, CELL, "eval", flags=FLAGS))


def format_error(e):
    tb = e.__traceback__
    while tb is not None and tb.tb_frame.f_code.co_filename != CELL:
        tb = tb.tb_next
    return "".join(traceback.format_exception(type(e), e, tb))


def reply(resp):
    data = (json.dumps(resp) + "\n").encode("utf-8")
    view = memoryview(data)
    written = 0
    while written < len(data):
        try:
            n = os.write(proto_fd, view[written:])
            if n <= 0:
                return
            written += n
        except KeyboardInterrupt:
            continue


def main():
    while True:
        try:
            line = sys.stdin.readline()
        except KeyboardInterrupt:
            continue
        if not line:
            return
        try:
            req = json.loads(line)
        except ValueError:
            continue
        out, err = io.StringIO(), io.StringIO()
        resp = {"id": req.get("id"), "value": None, "error": None}
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                v = run(req.get("code", ""))
            if v is not None:
                resp["value"] = repr(v)
        except KeyboardInterrupt:
            resp["error"] = "KeyboardInterrupt"
        except BaseException as e:  # noqa: BLE001 - every cell failure is reported
            resp["error"] = format_error(e)
        resp["stdout"] = out.getvalue()
        resp["stderr"] = err.getvalue()
        reply(resp)


main()
