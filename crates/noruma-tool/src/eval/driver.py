import ast
import asyncio
import base64
import contextlib
import inspect
import io
import json
import os
import queue
import subprocess
import sys
import threading
import time
import traceback

# Protocol frames go to a private copy of fd 1; stray fd-1 writes (C extensions,
# subprocesses) land on stderr, which the host drains separately. Requests and tool
# replies arrive on a private copy of fd 0; cell code sees an empty stdin.
proto_fd = os.dup(1)
os.dup2(2, 1)
proto_in = os.fdopen(os.dup(0), "r", encoding="utf-8")
_null = os.open(os.devnull, os.O_RDONLY)
os.dup2(_null, 0)
os.close(_null)
sys.stdin = open(os.devnull, encoding="utf-8")

FLAGS = ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
CELL = "<cell>"
# The host's limits (`cell.rs`), counted in characters here.
MAX_CELL_TEXT = 8 << 20
MAX_CELL_IMAGES = 20

loop = asyncio.new_event_loop()
asyncio.set_event_loop(loop)

send_lock = threading.Lock()
requests = queue.Queue()
pending = {}
images = []
current_id = None
call_seq = 0


def send(frame, errors="replace"):
    # Not escaped: rules and hooks match the arguments of a call as they are written here. A half
    # of a surrogate pair, as in the name of a file that is no UTF-8, has no place in a frame.
    data = (json.dumps(frame, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8", errors)
    view = memoryview(data)
    with send_lock:
        written = 0
        while written < len(data):
            try:
                n = os.write(proto_fd, view[written:])
                if n <= 0:
                    return
                written += n
            except KeyboardInterrupt:
                continue


class ToolError(Exception):
    pass


def _settle(fut, msg):
    if fut.done():
        return
    if msg.get("ok"):
        fut.set_result(msg.get("text", ""))
    else:
        fut.set_exception(ToolError(msg.get("text", "")))


def reader():
    for line in proto_in:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get("type") == "tool_reply":
            fut = pending.get(msg.get("call"))
            if fut is not None:
                try:
                    fut.get_loop().call_soon_threadsafe(_settle, fut, msg)
                except RuntimeError:
                    pass
        else:
            requests.put(msg)
    requests.put(None)


async def call_tool(name, args):
    global call_seq
    if current_id is None:
        raise ToolError("tool calls are only available while a cell runs")
    call_seq += 1
    call = call_seq
    fut = asyncio.get_running_loop().create_future()
    pending[call] = fut
    try:
        frame = {"type": "tool_call", "id": current_id, "call": call, "name": name, "args": args}
        send(frame, errors="strict")
        return await fut
    finally:
        pending.pop(call, None)


class Tools:
    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda args=None, /, **kw: self(name, args, **kw)

    def __call__(self, name, args=None, /, **kw):
        merged = dict(args or {})
        merged.update(kw)
        return call_tool(name, merged)

    async def json(self, name, args=None, /, **kw):
        return json.loads(await self(name, args, **kw))

    async def all(self, calls):
        return await asyncio.gather(*(self(*call) for call in calls))


def display_image(data, media_type="image/png"):
    if hasattr(data, "savefig"):
        buf = io.BytesIO()
        data.savefig(buf, format="png")
        data, media_type = buf.getvalue(), "image/png"
    if isinstance(data, str):
        if data.startswith("data:") and "," in data:
            data = data.split(",", 1)[1]
        b64 = data
    elif isinstance(data, (bytes, bytearray, memoryview)):
        b64 = base64.b64encode(bytes(data)).decode("ascii")
    else:
        raise TypeError("display_image expects bytes, a base64 string, or an object with savefig()")
    if not b64:
        raise ValueError("display_image: empty image")
    if len(images) >= MAX_CELL_IMAGES:
        raise ValueError(f"display_image: more than {MAX_CELL_IMAGES} images in one cell; show the rest in the next one")
    images.append({"data": b64, "media_type": str(media_type)})


def cap_text(s):
    if len(s) <= MAX_CELL_TEXT:
        return s
    return f"{s[:MAX_CELL_TEXT]}\n[{len(s) - MAX_CELL_TEXT} more characters dropped; write big output to a file]\n"


class Out(io.TextIOBase):
    def __init__(self, stream):
        self.stream = stream
        self.parts = []
        self.room = MAX_CELL_TEXT
        self.dropped = 0
        self.unsent = []
        self.last = 0.0

    def writable(self):
        return True

    def write(self, s):
        s = str(s)
        kept = s[: self.room]
        if kept:
            self.parts.append(kept)
            self.room -= len(kept)
        self.dropped += len(s) - len(kept)
        if self.stream and current_id is not None:
            self.unsent.append(s)
            now = time.monotonic()
            if now - self.last >= 0.2:
                send({"type": "progress", "id": current_id, "text": "".join(self.unsent)[-2000:]})
                self.unsent = []
                self.last = now
        return len(s)

    def getvalue(self):
        note = f"\n[{self.dropped} more characters dropped; write big output to a file]\n" if self.dropped else ""
        return "".join(self.parts) + note


def __noruma_sh(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    while True:
        try:
            out, err = p.communicate(timeout=0.05)
            break
        except subprocess.TimeoutExpired:
            continue
        except KeyboardInterrupt:
            p.kill()
            raise
    if out:
        print(out, end="")
    if err:
        print(err, end="", file=sys.stderr)


g = {
    "__name__": "__main__",
    "__noruma_sh": __noruma_sh,
    "tool": Tools(),
    "ToolError": ToolError,
    "display_image": display_image,
}


def run_awaitable(v):
    task = asyncio.ensure_future(v, loop=loop)
    try:
        return loop.run_until_complete(task)
    except BaseException:
        task.cancel()
        with contextlib.suppress(BaseException):
            loop.run_until_complete(task)
        raise


def run_code(co):
    v = eval(co, g)
    return run_awaitable(v) if co.co_flags & inspect.CO_COROUTINE else v


def run(code):
    tree = ast.parse(code, CELL, "exec")
    tail = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        tail = ast.Expression(tree.body.pop().value)
    run_code(compile(tree, CELL, "exec", flags=FLAGS))
    if tail is None:
        return None
    v = run_code(compile(tail, CELL, "eval", flags=FLAGS))
    # A call nobody awaited. A task is state of the cell: showing it must not wait for it.
    return run_awaitable(v) if inspect.iscoroutine(v) else v


def format_error(e):
    tb = e.__traceback__
    while tb is not None and tb.tb_frame.f_code.co_filename != CELL:
        tb = tb.tb_next
    return "".join(traceback.format_exception(type(e), e, tb))


def main():
    global current_id
    threading.Thread(target=reader, daemon=True).start()
    while True:
        try:
            req = requests.get()
        except KeyboardInterrupt:
            continue
        if req is None:
            return
        if req.get("type") != "run":
            continue
        current_id = req.get("id")
        images.clear()
        out, err = Out(True), Out(False)
        resp = {"type": "result", "id": current_id, "value": None, "error": None}
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                v = run(req.get("code", ""))
            if v is not None:
                is_text = isinstance(v, str) and "\n" in v
                resp["value"] = cap_text(v if is_text else repr(v))
        except KeyboardInterrupt:
            resp["error"] = "KeyboardInterrupt"
        except BaseException as e:  # noqa: BLE001 - every cell failure is reported
            resp["error"] = cap_text(format_error(e))
        finally:
            current_id = None
            for fut in pending.values():
                if not fut.done():
                    fut.cancel()
            pending.clear()
        resp["stdout"] = out.getvalue()
        resp["stderr"] = err.getvalue()
        resp["images"] = list(images)
        send(resp)


main()
