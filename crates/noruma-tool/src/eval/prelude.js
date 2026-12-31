// Globals of the embedded Eval JS kernel, layered over the `__n_*` natives.
(() => {
  const g = globalThis;
  const IDENT = /^[A-Za-z_$][\w$]*$/;

  function inspect(v, depth = 4, seen = []) {
    const t = typeof v;
    if (t === "string") return "'" + v.replace(/\\/g, "\\\\").replace(/'/g, "\\'") + "'";
    if (v === null || v === undefined || t === "number" || t === "boolean" || t === "symbol") return String(v);
    if (t === "bigint") return String(v) + "n";
    if (t === "function") return v.name ? `[Function: ${v.name}]` : "[Function (anonymous)]";
    if (v instanceof Error) return v.stack ? `${v.name}: ${v.message}\n${v.stack}` : `${v.name}: ${v.message}`;
    if (v instanceof Date) return isNaN(v) ? "Invalid Date" : v.toISOString();
    if (seen.includes(v)) return "[Circular]";
    const inner = seen.concat([v]);
    if (Array.isArray(v)) {
      if (v.length === 0) return "[]";
      if (depth < 0) return "[Array]";
      return "[ " + v.map((x) => inspect(x, depth - 1, inner)).join(", ") + " ]";
    }
    if (v instanceof Map) {
      if (depth < 0) return "[Map]";
      const items = [...v].map(([k, x]) => inspect(k, depth - 1, inner) + " => " + inspect(x, depth - 1, inner));
      return `Map(${v.size}) {` + (items.length ? " " + items.join(", ") + " " : "") + "}";
    }
    if (v instanceof Set) {
      if (depth < 0) return "[Set]";
      const items = [...v].map((x) => inspect(x, depth - 1, inner));
      return `Set(${v.size}) {` + (items.length ? " " + items.join(", ") + " " : "") + "}";
    }
    if (v instanceof Promise) return "Promise { <pending> }";
    const keys = Object.keys(v);
    if (keys.length === 0) return "{}";
    if (depth < 0) return "[Object]";
    return "{ " + keys.map((k) => (IDENT.test(k) ? k : inspect(k)) + ": " + inspect(v[k], depth - 1, inner)).join(", ") + " }";
  }

  const formatArgs = (args) => args.map((a) => (typeof a === "string" ? a : inspect(a))).join(" ") + "\n";
  g.__noruma_inspect = inspect;
  g.__noruma_format_args = formatArgs;

  const log = (...a) => __n_out(formatArgs(a));
  const warn = (...a) => __n_err(formatArgs(a));
  g.console = {
    log,
    info: log,
    debug: log,
    warn,
    error: warn,
    dir: (o) => __n_out(inspect(o) + "\n"),
    table: (rows) => log(JSON.stringify(rows, null, 2)),
  };
  g.print = log;

  class ToolError extends Error {
    constructor(message) {
      super(message);
      this.name = "ToolError";
    }
  }
  g.ToolError = ToolError;
  const callTool = async (name, args) => {
    const r = JSON.parse(await __n_tool(name, JSON.stringify(args ?? {})));
    if (!r.ok) throw new ToolError(r.text);
    return r.text;
  };
  // Both `tool.Name(args)` and `tool("Name", args)`, as in Python.
  const helpers = {
    then: undefined,
    json: async (name, args) => JSON.parse(await callTool(String(name), args)),
    all: (calls) => Promise.all([...calls].map(([name, args]) => callTool(String(name), args))),
  };
  g.tool = new Proxy((name, args) => callTool(String(name), args), {
    get: (_, k) => (typeof k !== "string" ? undefined : k in helpers ? helpers[k] : (args) => callTool(k, args)),
  });

  g.displayImage = (data, mime = "image/png") => {
    if (typeof data === "string") return __n_image_b64(data, String(mime));
    if (data instanceof ArrayBuffer) return __n_image_bytes(Array.from(new Uint8Array(data)), String(mime));
    if (ArrayBuffer.isView(data)) {
      return __n_image_bytes(Array.from(new Uint8Array(data.buffer, data.byteOffset, data.byteLength)), String(mime));
    }
    throw new TypeError("displayImage expects a base64 string, a TypedArray, or an ArrayBuffer");
  };

  g.sh = async (cmd) => JSON.parse(await __n_sh(String(cmd)));
  g.__noruma_sh = async (cmd) => {
    await __n_sh_print(String(cmd));
  };

  const fileResult = (json) => {
    const r = JSON.parse(json);
    if (!r.ok) throw new Error(r.text);
    return r.text;
  };
  g.readFile = (path) => fileResult(__n_read(String(path)));
  g.writeFile = (path, text) => {
    fileResult(__n_write(String(path), String(text)));
  };

  g.sleep = async (ms) => {
    if (!(await __n_sleep(Number(ms) || 0))) throw new Error("interrupted");
  };
  let timerSeq = 0;
  const timers = new Set();
  g.setTimeout = (fn, ms = 0, ...a) => {
    const id = ++timerSeq;
    timers.add(id);
    __n_sleep(Number(ms) || 0).then((done) => {
      if (timers.delete(id) && done) fn(...a);
    });
    return id;
  };
  g.clearTimeout = (id) => {
    timers.delete(id);
  };

  g.__noruma_import__ = (spec) => {
    spec = String(spec);
    if (spec.startsWith("file://")) spec = spec.slice(7);
    if (!(spec.startsWith(".") || spec.startsWith("/"))) {
      throw new Error("only local module paths can be imported in the embedded JS kernel (no npm/node: modules)");
    }
    const abs = spec.startsWith("/") ? spec : g.__noruma_cwd.replace(/\/$/, "") + "/" + spec;
    return import(abs);
  };

  g.__noruma_run = async (thunk) => {
    try {
      const v = await thunk();
      return JSON.stringify({ ok: true, value: v === undefined ? null : inspect(v) });
    } catch (e) {
      const error =
        e instanceof Error
          ? e.stack
            ? `${e.name}: ${e.message}\n${e.stack}`
            : `${e.name}: ${e.message}`
          : "Uncaught " + inspect(e);
      return JSON.stringify({ ok: false, error });
    }
  };
})();
