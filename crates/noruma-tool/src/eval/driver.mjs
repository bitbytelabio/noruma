// Persistent JavaScript/TypeScript eval worker for noruma (Bun-first, Node >= 20 compatible).
import { Console } from "node:console";
import { spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as moduleMod from "node:module";
import * as path from "node:path";
import * as readline from "node:readline";
import { Writable } from "node:stream";
import { pathToFileURL } from "node:url";
import * as util from "node:util";

let interrupted = false;
process.on("SIGINT", () => {
  interrupted = true;
});

const PROTO_TOKEN = process.env.NORUMA_EVAL_PROTO_TOKEN || "__NORUMA_EVAL_PROTO__:";
const rawStdoutWrite = process.stdout.write.bind(process.stdout);
const rawStderrWrite = process.stderr.write.bind(process.stderr);

let activeStdout = null;
let activeStderr = null;
let activeImages = null;
let activeCwd = process.cwd();
let activePackageRoot = "";

function writeChunkTo(buf, chunk, encoding) {
  if (typeof chunk === "string") {
    buf.push(chunk);
  } else if (chunk instanceof Uint8Array) {
    buf.push(Buffer.from(chunk).toString(typeof encoding === "string" ? encoding : "utf8"));
  } else {
    buf.push(String(chunk));
  }
}

process.stdout.write = (chunk, encoding, cb) => {
  if (typeof encoding === "function") {
    cb = encoding;
    encoding = "utf8";
  }
  if (activeStdout !== null) {
    writeChunkTo(activeStdout, chunk, encoding);
    if (typeof cb === "function") cb();
    return true;
  }
  return rawStdoutWrite(chunk, encoding, cb);
};

process.stderr.write = (chunk, encoding, cb) => {
  if (typeof encoding === "function") {
    cb = encoding;
    encoding = "utf8";
  }
  if (activeStderr !== null) {
    writeChunkTo(activeStderr, chunk, encoding);
    if (typeof cb === "function") cb();
    return true;
  }
  return rawStderrWrite(chunk, encoding, cb);
};

function emitOut(text) {
  if (activeStdout !== null) activeStdout.push(text);
  else rawStdoutWrite(text);
}

function emitErr(text) {
  if (activeStderr !== null) activeStderr.push(text);
  else rawStderrWrite(text);
}

function formatArgs(args) {
  return util.formatWithOptions({ colors: false, depth: 4 }, ...args) + "\n";
}

const tableSink = new Writable({
  write(chunk, encoding, callback) {
    const text =
      typeof chunk === "string"
        ? chunk
        : Buffer.from(chunk).toString(typeof encoding === "string" ? encoding : "utf8");
    emitOut(text);
    callback();
  },
});
const tableConsole = new Console({ stdout: tableSink, stderr: tableSink, colorMode: false });

// Mutate methods on the existing global console object so Bun/JSC cached references are captured.
globalThis.console.log = (...args) => emitOut(formatArgs(args));
globalThis.console.info = (...args) => emitOut(formatArgs(args));
globalThis.console.debug = (...args) => emitOut(formatArgs(args));
globalThis.console.warn = (...args) => emitErr(formatArgs(args));
globalThis.console.error = (...args) => emitErr(formatArgs(args));
globalThis.console.dir = (obj, opts) =>
  emitOut(util.inspect(obj, { colors: false, depth: 4, ...(opts || {}) }) + "\n");
globalThis.console.table = (...args) => tableConsole.table(...args);

globalThis.print = (...args) => {
  emitOut(formatArgs(args));
};

function toBase64Image(data) {
  if (typeof data === "string") {
    const trimmed = data.trim();
    const comma = trimmed.startsWith("data:") ? trimmed.indexOf(",") : -1;
    const raw = comma >= 0 ? trimmed.slice(comma + 1) : trimmed;
    if (raw.length > 0) return raw;
    return null;
  }
  if (data instanceof Uint8Array) {
    return Buffer.from(data).toString("base64");
  }
  if (data instanceof ArrayBuffer) {
    return Buffer.from(data).toString("base64");
  }
  if (ArrayBuffer.isView(data)) {
    return Buffer.from(data.buffer, data.byteOffset, data.byteLength).toString("base64");
  }
  return null;
}

globalThis.displayImage = (data, mediaType = "image/png") => {
  const b64 = toBase64Image(data);
  if (!b64) {
    throw new TypeError("displayImage expects a Buffer, Uint8Array, ArrayBuffer, or base64 string");
  }
  if (activeImages !== null) {
    activeImages.push({ data: b64, media_type: String(mediaType || "image/png") });
  }
};

function runShell(cmd) {
  const command = String(cmd);
  if (typeof Bun !== "undefined" && typeof Bun.spawnSync === "function") {
    const res = Bun.spawnSync(["sh", "-c", command], {
      cwd: activeCwd,
      stdout: "pipe",
      stderr: "pipe",
    });
    const stdout = res.stdout ? Buffer.from(res.stdout).toString("utf8") : "";
    const stderr = res.stderr ? Buffer.from(res.stderr).toString("utf8") : "";
    if (stdout && activeStdout !== null) activeStdout.push(stdout);
    if (stderr && activeStderr !== null) activeStderr.push(stderr);
    return { stdout, stderr, exitCode: res.exitCode ?? 0 };
  }
  const res = spawnSync(command, {
    cwd: activeCwd,
    shell: true,
    encoding: "utf8",
  });
  const stdout = res.stdout || "";
  const stderr = res.stderr || "";
  if (stdout && activeStdout !== null) activeStdout.push(stdout);
  if (stderr && activeStderr !== null) activeStderr.push(stderr);
  return { stdout, stderr, exitCode: res.status ?? 0 };
}

globalThis.__noruma_sh = (cmd) => {
  runShell(cmd);
};
globalThis.sh = runShell;

function makeRequire() {
  const projectAnchor = path.join(activeCwd, "__noruma_eval__.cjs");
  const projReq = moduleMod.createRequire(projectAnchor);
  const pkgReq = activePackageRoot
    ? moduleMod.createRequire(path.join(activePackageRoot, "package.json"))
    : null;
  const reqFn = (spec) => {
    try {
      return projReq(spec);
    } catch (firstErr) {
      if (pkgReq) {
        return pkgReq(spec);
      }
      throw firstErr;
    }
  };
  reqFn.resolve = (spec, opts) => {
    try {
      return projReq.resolve(spec, opts);
    } catch (firstErr) {
      if (pkgReq) return pkgReq.resolve(spec, opts);
      throw firstErr;
    }
  };
  return reqFn;
}

globalThis.require = makeRequire();

function resolveLocalFile(spec) {
  const base = path.resolve(activeCwd, spec);
  const candidates = [
    base,
    `${base}.ts`,
    `${base}.tsx`,
    `${base}.mts`,
    `${base}.js`,
    `${base}.mjs`,
    `${base}.cjs`,
    `${base}.json`,
    path.join(base, "index.ts"),
    path.join(base, "index.js"),
    path.join(base, "index.mjs"),
  ];
  for (const c of candidates) {
    try {
      if (fs.statSync(c).isFile()) return c;
    } catch {}
  }
  return base;
}

globalThis.__noruma_import__ = async (spec) => {
  if (spec.startsWith("./") || spec.startsWith("../") || path.isAbsolute(spec)) {
    const target = resolveLocalFile(spec);
    return await import(pathToFileURL(target).href);
  }
  if (spec.startsWith("node:") || spec.startsWith("bun:") || spec.startsWith("file://")) {
    return await import(spec);
  }
  try {
    const resolved = globalThis.require.resolve(spec);
    return await import(pathToFileURL(resolved).href);
  } catch {
    return await import(spec);
  }
};

const bunTranspiler =
  typeof Bun !== "undefined" && typeof Bun.Transpiler === "function"
    ? new Bun.Transpiler({ loader: "ts", target: "bun" })
    : null;

function transpileIfNeeded(code, isTs) {
  if (!isTs) return code;
  if (bunTranspiler) {
    return bunTranspiler.transformSync(code);
  }
  if (typeof moduleMod.stripTypeScriptTypes === "function") {
    return moduleMod.stripTypeScriptTypes(code);
  }
  return code;
}

function formatError(err) {
  if (err && typeof err === "object" && typeof err.stack === "string") {
    const lines = err.stack.split("\n");
    const cellIdx = lines.findIndex((l) => l.includes("<cell>"));
    if (cellIdx > 0) {
      return lines.slice(0, cellIdx + 2).join("\n");
    }
    return err.stack;
  }
  return String(err);
}

function sendReply(resp) {
  rawStdoutWrite(PROTO_TOKEN + JSON.stringify(resp) + "\n");
}

const rl = readline.createInterface({
  input: process.stdin,
  crlfDelay: Infinity,
});

(async () => {
  for await (const line of rl) {
    if (!line.trim()) continue;
    let req;
    try {
      req = JSON.parse(line);
    } catch {
      continue;
    }
    if (req.cwd && req.cwd !== activeCwd) {
      try {
        process.chdir(req.cwd);
        activeCwd = process.cwd();
      } catch {}
    }
    if (typeof req.packageRoot === "string" && req.packageRoot !== activePackageRoot) {
      activePackageRoot = req.packageRoot;
    }
    globalThis.require = makeRequire();

    interrupted = false;
    activeStdout = [];
    activeStderr = [];
    activeImages = [];
    const resp = {
      id: req.id,
      stdout: "",
      stderr: "",
      value: null,
      error: null,
      images: [],
    };
    try {
      const jsSource = transpileIfNeeded(String(req.code ?? ""), Boolean(req.ts));
      const indirectEval = globalThis.eval;
      const maybePromise = indirectEval(`${jsSource}\n//# sourceURL=<cell>`);
      const value = await maybePromise;
      if (interrupted) {
        resp.error = "Interrupted";
      } else if (value !== undefined) {
        resp.value = util.inspect(value, {
          depth: 4,
          maxArrayLength: 100,
          breakLength: 100,
          colors: false,
        });
      }
    } catch (err) {
      resp.error = formatError(err);
    }
    resp.stdout = activeStdout.join("");
    resp.stderr = activeStderr.join("");
    resp.images = activeImages;
    activeStdout = null;
    activeStderr = null;
    activeImages = null;
    sendReply(resp);
  }
})();
