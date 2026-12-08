#!/usr/bin/env python3
"""Workspace version checks and idempotent crates.io publisher for noruma.

Usage:
  python3 scripts/publish-crates.py --check-versions [--tag v0.1.0]
  python3 scripts/publish-crates.py --print-order
  python3 scripts/publish-crates.py --dry-run [--tag v0.1.0]
  python3 scripts/publish-crates.py --publish [--tag v0.1.0]
"""

from __future__ import annotations

import argparse
import datetime
import email.utils
import heapq
import json
import math
import os
import re
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO_TOML = ROOT / "Cargo.toml"
USER_AGENT = "noruma-release/1.0 (+https://github.com/bitbytelabio/noruma)"
RETRY_AFTER_RE = re.compile(r"Please try again after ([^\n.]+GMT)")


def load_root_manifest() -> dict:
    with CARGO_TOML.open("rb") as fh:
        return tomllib.load(fh)


def load_metadata() -> dict:
    raw = subprocess.check_output(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        cwd=ROOT,
        text=True,
    )
    return json.loads(raw)


def is_publishable(pkg: dict) -> bool:
    publish = pkg.get("publish")
    return publish is None or "crates-io" in publish


def workspace_packages(metadata: dict) -> dict[str, dict]:
    ws_ids = set(metadata["workspace_members"])
    return {
        pkg["name"]: pkg
        for pkg in metadata["packages"]
        if pkg["id"] in ws_ids and is_publishable(pkg)
    }


def check_versions(tag: str | None = None) -> None:
    root = load_root_manifest()
    ws = root.get("workspace", {})
    ws_version = ws.get("package", {}).get("version")
    if not ws_version:
        sys.exit("ERROR: missing [workspace.package].version in Cargo.toml")

    errors: list[str] = []

    if tag is not None:
        if not tag.startswith("v"):
            errors.append(f"Release tag {tag!r} must start with 'v'")
        else:
            tag_version = tag[1:]
            if tag_version != ws_version:
                errors.append(
                    f"Release tag {tag!r} does not match workspace.package.version ({ws_version!r})"
                )

    if "crates-io" in root.get("patch", {}):
        errors.append(
            "[patch.crates-io] is present in root Cargo.toml; cargo publish ignores patches"
        )

    metadata = load_metadata()
    pkgs = workspace_packages(metadata)
    ws_names = set(pkgs)

    for name, pkg in sorted(pkgs.items()):
        if pkg["version"] != ws_version:
            errors.append(
                f"Crate {name!r} has version {pkg['version']!r}, expected {ws_version!r}"
            )
        for dep in pkg["dependencies"]:
            if dep["kind"] == "dev":
                continue
            source = dep.get("source") or ""
            if source.startswith("git+"):
                errors.append(
                    f"Crate {name!r} has git dependency {dep['name']!r} ({source})"
                )

    ws_deps = ws.get("dependencies", {})
    for dep_name, spec in sorted(ws_deps.items()):
        if not isinstance(spec, dict):
            continue
        if "git" in spec:
            errors.append(
                f"[workspace.dependencies].{dep_name} uses a git dependency"
            )
        if "path" in spec:
            target_name = spec.get("package", dep_name)
            if target_name in ws_names:
                ver = spec.get("version")
                if ver != ws_version:
                    errors.append(
                        f"[workspace.dependencies].{dep_name} has version={ver!r}, expected {ws_version!r}"
                    )

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(1)

    print(
        f"OK: {len(pkgs)} publishable crates aligned at version {ws_version}"
        + (f" (matches tag {tag})" if tag else "")
    )


def topo_order(metadata: dict) -> list[tuple[str, str]]:
    pkgs = workspace_packages(metadata)
    ws_names = set(pkgs)

    indegree: dict[str, int] = {name: 0 for name in pkgs}
    dependents: dict[str, set[str]] = {name: set() for name in pkgs}

    for name, pkg in pkgs.items():
        seen: set[str] = set()
        for dep in pkg["dependencies"]:
            dep_name = dep["name"]
            if dep_name in ws_names and dep_name != name and dep_name not in seen:
                seen.add(dep_name)
                dependents[dep_name].add(name)
                indegree[name] += 1

    heap = [name for name, deg in indegree.items() if deg == 0]
    heapq.heapify(heap)
    ordered: list[tuple[str, str]] = []

    while heap:
        curr = heapq.heappop(heap)
        ordered.append((curr, pkgs[curr]["version"]))
        for nxt in sorted(dependents[curr]):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(heap, nxt)

    if len(ordered) != len(pkgs):
        remaining = sorted(set(pkgs) - {n for n, _ in ordered})
        sys.exit(
            f"ERROR: dependency cycle among workspace crates: {', '.join(remaining)}"
        )

    return ordered


def sparse_index_url(crate_name: str) -> str:
    n = crate_name.lower()
    if len(n) == 1:
        prefix = "1"
    elif len(n) == 2:
        prefix = "2"
    elif len(n) == 3:
        prefix = f"3/{n[0]}"
    else:
        prefix = f"{n[0:2]}/{n[2:4]}"
    return f"https://index.crates.io/{prefix}/{n}"


def is_published_on_crates_io(crate_name: str, version: str) -> bool:
    url = sparse_index_url(crate_name)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        raise
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        entry = json.loads(line)
        if entry.get("vers") == version:
            return True
    return False


def wait_for_index(crate_name: str, version: str, timeout_secs: int = 120) -> None:
    deadline = time.monotonic() + timeout_secs
    while time.monotonic() < deadline:
        try:
            if is_published_on_crates_io(crate_name, version):
                return
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] index check for {crate_name}@{version} failed: {exc}", flush=True)
        time.sleep(5)
    print(
        f"[warn] {crate_name}@{version} not yet visible in sparse index after {timeout_secs}s; continuing",
        flush=True,
    )


def parse_rate_limit_wait(output: str) -> int:
    match = RETRY_AFTER_RE.search(output)
    if match:
        try:
            retry_at = email.utils.parsedate_to_datetime(match.group(1).strip())
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=datetime.timezone.utc)
            now = datetime.datetime.now(datetime.timezone.utc)
            delta = math.ceil((retry_at - now).total_seconds()) + 15
            return max(30, min(delta, 900))
        except Exception:  # noqa: BLE001
            pass
    return 615


def run_capture(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    chunks: list[str] = []
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        chunks.append(line)
    rc = proc.wait()
    return rc, "".join(chunks)


def publish_crate(crate_name: str, version: str) -> None:
    if is_published_on_crates_io(crate_name, version):
        print(f"[skip] {crate_name}@{version} already on crates.io", flush=True)
        return

    max_attempts = 8
    for attempt in range(1, max_attempts + 1):
        print(
            f"[publish] {crate_name}@{version} (attempt {attempt}/{max_attempts})",
            flush=True,
        )
        rc, output = run_capture(
            ["cargo", "publish", "-p", crate_name, "--locked"]
        )
        if rc == 0:
            wait_for_index(crate_name, version)
            print(f"[ok] published {crate_name}@{version}", flush=True)
            return

        lower = output.lower()
        if "already uploaded" in lower or "already exists" in lower:
            print(
                f"[skip] {crate_name}@{version} reported already uploaded",
                flush=True,
            )
            wait_for_index(crate_name, version)
            return

        if (
            "status 429" in lower
            or "too many requests" in lower
            or "please try again after" in lower
        ):
            wait_secs = parse_rate_limit_wait(output)
            print(
                f"[rate-limit] {crate_name}@{version}: sleeping {wait_secs}s before retry",
                flush=True,
            )
            time.sleep(wait_secs)
            continue

        if (
            "no matching package named `noruma-" in lower
            or "failed to select a version for the requirement `noruma-" in lower
        ) and attempt < max_attempts:
            print(
                f"[index-lag] {crate_name}@{version}: waiting 20s for crates.io index propagation",
                flush=True,
            )
            time.sleep(20)
            continue

        sys.exit(f"ERROR: cargo publish failed for {crate_name}@{version} (exit {rc})")

    sys.exit(f"ERROR: exhausted retries publishing {crate_name}@{version}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-versions", action="store_true")
    mode.add_argument("--print-order", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--publish", action="store_true")
    parser.add_argument("--tag", help="Optional git tag (e.g. v0.1.0) to match against workspace version")
    args = parser.parse_args()

    if args.check_versions:
        check_versions(args.tag)
        return

    metadata = load_metadata()
    order = topo_order(metadata)

    if args.print_order:
        for idx, (name, version) in enumerate(order, 1):
            print(f"{idx:2d}. {name} {version}")
        return

    check_versions(args.tag)

    if args.dry_run:
        rc, _ = run_capture(["cargo", "publish", "--workspace", "--dry-run", "--locked"])
        sys.exit(rc)

    if not os.environ.get("CARGO_REGISTRY_TOKEN"):
        sys.exit("ERROR: CARGO_REGISTRY_TOKEN environment variable is not set or empty")

    for name, version in order:
        publish_crate(name, version)

    print(f"DONE: all {len(order)} crates published on crates.io", flush=True)


if __name__ == "__main__":
    main()
