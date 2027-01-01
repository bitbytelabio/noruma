#!/usr/bin/env bash
# Checks the Verus proofs. Downloads the pinned Verus on first use (to ~/.cache/verus).
#
#   scripts/verus.sh            every crate with proofs
#   scripts/verus.sh -p CRATE   one crate
#
# To update: take a new release, its toolchain (version.json) and its checksums, and set the
# vstd version that `cargo verus new` writes in Cargo.toml. kage, noruma and sato must pin the
# same vstd: sato links all three, and Cargo takes only one.
set -euo pipefail

version=0.2026.12.20.7c69201
toolchain=1.100.1

case "$(uname -s)-$(uname -m)" in
Linux-x86_64)
    platform=x86-linux
    sha256=eadaef1792343e7bb8c220d63411d228d898085f5a66bca79e15754cf443b365
    ;;
Linux-aarch64)
    platform=arm64-linux
    sha256=56a7e8e065e86b8fb0532f5543c7290061f8c86b0788d15df8b6a8b1f22bb8aa
    ;;
Darwin-arm64)
    platform=arm64-macos
    sha256=2b4d17369c8e8e19d20455cda8ac057685c0f0735483ea964f99f4c7ba56627c
    ;;
*)
    echo "no pinned Verus for $(uname -sm)" >&2
    exit 1
    ;;
esac

cache="${XDG_CACHE_HOME:-$HOME/.cache}/verus/$version"
if [[ ! -x "$cache/verus-$platform/cargo-verus" ]]; then
    mkdir -p "$cache"
    tmp="$(mktemp -d "$cache/tmp.XXXXXX")"
    trap 'rm -rf "$tmp"' EXIT
    curl -fsSL --retry 3 -o "$tmp/verus.zip" \
        "https://github.com/verus-lang/verus/releases/download/release/$version/verus-$version-$platform.zip"
    if command -v sha256sum >/dev/null; then
        echo "$sha256  $tmp/verus.zip" | sha256sum -c - >&2
    else
        echo "$sha256  $tmp/verus.zip" | shasum -a 256 -c - >&2
    fi
    unzip -q "$tmp/verus.zip" -d "$tmp"
    mv "$tmp/verus-$platform" "$cache/"
    rm -rf "$tmp"
    trap - EXIT
fi
grep -q "^$toolchain-" <<<"$(rustup toolchain list)" || rustup toolchain install "$toolchain" --profile minimal

cd "$(dirname "$0")/.."
export PATH="$cache/verus-$platform:$PATH"
if (($# == 0)); then
    set -- -p noruma-permission -p noruma-compaction -p noruma-toolcmd -p noruma-noa
fi
for crate in "$@"; do
    [[ "$crate" == -* ]] && continue
    # Without this key Verus skips the crate and still succeeds.
    grep -qx 'verify = true' "crates/$crate/Cargo.toml" || {
        echo "crates/$crate/Cargo.toml: no [package.metadata.verus] verify = true" >&2
        exit 1
    }
done
# --no-cheating refuses assume, admit, external_body and assume_specification.
exec cargo verus focus --locked "$@" -- --no-cheating
