#!/bin/sh
# Builds the Rust core, the native binaries and the Python module, and puts the
# module at the root as wordle_core.pyd (wordle_core.so off Windows).
#
#     ./build.sh              release, into target/release
#     ./build.sh --debug      unoptimized, with debug assertions
#     ./build.sh --test       release, then the unit tests
#
# rustup was installed without touching PATH, so cargo is looked for in
# ~/.cargo/bin too.  The module links against the .venv interpreter.

set -e
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"

command -v cargo >/dev/null 2>&1 || {
    echo "cargo is not on PATH and is not in ~/.cargo/bin" >&2
    echo "install it from https://rustup.rs, or add it to PATH yourself" >&2
    exit 1
}

for python in .venv/Scripts/python.exe .venv/bin/python; do
    if [ -x "$python" ]; then
        PYO3_PYTHON="$(pwd)/$python"
        export PYO3_PYTHON
        break
    fi
done
[ -n "$PYO3_PYTHON" ] || { echo "no .venv interpreter to link the module against" >&2; exit 1; }

case "$1" in
    --debug) profile=debug; flags= ;;
    *)       profile=release; flags=--release ;;
esac
cargo build $flags
cargo build $flags -p wordle_py
if [ "$1" = "--test" ]; then
    cargo test --release
fi

if [ -f "target/$profile/wordle_core.dll" ]; then
    cp "target/$profile/wordle_core.dll" wordle_core.pyd
else
    cp "target/$profile/libwordle_core.so" wordle_core.so
fi
