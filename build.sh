#!/bin/sh
set -eu
export BLOOD_JOBS=1 RAYON_NUM_THREADS=1 BLOOD_THREADS=1 BLOOD_JOBSERVER_SLOTS=1
cd "$(dirname "$0")"

OS="$(uname -s)"
case "$OS" in
  Darwin)
    LIB_NAME="libvoice.dylib"
    ;;
  Linux)
    LIB_NAME="libvoice.so"
    ;;
  *)
    LIB_NAME="libvoice.so"
    ;;
esac

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! "$PYTHON_BIN" -c 'import psutil' 2>/dev/null; then
  if [ -x ".venv/bin/python" ] && ".venv/bin/python" -c 'import psutil' 2>/dev/null; then
    PYTHON_BIN=".venv/bin/python"
  fi
fi

# Admit and bound the build BEFORE compiling or writing any artifacts.
# Fresh checkouts without an existing library use --bootstrap for bounded
# supervision until the Love library is built.
if [ -z "${VL_GUARD_PID:-}" ]; then
  if [ -e "$LIB_NAME" ]; then
    exec "$PYTHON_BIN" -B resource_guard.py --build --seconds 240 -- "./$(basename "$0")" "$@"
  else
    exec "$PYTHON_BIN" -B resource_guard.py --build --bootstrap --seconds 240 -- "./$(basename "$0")" "$@"
  fi
fi

case "$OS" in
  Darwin)
    export MACOSX_DEPLOYMENT_TARGET=14.4
    TARGET_FLAGS="--target macos-arm64 --release"
    if [ -x /opt/homebrew/opt/llvm@20/bin/clang ]; then
      export BLOOD_CC="${BLOOD_CC:-/opt/homebrew/opt/llvm@20/bin/clang}"
    fi
    ;;
  Linux)
    if command -v clang >/dev/null 2>&1; then
      CC_FOR_C="${BLOOD_CC:-clang}"
      TARGET_FLAGS="--release"
    else
      # On Linux hosts without Clang, Blood's built-in libllvm compiles LLVM IR
      # at -O3 under --dev --opt 3 and links cleanly with gcc + GNU ld.
      export BLOOD_CC="${BLOOD_CC:-gcc}"
      export BLOOD_DEV_CC="${BLOOD_DEV_CC:-libllvm}"
      export BLOOD_TEST_CC="${BLOOD_TEST_CC:-libllvm}"
      CC_FOR_C="$BLOOD_CC"
      TARGET_FLAGS="--dev --opt 3"
    fi
    # Portable C kernel target:
    # - VOICE_PORTABLE_ARCH=native (default): host-only build (-march=native; enables AVX2+FMA if supported)
    # - VOICE_PORTABLE_ARCH=generic: portable scalar ISO C11 build (no host-specific ISA instructions)
    PORTABLE_ARCH="${VOICE_PORTABLE_ARCH:-native}"
    case "$PORTABLE_ARCH" in
      native)
        PORTABLE_CFLAGS="-O3 -march=native -fPIC"
        ;;
      generic)
        PORTABLE_CFLAGS="-O3 -fPIC -DVL_PORTABLE_SCALAR=1"
        ;;
      *)
        echo "Unsupported VOICE_PORTABLE_ARCH: $PORTABLE_ARCH (expected 'native' or 'generic')" >&2
        exit 2
        ;;
    esac
    TMP_OBJ="core/tensor_portable.$$.o"
    TMP_ARC="core/libvl_portable.$$.a"
    trap 'rm -f "$TMP_OBJ" "$TMP_ARC"' EXIT INT TERM
    # shellcheck disable=SC2086
    "$CC_FOR_C" $PORTABLE_CFLAGS -c core/tensor_portable.c -o "$TMP_OBJ"
    ar rcs "$TMP_ARC" "$TMP_OBJ"
    rm -f "$TMP_OBJ"
    mv -f "$TMP_ARC" core/libvl_portable.a
    trap - EXIT INT TERM
    ;;
  *)
    TARGET_FLAGS="--release"
    ;;
esac

if [ -z "${LOVE_BIN:-}" ]; then
  if command -v lovec >/dev/null 2>&1; then
    LOVE_BIN="lovec"
  elif command -v blood >/dev/null 2>&1; then
    LOVE_BIN="blood"
  else
    LOVE_BIN="lovec"
  fi
fi

if [ -z "${BLOOD_STD_STORE:-}" ]; then
  LOVE_PATH="$(command -v "$LOVE_BIN" 2>/dev/null || printf '%s' "$LOVE_BIN")"
  export BLOOD_STD_STORE="$(dirname "$LOVE_PATH")/std-store"
fi

"$LOVE_BIN" test core
# shellcheck disable=SC2086
"$LOVE_BIN" build voice $TARGET_FLAGS --emit cdylib --emit-header voice.h -o "$LIB_NAME"
