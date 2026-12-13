#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"

WHEEL_ARG=""
EXPECTED_VERSION=""
EXPECTED_SHA256=""
SKIP_TESTS=0
PYTHON_SPEC=""

usage() {
  cat <<'EOF'
Usage: verify-wheel.sh [options]

Install a DocVortex wheel into a fresh uv virtual environment outside the source
checkout, verify its package identity and native extension, and run smoke + unit tests.

Options:
  --wheel <path>             Path to the .whl file (default: single .whl in dist/)
  --expected-version <ver>   Assert wheel METADATA and installed version equal <ver>
  --expected-sha256 <hex>    Assert wheel SHA-256 digest equals <hex>
  --skip-tests               Skip focused pytest unit tests (still runs import & PDF smoke)
  --python <spec>            Python interpreter/version passed to uv venv
  -h, --help                 Show this help message
EOF
}

native_path() {
  if command -v cygpath >/dev/null 2>&1; then
    cygpath -m "$1"
  else
    printf '%s\n' "$1"
  fi
}

abs_file() {
  local dir base
  dir="$(cd -- "$(dirname -- "$1")" && pwd -P)"
  base="$(basename -- "$1")"
  printf '%s/%s\n' "$dir" "$base"
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --wheel)
      [ "$#" -ge 2 ] || { echo "Missing value for --wheel" >&2; exit 2; }
      WHEEL_ARG="$2"
      shift 2
      ;;
    --expected-version)
      [ "$#" -ge 2 ] || { echo "Missing value for --expected-version" >&2; exit 2; }
      EXPECTED_VERSION="$2"
      shift 2
      ;;
    --expected-sha256)
      [ "$#" -ge 2 ] || { echo "Missing value for --expected-sha256" >&2; exit 2; }
      EXPECTED_SHA256="$2"
      shift 2
      ;;
    --skip-tests)
      SKIP_TESTS=1
      shift
      ;;
    --python)
      [ "$#" -ge 2 ] || { echo "Missing value for --python" >&2; exit 2; }
      PYTHON_SPEC="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

command -v uv >/dev/null 2>&1 || { echo "ERROR: uv not found in PATH" >&2; exit 1; }

if [ -z "$WHEEL_ARG" ]; then
  shopt -s nullglob
  candidates=("$REPO_ROOT"/dist/*.whl)
  shopt -u nullglob
  if [ "${#candidates[@]}" -ne 1 ]; then
    echo "ERROR: Expected exactly 1 wheel in $REPO_ROOT/dist when --wheel is omitted, found ${#candidates[@]}" >&2
    exit 1
  fi
  WHEEL_ABS="${candidates[0]}"
else
  [ -f "$WHEEL_ARG" ] || { echo "ERROR: Wheel file not found: $WHEEL_ARG" >&2; exit 1; }
  WHEEL_ABS="$(abs_file "$WHEEL_ARG")"
fi

TMP_WORK="$(mktemp -d)"
cleanup() {
  rm -rf -- "$TMP_WORK"
}
trap cleanup EXIT

TMP_WORK_NAT="$(native_path "$TMP_WORK")"
WHEEL_NAT="$(native_path "$WHEEL_ABS")"
REPO_ROOT_NAT="$(native_path "$REPO_ROOT")"

cd "$TMP_WORK"

VENV_DIR="$TMP_WORK/venv"
VENV_DIR_NAT="$(native_path "$VENV_DIR")"
if [ -n "$PYTHON_SPEC" ]; then
  uv venv --python "$PYTHON_SPEC" "$VENV_DIR_NAT"
else
  uv venv "$VENV_DIR_NAT"
fi

if [ -x "$VENV_DIR/Scripts/python.exe" ]; then
  VENV_PYTHON="$VENV_DIR/Scripts/python.exe"
elif [ -x "$VENV_DIR/bin/python" ]; then
  VENV_PYTHON="$VENV_DIR/bin/python"
else
  echo "ERROR: Could not locate python executable inside $VENV_DIR" >&2
  exit 1
fi
VENV_PYTHON_NAT="$(native_path "$VENV_PYTHON")"

INSTALL_PKGS=("$WHEEL_NAT")
if [ "$SKIP_TESTS" -ne 1 ]; then
  INSTALL_PKGS+=("pytest<9.2" "jsonschema>=4,<5" "packaging")
fi

uv pip install --python "$VENV_PYTHON_NAT" "${INSTALL_PKGS[@]}"
uv pip check --python "$VENV_PYTHON_NAT"

WHEEL_META_VERSION="$(
  "$VENV_PYTHON" -I - "$WHEEL_NAT" "$EXPECTED_SHA256" "$EXPECTED_VERSION" "$VENV_DIR_NAT" <<'PY'
import hashlib
import importlib.metadata as meta
import sys
from email.parser import Parser
from pathlib import Path
from zipfile import ZipFile

wheel_path = Path(sys.argv[1])
expected_sha = sys.argv[2].strip().lower()
expected_ver = sys.argv[3].strip()
venv_dir = Path(sys.argv[4]).resolve()

actual_sha = hashlib.sha256(wheel_path.read_bytes()).hexdigest()
if expected_sha and actual_sha != expected_sha:
    raise SystemExit(f"SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")

with ZipFile(wheel_path) as zf:
    meta_files = [n for n in zf.namelist() if n.endswith(".dist-info/METADATA")]
    assert len(meta_files) == 1, meta_files
    parsed = Parser().parsestr(zf.read(meta_files[0]).decode("utf-8"))
pkg_name = (parsed.get("Name") or "").strip()
wheel_ver = (parsed.get("Version") or "").strip()
assert pkg_name.lower() == "docvortex", pkg_name
if expected_ver and wheel_ver != expected_ver:
    raise SystemExit(f"Wheel version mismatch: expected {expected_ver}, got {wheel_ver}")

import docvortex
import docvortex._native
from docvortex.postprocess import pdf_figures, pdf_footnotes
from docvortex.schema import MiddleJson

pkg_file = Path(docvortex.__file__).resolve()
if not pkg_file.is_relative_to(venv_dir):
    raise SystemExit(f"Import shadowed! docvortex.__file__={pkg_file} is outside {venv_dir}")
installed_ver = meta.version("docvortex")
if installed_ver != wheel_ver:
    raise SystemExit(f"Installed version {installed_ver} != wheel METADATA version {wheel_ver}")

print(f"Verified import={pkg_file}", file=sys.stderr)
print(f"Verified version={installed_ver} sha256={actual_sha}", file=sys.stderr)
print(wheel_ver)
PY
)"

if [ -f "$REPO_ROOT/tools/verify_native_wheel.py" ] && [ -f "$REPO_ROOT/demo/pdfs/demo1.pdf" ]; then
  "$VENV_PYTHON" "$REPO_ROOT_NAT/tools/verify_native_wheel.py" \
    "$REPO_ROOT_NAT/demo/pdfs/demo1.pdf" \
    --expected-version "$WHEEL_META_VERSION"
else
  echo "WARNING: demo1.pdf or tools/verify_native_wheel.py not found; skipping native PDF smoke." >&2
fi

if [ "$SKIP_TESTS" -ne 1 ]; then
  printf '[pytest]\n' > "$TMP_WORK/empty.ini"
  PYTHONPATH="$REPO_ROOT_NAT/tests/unittest" "$VENV_PYTHON" -m pytest -c "$TMP_WORK_NAT/empty.ini" -q \
    "$REPO_ROOT_NAT/tests/unittest/test_postprocess_pages.py" \
    "$REPO_ROOT_NAT/tests/unittest/test_postprocess_paragraphs.py" \
    "$REPO_ROOT_NAT/tests/unittest/test_fragment_continuation.py"
fi

echo "DocVortex wheel verification passed: $WHEEL_ABS"
