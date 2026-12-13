#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"

OUT_DIR="$REPO_ROOT/dist"
ALLOW_DIRTY=0
EXPECTED_VERSION=""
PYTHON_SPEC=""

usage() {
  cat <<'EOF'
Usage: build-wheel.sh [options]

Build a native DocVortex wheel from clean source using uv and emit SHA-256 checksums
and build provenance metadata.

Options:
  --out-dir <dir>            Output directory for built wheel and metadata (default: dist)
  --allow-dirty              Allow building from a working tree with uncommitted changes
  --expected-version <ver>   Fail unless src/docvortex/version.py equals <ver>
  --python <spec>            Python interpreter/version passed to uv build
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

while [ "$#" -gt 0 ]; do
  case "$1" in
    --out-dir)
      [ "$#" -ge 2 ] || { echo "Missing value for --out-dir" >&2; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
    --allow-dirty)
      ALLOW_DIRTY=1
      shift
      ;;
    --expected-version)
      [ "$#" -ge 2 ] || { echo "Missing value for --expected-version" >&2; exit 2; }
      EXPECTED_VERSION="$2"
      shift 2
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

case "$OUT_DIR" in
  /*|[A-Za-z]:/*|[A-Za-z]:\\*) ;;
  *) OUT_DIR="$PWD/$OUT_DIR" ;;
esac

for tool in git uv; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "ERROR: Required tool not found in PATH: $tool" >&2
    exit 1
  fi
done

if ! command -v rustc >/dev/null 2>&1 || ! command -v cargo >/dev/null 2>&1; then
  TOOLCHAIN_CHANNEL="1.98.1"
  if [ -f "$REPO_ROOT/rust-toolchain.toml" ]; then
    TOOLCHAIN_CHANNEL="$(sed -n 's/^channel[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' "$REPO_ROOT/rust-toolchain.toml" | head -n 1 || echo "1.98.1")"
  fi
  echo "ERROR: rustc/cargo not found in PATH. DocVortex requires Rust ${TOOLCHAIN_CHANNEL:-1.98.1} (rust-toolchain.toml) and platform C/C++ build tools to build native wheels." >&2
  exit 1
fi

REPO_ROOT_NAT="$(native_path "$REPO_ROOT")"

DIRTY_FLAG=0
if [ -n "$(git -C "$REPO_ROOT_NAT" status --porcelain --untracked-files=normal)" ]; then
  DIRTY_FLAG=1
  if [ "$ALLOW_DIRTY" -ne 1 ]; then
    echo "ERROR: DocVortex working tree is dirty. Commit or clean changes first, or pass --allow-dirty." >&2
    git -C "$REPO_ROOT_NAT" status --short >&2
    exit 1
  fi
fi

PYTHON_HOST=""
for cand in python3 python "$PYTHON_SPEC"; do
  [ -n "$cand" ] || continue
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >/dev/null 2>&1; then
    PYTHON_HOST="$cand"
    break
  fi
done

SOURCE_VERSION="$(
  if [ -n "$PYTHON_HOST" ]; then
    "$PYTHON_HOST" - "$REPO_ROOT_NAT/src/docvortex/version.py" <<'PY'
import ast, pathlib, sys
tree = ast.parse(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
for node in tree.body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets):
        print(ast.literal_eval(node.value))
        raise SystemExit(0)
raise SystemExit(1)
PY
  else
    sed -n 's/^__version__[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' "$REPO_ROOT/src/docvortex/version.py" | head -n 1
  fi
)"

if [ -z "$SOURCE_VERSION" ]; then
  echo "ERROR: Could not read __version__ from $REPO_ROOT/src/docvortex/version.py" >&2
  exit 1
fi

if [ -n "$EXPECTED_VERSION" ] && [ "$SOURCE_VERSION" != "$EXPECTED_VERSION" ]; then
  echo "ERROR: Source version ($SOURCE_VERSION) does not match --expected-version ($EXPECTED_VERSION)" >&2
  exit 1
fi

if [ -f "$REPO_ROOT/rust-toolchain.toml" ]; then
  REQ_RUST="$(sed -n 's/^channel[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' "$REPO_ROOT/rust-toolchain.toml" | head -n 1 || true)"
  RUSTC_VER="$(rustc --version)"
  if [ -n "$REQ_RUST" ] && [[ "$RUSTC_VER" != *"$REQ_RUST"* ]]; then
    echo "WARNING: rustc ($RUSTC_VER) does not match rust-toolchain.toml channel ($REQ_RUST)" >&2
  fi
fi

mkdir -p "$OUT_DIR"
OUT_DIR_NAT="$(native_path "$OUT_DIR")"

BUILD_ARGS=(build --wheel --out-dir "$OUT_DIR_NAT")
if [ -n "$PYTHON_SPEC" ]; then
  BUILD_ARGS+=(--python "$PYTHON_SPEC")
fi

echo "Building DocVortex $SOURCE_VERSION wheel into $OUT_DIR..."
(
  cd "$REPO_ROOT"
  uv "${BUILD_ARGS[@]}"
)

WHEEL_PATH=""
for candidate in "$OUT_DIR"/docvortex-"$SOURCE_VERSION"-*.whl; do
  if [ -f "$candidate" ]; then
    WHEEL_PATH="$candidate"
  fi
done

if [ -z "$WHEEL_PATH" ]; then
  echo "ERROR: No wheel matching docvortex-${SOURCE_VERSION}-*.whl found in $OUT_DIR" >&2
  exit 1
fi

WHEEL_NAT="$(native_path "$WHEEL_PATH")"
GIT_COMMIT="$(git -C "$REPO_ROOT_NAT" rev-parse HEAD)"
RUSTC_VERSION="$(rustc --version)"
CARGO_VERSION="$(cargo --version)"

uv run --no-project ${PYTHON_SPEC:+--python "$PYTHON_SPEC"} python - "$REPO_ROOT_NAT" "$WHEEL_NAT" "$SOURCE_VERSION" "$GIT_COMMIT" "$DIRTY_FLAG" "$RUSTC_VERSION" "$CARGO_VERSION" <<'PY'
import hashlib
import json
import platform
import re
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

repo_root = Path(sys.argv[1])
wheel_path = Path(sys.argv[2])
version = sys.argv[3]
git_commit = sys.argv[4]
dirty = sys.argv[5] == "1"
rustc_version = sys.argv[6]
cargo_version = sys.argv[7]

digest = hashlib.sha256(wheel_path.read_bytes()).hexdigest()
sums_path = wheel_path.parent / "SHA256SUMS.txt"
existing = []
if sums_path.is_file():
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.endswith(f"*{wheel_path.name}") and not line.endswith(f" {wheel_path.name}"):
            existing.append(line)
existing.append(f"{digest}  {wheel_path.name}")
sums_path.write_text("\n".join(existing) + "\n", encoding="utf-8", newline="\n")

pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
deps = pyproject.get("project", {}).get("dependencies", [])
pypdfium2_spec = next((d for d in deps if re.match(r"^pypdfium2\b", d)), "")

metadata = {
    "schema_version": 1,
    "package": "docvortex",
    "version": version,
    "wheel_filename": wheel_path.name,
    "sha256": digest,
    "git_commit": git_commit,
    "git_dirty": dirty,
    "built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "platform": {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "platform": platform.platform(),
    },
    "python_version": platform.python_version(),
    "rustc_version": rustc_version,
    "cargo_version": cargo_version,
    "pypdfium2_spec": pypdfium2_spec,
}
meta_path = Path(f"{wheel_path}.metadata.json")
meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n")
print(f"Built wheel : {wheel_path}")
print(f"SHA-256     : {digest}")
print(f"Metadata    : {meta_path}")
PY
