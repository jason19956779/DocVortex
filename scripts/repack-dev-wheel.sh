#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"

BASE_WHEEL=""
BASE_COMMIT=""
DEV_VERSION=""
OUT_DIR="$REPO_ROOT/dist/dev"
INSTALL_VENV=""
ALLOW_NATIVE_DRIFT=0

usage() {
  cat <<'EOF'
Usage: repack-dev-wheel.sh --base-wheel <path> [options]

Local development helper: dynamically repack all Python and resource files from
src/docvortex/ onto a precompiled base wheel's native extension (_native), stamp
a non-release dev version, and optionally install it into a uv environment.

Not for releases: released wheels must be built from source via CI or build-wheel.sh.

Options:
  --base-wheel <path>     Precompiled DocVortex .whl providing _native (required)
  --base-commit <ref>     Git commit/ref that built --base-wheel (auto-read from
                          <base-wheel>.metadata.json if present)
  --dev-version <ver>     Output wheel version (default: <base_release>+mineru.dev;
                          must contain 'dev')
  --out-dir <dir>         Output directory for dev wheel (default: dist/dev)
  --install-venv <venv>   Install the repacked wheel into <venv> using uv
                          (--no-deps --no-cache --reinstall --link-mode copy)
  --allow-native-drift    Bypass the rust/Cargo/setup.py drift guard (unsafe)
  -h, --help              Show this help message
EOF
}

native_path() {
  if command -v cygpath >/dev/null 2>&1; then
    cygpath -m "$1"
  else
    printf '%s\n' "$1"
  fi
}

abs_path() {
  case "$1" in
    /*|[A-Za-z]:/*|[A-Za-z]:\\*) printf '%s\n' "$1" ;;
    *) printf '%s/%s\n' "$PWD" "$1" ;;
  esac
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --base-wheel)
      [ "$#" -ge 2 ] || { echo "Missing value for --base-wheel" >&2; exit 2; }
      BASE_WHEEL="$(abs_path "$2")"
      shift 2
      ;;
    --base-commit)
      [ "$#" -ge 2 ] || { echo "Missing value for --base-commit" >&2; exit 2; }
      BASE_COMMIT="$2"
      shift 2
      ;;
    --dev-version)
      [ "$#" -ge 2 ] || { echo "Missing value for --dev-version" >&2; exit 2; }
      DEV_VERSION="$2"
      shift 2
      ;;
    --out-dir)
      [ "$#" -ge 2 ] || { echo "Missing value for --out-dir" >&2; exit 2; }
      OUT_DIR="$(abs_path "$2")"
      shift 2
      ;;
    --install-venv)
      [ "$#" -ge 2 ] || { echo "Missing value for --install-venv" >&2; exit 2; }
      INSTALL_VENV="$(abs_path "$2")"
      shift 2
      ;;
    --allow-native-drift)
      ALLOW_NATIVE_DRIFT=1
      shift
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

[ -n "$BASE_WHEEL" ] || { echo "ERROR: --base-wheel is required" >&2; usage >&2; exit 2; }
[ -f "$BASE_WHEEL" ] || { echo "ERROR: Base wheel not found: $BASE_WHEEL" >&2; exit 1; }

REPO_ROOT_NAT="$(native_path "$REPO_ROOT")"
BASE_WHEEL_NAT="$(native_path "$BASE_WHEEL")"
OUT_DIR_NAT="$(native_path "$OUT_DIR")"

PYTHON_HOST=""
if [ -n "$INSTALL_VENV" ]; then
  if [ -x "$INSTALL_VENV/Scripts/python.exe" ]; then
    PYTHON_HOST="$INSTALL_VENV/Scripts/python.exe"
  elif [ -x "$INSTALL_VENV/bin/python" ]; then
    PYTHON_HOST="$INSTALL_VENV/bin/python"
  else
    echo "ERROR: Python interpreter not found in --install-venv: $INSTALL_VENV" >&2
    exit 1
  fi
else
  for cand in "$REPO_ROOT/.venv/Scripts/python.exe" "$REPO_ROOT/.venv/bin/python" python3 python; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >/dev/null 2>&1; then
      PYTHON_HOST="$cand"
      break
    fi
  done
  if [ -z "$PYTHON_HOST" ]; then
    echo "ERROR: Python 3.11+ not found in PATH (or pass --install-venv)" >&2
    exit 1
  fi
fi

if [ -z "$BASE_COMMIT" ] && [ -f "${BASE_WHEEL}.metadata.json" ]; then
  BASE_COMMIT="$(
    "$PYTHON_HOST" - "${BASE_WHEEL_NAT}.metadata.json" <<'PY'
import json, pathlib, sys
data = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
print(data.get("git_commit", ""))
PY
  )"
fi

if [ -n "$BASE_COMMIT" ] && [ "$ALLOW_NATIVE_DRIFT" -ne 1 ]; then
  if ! git -C "$REPO_ROOT_NAT" rev-parse --verify --quiet "${BASE_COMMIT}^{commit}" >/dev/null; then
    echo "ERROR: Base commit/ref '$BASE_COMMIT' not found in $REPO_ROOT. Fetch upstream or pass --allow-native-drift." >&2
    exit 1
  fi
  NATIVE_DIFF="$(git -C "$REPO_ROOT_NAT" diff --name-only "$BASE_COMMIT" -- rust/ Cargo.toml Cargo.lock setup.py)"
  if [ -n "$NATIVE_DIFF" ]; then
    echo "ERROR: Native/build files changed since base commit '$BASE_COMMIT':" >&2
    printf '%s\n' "$NATIVE_DIFF" >&2
    echo "Rebuild a new base wheel via GitHub Actions (fork-release.yml / native-wheels.yml) before repacking." >&2
    exit 1
  fi
elif [ -z "$BASE_COMMIT" ] && [ "$ALLOW_NATIVE_DRIFT" -ne 1 ]; then
  echo "WARNING: --base-commit not supplied and ${BASE_WHEEL}.metadata.json not found; skipping native drift check." >&2
fi

mkdir -p "$OUT_DIR"

REPACK_RESULT="$(
  "$PYTHON_HOST" - "$REPO_ROOT_NAT" "$BASE_WHEEL_NAT" "$OUT_DIR_NAT" "$DEV_VERSION" <<'PY'
import base64
import csv
import hashlib
import io
import re
import sys
from email.parser import Parser
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

repo_root = Path(sys.argv[1])
base_wheel = Path(sys.argv[2])
out_dir = Path(sys.argv[3])
requested_dev_ver = sys.argv[4].strip()

src_pkg = repo_root / "src" / "docvortex"
if not src_pkg.is_dir():
    raise SystemExit(f"ERROR: Source package directory not found: {src_pkg}")


def record_digest(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode("ascii").rstrip("=")


with ZipFile(base_wheel, "r") as orig:
    names = orig.namelist()
    meta_names = [n for n in names if n.endswith(".dist-info/METADATA")]
    wheel_names = [n for n in names if n.endswith(".dist-info/WHEEL")]
    record_names = [n for n in names if n.endswith(".dist-info/RECORD")]
    if len(meta_names) != 1 or len(wheel_names) != 1 or len(record_names) != 1:
        raise SystemExit(f"ERROR: Invalid wheel dist-info layout in {base_wheel}")

    orig_dist_info = meta_names[0].rsplit("/", 1)[0] + "/"
    meta_parsed = Parser().parsestr(orig.read(meta_names[0]).decode("utf-8"))
    pkg_name = (meta_parsed.get("Name") or "").strip()
    base_version = (meta_parsed.get("Version") or "").strip()
    if pkg_name.lower() != "docvortex" or not base_version:
        raise SystemExit(f"ERROR: Unexpected package metadata in {base_wheel}: {pkg_name!r} {base_version!r}")

    wheel_parsed = Parser().parsestr(orig.read(wheel_names[0]).decode("utf-8"))
    tags = wheel_parsed.get_all("Tag") or []
    if len(tags) != 1:
        raise SystemExit(f"ERROR: Expected exactly 1 Tag in {wheel_names[0]}, found {tags!r}")
    wheel_tag = tags[0].strip()

    if requested_dev_ver:
        dev_version = requested_dev_ver
    else:
        base_release = base_version.split("+", 1)[0]
        dev_version = f"{base_release}+mineru.dev"

    if "dev" not in dev_version.lower():
        raise SystemExit(f"ERROR: --dev-version ({dev_version!r}) must contain 'dev' to distinguish from releases.")

    new_dist_info = f"docvortex-{dev_version}.dist-info/"
    out_wheel = out_dir / f"docvortex-{dev_version}-{wheel_tag}.whl"

    native_members = [
        n for n in names if n.startswith("docvortex/_native") and n.endswith((".pyd", ".so", ".dll"))
    ]
    if not native_members:
        raise SystemExit(f"ERROR: No docvortex/_native binary found inside {base_wheel}")

    rows: list[list[object]] = []
    written: set[str] = set()

    with ZipFile(out_wheel, "w", compression=ZIP_DEFLATED) as target:
        def write_member(arcname: str, data: bytes) -> None:
            if arcname in written:
                raise SystemExit(f"ERROR: Duplicate archive member: {arcname}")
            written.add(arcname)
            target.writestr(arcname, data)
            rows.append([arcname, record_digest(data), len(data)])

        for member in sorted(native_members):
            write_member(member, orig.read(member))

        for file_path in sorted(src_pkg.rglob("*")):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(repo_root / "src").as_posix()
            parts = rel.split("/")
            if "__pycache__" in parts or file_path.suffix in (".pyc", ".pyo"):
                continue
            if rel.startswith("docvortex/_native") and file_path.suffix in (".pyd", ".so", ".dll"):
                continue
            if rel == "docvortex/version.py":
                data = f'__version__ = "{dev_version}"\n\n__all__ = ["__version__"]\n'.encode("utf-8")
            else:
                data = file_path.read_bytes()
            write_member(rel, data)

        for member in sorted(names):
            if not member.startswith(orig_dist_info) or member == record_names[0]:
                continue
            sub = member[len(orig_dist_info) :]
            data = orig.read(member)
            if sub == "METADATA":
                text = data.decode("utf-8")
                updated, count = re.subn(r"^Version:\s*.*$", f"Version: {dev_version}", text, count=1, flags=re.MULTILINE)
                if count != 1:
                    raise SystemExit("ERROR: Could not rewrite Version header in METADATA")
                data = updated.encode("utf-8")
            write_member(new_dist_info + sub, data)

        record_name = new_dist_info + "RECORD"
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerows(rows + [[record_name, "", ""]])
        target.writestr(record_name, buf.getvalue().encode("utf-8"))

digest = hashlib.sha256(out_wheel.read_bytes()).hexdigest()
print(f"{out_wheel}|{dev_version}|{digest}")
PY
)"

IFS="|" read -r OUT_WHEEL_PATH OUT_VERSION OUT_SHA <<< "$REPACK_RESULT"
echo "Repacked dev wheel : $OUT_WHEEL_PATH"
echo "Dev version        : $OUT_VERSION"
echo "SHA-256            : $OUT_SHA"

if [ -n "$INSTALL_VENV" ]; then
  command -v uv >/dev/null 2>&1 || { echo "ERROR: uv not found in PATH for --install-venv" >&2; exit 1; }
  PYTHON_NAT="$(native_path "$PYTHON_HOST")"
  OUT_WHEEL_NAT="$(native_path "$OUT_WHEEL_PATH")"
  uv pip install --python "$PYTHON_NAT" --no-deps --no-cache --reinstall --link-mode copy "$OUT_WHEEL_NAT"
  "$PYTHON_HOST" -I - "$OUT_VERSION" <<'PY'
import importlib.metadata as meta
import sys
import docvortex
import docvortex._native

expected = sys.argv[1]
assert docvortex.__version__ == expected, (docvortex.__version__, expected)
assert meta.version("docvortex") == expected, (meta.version("docvortex"), expected)
print(f"Installed dev wheel verified: {docvortex.__version__} ({docvortex.__file__})")
PY
fi
