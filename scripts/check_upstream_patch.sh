#!/usr/bin/env bash
# Upgrade gate for patches/libyuv-arm64-legacy-toolchain.patch and
# cmake/bridge_upstream_libyuv.cmake. Run whenever updating the libyuv/
# submodule or modifying the legacy ARM64 bridge.
#
# Read-only with respect to libyuv/: all staging happens in a temporary
# directory cleaned up automatically on exit.
#
# Usage:
#   scripts/check_upstream_patch.sh [--no-compile] [--aarch64-cxx <compiler>]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
UPSTREAM_DIR="${ROOT_DIR}/libyuv"
PATCH_FILE="${ROOT_DIR}/patches/libyuv-arm64-legacy-toolchain.patch"

NO_COMPILE=0
AARCH64_CXX=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-compile)
      NO_COMPILE=1
      shift
      ;;
    --aarch64-cxx)
      AARCH64_CXX="${2:?missing compiler argument for --aarch64-cxx}"
      shift 2
      ;;
    -h|--help)
      sed -n '2,12p' "${BASH_SOURCE[0]}"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [[ ! -d "${UPSTREAM_DIR}/include/libyuv" || ! -f "${PATCH_FILE}" ]]; then
  echo "[FAIL] Missing libyuv/ submodule or ${PATCH_FILE}." >&2
  exit 1
fi

UP_HEAD="$(git -C "${UPSTREAM_DIR}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
PATCH_BASE="$(grep -m1 '^# Tested-Against-Libyuv:' "${PATCH_FILE}" | awk '{print $3}' || echo unknown)"
echo "=== Upstream Patch Gate (libyuv=${UP_HEAD}, patch Tested-Against=${PATCH_BASE}) ==="

# ---------------------------------------------------------------------------
# Gate 1: Check whether upstream libyuv has natively adopted the guards.
# ---------------------------------------------------------------------------
NATIVE_I8MM=0
NATIVE_DP=0
if grep -q 'LIBYUV_DISABLE_I8MM' "${UPSTREAM_DIR}/include/libyuv/row.h"; then
  NATIVE_I8MM=1
fi
if grep -q 'LIBYUV_DISABLE_DOTPROD' "${UPSTREAM_DIR}/include/libyuv/row.h" && \
   grep -q 'LIBYUV_DISABLE_DOTPROD' "${UPSTREAM_DIR}/include/libyuv/compare_row.h" && \
   grep -q 'LIBYUV_DISABLE_DOTPROD' "${UPSTREAM_DIR}/include/libyuv/scale_row.h"; then
  NATIVE_DP=1
fi

if [[ "${NATIVE_I8MM}" -eq 1 && "${NATIVE_DP}" -eq 1 ]]; then
  echo "[INFO] Gate 1: Upstream natively defines LIBYUV_DISABLE_DOTPROD & LIBYUV_DISABLE_I8MM."
  echo "       patches/libyuv-arm64-legacy-toolchain.patch can be retired once CMake flags are verified."
  SKIP_PATCH=1
else
  echo "[OK]   Gate 1: Upstream still lacks native guards (I8MM=${NATIVE_I8MM}, DOTPROD=${NATIVE_DP}); patch active."
  SKIP_PATCH=0
fi

# ---------------------------------------------------------------------------
# Gate 2: Strict 0-fuzz apply check (read-only on libyuv/).
# ---------------------------------------------------------------------------
if [[ "${SKIP_PATCH}" -eq 0 ]]; then
  if git -C "${UPSTREAM_DIR}" apply --check "${PATCH_FILE}"; then
    echo "[OK]   Gate 2: 0-fuzz git apply --check passed."
  else
    echo "[FAIL] Gate 2: Patch does NOT apply cleanly (0-fuzz) to libyuv ${UP_HEAD}." >&2
    echo "       Refresh patches/libyuv-arm64-legacy-toolchain.patch before updating libyuv/." >&2
    exit 1
  fi
fi

# ---------------------------------------------------------------------------
# Gate 3: Stage into /tmp, apply patch, and audit semantic invariants.
# ---------------------------------------------------------------------------
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/lye_patch_gate.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

STAGE_DIR="${TMP_DIR}/libyuv"
mkdir -p "${STAGE_DIR}"
cp "${UPSTREAM_DIR}/CMakeLists.txt" "${STAGE_DIR}/"
cp -R "${UPSTREAM_DIR}/include" "${UPSTREAM_DIR}/source" "${STAGE_DIR}/"

if [[ "${SKIP_PATCH}" -eq 0 ]]; then
  (cd "${STAGE_DIR}" && GIT_CEILING_DIRECTORIES="${TMP_DIR}" git apply "${PATCH_FILE}")
fi

python3 - "${STAGE_DIR}" << 'PYEOF'
import glob
import os
import re
import sys

stage = sys.argv[1]
errors = []

def strip_comments(line, in_block):
    out = []
    i = 0
    n = len(line)
    while i < n:
        if in_block:
            end = line.find("*/", i)
            if end == -1:
                return "".join(out), True
            i = end + 2
            in_block = False
        else:
            if line[i:i+2] == "//":
                break
            if line[i:i+2] == "/*":
                in_block = True
                i += 2
            else:
                out.append(line[i])
                i += 1
    return "".join(out), in_block

def join_logical_lines(path):
    """Yield (start_lineno, logical_text) with backslash continuations joined."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        raw_lines = fh.readlines()
    i = 0
    in_block = False
    while i < len(raw_lines):
        start = i + 1
        buf = raw_lines[i].rstrip("\r\n")
        while buf.endswith("\\") and i + 1 < len(raw_lines):
            buf = buf[:-1] + " " + raw_lines[i + 1].rstrip("\r\n")
            i += 1
        clean, in_block = strip_comments(buf, in_block)
        yield start, clean
        i += 1

def parse_guard(cond):
    """Return (guards_dp, guards_i8mm) for a preprocessor condition."""
    dp = bool(re.search(r"!\s*defined\s*\(\s*LIBYUV_DISABLE_DOTPROD\s*\)", cond) or
              re.search(r"^\s*ifndef\s+LIBYUV_DISABLE_DOTPROD\b", cond))
    i8 = bool(re.search(r"!\s*defined\s*\(\s*LIBYUV_DISABLE_I8MM\s*\)", cond) or
              re.search(r"^\s*ifndef\s+LIBYUV_DISABLE_I8MM\b", cond))
    # Any || makes a single disable macro non-sufficient unless both sides guard it.
    if "||" in cond:
        dp = False
        i8 = False
    return dp, i8

def audit_pp_file(path, mode):
    # Stack entries: (guards_dp, guards_i8mm)
    stack = []
    for lineno, line in join_logical_lines(path):
        s = line.strip()
        if s.startswith("#"):
            m = re.match(r"^#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", s)
            if m:
                kw, rest = m.group(1), m.group(2)
                if kw == "if":
                    stack.append(parse_guard(rest))
                elif kw == "ifndef":
                    stack.append(parse_guard("ifndef " + rest.strip()))
                elif kw == "ifdef":
                    stack.append((False, False))
                elif kw == "elif":
                    if stack:
                        stack[-1] = parse_guard(rest)
                elif kw == "else":
                    if stack:
                        stack[-1] = (False, False)
                elif kw == "endif":
                    if stack:
                        stack.pop()
                continue

        has_dp = any(g[0] for g in stack)
        has_i8 = any(g[1] for g in stack)
        rel = os.path.relpath(path, stage)

        if mode == "header":
            m_def = re.match(r"^#\s*define\s+(HAS_[A-Z0-9_]+)\b", s)
            if m_def:
                sym = m_def.group(1)
                if sym.endswith("_NEON_I8MM") and not has_i8:
                    errors.append(f"{rel}:{lineno}: {sym} is not guarded by !defined(LIBYUV_DISABLE_I8MM)")
                if sym.endswith("_NEON_DOTPROD") and not has_dp:
                    errors.append(f"{rel}:{lineno}: {sym} is not guarded by !defined(LIBYUV_DISABLE_DOTPROD)")
        elif mode == "neon64":
            # Pragma / function target attributes
            if re.search(r"(#\s*pragma\b|__attribute__\s*\(\s*\(\s*target\b)", s):
                if re.search(r"\bi8mm\b", s) and not has_i8:
                    errors.append(f"{rel}:{lineno}: target/pragma with i8mm is not guarded by !defined(LIBYUV_DISABLE_I8MM)")
                if re.search(r"\bdotprod\b", s) and not has_dp:
                    errors.append(f"{rel}:{lineno}: target/pragma with dotprod is not guarded by !defined(LIBYUV_DISABLE_DOTPROD)")
            # Inline asm instructions inside string literals
            for lit in re.findall(r'"((?:[^"\\]|\\.)*)"', s):
                if re.search(r"\b(usdot|sudot|usmmla|smmla|ummla)\b", lit) and not has_i8:
                    errors.append(f"{rel}:{lineno}: I8MM asm instruction not guarded by !defined(LIBYUV_DISABLE_I8MM): {lit.strip()}")
                if re.search(r"\b(udot|sdot)\b", lit) and not has_dp:
                    errors.append(f"{rel}:{lineno}: DotProd asm instruction not guarded by !defined(LIBYUV_DISABLE_DOTPROD): {lit.strip()}")

for hdr in sorted(glob.glob(os.path.join(stage, "include", "libyuv", "*.h"))):
    audit_pp_file(hdr, "header")

for src in sorted(glob.glob(os.path.join(stage, "source", "*_neon64.cc"))):
    audit_pp_file(src, "neon64")

# Audit upstream CMakeLists.txt for any new AArch64 -march= flags not handled by
# cmake/bridge_upstream_libyuv.cmake.
known_flags = {
    "-march=armv8.2-a+dotprod",
    "-march=armv8.2-a+dotprod+i8mm",
    "-march=armv8.5-a+i8mm+sve2",
    "-march=armv8.5-a+i8mm+sme",
    "-march=armv8.5-a+i8mm+sve2+sme",
}
cmake_path = os.path.join(stage, "CMakeLists.txt")
with open(cmake_path, "r", encoding="utf-8", errors="replace") as fh:
    for lineno, line in enumerate(fh, 1):
        code = line.split("#", 1)[0]
        for flag in re.findall(r"-march=armv(?:8\.[2-9]|9)[^\s\")]+", code):
            if flag not in known_flags:
                errors.append(
                    f"CMakeLists.txt:{lineno}: unrecognized AArch64 flag '{flag}' "
                    f"(add probe/handling in cmake/bridge_upstream_libyuv.cmake)"
                )

if errors:
    for e in errors:
        print(f"[FAIL] Gate 3: {e}", file=sys.stderr)
    sys.exit(1)

print("[OK]   Gate 3: Semantic invariant audit passed (headers, *_neon64.cc pragmas/asm, CMakeLists.txt flags).")
PYEOF

# ---------------------------------------------------------------------------
# Gate 4: Dual-tier simulated legacy AArch64 compile + nm symbol leak check.
# ---------------------------------------------------------------------------
if [[ "${NO_COMPILE}" -eq 1 ]]; then
  echo "[SKIP] Gate 4: skipped by --no-compile."
  exit 0
fi

if [[ -z "${AARCH64_CXX}" ]]; then
  HOST_ARCH="$(uname -m)"
  if [[ "${HOST_ARCH}" == "arm64" || "${HOST_ARCH}" == "aarch64" ]] && command -v c++ >/dev/null 2>&1; then
    AARCH64_CXX="c++"
  elif command -v aarch64-linux-gnu-g++ >/dev/null 2>&1; then
    AARCH64_CXX="aarch64-linux-gnu-g++"
  fi
fi

if [[ -z "${AARCH64_CXX}" ]]; then
  echo "[SKIP] Gate 4: no aarch64 C++ compiler found (pass --aarch64-cxx <compiler> to run)."
  exit 0
fi

# Representative neon64 definitions + all upstream caller translation units that
# dispatch to *_NEON_DotProd or *_NEON_I8MM symbols.
TEST_SRCS=(
  source/compare_neon64.cc
  source/rotate_neon64.cc
  source/row_neon64.cc
  source/scale_neon64.cc
  source/compare.cc
  source/convert_argb.cc
  source/convert_from_argb.cc
  source/planar_functions.cc
  source/scale.cc
  source/scale_argb.cc
  source/scale_uv.cc
)

NM_BIN="nm"
if [[ "${AARCH64_CXX}" == *aarch64-linux-gnu-* ]] && command -v aarch64-linux-gnu-nm >/dev/null 2>&1; then
  NM_BIN="aarch64-linux-gnu-nm"
elif [[ "${AARCH64_CXX}" == *llvm* || "${AARCH64_CXX}" == *android* ]]; then
  CANDIDATE_NM="$(dirname "${AARCH64_CXX}")/llvm-nm"
  [[ -x "${CANDIDATE_NM}" ]] && NM_BIN="${CANDIDATE_NM}"
fi

run_tier_check() {
  local tier_name="$1"
  local arch_flag="$2"
  local forbid_regex="$3"
  shift 3
  local defs=("$@")
  local out_dir="${TMP_DIR}/${tier_name}"
  mkdir -p "${out_dir}"

  local objs=()
  for rel in "${TEST_SRCS[@]}"; do
    local base
    base="$(basename "${rel}" .cc)"
    local obj="${out_dir}/${base}.o"
    "${AARCH64_CXX}" -std=c++11 -O2 "${arch_flag}" "${defs[@]}" \
      -I"${STAGE_DIR}/include" -c "${STAGE_DIR}/${rel}" -o "${obj}"
    objs+=("${obj}")
  done

  local leaked
  leaked="$("${NM_BIN}" "${objs[@]}" | grep -E "${forbid_regex}" || true)"
  if [[ -n "${leaked}" ]]; then
    echo "[FAIL] Gate 4 (${tier_name}): forbidden symbols found:" >&2
    echo "${leaked}" >&2
    exit 1
  fi
  echo "[OK]   Gate 4 (${tier_name}): compiled ${#objs[@]} TUs with ${AARCH64_CXX}, 0 leaked symbols."
}

run_tier_check "tier_dotprod_only" "-march=armv8.2-a+dotprod" "_NEON_I8MM" \
  -DLIBYUV_DISABLE_I8MM -DLIBYUV_DISABLE_SVE -DLIBYUV_DISABLE_SME

run_tier_check "tier_baseline_neon" "-march=armv8-a" "(_NEON_I8MM|_NEON_DotProd)" \
  -DLIBYUV_DISABLE_DOTPROD -DLIBYUV_DISABLE_I8MM -DLIBYUV_DISABLE_SVE -DLIBYUV_DISABLE_SME

echo "=== PASS: all upstream patch gates succeeded ==="
