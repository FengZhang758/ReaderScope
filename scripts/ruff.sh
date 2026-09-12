#!/usr/bin/env bash

set -Eeuo pipefail

readonly PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
readonly RUFF_VERSION_SPEC="ruff==0.16.6"
readonly DEFAULT_TARGETS=(
    "calibration/src"
    "offline_reading"
    "online_writing"
    "results"
    "utils"
)

cd "$PROJECT_ROOT"

if [[ -x "$PROJECT_ROOT/.venv/bin/ruff" ]]; then
    RUFF_COMMAND=("$PROJECT_ROOT/.venv/bin/ruff")
elif command -v ruff >/dev/null 2>&1; then
    RUFF_COMMAND=(ruff)
elif command -v uvx >/dev/null 2>&1; then
    # uvx keeps Ruff isolated from the project's runtime dependencies.
    RUFF_COMMAND=(uvx --from "$RUFF_VERSION_SPEC" ruff)
else
    echo "Ruff is not installed and uvx is unavailable." >&2
    echo "Install it with: python -m pip install '$RUFF_VERSION_SPEC'" >&2
    exit 127
fi

usage() {
    cat <<'EOF'
Usage: scripts/ruff.sh [check|lint|format-check|fix|format] [PATH ...]

Commands:
  check         Run lint and formatting checks without changing files (default).
  lint          Run lint checks only, without changing files.
  format-check  Check formatting only, without changing files.
  fix           Apply safe lint fixes, sort imports, and format files.
  format        Format files only; this does not sort imports.

When PATH is omitted, the project's five Python source directories are used.
Examples:
  scripts/ruff.sh check
  scripts/ruff.sh fix online_writing
  scripts/ruff.sh format-check results/main.py
EOF
}

readonly ACTION="${1:-check}"
if (($# > 0)); then
    shift
fi

if (($# > 0)); then
    TARGETS=("$@")
else
    TARGETS=("${DEFAULT_TARGETS[@]}")
fi

case "$ACTION" in
    check)
        lint_status=0
        format_status=0
        "${RUFF_COMMAND[@]}" check --output-format concise "${TARGETS[@]}" || lint_status=$?
        "${RUFF_COMMAND[@]}" format --check --output-format concise "${TARGETS[@]}" \
            || format_status=$?
        if ((lint_status != 0 || format_status != 0)); then
            exit 1
        fi
        ;;
    lint)
        "${RUFF_COMMAND[@]}" check "${TARGETS[@]}"
        ;;
    format-check)
        "${RUFF_COMMAND[@]}" format --check --output-format concise "${TARGETS[@]}"
        ;;
    fix)
        # Finish formatting even when Ruff finds a problem without an automatic fix.
        "${RUFF_COMMAND[@]}" check --fix --exit-zero "${TARGETS[@]}"
        "${RUFF_COMMAND[@]}" format "${TARGETS[@]}"
        "${RUFF_COMMAND[@]}" check "${TARGETS[@]}"
        ;;
    format)
        "${RUFF_COMMAND[@]}" format "${TARGETS[@]}"
        ;;
    -h|--help|help)
        usage
        ;;
    *)
        echo "Unknown command: $ACTION" >&2
        usage >&2
        exit 2
        ;;
esac
