#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DRY_RUN=0

usage() {
  cat <<'EOF'
用法：
  bash scripts/prepare_submission.sh [--dry-run] [--help]

功能：
  - 清理提交/打包前不应保留的生成物与环境痕迹
  - 默认直接执行删除
  - 使用 --dry-run 仅预览，不实际删除

当前会清理的内容：
  - build/
  - 各类 Python 缓存目录与缓存文件
  - 常见测试/格式化缓存目录
  - 编辑器与系统临时文件
EOF
}

log() {
  printf '%s\n' "$1"
}

remove_path() {
  local target="$1"
  local rel="${target#${REPO_ROOT}/}"
  if [[ ! -e "$target" ]]; then
    return 0
  fi

  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "[预览] 删除 ${rel}"
  else
    rm -rf "$target"
    log "[已删除] ${rel}"
  fi
}

remove_glob_matches() {
  local pattern="$1"
  while IFS= read -r path; do
    [[ -n "$path" ]] || continue
    remove_path "$path"
  done < <(find "$REPO_ROOT" -path "$pattern" 2>/dev/null | sort)
}

check_absolute_paths() {
  local hit_count
  local project_hits
  local user_hits

  project_hits="$(
    cd "$REPO_ROOT"
    grep -RInF --binary-files=without-match "$REPO_ROOT" . \
      --exclude-dir=.git --exclude-dir=build 2>/dev/null || true
  )"
  user_hits="$(
    cd "$REPO_ROOT"
    grep -RInF --binary-files=without-match "$HOME" . \
      --exclude-dir=.git --exclude-dir=build 2>/dev/null || true
  )"

  hit_count=0
  if [[ -n "$project_hits" ]]; then
    log ""
    log "警告：源码/文档目录中仍检测到项目绝对路径："
    printf '%s\n' "$project_hits"
    hit_count=1
  fi
  if [[ -n "$user_hits" ]]; then
    log ""
    log "提示：源码/文档目录中仍检测到用户目录绝对路径："
    printf '%s\n' "$user_hits"
    hit_count=1
  fi

  if [[ "$hit_count" -eq 0 ]]; then
    log ""
    log "绝对路径检查通过：源码/文档目录中未发现残留的本机路径。"
  fi
}

for arg in "$@"; do
  case "$arg" in
    --dry-run)
      DRY_RUN=1
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      log "未知参数：$arg"
      usage
      exit 2
      ;;
  esac
done

log "仓库根目录：${REPO_ROOT}"
if [[ "$DRY_RUN" -eq 1 ]]; then
  log "当前模式：预览（不实际删除）"
else
  log "当前模式：执行清理"
fi
log ""

# 1) 直接清理的大型生成目录
remove_path "${REPO_ROOT}/build"

# 2) Python / 测试 / 工具缓存
remove_glob_matches "*/__pycache__"
remove_glob_matches "*/.pytest_cache"
remove_glob_matches "*/.mypy_cache"
remove_glob_matches "*/.ruff_cache"
remove_glob_matches "*/.cache"

# 3) 常见临时文件
while IFS= read -r file; do
  [[ -n "$file" ]] || continue
  remove_path "$file"
done < <(
  find "$REPO_ROOT" \
    \( -name "*.pyc" -o -name "*.pyo" -o -name "*.tmp" -o -name "*.temp" -o -name "*.swp" -o -name "*.swo" -o -name ".DS_Store" \) \
    -type f 2>/dev/null | sort
)

log ""
check_absolute_paths

log ""
if [[ "$DRY_RUN" -eq 1 ]]; then
  log "预览完成。"
else
  log "清理完成。现在可以基于当前仓库内容进行打包。"
fi
