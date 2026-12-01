#!/usr/bin/env bash
# Installs the Clip Forge "clip" command into AI coding agents. Writes only to the agents' own config folders.
#   bash adapters/install.sh            # every agent found on this machine
#   bash adapters/install.sh claude codex antigravity gemini
# Re-run after moving or cloning the repo (the command embeds the repo path).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMPL="${REPO}/adapters/clip/SKILL.md.tmpl"

skill() {  # skill <dest dir> <how the user invokes it>
  mkdir -p "$1"
  sed -e "s|__CLIPFORGE_REPO__|${REPO}|g" -e "s|__INVOKE__|$2|g" "${TMPL}" > "$1/SKILL.md"
  echo "  installed $1/SKILL.md  (call it with $2)"
}

install_claude()      { skill "${HOME}/.claude/skills/clip" "/clip"; }
install_codex()       { skill "${HOME}/.codex/skills/clip" "\$clip"; }
install_antigravity() {
  skill "${HOME}/.gemini/antigravity/skills/clip" "/clip"
  [ -d "${HOME}/.gemini/config/skills" ] && skill "${HOME}/.gemini/config/skills/clip" "/clip"
  return 0
}
install_gemini() {
  mkdir -p "${HOME}/.gemini/commands"
  sed "s|__CLIPFORGE_REPO__|${REPO}|g" "${REPO}/adapters/gemini-cli/clip.toml.tmpl" > "${HOME}/.gemini/commands/clip.toml"
  echo "  installed ${HOME}/.gemini/commands/clip.toml  (call it with /clip)"
}

targets=("$@")
if [ ${#targets[@]} -eq 0 ]; then  # auto-detect
  [ -d "${HOME}/.claude" ] && targets+=(claude)
  [ -d "${HOME}/.codex" ] && targets+=(codex)
  [ -d "${HOME}/.gemini/antigravity" ] && targets+=(antigravity)
  command -v gemini >/dev/null 2>&1 && targets+=(gemini)
fi
[ ${#targets[@]} -eq 0 ] && { echo "no supported agent found; see adapters/README.md for other agents"; exit 1; }

echo "Clip Forge repo: ${REPO}"
for t in "${targets[@]}"; do
  case "$t" in
    claude|codex|antigravity|gemini) echo "$t:"; "install_$t" ;;
    *) echo "unknown agent '$t' (use: claude codex antigravity gemini)"; exit 1 ;;
  esac
done
echo "Any other agent: run 'uv run clipforge agent-prompt' and paste the output into its instructions."
