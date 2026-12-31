#!/bin/bash
# Make the skills in this checkout visible to Claude Code and Codex (safe to run again; run after every install or update):
#   ~/.claude/skills/zernio-publish and ~/.agents/skills/zernio-publish -> skills/zernio (publishing, its own trigger words)
#   ~/.codex/skills/ghost-editor -> this checkout, when Codex is installed
# A path that already holds something else is left unchanged and reported.
S="$(cd "$(dirname "$0")/.." && pwd)"
# Windows: `ln -s` in Git Bash makes a copy that never updates, so a directory junction is used there (no admin rights needed)
make_link() {
  case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) MSYS_NO_PATHCONV=1 cmd.exe /c mklink /J "$(cygpath -w "$2")" "$(cygpath -w "$1")" >/dev/null ;;
    *) ln -s "$1" "$2" ;;
  esac
}
link() {   # link <target> <path>
  mkdir -p "$(dirname "$2")"
  if [ ! -e "$2" ] && [ ! -L "$2" ]; then make_link "$1" "$2"
  elif [ -L "$2" ] && [ ! -e "$2" ]; then rm -f "$2"; make_link "$1" "$2"      # a dangling link from an older install
  fi
  if [ "$2" -ef "$1" ]; then echo "ok    $2"; else echo "kept  $2 (holds something else; not changed)"; fi
}
link "$S/skills/zernio" "$HOME/.claude/skills/zernio-publish"
link "$S/skills/zernio" "$HOME/.agents/skills/zernio-publish"
if command -v codex >/dev/null 2>&1 || [ -d "$HOME/.codex" ]; then
  [ "$S" -ef "$HOME/.claude/skills/ghost-editor" ] && link "$S" "$HOME/.codex/skills/ghost-editor"
fi
exit 0
