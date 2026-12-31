# Shared by the setup_*.sh / denoise.sh / doctor.sh scripts: a Python 3.11 and the venv layout on this platform.
#   source "$HERE/lib/venv.sh"      (HERE = the scripts dir)
#   is_win                           true under Git Bash / MSYS / Cygwin on Windows
#   PY=$(find_py311)                 python3.11 on PATH, the Windows `py -3.11` launcher, or Homebrew's
#   VB=$(venv_bin "$V")              "$V/bin" on macOS / Linux, "$V/Scripts" on Windows (after the venv exists)
#   venv_ok "$V"                     true when the venv's python exists
#   pip_run "$V" install -q x        "$V/bin/pip" ...; on Windows `python -m pip` (pip.exe cannot replace itself)
#   PY=$(media_python)               python3 when it has numpy, else the ~/.venvs/media one
# On Windows python3 is often only the Microsoft Store stub: python3 then runs `python` in the script that sources this.
is_win() { case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) return 0;; esac; return 1; }
find_py311() {
  if command -v python3.11 >/dev/null 2>&1; then command -v python3.11; return; fi
  if is_win && command -v py >/dev/null 2>&1; then
    local p; p=$(py -3.11 -c "import sys; print(sys.executable)" 2>/dev/null | tr -d '\r')
    [ -n "$p" ] && { echo "$p"; return; }
  fi
  echo /opt/homebrew/bin/python3.11
}
venv_bin() { if [ -d "$1/Scripts" ]; then echo "$1/Scripts"; else echo "$1/bin"; fi; }
venv_ok() { [ -x "$1/bin/python" ] || [ -x "$1/Scripts/python.exe" ]; }
media_python() {
  if ! python3 -c "import numpy" >/dev/null 2>&1; then
    for p in "$HOME/.venvs/media/bin/python" "$HOME/.venvs/media/Scripts/python.exe"; do [ -x "$p" ] && { echo "$p"; return; }; done
  fi
  echo python3
}
if is_win && ! python3 -c "import sys" >/dev/null 2>&1; then python3() { command python "$@"; }; PYTHON3_IS_PYTHON=1; fi
pip_run() { local v="$1"; shift; if is_win; then "$(venv_bin "$v")/python" -m pip "$@"; else "$v/bin/pip" "$@"; fi; }
