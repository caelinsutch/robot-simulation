#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ] || [ ! -e vendor/dyna_taku/taku.xml ] || ! .venv/bin/python -c 'import moderngl, glfw' 2>/dev/null; then
    sh setup.sh
fi
exec .venv/bin/python realtime.py --household
