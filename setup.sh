#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p outputs
rev=1b36030524aedffa25f19126f51ee24f8b252d89
if [ ! -e vendor/.git ] && [ -f .gitmodules ] && [ -e .git ]; then
  git submodule update --init -- vendor
elif [ ! -e vendor/.git ]; then
  git clone --no-checkout https://github.com/dyna-robotics/dyna_robot_description.git vendor
  git -C vendor checkout --detach "$rev"
fi
test "$(git -C vendor rev-parse HEAD)" = "$rev"
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python run.py check
