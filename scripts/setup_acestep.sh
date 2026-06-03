#!/usr/bin/env bash
set -euo pipefail
mkdir -p external
if [ -d external/ACE-Step-1.5/.git ]; then
  git -C external/ACE-Step-1.5 pull --ff-only
else
  git clone https://github.com/ace-step/ACE-Step.git external/ACE-Step-1.5
fi
