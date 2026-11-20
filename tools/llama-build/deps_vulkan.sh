#!/bin/bash
# System dependencies for a Vulkan llama.cpp build. Run BY HAND, rarely - never from the build
# script: a build must not need root, and the driver stack is not rebuilt per commit.
#
# Deliberately does *not* run `apt upgrade -y` (the old build_vulkan.sh did): upgrading a working
# desktop's packages while a model is resident is not something a build script should decide.
# Pass --upgrade if you actually want it.
set -euo pipefail

UPGRADE=0
[ "${1:-}" = "--upgrade" ] && UPGRADE=1

sudo add-apt-repository -y ppa:kisak/kisak-mesa
sudo apt update
sudo apt install -y vulkan-tools mesa-vulkan-drivers spirv-headers libvulkan-dev glslang-tools
if [ "$UPGRADE" = 1 ]; then
    sudo apt upgrade -y
    sudo apt autoremove -y
fi

echo "==> vulkaninfo --summary (first two devices):"
vulkaninfo --summary 2>/dev/null | sed -n '1,20p' || echo "vulkaninfo not available"