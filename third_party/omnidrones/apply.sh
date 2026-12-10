#!/bin/bash
# usage: apply.sh <OmniDrones checkout at BASE_COMMIT> <4|6>
#   4: Isaac Sim 4.1 (isaacsim4/aetos.patch, isaacsim4/overlay over overlay)
#   6: Isaac Sim 6   (aetos.patch, overlay)
set -e
here="$(cd "$(dirname "$0")" && pwd)"
case "$2" in
    4) patch="$here/isaacsim4/aetos.patch" ;;
    6) patch="$here/aetos.patch" ;;
    *) echo "usage: apply.sh <OmniDrones checkout at BASE_COMMIT> <4|6>   (the Isaac Sim major version)" >&2; exit 2 ;;
esac
cd "$1"
git apply --check "$patch"
git apply "$patch"
if [ "$2" = 4 ]; then
    # the few overlay files that differ on 4.1 go in first; -n keeps them
    cp -rn "$here/isaacsim4/overlay/." .
fi
cp -rn "$here/overlay/." .
echo "applied $(basename "$(dirname "$patch")")/aetos.patch and overlay for Isaac Sim $2 onto $(pwd)"
