#!/usr/bin/env bash
# Checks an assembled `/demo/` tree before it is published: the live
# demo at the root and the fixture gallery in `gallery/`, each with its page
# and a nonempty wasm-bindgen JS and WASM payload. A `trunk build` that emitted
# no bundle, or a gallery build that ran first and was emptied by the root
# build, fails here instead of deploying a page with nothing behind it.
set -euo pipefail

root=${1:?usage: check_demo_tree.sh DEMO_DIR}

check_bundle() {
    local dir=$1 name=$2 js wasm
    test -s "$dir/index.html" || { echo "missing $dir/index.html" >&2; exit 1; }
    js=$(find "$dir" -maxdepth 1 -name "$name-*.js" -size +0 -print -quit)
    wasm=$(find "$dir" -maxdepth 1 -name "$name-*_bg.wasm" -size +0 -print -quit)
    test -n "$js" || { echo "no nonempty $name JS in $dir" >&2; exit 1; }
    test -n "$wasm" || { echo "no nonempty $name WASM in $dir" >&2; exit 1; }
    grep -q "$(basename "$js")" "$dir/index.html" \
        || { echo "$dir/index.html does not load $(basename "$js")" >&2; exit 1; }
    printf '%s: %s (%s bytes), %s\n' "$dir" "$(basename "$wasm")" "$(wc -c <"$wasm")" "$(basename "$js")"
}

check_bundle "$root" atune_showcase
for payload in atune_showcase_model.js atune_showcase_model_bg.wasm atune_showcase_model_loader.js; do
    test -s "$root/$payload" || { echo "missing nonempty worker payload $root/$payload" >&2; exit 1; }
done
printf '%s: model worker JS, WASM and loader present\n' "$root"
check_bundle "$root/gallery" atune_gui_gallery
