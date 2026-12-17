#!/bin/sh
set -eu
dest="${1:-work/xn-ptts}"
if [ ! -d "$dest/.git" ]; then git clone --no-checkout https://github.com/gradium-ai/xn-ptts.git "$dest"; fi
cd "$dest"
git checkout --detach ce2b35c09206596365d12eac1e6b0d485faca622
RUSTFLAGS="-C target-cpu=generic" cargo build --locked -p ptts --release --example quantize
