#!/bin/sh
# Puts what the window needs into a folder, as it would be shipped: pack.sh BUILT FOLDER
set -eu
mkdir -p "$2/locales"
for file in rig-window-cef libcef.so chrome-sandbox libvk_swiftshader.so libvulkan.so.1 libEGL.so libGLESv2.so; do
  [ ! -e "$1/$file" ] || strip -o "$2/$file" "$1/$file"
done
for file in chrome_100_percent.pak chrome_200_percent.pak resources.pak icudtl.dat v8_context_snapshot.bin snapshot_blob.bin vk_swiftshader_icd.json CREDITS.html; do
  [ ! -e "$1/$file" ] || cp "$1/$file" "$2/"
done
cp "$1"/locales/en-US*.pak "$2/locales/"
chmod 755 "$2/rig-window-cef"
