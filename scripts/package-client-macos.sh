#!/usr/bin/env bash
# Packages the macOS (Apple Silicon) client into two archives:
#   verbarelay-client-<label>-macos-arm64.zip  executable + engine + CPU/Metal/BLAS/Core ML
#                                              backends, flat; what the updater installs
#   VerbaRelay-<label>-macos-arm64.app.zip     the same files as VerbaRelay.app, for new
#                                              installations
#
# The app is a menu bar app (LSUIElement): it opens no Terminal window and has no Dock
# icon, only the icon in the menu bar. Its files sit in Contents/MacOS, which is the
# client's install directory, so the updater keeps working with the flat archive.
#
# Usage: scripts/package-client-macos.sh <label> <client binary> <engine install dir> <out dir>
set -euo pipefail

label="$1"
binary="$2"
engine="$3"
out="$4"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
core="$work/core"
mkdir -p "$core"

cp "$binary" "$core/verbarelay-client"
chmod 755 "$core/verbarelay-client"
# Dereference symlinks so the archive holds real files under the install names.
for lib in "$engine"/*.dylib "$engine"/*.so; do
    [ -e "$lib" ] && cp -L "$lib" "$core/"
done
cp LICENSE THIRD-PARTY-NOTICES.md "$core/"

mkdir -p "$out"
out="$(cd "$out" && pwd)"
(cd "$core" && zip -q -r -X "$out/verbarelay-client-$label-macos-arm64.zip" .)

# The app bundle around the same files.
version="${label#v}"
case "$version" in
    [0-9]*) ;;
    *) version="0.0.0" ;;
esac
app="$work/VerbaRelay.app"
mkdir -p "$app/Contents/MacOS"
cp -R "$core/." "$app/Contents/MacOS/"
cat > "$app/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>VerbaRelay</string>
    <key>CFBundleDisplayName</key>
    <string>VerbaRelay</string>
    <key>CFBundleIdentifier</key>
    <string>com.verbarelay.client</string>
    <key>CFBundleExecutable</key>
    <string>verbarelay-client</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>$version</string>
    <key>CFBundleVersion</key>
    <string>$version</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
EOF
plutil -lint "$app/Contents/Info.plist"
ditto -c -k --keepParent "$app" "$out/VerbaRelay-$label-macos-arm64.app.zip"
ls -l "$out"
