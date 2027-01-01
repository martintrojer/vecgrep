#!/usr/bin/env bash
# Generic Debian (.deb) package builder driven by packaging/package.env.
#
#   packaging/deb/build-deb.sh <tag> <tarball> <out-dir> [revision]
set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=../package.env
source "$script_dir/../package.env"

tag=${1:?usage: build-deb.sh <tag> <tarball> <out-dir> [revision]}
tarball=${2:?usage: build-deb.sh <tag> <tarball> <out-dir> [revision]}
out_dir=${3:?usage: build-deb.sh <tag> <tarball> <out-dir> [revision]}
revision=${4:-1}

if ! command -v dpkg-deb >/dev/null 2>&1; then
  echo "build-deb.sh: dpkg-deb not found (run on Debian/Ubuntu)" >&2
  exit 1
fi

case "$(basename "$tarball")" in
*-x86_64-unknown-linux-*) arch=amd64 ;;
*-aarch64-unknown-linux-*) arch=arm64 ;;
*)
  echo "build-deb.sh: cannot determine Debian arch from $tarball" >&2
  exit 1
  ;;
esac

version=${tag#v}
case "$version" in
*-rc* | *-beta* | *-alpha*) deb_upstream=${version//-/\~} ;;
*) deb_upstream=${version//-/.} ;;
esac
deb_version="${deb_upstream}-${revision}"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

tar -xzf "$tarball" -C "$work"
src_dir=$(find "$work" -mindepth 1 -maxdepth 1 -type d | head -1)
if [ -z "$src_dir" ] || [ ! -x "$src_dir/$PKG_BIN" ]; then
  echo "build-deb.sh: unexpected tarball layout in $tarball" >&2
  exit 1
fi

pkg_root="$work/pkg"
install -d -m 755 \
  "$pkg_root/DEBIAN" \
  "$pkg_root/usr/bin" \
  "$pkg_root/usr/share/doc/${PKG_NAME}"

install -m 755 "$src_dir/$PKG_BIN" "$pkg_root/usr/bin/$PKG_BIN"
for extra_bin in ${PKG_EXTRA_BINS:-}; do
  if [ ! -x "$src_dir/$extra_bin" ]; then
    echo "build-deb.sh: missing extra binary $extra_bin in $tarball" >&2
    exit 1
  fi
  install -m 755 "$src_dir/$extra_bin" "$pkg_root/usr/bin/$extra_bin"
done
[ -f "$src_dir/README.md" ] && install -m 644 "$src_dir/README.md" "$pkg_root/usr/share/doc/${PKG_NAME}/README.md"
[ -f "$src_dir/CHANGELOG.md" ] && install -m 644 "$src_dir/CHANGELOG.md" "$pkg_root/usr/share/doc/${PKG_NAME}/CHANGELOG.md"
[ -f "$src_dir/LICENSE" ] && install -m 644 "$src_dir/LICENSE" "$pkg_root/usr/share/doc/${PKG_NAME}/copyright"
if [ -d "$src_dir/licenses" ]; then
  for f in "$src_dir"/licenses/*; do
    [ -f "$f" ] && install -m 644 "$f" "$pkg_root/usr/share/doc/${PKG_NAME}/$(basename "$f")"
  done
fi

installed_kb=$(du -sk "$pkg_root/usr" | awk '{ print $1 }')

case "$(basename "$tarball")" in
*-linux-musl.tar.gz) depends_line="" ;;
*) depends_line="${PKG_DEB_DEPENDS:+Depends: ${PKG_DEB_DEPENDS}}" ;;
esac

{
  cat <<EOF
Package: ${PKG_NAME}
Version: ${deb_version}
Architecture: ${arch}
Maintainer: Martin Trojer <martin.trojer@gmail.com>
Section: utils
Priority: optional
Homepage: https://github.com/${PKG_REPO}
Installed-Size: ${installed_kb}
EOF
  if [ -n "$depends_line" ]; then
    printf '%s\n' "$depends_line"
  fi
  cat <<EOF
Description: ${PKG_SUMMARY}
 ${PKG_DESCRIPTION}
EOF
} >"$pkg_root/DEBIAN/control"

mkdir -p "$out_dir"
deb_name="${PKG_NAME}_${deb_version}_${arch}.deb"
deb_path="${out_dir}/${deb_name}"
dpkg-deb --root-owner-group --build "$pkg_root" "$deb_path" >/dev/null
(cd "$out_dir" && sha256sum "$deb_name" >"${deb_name}.sha256")
printf '%s\n' "$deb_path"
