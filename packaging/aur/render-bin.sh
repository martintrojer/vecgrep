#!/usr/bin/env bash
# Generic AUR <pkg>-bin PKGBUILD + .SRCINFO renderer driven by
# packaging/package.env.
#
#   packaging/aur/render-bin.sh <tag> <SHA256SUMS> <out-dir> [pkgrel]
set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=../package.env
source "$script_dir/../package.env"

tag=${1:?usage: render-bin.sh <tag> <SHA256SUMS> <out-dir> [pkgrel]}
sums=${2:?usage: render-bin.sh <tag> <SHA256SUMS> <out-dir> [pkgrel]}
out_dir=${3:?usage: render-bin.sh <tag> <SHA256SUMS> <out-dir> [pkgrel]}
pkgrel=${4:-1}

version=${tag#v}
pkgver=${version//-/_}

sha_for() {
  local asset="${PKG_NAME}-${tag}-${1}.tar.gz"
  local hash
  hash=$(awk -v f="$asset" '$2 == f || $2 == "*" f { print $1; exit }' "$sums")
  if [ -z "$hash" ]; then
    echo "render-bin.sh: missing checksum for $asset in $sums" >&2
    exit 1
  fi
  printf '%s' "$hash"
}

sha_x86_64=$(sha_for x86_64-unknown-linux-gnu)
sha_aarch64=$(sha_for aarch64-unknown-linux-gnu)

read -r -a spdx_arr <<<"$PKG_SPDX_LICENSES"
aur_licenses=$(printf "'%s' " "${spdx_arr[@]}")
aur_licenses=${aur_licenses% }

mkdir -p "$out_dir"

cat >"$out_dir/PKGBUILD" <<EOF
# Maintainer: Martin Trojer <martin.trojer@gmail.com>
pkgname=${PKG_NAME}-bin
pkgver=${pkgver}
pkgrel=${pkgrel}
_tag=${tag}
pkgdesc="${PKG_SUMMARY} (prebuilt binary)"
arch=('x86_64' 'aarch64')
url="https://github.com/${PKG_REPO}"
license=(${aur_licenses})
depends=('glibc')
provides=('${PKG_NAME}')
conflicts=('${PKG_NAME}')
options=('!strip')
source_x86_64=("https://github.com/${PKG_REPO}/releases/download/\${_tag}/${PKG_NAME}-\${_tag}-x86_64-unknown-linux-gnu.tar.gz")
source_aarch64=("https://github.com/${PKG_REPO}/releases/download/\${_tag}/${PKG_NAME}-\${_tag}-aarch64-unknown-linux-gnu.tar.gz")
sha256sums_x86_64=('${sha_x86_64}')
sha256sums_aarch64=('${sha_aarch64}')

package() {
  local _dir="\${srcdir}/${PKG_NAME}-\${_tag}-\${CARCH}-unknown-linux-gnu"
  install -Dm755 "\${_dir}/${PKG_BIN}" "\${pkgdir}/usr/bin/${PKG_BIN}"
EOF
for extra_bin in ${PKG_EXTRA_BINS:-}; do
  printf '  install -Dm755 "${_dir}/%s" "${pkgdir}/usr/bin/%s"\n' "$extra_bin" "$extra_bin"
done >>"$out_dir/PKGBUILD"
cat >>"$out_dir/PKGBUILD" <<EOF
  [ -f "\${_dir}/README.md" ] && install -Dm644 "\${_dir}/README.md" "\${pkgdir}/usr/share/doc/\${pkgname}/README.md"
  [ -f "\${_dir}/CHANGELOG.md" ] && install -Dm644 "\${_dir}/CHANGELOG.md" "\${pkgdir}/usr/share/doc/\${pkgname}/CHANGELOG.md"
  [ -f "\${_dir}/LICENSE" ] && install -Dm644 "\${_dir}/LICENSE" "\${pkgdir}/usr/share/licenses/\${pkgname}/LICENSE"
  if [ -d "\${_dir}/licenses" ]; then
    for _f in "\${_dir}"/licenses/*; do
      [ -f "\$_f" ] && install -Dm644 "\$_f" "\${pkgdir}/usr/share/licenses/\${pkgname}/\$(basename "\$_f")"
    done
  fi
}
EOF

{
  cat <<EOF
pkgbase = ${PKG_NAME}-bin
	pkgdesc = ${PKG_SUMMARY} (prebuilt binary)
	pkgver = ${pkgver}
	pkgrel = ${pkgrel}
	url = https://github.com/${PKG_REPO}
	arch = x86_64
	arch = aarch64
EOF
  for lic in "${spdx_arr[@]}"; do
    printf '\tlicense = %s\n' "$lic"
  done
  cat <<EOF
	depends = glibc
	provides = ${PKG_NAME}
	conflicts = ${PKG_NAME}
	options = !strip
	source_x86_64 = https://github.com/${PKG_REPO}/releases/download/${tag}/${PKG_NAME}-${tag}-x86_64-unknown-linux-gnu.tar.gz
	sha256sums_x86_64 = ${sha_x86_64}
	source_aarch64 = https://github.com/${PKG_REPO}/releases/download/${tag}/${PKG_NAME}-${tag}-aarch64-unknown-linux-gnu.tar.gz
	sha256sums_aarch64 = ${sha_aarch64}

pkgname = ${PKG_NAME}-bin
EOF
} >"$out_dir/.SRCINFO"
