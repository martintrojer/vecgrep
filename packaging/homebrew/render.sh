#!/usr/bin/env bash
# Generic Homebrew Formula renderer driven by packaging/package.env.
#
#   packaging/homebrew/render.sh <tag> <SHA256SUMS> [out-file]
set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=../package.env
source "$script_dir/../package.env"

tag=${1:?usage: render.sh <tag> <SHA256SUMS> [out-file]}
sums=${2:?usage: render.sh <tag> <SHA256SUMS> [out-file]}
out=${3:-}
version=${tag#v}

# CamelCase Formula class name from PKG_NAME (e.g. vtmux -> Vtmux, my-app -> MyApp)
formula_class=$(printf '%s' "$PKG_NAME" | awk -F'[-_]' '{ for (i=1; i<=NF; i++) printf "%s%s", toupper(substr($i,1,1)), substr($i,2) }')

sha_for() {
  local asset="${PKG_NAME}-${tag}-${1}.tar.gz"
  local hash
  hash=$(awk -v f="$asset" '$2 == f || $2 == "*" f { print $1; exit }' "$sums")
  if [ -z "$hash" ]; then
    echo "render.sh: missing checksum for $asset in $sums" >&2
    exit 1
  fi
  printf '%s' "$hash"
}

sha_darwin_arm64=$(sha_for aarch64-apple-darwin)
sha_linux_x86_64=$(sha_for x86_64-unknown-linux-gnu)
sha_linux_arm64=$(sha_for aarch64-unknown-linux-gnu)

# Format SPDX license line
read -r -a spdx_arr <<<"$PKG_SPDX_LICENSES"
if [ "${#spdx_arr[@]}" -eq 1 ]; then
  license_line="license \"${spdx_arr[0]}\""
else
  quoted=$(printf '"%s", ' "${spdx_arr[@]}")
  license_line="license all_of: [${quoted%, }]"
fi

render() {
  cat <<EOF
class ${formula_class} < Formula
  desc "${PKG_SUMMARY}"
  homepage "https://github.com/${PKG_REPO}"
  version "${version}"
  ${license_line}

  on_macos do
EOF
  if [ -n "${PKG_MACOS_MIN:-}" ]; then
    printf '    depends_on macos: :%s\n' "$PKG_MACOS_MIN"
  fi
  cat <<EOF
    depends_on arch: :arm64

    url "https://github.com/${PKG_REPO}/releases/download/${tag}/${PKG_NAME}-${tag}-aarch64-apple-darwin.tar.gz"
    sha256 "${sha_darwin_arm64}"
  end

  on_linux do
    on_intel do
      url "https://github.com/${PKG_REPO}/releases/download/${tag}/${PKG_NAME}-${tag}-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "${sha_linux_x86_64}"
    end

    on_arm do
      url "https://github.com/${PKG_REPO}/releases/download/${tag}/${PKG_NAME}-${tag}-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "${sha_linux_arm64}"
    end
  end

  def install
    bin.install "${PKG_BIN}"
EOF
  for extra_bin in ${PKG_EXTRA_BINS:-}; do
    printf '    bin.install "%s"\n' "$extra_bin"
  done
  cat <<EOF
    doc.install "README.md" if File.exist?("README.md")
    doc.install "CHANGELOG.md" if File.exist?("CHANGELOG.md")
    prefix.install "LICENSE" if File.exist?("LICENSE")
    prefix.install "licenses" if Dir.exist?("licenses")
  end
EOF
  if [ -f "$script_dir/caveats.txt" ]; then
    printf '\n  def caveats\n    <<~EOS\n'
    sed 's/^/      /; s/^      $//' "$script_dir/caveats.txt"
    printf '    EOS\n  end\n'
  fi
  cat <<EOF

  test do
    assert_match version.to_s, shell_output("#{bin}/${PKG_BIN} ${PKG_VERSION_FLAG}")
  end
end
EOF
}

if [ -n "$out" ]; then
  mkdir -p "$(dirname "$out")"
  render >"$out"
else
  render
fi
