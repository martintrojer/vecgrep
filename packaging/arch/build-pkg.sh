#!/usr/bin/env bash
# Package a prebuilt release tarball as an Arch Linux .pkg.tar.zst using
# metadata from packaging/package.env. Portable across Linux and macOS (no
# makepkg required).
#
#   packaging/arch/build-pkg.sh <version> <arch> <tarball> <out-dir>
#
# <arch> is an Arch Linux architecture: x86_64 or aarch64.
set -euo pipefail

version=${1:?usage: build-pkg.sh <version> <arch> <tarball> <out-dir>}
arch=${2:?usage: build-pkg.sh <version> <arch> <tarball> <out-dir>}
tarball=${3:?usage: build-pkg.sh <version> <arch> <tarball> <out-dir>}
out_dir=${4:?usage: build-pkg.sh <version> <arch> <tarball> <out-dir>}

case "$arch" in
x86_64 | aarch64) ;;
*)
  echo "build-pkg.sh: unsupported Arch architecture: $arch (expected x86_64 or aarch64)" >&2
  exit 1
  ;;
esac

for cmd in python3 zstd tar; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "build-pkg.sh: missing required tool: $cmd" >&2
    exit 1
  fi
done

script_dir=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=../package.env
source "$script_dir/../package.env"

version=${version#v}
# Pacman pkgver cannot contain '-'. Map pre-releases (-alpha/-beta/-rc) to
# 'rc' style via '.' and stable patch suffixes (-1, -2) to '.1', '.2'.
if [[ "$version" =~ ^(.+)-((alpha|beta|rc).*)$ ]]; then
  pkgver="${BASH_REMATCH[1]}.${BASH_REMATCH[2]//-/.}"
else
  pkgver="${version//-/.}"
fi
pkgrel=1
full_ver="${pkgver}-${pkgrel}"

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT

mkdir -p "$stage/extract" "$stage/root/usr/bin" \
  "$stage/root/usr/share/doc/${PKG_NAME}" \
  "$stage/root/usr/share/licenses/${PKG_NAME}"
tar -xzf "$tarball" -C "$stage/extract" --strip-components=1

install -m 0755 "$stage/extract/${PKG_BIN}" "$stage/root/usr/bin/${PKG_BIN}"
for extra_bin in ${PKG_EXTRA_BINS:-}; do
  if [ ! -x "$stage/extract/$extra_bin" ]; then
    echo "build-pkg.sh: missing extra binary $extra_bin in $tarball" >&2
    exit 1
  fi
  install -m 0755 "$stage/extract/$extra_bin" "$stage/root/usr/bin/$extra_bin"
done
if [ -f "$stage/extract/README.md" ]; then
  install -m 0644 "$stage/extract/README.md" "$stage/root/usr/share/doc/${PKG_NAME}/README.md"
fi
if [ -f "$stage/extract/LICENSE" ]; then
  install -m 0644 "$stage/extract/LICENSE" "$stage/root/usr/share/licenses/${PKG_NAME}/LICENSE"
fi
for extra in ${PKG_EXTRA_LICENSES:-}; do
  if [ -f "$stage/extract/$extra" ]; then
    install -m 0644 "$stage/extract/$extra" \
      "$stage/root/usr/share/licenses/${PKG_NAME}/$(basename "$extra")"
  fi
done

mkdir -p "$out_dir"
out_file="${out_dir}/${PKG_NAME}-${full_ver}-${arch}.pkg.tar.zst"

PKG_NAME="$PKG_NAME" \
PKG_REPO="$PKG_REPO" \
PKG_SUMMARY="$PKG_SUMMARY" \
PKG_SPDX_LICENSES="${PKG_SPDX_LICENSES:-$PKG_LICENSE}" \
PKG_ARCH_DEPENDS="${PKG_ARCH_DEPENDS:-glibc}" \
PKG_FULL_VER="$full_ver" \
PKG_ARCH="$arch" \
STAGE_ROOT="$stage/root" \
OUT_TAR="$stage/pkg.tar" \
python3 - <<'PY'
import io
import os
import stat
import tarfile
import time

root = os.environ["STAGE_ROOT"]
out_tar = os.environ["OUT_TAR"]
pkgname = os.environ["PKG_NAME"]
repo = os.environ["PKG_REPO"]
summary = os.environ["PKG_SUMMARY"]
licenses = os.environ["PKG_SPDX_LICENSES"].split()
depends = os.environ["PKG_ARCH_DEPENDS"].split()
full_ver = os.environ["PKG_FULL_VER"]
arch = os.environ["PKG_ARCH"]
builddate = int(time.time())

# Collect payload files and total installed size.
entries = []
total_size = 0
for dirpath, dirnames, filenames in os.walk(root):
    dirnames.sort()
    filenames.sort()
    rel_dir = os.path.relpath(dirpath, root)
    if rel_dir != ".":
        entries.append((rel_dir + "/", dirpath, True))
    for fn in filenames:
        full = os.path.join(dirpath, fn)
        rel = os.path.relpath(full, root)
        total_size += os.lstat(full).st_size
        entries.append((rel, full, False))

pkginfo_lines = [
    f"pkgname = {pkgname}",
    f"pkgbase = {pkgname}",
    f"pkgver = {full_ver}",
    f"pkgdesc = {summary}",
    f"url = https://github.com/{repo}",
    f"builddate = {builddate}",
    "packager = Martin Trojer <martin.trojer@gmail.com>",
    f"size = {total_size}",
    f"arch = {arch}",
]
for lic in licenses:
    pkginfo_lines.append(f"license = {lic}")
for dep in depends:
    pkginfo_lines.append(f"depend = {dep}")
pkginfo_bytes = ("\n".join(pkginfo_lines) + "\n").encode("utf-8")

with tarfile.open(out_tar, "w", format=tarfile.GNU_FORMAT) as tf:
    ti = tarfile.TarInfo(name=".PKGINFO")
    ti.size = len(pkginfo_bytes)
    ti.mode = 0o644
    ti.mtime = builddate
    ti.uid = 0
    ti.gid = 0
    ti.uname = "root"
    ti.gname = "root"
    tf.addfile(ti, io.BytesIO(pkginfo_bytes))

    for rel, full, is_dir in entries:
        st = os.lstat(full)
        ti = tarfile.TarInfo(name=rel.rstrip("/"))
        ti.mtime = builddate
        ti.uid = 0
        ti.gid = 0
        ti.uname = "root"
        ti.gname = "root"
        if is_dir:
            ti.type = tarfile.DIRTYPE
            ti.mode = 0o755
            ti.size = 0
            tf.addfile(ti)
        else:
            ti.type = tarfile.REGTYPE
            ti.mode = stat.S_IMODE(st.st_mode)
            ti.size = st.st_size
            with open(full, "rb") as f:
                tf.addfile(ti, f)
PY

zstd -q -f -19 "$stage/pkg.tar" -o "$out_file"
echo "wrote $out_file"
