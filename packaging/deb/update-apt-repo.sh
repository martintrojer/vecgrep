#!/usr/bin/env bash
# Update a shared static Debian/Ubuntu APT repository directory (for GitHub
# Pages, e.g. martintrojer/apt) with one or more .deb packages and sign the
# Release metadata with GPG.
#
#   packaging/deb/update-apt-repo.sh <repo-dir> <gpg-key-id> <site-url> <deb>...
#
# Environment:
#   APT_GPG_PASSPHRASE  Optional passphrase for <gpg-key-id> (loopback pinentry).
#
# Requires: dpkg-scanpackages (dpkg-dev), apt-ftparchive (apt-utils), gpg.
set -euo pipefail

repo_dir=${1:?usage: update-apt-repo.sh <repo-dir> <gpg-key-id> <site-url> <deb>...}
gpg_key=${2:?usage: update-apt-repo.sh <repo-dir> <gpg-key-id> <site-url> <deb>...}
site_url=${3:?usage: update-apt-repo.sh <repo-dir> <gpg-key-id> <site-url> <deb>...}
shift 3

if [ "$#" -lt 1 ]; then
  echo "update-apt-repo.sh: pass at least one .deb file" >&2
  exit 1
fi

for cmd in dpkg-scanpackages apt-ftparchive gpg gzip; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "update-apt-repo.sh: missing required tool: $cmd" >&2
    exit 1
  fi
done

site_url=${site_url%/}

mkdir -p \
  "$repo_dir/dists/stable/main/binary-amd64" \
  "$repo_dir/dists/stable/main/binary-arm64"

for deb in "$@"; do
  base=$(basename "$deb")
  pkg=${base%%_*}
  initial=${pkg:0:1}
  mkdir -p "$repo_dir/pool/main/${initial}/${pkg}"
  cp -f "$deb" "$repo_dir/pool/main/${initial}/${pkg}/"
done

(
  cd "$repo_dir"
  for arch in amd64 arm64; do
    out="dists/stable/main/binary-${arch}/Packages"
    dpkg-scanpackages --multiversion --arch "$arch" pool/ >"$out"
    gzip -9nc "$out" >"${out}.gz"
  done

  apt-ftparchive \
    -o APT::FTPArchive::Release::Origin="martintrojer" \
    -o APT::FTPArchive::Release::Label="martintrojer" \
    -o APT::FTPArchive::Release::Suite="stable" \
    -o APT::FTPArchive::Release::Codename="stable" \
    -o APT::FTPArchive::Release::Architectures="amd64 arm64" \
    -o APT::FTPArchive::Release::Components="main" \
    -o APT::FTPArchive::Release::Description="APT repository for martintrojer packages (supported releases and architectures vary by package)" \
    release dists/stable >dists/stable/Release
)

gpg_args=(--batch --yes --digest-algo SHA256 --default-key "$gpg_key")
if [ -n "${APT_GPG_PASSPHRASE:-}" ]; then
  gpg_args+=(--pinentry-mode loopback --passphrase-fd 0)
  printf '%s' "$APT_GPG_PASSPHRASE" | gpg "${gpg_args[@]}" -abs -o "$repo_dir/dists/stable/Release.gpg" "$repo_dir/dists/stable/Release"
  printf '%s' "$APT_GPG_PASSPHRASE" | gpg "${gpg_args[@]}" --clearsign -o "$repo_dir/dists/stable/InRelease" "$repo_dir/dists/stable/Release"
else
  gpg "${gpg_args[@]}" -abs -o "$repo_dir/dists/stable/Release.gpg" "$repo_dir/dists/stable/Release"
  gpg "${gpg_args[@]}" --clearsign -o "$repo_dir/dists/stable/InRelease" "$repo_dir/dists/stable/Release"
fi

gpg --batch --yes --armor --export "$gpg_key" >"$repo_dir/martintrojer.asc"
gpg --batch --yes --export "$gpg_key" >"$repo_dir/martintrojer.gpg"

pkgs=$(find "$repo_dir/pool/main" -mindepth 2 -maxdepth 2 -type d -exec basename {} \; | sort -u | paste -sd ' ' -)

cat >"$repo_dir/index.html" <<EOF
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>martintrojer APT repository</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 48rem; margin: 2rem auto; padding: 0 1rem; line-height: 1.5; }
    pre { background: #f4f4f5; padding: 1rem; overflow-x: auto; border-radius: 6px; }
  </style>
</head>
<body>
  <h1>martintrojer APT repository</h1>
  <p>Debian and Ubuntu (supported releases and architectures vary by package).</p>
  <p>Available packages: <code>${pkgs}</code></p>
  <pre><code>curl -fsSL ${site_url}/martintrojer.gpg | sudo tee /usr/share/keyrings/martintrojer.gpg &gt;/dev/null
cat &lt;&lt;'EOT' | sudo tee /etc/apt/sources.list.d/martintrojer.sources &gt;/dev/null
Types: deb
URIs: ${site_url}
Suites: stable
Components: main
Signed-By: /usr/share/keyrings/martintrojer.gpg
EOT
sudo apt update &amp;&amp; sudo apt install &lt;package&gt;</code></pre>
</body>
</html>
EOF
