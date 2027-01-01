#!/usr/bin/env bash
# Update a shared static Arch Linux Pacman repository directory (for GitHub
# Pages, e.g. martintrojer/arch) with one or more .pkg.tar.zst packages, sign
# packages and repo databases with GPG, and generate index.html.
#
#   packaging/arch/update-arch-repo.sh <repo-dir> <gpg-key-id> <site-url> <pkg.tar.zst>...
#
# Environment:
#   APT_GPG_PASSPHRASE  Optional passphrase for <gpg-key-id> (loopback pinentry).
#
# Requires: gpg, python3, zstd.
set -euo pipefail

repo_dir=${1:?usage: update-arch-repo.sh <repo-dir> <gpg-key-id> <site-url> <pkg.tar.zst>...}
gpg_key=${2:?usage: update-arch-repo.sh <repo-dir> <gpg-key-id> <site-url> <pkg.tar.zst>...}
site_url=${3:?usage: update-arch-repo.sh <repo-dir> <gpg-key-id> <site-url> <pkg.tar.zst>...}
shift 3

if [ "$#" -lt 1 ]; then
  echo "update-arch-repo.sh: pass at least one .pkg.tar.zst file" >&2
  exit 1
fi

for cmd in gpg python3 zstd; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "update-arch-repo.sh: missing required tool: $cmd" >&2
    exit 1
  fi
done

site_url=${site_url%/}
repo_name="martintrojer"

mkdir -p "$repo_dir/x86_64" "$repo_dir/aarch64"
touch "$repo_dir/.nojekyll"

sign_file() {
  local src=$1
  local sig="${src}.sig"
  local gpg_args=(--batch --yes --digest-algo SHA256 --default-key "$gpg_key")
  if [ -n "${APT_GPG_PASSPHRASE:-}" ]; then
    gpg_args+=(--pinentry-mode loopback --passphrase-fd 0)
    printf '%s' "$APT_GPG_PASSPHRASE" | gpg "${gpg_args[@]}" --detach-sign --output "$sig" "$src"
  else
    gpg "${gpg_args[@]}" --detach-sign --output "$sig" "$src"
  fi
}

# Copy incoming packages into their arch directory, replacing any older build
# of the same pkgname so the repo stays lean.
for pkg_file in "$@"; do
  meta=$(python3 - "$pkg_file" <<'PY'
import io, subprocess, sys, tarfile
raw = subprocess.check_output(["zstd", "-dc", sys.argv[1]])
with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tf:
    data = tf.extractfile(".PKGINFO").read().decode("utf-8")
vals = {}
for line in data.splitlines():
    if " = " in line:
        k, v = line.split(" = ", 1)
        vals.setdefault(k.strip(), []).append(v.strip())
print(vals["pkgname"][0], vals["arch"][0])
PY
  )
  read -r pkgname pkgarch <<<"$meta"
  dest_dir="$repo_dir/$pkgarch"
  mkdir -p "$dest_dir"
  # Remove older versions of the same package in this arch dir.
  for existing in "$dest_dir"/"${pkgname}"-*.pkg.tar.zst; do
    [ -f "$existing" ] || continue
    ex_name=$(python3 - "$existing" <<'PY'
import io, subprocess, sys, tarfile
raw = subprocess.check_output(["zstd", "-dc", sys.argv[1]])
with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tf:
    data = tf.extractfile(".PKGINFO").read().decode("utf-8")
for line in data.splitlines():
    if line.startswith("pkgname = "):
        print(line.split(" = ", 1)[1].strip())
        break
PY
    )
    if [ "$ex_name" = "$pkgname" ]; then
      rm -f "$existing" "${existing}.sig"
    fi
  done
  base=$(basename "$pkg_file")
  cp -f "$pkg_file" "$dest_dir/$base"
  sign_file "$dest_dir/$base"
done

# Rebuild .db.tar.gz and .files.tar.gz for every arch directory.
for arch in x86_64 aarch64; do
  arch_dir="$repo_dir/$arch"
  python3 - "$arch_dir" "$repo_name" <<'PY'
import base64
import glob
import hashlib
import io
import os
import subprocess
import sys
import tarfile

arch_dir = sys.argv[1]
repo_name = sys.argv[2]
pkgs = sorted(glob.glob(os.path.join(arch_dir, "*.pkg.tar.zst")))

db_path = os.path.join(arch_dir, f"{repo_name}.db.tar.gz")
files_path = os.path.join(arch_dir, f"{repo_name}.files.tar.gz")

def add_bytes(tf, name, content):
    data = content.encode("utf-8")
    ti = tarfile.TarInfo(name=name)
    ti.size = len(data)
    ti.mode = 0o644
    ti.uid = 0
    ti.gid = 0
    tf.addfile(ti, io.BytesIO(data))

with tarfile.open(db_path, "w:gz") as db_tf, tarfile.open(files_path, "w:gz") as files_tf:
    for pkg_path in pkgs:
        filename = os.path.basename(pkg_path)
        csize = os.path.getsize(pkg_path)
        with open(pkg_path, "rb") as f:
            pkg_bytes = f.read()
        md5sum = hashlib.md5(pkg_bytes).hexdigest()
        sha256sum = hashlib.sha256(pkg_bytes).hexdigest()
        sig_path = pkg_path + ".sig"
        with open(sig_path, "rb") as f:
            pgpsig = base64.b64encode(f.read()).decode("ascii")

        raw_tar = subprocess.check_output(["zstd", "-dc", pkg_path])
        file_list = []
        vals = {}
        with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as ptf:
            for member in ptf.getmembers():
                if member.name == ".PKGINFO":
                    info = ptf.extractfile(member).read().decode("utf-8")
                    for line in info.splitlines():
                        if " = " in line:
                            k, v = line.split(" = ", 1)
                            vals.setdefault(k.strip(), []).append(v.strip())
                elif not member.name.startswith("."):
                    name = member.name.lstrip("./")
                    if member.isdir() and not name.endswith("/"):
                        name += "/"
                    file_list.append(name)

        pkgname = vals["pkgname"][0]
        pkgbase = vals.get("pkgbase", [pkgname])[0]
        pkgver = vals["pkgver"][0]
        entry_dir = f"{pkgname}-{pkgver}"

        sections = [
            ("FILENAME", [filename]),
            ("NAME", [pkgname]),
            ("BASE", [pkgbase]),
            ("VERSION", [pkgver]),
            ("DESC", vals.get("pkgdesc", [""])),
            ("CSIZE", [str(csize)]),
            ("ISIZE", vals.get("size", ["0"])),
            ("MD5SUM", [md5sum]),
            ("SHA256SUM", [sha256sum]),
            ("PGPSIG", [pgpsig]),
            ("URL", vals.get("url", [""])),
            ("LICENSE", vals.get("license", [])),
            ("ARCH", vals.get("arch", [])),
            ("BUILDDATE", vals.get("builddate", ["0"])),
            ("PACKAGER", vals.get("packager", [""])),
            ("DEPENDS", vals.get("depend", [])),
        ]
        desc_parts = []
        for header, items in sections:
            if not items:
                continue
            desc_parts.append(f"%{header}%\n" + "\n".join(items) + "\n")
        desc_text = "\n".join(desc_parts) + "\n"
        files_text = "%FILES%\n" + "\n".join(sorted(file_list)) + "\n\n"

        add_bytes(db_tf, f"{entry_dir}/desc", desc_text)
        add_bytes(files_tf, f"{entry_dir}/desc", desc_text)
        add_bytes(files_tf, f"{entry_dir}/files", files_text)
PY

  sign_file "$arch_dir/${repo_name}.db.tar.gz"
  sign_file "$arch_dir/${repo_name}.files.tar.gz"

  # Copy rather than symlink so GitHub Pages serves .db / .db.sig cleanly.
  cp -f "$arch_dir/${repo_name}.db.tar.gz" "$arch_dir/${repo_name}.db"
  cp -f "$arch_dir/${repo_name}.db.tar.gz.sig" "$arch_dir/${repo_name}.db.sig"
  cp -f "$arch_dir/${repo_name}.files.tar.gz" "$arch_dir/${repo_name}.files"
  cp -f "$arch_dir/${repo_name}.files.tar.gz.sig" "$arch_dir/${repo_name}.files.sig"
done

gpg --batch --yes --armor --export "$gpg_key" >"$repo_dir/martintrojer.asc"
gpg --batch --yes --export "$gpg_key" >"$repo_dir/martintrojer.gpg"

key_fpr=$(gpg --batch --with-colons --fingerprint "$gpg_key" | awk -F: '$1 == "fpr" { print $10; exit }')
pkgs=$(
  REPO_DIR="$repo_dir" python3 - <<'PY'
import glob
import io
import os
import subprocess
import tarfile

repo_dir = os.environ["REPO_DIR"]
names = set()
for arch in ("x86_64", "aarch64"):
    for pkg in glob.glob(os.path.join(repo_dir, arch, "*.pkg.tar.zst")):
        raw = subprocess.check_output(["zstd", "-dc", pkg])
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tf:
            for m in tf.getmembers():
                if m.name == ".PKGINFO":
                    for line in tf.extractfile(m).read().decode("utf-8").splitlines():
                        if line.startswith("pkgname = "):
                            names.add(line.split(" = ", 1)[1].strip())
                            break
                    break
print(" ".join(sorted(names)))
PY
)

cat >"$repo_dir/index.html" <<EOF
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>martintrojer Arch Linux Pacman repository</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 48rem; margin: 2rem auto; padding: 0 1rem; line-height: 1.5; }
    pre { background: #f4f4f5; padding: 1rem; overflow-x: auto; border-radius: 6px; }
  </style>
</head>
<body>
  <h1>martintrojer Arch Linux Pacman repository</h1>
  <p>Signed binary packages for Arch Linux (<code>x86_64</code> and <code>aarch64</code>). Works with <code>pacman</code>, <code>paru</code>, and <code>yay</code>.</p>
  <p>Available packages: <code>${pkgs}</code></p>
  <pre><code>curl -fsSL ${site_url}/martintrojer.asc | sudo pacman-key --add -
sudo pacman-key --lsign-key ${key_fpr}
cat &lt;&lt;'EOT' | sudo tee -a /etc/pacman.conf &gt;/dev/null

[martintrojer]
Server = ${site_url}/\$arch
EOT
sudo pacman -Syu &lt;package&gt;</code></pre>
</body>
</html>
EOF
