# Installing vecgrep

Prebuilt binaries are published for macOS (Apple silicon) and Linux (`x86_64`, `aarch64`).

## Homebrew (macOS and Linux)

```sh
brew install martintrojer/tap/vecgrep
```

## Debian 13+ and Ubuntu 24.04+ (APT)

```sh
curl -fsSL https://martintrojer.github.io/apt/martintrojer.gpg | sudo tee /usr/share/keyrings/martintrojer.gpg >/dev/null
cat <<'EOF' | sudo tee /etc/apt/sources.list.d/martintrojer.sources >/dev/null
Types: deb
URIs: https://martintrojer.github.io/apt
Suites: stable
Components: main
Signed-By: /usr/share/keyrings/martintrojer.gpg
EOF
sudo apt update && sudo apt install vecgrep
```

Individual `.deb` packages are also attached to each [GitHub release](https://github.com/martintrojer/vecgrep/releases).

## Fedora and EPEL 10 (Copr)

```sh
sudo dnf copr enable martintrojer/vecgrep
sudo dnf install vecgrep
```

## Arch Linux (Pacman)

Signed binary packages (`x86_64` and `aarch64`), compatible with `pacman`, `paru`, and `yay`:

```sh
curl -fsSL https://martintrojer.github.io/arch/martintrojer.asc | sudo pacman-key --add -
sudo pacman-key --lsign-key 93E2ECB818B105C553936FE2D588210C663CD427
cat <<'EOF' | sudo tee -a /etc/pacman.conf >/dev/null

[martintrojer]
Server = https://martintrojer.github.io/arch/$arch
EOF
sudo pacman -Syu vecgrep
```

## mise

```sh
mise use -g github:martintrojer/vecgrep   # latest release
mise up github:martintrojer/vecgrep       # update later
```

## Nix (Linux and macOS)

```sh
nix profile install github:martintrojer/vecgrep
```

## Cargo (from source)

```sh
cargo install --locked vecgrep
```
