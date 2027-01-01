#!/usr/bin/env bash
# Generic Fedora Copr RPM .spec renderer driven by packaging/package.env.
#
#   packaging/copr/render.sh <tag> [out-file] [release]
set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=../package.env
source "$script_dir/../package.env"

tag=${1:?usage: render.sh <tag> [out-file] [release]}
out=${2:-}
rel=${3:-1}

version=${tag#v}
case "$version" in
*-rc* | *-beta* | *-alpha*) rpm_version=${version//-/\~} ;;
*) rpm_version=${version//-/.} ;;
esac
date_str=$(LC_ALL=C date '+%a %b %d %Y')

read -r -a spdx_arr <<<"$PKG_SPDX_LICENSES"
rpm_license=$(printf '%s AND ' "${spdx_arr[@]}")
rpm_license=${rpm_license% AND }

license_files="LICENSE"
if [ -n "${PKG_EXTRA_LICENSES:-}" ]; then
  license_files="$license_files $PKG_EXTRA_LICENSES"
fi

render() {
  cat <<EOF
%global debug_package %{nil}
%global upstream_tag ${tag}

Name:           ${PKG_NAME}
Version:        ${rpm_version}
Release:        ${rel}%{?dist}
Summary:        ${PKG_SUMMARY}
License:        ${rpm_license}
URL:            https://github.com/${PKG_REPO}
ExclusiveArch:  x86_64 aarch64
EOF
  if [ -n "${PKG_RPM_REQUIRES:-}" ]; then
    for req in $PKG_RPM_REQUIRES; do
      printf 'Requires:       %s\n' "$req"
    done
  fi
  cat <<EOF

Source0:        https://github.com/${PKG_REPO}/releases/download/%{upstream_tag}/${PKG_NAME}-%{upstream_tag}-x86_64-unknown-linux-gnu.tar.gz
Source1:        https://github.com/${PKG_REPO}/releases/download/%{upstream_tag}/${PKG_NAME}-%{upstream_tag}-aarch64-unknown-linux-gnu.tar.gz
EOF
  if [ "${PKG_NO_MUSL:-0}" != "1" ]; then
    cat <<EOF
Source2:        https://github.com/${PKG_REPO}/releases/download/%{upstream_tag}/${PKG_NAME}-%{upstream_tag}-x86_64-unknown-linux-musl.tar.gz
Source3:        https://github.com/${PKG_REPO}/releases/download/%{upstream_tag}/${PKG_NAME}-%{upstream_tag}-aarch64-unknown-linux-musl.tar.gz
EOF
  fi
  cat <<EOF

%description
${PKG_DESCRIPTION}

%prep
EOF
  if [ "${PKG_NO_MUSL:-0}" != "1" ]; then
    cat <<EOF
%if 0%{?rhel} == 9
%ifarch x86_64
%setup -q -T -b 2 -n ${PKG_NAME}-%{upstream_tag}-x86_64-unknown-linux-musl
%endif
%ifarch aarch64
%setup -q -T -b 3 -n ${PKG_NAME}-%{upstream_tag}-aarch64-unknown-linux-musl
%endif
%else
%ifarch x86_64
%setup -q -T -b 0 -n ${PKG_NAME}-%{upstream_tag}-x86_64-unknown-linux-gnu
%endif
%ifarch aarch64
%setup -q -T -b 1 -n ${PKG_NAME}-%{upstream_tag}-aarch64-unknown-linux-gnu
%endif
%endif
EOF
  else
    cat <<EOF
%ifarch x86_64
%setup -q -T -b 0 -n ${PKG_NAME}-%{upstream_tag}-x86_64-unknown-linux-gnu
%endif
%ifarch aarch64
%setup -q -T -b 1 -n ${PKG_NAME}-%{upstream_tag}-aarch64-unknown-linux-gnu
%endif
EOF
  fi
  cat <<EOF

%build

%install
install -Dm755 ${PKG_BIN} %{buildroot}%{_bindir}/${PKG_BIN}
EOF
  for extra_bin in ${PKG_EXTRA_BINS:-}; do
    printf 'install -Dm755 %s %%{buildroot}%%{_bindir}/%s\n' "$extra_bin" "$extra_bin"
  done
  cat <<EOF

%check
%{buildroot}%{_bindir}/${PKG_BIN} ${PKG_VERSION_FLAG}

%files
%license ${license_files}
%doc README.md CHANGELOG.md
%{_bindir}/${PKG_BIN}
EOF
  for extra_bin in ${PKG_EXTRA_BINS:-}; do
    printf '%%{_bindir}/%s\n' "$extra_bin"
  done
  cat <<EOF

%changelog
* ${date_str} Martin Trojer <martin.trojer@gmail.com> - ${rpm_version}-${rel}
- Release ${version}
EOF
}

if [ -n "$out" ]; then
  mkdir -p "$(dirname "$out")"
  render >"$out"
else
  render
fi
