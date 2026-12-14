#!/bin/sh
# Install or update the rig launcher and prebuilt agent binary.
#
# All executable code lives in functions invoked via `main "$@"` on the final
# line so a truncated download executes nothing.

usage() {
    cat <<'EOF'
Usage: install.sh [OPTIONS]

Install or update rig from GitHub Releases.

Options:
      --version <ver>    Install a specific version (e.g. 0.47.2 or v0.47.2)
      --root <dir>       Install prefix for bin/ and libexec/ (default: ~/.local)
      --no-modify-path   Do not modify shell profile files or GITHUB_PATH
  -h, --help             Show this help message and exit

Environment:
  RIG_RELEASE_URL        Override the releases base URL
                         (default: https://github.com/0xPlaygrounds/rig/releases)
EOF
}

die() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

warn() {
    printf 'warning: %s\n' "$*" >&2
}

require_cmd() {
    command -v "$1" >/dev/null 2>&1 || die "'$1' is required but was not found on PATH"
}

strip_trailing_slashes() {
    val=$1
    while :; do
        case "$val" in
            */) val=${val%/} ;;
            *) break ;;
        esac
    done
    printf '%s' "$val"
}

resolve_abs_dir() {
    dir=$1
    case "$dir" in
        /*) printf '%s' "$dir" ;;
        *) printf '%s/%s' "$(pwd -P)" "$dir" ;;
    esac
}

detect_target() {
    os=$(uname -s)
    arch=$(uname -m)
    case "$os" in
        Darwin)
            case "$arch" in
                arm64 | aarch64)
                    printf 'aarch64-apple-darwin'
                    ;;
                x86_64)
                    if [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = "1" ]; then
                        printf 'aarch64-apple-darwin'
                    else
                        printf 'x86_64-apple-darwin'
                    fi
                    ;;
                *)
                    die "unsupported macOS CPU architecture: $arch"
                    ;;
            esac
            ;;
        Linux)
            case "$arch" in
                x86_64 | amd64)
                    printf 'x86_64-unknown-linux-musl'
                    ;;
                aarch64 | arm64)
                    printf 'aarch64-unknown-linux-musl'
                    ;;
                *)
                    die "unsupported Linux CPU architecture: $arch"
                    ;;
            esac
            ;;
        *)
            die "unsupported operating system: $os"
            ;;
    esac
}

discover_latest_version() {
    releases_url=$1
    effective_url=$(curl -fsSL -o /dev/null -w '%{url_effective}' "${releases_url}/latest") ||
        die "failed to query ${releases_url}/latest"
    case "$effective_url" in
        */tag/*)
            tag=${effective_url##*/tag/}
            tag=${tag%%[?#]*}
            tag=${tag%/}
            ;;
        *)
            tag=""
            ;;
    esac
    ver=${tag#v}
    [ -n "$ver" ] || die "could not determine latest rig version from ${effective_url}"
    printf '%s' "$ver"
}

download_file() {
    url=$1
    dest=$2
    progress=${3:-0}
    if [ "$progress" = "1" ] && [ -t 2 ]; then
        curl -fL --progress-bar -o "$dest" "$url" || die "failed to download $url"
    else
        curl -fsSL -o "$dest" "$url" || die "failed to download $url"
    fi
}

verify_checksum() {
    sums_file=$1
    archive_file=$2
    archive_name=$3

    expected=$(awk -v f="$archive_name" '
        {
            name = $2
            sub(/^\*/, "", name)
            sub(/^\.\//, "", name)
            if (name == f) {
                print tolower($1)
                exit
            }
        }
    ' "$sums_file")
    [ -n "$expected" ] || die "no SHA-256 entry found for ${archive_name} in SHA256SUMS"

    if command -v sha256sum >/dev/null 2>&1; then
        actual=$(sha256sum "$archive_file" | awk '{print tolower($1)}')
    elif command -v shasum >/dev/null 2>&1; then
        actual=$(shasum -a 256 "$archive_file" | awk '{print tolower($1)}')
    elif command -v openssl >/dev/null 2>&1; then
        actual=$(openssl dgst -sha256 "$archive_file" | awk '{print tolower($NF)}')
    else
        die "one of sha256sum, shasum, or openssl is required to verify checksums"
    fi

    [ "$actual" = "$expected" ] ||
        die "checksum verification failed for ${archive_name} (expected ${expected}, got ${actual})"
}

prune_old_agents() {
    libexec_dir=$1
    keep_name=$2
    for candidate in "$libexec_dir"/agent-*; do
        [ -e "$candidate" ] || continue
        case "${candidate##*/}" in
            "$keep_name") ;;
            *) rm -f "$candidate" ;;
        esac
    done
}

path_has_dir() {
    dir=$1
    case ":${PATH:-}:" in
        *":${dir}:"*) return 0 ;;
        *) return 1 ;;
    esac
}

append_line_idempotent() {
    rc_file=$1
    line=$2
    needle=$3
    rc_dir=$(dirname "$rc_file")
    [ -d "$rc_dir" ] || mkdir -p "$rc_dir"
    if [ -f "$rc_file" ] && grep -F "$needle" "$rc_file" >/dev/null 2>&1; then
        return 1
    fi
    if [ -f "$rc_file" ] && [ -s "$rc_file" ]; then
        last_char=$(tail -c 1 "$rc_file" 2>/dev/null || true)
        if [ -n "$last_char" ]; then
            printf '\n' >> "$rc_file"
        fi
    fi
    printf '%s\n' "$line" >> "$rc_file"
    return 0
}

configure_path() {
    bin_dir=$1
    rc_updated=""

    if [ -n "${GITHUB_PATH:-}" ]; then
        printf '%s\n' "$bin_dir" >> "$GITHUB_PATH"
        return 0
    fi

    if path_has_dir "$bin_dir"; then
        return 0
    fi

    if [ -z "${HOME:-}" ]; then
        warn "HOME is not set; add ${bin_dir} to PATH manually"
        return 0
    fi

    case "${SHELL:-}" in
        */fish)
            rc_file="${HOME}/.config/fish/config.fish"
            rc_line="set -gx PATH \"${bin_dir}\" \$PATH"
            ;;
        */zsh)
            rc_file="${HOME}/.zshrc"
            rc_line="export PATH=\"${bin_dir}:\$PATH\""
            ;;
        */bash)
            if [ -f "${HOME}/.bashrc" ]; then
                rc_file="${HOME}/.bashrc"
            elif [ -f "${HOME}/.bash_profile" ]; then
                rc_file="${HOME}/.bash_profile"
            elif [ "$(uname -s)" = "Darwin" ]; then
                rc_file="${HOME}/.bash_profile"
            else
                rc_file="${HOME}/.bashrc"
            fi
            rc_line="export PATH=\"${bin_dir}:\$PATH\""
            ;;
        *)
            if [ -f "${HOME}/.zshrc" ]; then
                rc_file="${HOME}/.zshrc"
            elif [ -f "${HOME}/.bashrc" ]; then
                rc_file="${HOME}/.bashrc"
            elif [ -f "${HOME}/.bash_profile" ]; then
                rc_file="${HOME}/.bash_profile"
            else
                rc_file="${HOME}/.profile"
            fi
            rc_line="export PATH=\"${bin_dir}:\$PATH\""
            ;;
    esac

    if append_line_idempotent "$rc_file" "$rc_line" "$bin_dir"; then
        rc_updated=$rc_file
    fi
}

main() {
    set -eu

    version=""
    root=""
    no_modify_path=0

    while [ "$#" -gt 0 ]; do
        case "$1" in
            --version)
                [ "$#" -ge 2 ] || die "--version requires a value"
                version=${2#v}
                shift 2
                ;;
            --version=*)
                version=${1#--version=}
                version=${version#v}
                shift
                ;;
            --root)
                [ "$#" -ge 2 ] || die "--root requires a value"
                root=$2
                shift 2
                ;;
            --root=*)
                root=${1#--root=}
                shift
                ;;
            --no-modify-path)
                no_modify_path=1
                shift
                ;;
            -h | --help)
                usage
                return 0
                ;;
            *)
                die "unknown option: $1 (run with --help for usage)"
                ;;
        esac
    done

    if [ -z "$root" ]; then
        [ -n "${HOME:-}" ] || die "HOME is not set; pass --root <dir>"
        root="${HOME}/.local"
    fi
    root=$(strip_trailing_slashes "$root")
    [ -n "$root" ] || root="/"
    root=$(resolve_abs_dir "$root")

    require_cmd curl
    require_cmd tar
    require_cmd mktemp
    require_cmd awk

    target=$(detect_target)
    releases_url=$(strip_trailing_slashes "${RIG_RELEASE_URL:-https://github.com/0xPlaygrounds/rig/releases}")

    if [ -z "$version" ]; then
        version=$(discover_latest_version "$releases_url")
    fi
    [ -n "$version" ] || die "version cannot be empty"

    tmp_dir=$(mktemp -d)
    trap 'rm -rf "$tmp_dir"' EXIT
    trap 'exit 130' INT
    trap 'exit 143' HUP TERM

    archive_name="rig-${target}.tar.gz"
    archive_url="${releases_url}/download/v${version}/${archive_name}"
    sums_url="${releases_url}/download/v${version}/SHA256SUMS"

    archive_path="${tmp_dir}/${archive_name}"
    sums_path="${tmp_dir}/SHA256SUMS"
    extract_dir="${tmp_dir}/extract"

    download_file "$sums_url" "$sums_path" 0
    download_file "$archive_url" "$archive_path" 1
    verify_checksum "$sums_path" "$archive_path" "$archive_name"

    old_version=""
    if [ -x "${root}/bin/rig" ]; then
        old_version=$("${root}/bin/rig" --version 2>/dev/null || true)
    fi

    mkdir -p "$extract_dir"
    tar -xzf "$archive_path" -C "$extract_dir"

    agent_name="agent-${version}"
    [ -f "${extract_dir}/bin/rig" ] || die "archive missing bin/rig"
    [ -f "${extract_dir}/libexec/rig/${agent_name}" ] ||
        die "archive missing libexec/rig/${agent_name}"

    mkdir -p "${root}/bin" "${root}/libexec/rig"

    staged_agent="${root}/libexec/rig/.${agent_name}.$$"
    cp "${extract_dir}/libexec/rig/${agent_name}" "$staged_agent"
    chmod 0755 "$staged_agent"
    mv -f "$staged_agent" "${root}/libexec/rig/${agent_name}"

    staged_rig="${root}/bin/.rig.$$"
    cp "${extract_dir}/bin/rig" "$staged_rig"
    chmod 0755 "$staged_rig"
    mv -f "$staged_rig" "${root}/bin/rig"

    prune_old_agents "${root}/libexec/rig" "$agent_name"

    rc_updated=""
    if [ "$no_modify_path" = "0" ]; then
        configure_path "${root}/bin"
    fi

    resolved_rig=$(command -v rig 2>/dev/null || true)
    if [ -n "$resolved_rig" ]; then
        resolved_dir=$(CDPATH= cd -- "$(dirname "$resolved_rig")" 2>/dev/null && pwd -P || true)
        installed_dir=$(CDPATH= cd -- "${root}/bin" 2>/dev/null && pwd -P || printf '%s/bin' "$root")
        resolved_real="${resolved_dir:+${resolved_dir}/${resolved_rig##*/}}"
        if [ -n "$resolved_real" ] && [ "$resolved_real" != "${installed_dir}/rig" ]; then
            warn "another 'rig' exists earlier on PATH at ${resolved_rig}; ${root}/bin/rig is shadowed"
        fi
    fi

    printf '\n'
    printf ' █▙ █▙ █▙  ▟█ ▟█ ▟█\n'
    printf ' ██ ██ ██  ██ ██ ██\n'
    printf ' █▛ █▛ █▛  ▜█ ▜█ ▜█\n'
    printf '\n'
    if [ -n "$old_version" ]; then
        printf 'rig %s updated (was %s) at %s/bin/rig\n' "$version" "$old_version" "$root"
    else
        printf 'rig %s installed at %s/bin/rig\n' "$version" "$root"
    fi

    if [ "$no_modify_path" = "0" ]; then
        if [ -n "$rc_updated" ]; then
            printf 'Added %s/bin to %s (restart your shell or source it to update PATH)\n' "$root" "$rc_updated"
        fi
        printf '\n  cd <project>\n  rig\n'
    fi
}

main "$@"
