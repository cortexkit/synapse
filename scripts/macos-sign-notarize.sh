#!/usr/bin/env bash
# Import the Developer ID into a keychain under $RUNNER_TEMP so later steps can
# sign with it: our script signs and notarizes the macOS worker programs, while
# the shared macOS app step signs, notarizes and packs ck-synapse from the same
# keychain and from the App Store key file at $RUNNER_TEMP/app-store-connect.p8.
#   import                            before signing; needs certificate and App Store key
#   sign <directory> <program>...     after import; needs no certificate secret
#   notarize <zip>...                 after packaging; needs the App Store key
#   cleanup                           removes keychain and key file, restores search list
# Each hardware test record names the checksum of the program it tested. Signing
# changes that checksum, so it happens in the candidate build, before the tests.
set -euo pipefail

die() { printf 'macos-sign-notarize.sh: %s\n' "$*" >&2; exit 1; }

verify() {
  local program=$1 name info
  name=$(basename "$program")
  codesign --verify --strict "$program"
  info=$(codesign -d --verbose=4 "$program" 2>&1)
  grep -qx "Identifier=$name" <<< "$info" || die "$name: wrong signing identifier"
  grep -q '^Authority=Developer ID Application:' <<< "$info" || die "$name: not signed with the Developer ID"
  grep -q '^Timestamp=' <<< "$info" || die "$name: no secure timestamp"
  grep -Eq '^CodeDirectory .*flags=0x[0-9a-f]+\(([^)]*,)?runtime(,[^)]*)?\)' <<< "$info" \
    || die "$name: hardened runtime is missing"
  [ -z "$(codesign -d --entitlements - --xml "$program" 2>/dev/null)" ] || die "$name: unexpected entitlements"
}

restore_search_list() {
  [ -n "${RUNNER_TEMP:-}" ] || return 0
  local saved="$RUNNER_TEMP/synapse-signing-state/search-list"
  [ -f "$saved" ] || return 0
  local others=() other
  while IFS= read -r other; do others+=("$other"); done < "$saved"
  # macOS Bash 3.2 treats "${others[@]}" as unset when the array is empty under `set -u`.
  if [ "${#others[@]}" -gt 0 ]; then
    security list-keychains -d user -s "${others[@]}"
  else
    security list-keychains -d user -s
  fi
}

remove_keychain_and_key() {
  [ -n "${RUNNER_TEMP:-}" ] || return 0
  security delete-keychain "$RUNNER_TEMP/synapse-signing.keychain-db" 2>/dev/null || true
  rm -f "$RUNNER_TEMP/app-store-connect.p8"
}

# macOS still ships Bash 3.2, whose EXIT trap can turn an abort into success.
# Only reaching the end sets `finished`.
finished=
action=${1:-}
scratch=$(mktemp -d)
cleanup() {
  rm -rf "$scratch"
  if [ -z "$finished" ]; then
    # A failed import must not leave a half-imported keychain, key or search list.
    if [ "$action" = import ]; then
      restore_search_list || true
      remove_keychain_and_key || true
      [ -n "${RUNNER_TEMP:-}" ] && rm -rf "$RUNNER_TEMP/synapse-signing-state"
    fi
    exit 1
  fi
}
trap cleanup EXIT
umask 077

case "$action" in
  import)
    : "${RUNNER_TEMP:?missing RUNNER_TEMP}"
    : "${DEVELOPER_ID_APPLICATION_CERTIFICATE_BASE64:?missing Developer ID certificate}"
    : "${DEVELOPER_ID_APPLICATION_CERTIFICATE_PASSWORD:?missing Developer ID certificate password}"
    : "${APP_STORE_CONNECT_API_KEY:?missing App Store Connect API key}"
    state="$RUNNER_TEMP/synapse-signing-state"
    keychain="$RUNNER_TEMP/synapse-signing.keychain-db"
    mkdir -p "$state"
    chmod 700 "$state"
    # Keep the caller's search list before adding ours so cleanup can put it back.
    security list-keychains -d user | sed 's/^ *"//; s/"$//' > "$state/search-list"
    printf '%s' "$DEVELOPER_ID_APPLICATION_CERTIFICATE_BASE64" | base64 -D > "$scratch/certificate.p12"
    password=$(openssl rand -hex 32)
    printf '%s' "$password" > "$state/keychain-password"
    security create-keychain -p "$password" "$keychain"
    # A new keychain locks itself after five minutes, but the app step signs
    # after Apple has notarized the workers. Without options it stays open.
    security set-keychain-settings "$keychain"
    security unlock-keychain -p "$password" "$keychain"
    security import "$scratch/certificate.p12" -k "$keychain" \
      -P "$DEVELOPER_ID_APPLICATION_CERTIFICATE_PASSWORD" -T /usr/bin/codesign >/dev/null
    rm -f "$scratch/certificate.p12"
    security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$password" "$keychain" >/dev/null
    # codesign and the app step build the certificate chain from the search list,
    # so our keychain has to be on it, beside those already there.
    others=()
    while IFS= read -r other; do others+=("$other"); done < "$state/search-list"
    if [ "${#others[@]}" -gt 0 ]; then
      security list-keychains -d user -s "$keychain" "${others[@]}"
    else
      security list-keychains -d user -s "$keychain"
    fi
    printf '%s' "$APP_STORE_CONNECT_API_KEY" > "$RUNNER_TEMP/app-store-connect.p8"
    ;;
  sign)
    directory=${2:?directory of the programs is required}
    shift 2
    [ "$#" -gt 0 ] || die "name at least one program"
    : "${RUNNER_TEMP:?missing RUNNER_TEMP}"
    state="$RUNNER_TEMP/synapse-signing-state"
    keychain="$RUNNER_TEMP/synapse-signing.keychain-db"
    [ -f "$state/keychain-password" ] || die "signing keychain was not imported"
    password=$(cat "$state/keychain-password")
    security unlock-keychain -p "$password" "$keychain"
    identity=$(security find-identity -v -p codesigning "$keychain" \
      | awk -F'"' '$2 ~ /^Developer ID Application:/ { print $2 }')
    [ -n "$identity" ] || die "the certificate holds no valid Developer ID Application identity"
    [ "$(wc -l <<< "$identity")" -eq 1 ] || die "the certificate holds more than one Developer ID identity"
    for name in "$@"; do
      codesign --force --options runtime --timestamp --keychain "$keychain" \
        --sign "$identity" --identifier "$name" "$directory/$name"
      verify "$directory/$name"
      printf '%s: signed\n' "$name"
    done
    ;;
  notarize)
    shift
    [ "$#" -gt 0 ] || die "name at least one ZIP"
    : "${APP_STORE_CONNECT_API_KEY:?missing App Store Connect API key}"
    : "${APP_STORE_CONNECT_API_KEY_ID:?missing App Store Connect API key ID}"
    : "${APP_STORE_CONNECT_API_ISSUER_ID:?missing App Store Connect API issuer ID}"
    printf '%s' "$APP_STORE_CONNECT_API_KEY" > "$scratch/notary-key.p8"
    credentials=(--key "$scratch/notary-key.p8" --key-id "$APP_STORE_CONNECT_API_KEY_ID"
      --issuer "$APP_STORE_CONNECT_API_ISSUER_ID")
    for zip in "$@"; do
      contents="$scratch/$(basename "$zip" .zip)"
      unzip -q "$zip" -d "$contents"
      found=
      for program in "$contents"/ck-*; do
        verify "$program"
        found=1
      done
      [ -n "$found" ] || die "$zip holds no program"
      xcrun notarytool submit "$zip" "${credentials[@]}" --output-format json --wait --timeout 30m > "$scratch/result.json" \
        || { cat "$scratch/result.json" >&2; die "$zip: the submission failed"; }
      status=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$scratch/result.json")
      if [ "$status" != Accepted ]; then
        id=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "$scratch/result.json")
        xcrun notarytool log "$id" "${credentials[@]}" >&2 || true
        die "$zip: Apple answered $status"
      fi
      # A bare program can't carry Apple's notarization ticket; macOS looks it up online.
      printf '%s: notarized\n' "$(basename "$zip")"
    done
    ;;
  cleanup)
    : "${RUNNER_TEMP:?missing RUNNER_TEMP}"
    restore_search_list
    remove_keychain_and_key
    rm -rf "$RUNNER_TEMP/synapse-signing-state"
    ;;
  *) die "usage: $0 import | sign <directory> <program>... | notarize <zip>... | cleanup" ;;
esac
finished=1
