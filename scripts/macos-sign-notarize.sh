#!/usr/bin/env bash
# Sign the macOS release programs with the Developer ID, and have Apple
# notarize the ZIPs that carry them.
#   sign <directory> <program>...   before packaging; needs the certificate
#   notarize <zip>...               after packaging; needs the App Store key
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

# macOS still ships Bash 3.2, whose EXIT trap can turn an abort into success.
# Only reaching the end sets `finished`.
finished=
scratch=$(mktemp -d)
keychain="$scratch/signing.keychain-db"
cleanup() {
  security delete-keychain "$keychain" 2>/dev/null || true
  rm -rf "$scratch"
  [ -n "$finished" ] || exit 1
}
trap cleanup EXIT
umask 077

case "${1:-}" in
  sign)
    directory=${2:?directory of the programs is required}
    shift 2
    [ "$#" -gt 0 ] || die "name at least one program"
    : "${DEVELOPER_ID_APPLICATION_CERTIFICATE_BASE64:?missing Developer ID certificate}"
    : "${DEVELOPER_ID_APPLICATION_CERTIFICATE_PASSWORD:?missing Developer ID certificate password}"
    printf '%s' "$DEVELOPER_ID_APPLICATION_CERTIFICATE_BASE64" | base64 -D > "$scratch/certificate.p12"
    password=$(openssl rand -hex 32)
    security create-keychain -p "$password" "$keychain"
    security unlock-keychain -p "$password" "$keychain"
    security import "$scratch/certificate.p12" -k "$keychain" \
      -P "$DEVELOPER_ID_APPLICATION_CERTIFICATE_PASSWORD" -T /usr/bin/codesign >/dev/null
    security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$password" "$keychain" >/dev/null
    # codesign builds the certificate chain from the search list, so the
    # keychain has to be on it, beside those already there.
    security list-keychains -d user | sed 's/^ *"//; s/"$//' > "$scratch/search-list"
    others=()
    while IFS= read -r other; do others+=("$other"); done < "$scratch/search-list"
    security list-keychains -d user -s "$keychain" ${others[@]+"${others[@]}"}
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
  *) die "usage: $0 sign <directory> <program>... | notarize <zip>..." ;;
esac
finished=1
