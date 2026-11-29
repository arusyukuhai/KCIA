#!/bin/bash
# Hosted CI only. Credentials are never stored in repository or artifacts.
set -euo pipefail
: "${KCIA_MAC_CERT_P12_BASE64:?missing Developer ID certificate}"
: "${KCIA_MAC_CERT_PASSWORD:?missing certificate password}"
: "${KCIA_MAC_SIGN_IDENTITY:?missing Developer ID identity}"
: "${KCIA_NOTARY_KEY_BASE64:?missing App Store Connect API key}"
: "${KCIA_NOTARY_KEY_ID:?missing API key ID}"
: "${KCIA_NOTARY_ISSUER_ID:?missing API issuer ID}"
[[ "$KCIA_MAC_SIGN_IDENTITY" == 'Developer ID Application:'* ]]
secret_dir=$(mktemp -d "${RUNNER_TEMP:-/tmp}/kcia-sign.XXXXXX")
chmod 700 "$secret_dir"
export KCIA_MAC_KEYCHAIN="$secret_dir/signing.keychain-db"
export KCIA_NOTARY_PROFILE=KCIA-notary
keychain_password=$(openssl rand -hex 32)
old_keychains=()
while IFS= read -r line; do
  line="${line#*\"}"; line="${line%\"*}"; [[ -n "$line" ]] && old_keychains+=("$line")
done < <(security list-keychains -d user)
cleanup() {
  if ((${#old_keychains[@]})); then security list-keychains -d user -s "${old_keychains[@]}" || true; fi
  security delete-keychain "$KCIA_MAC_KEYCHAIN" >/dev/null 2>&1 || true
  rm -rf -- "$secret_dir"
}
trap cleanup EXIT
umask 077
printf '%s' "$KCIA_MAC_CERT_P12_BASE64" | base64 -D > "$secret_dir/developer.p12"
printf '%s' "$KCIA_NOTARY_KEY_BASE64" | base64 -D > "$secret_dir/notary.p8"
security create-keychain -p "$keychain_password" "$KCIA_MAC_KEYCHAIN"
security set-keychain-settings -lut 21600 "$KCIA_MAC_KEYCHAIN"
security unlock-keychain -p "$keychain_password" "$KCIA_MAC_KEYCHAIN"
security import "$secret_dir/developer.p12" -k "$KCIA_MAC_KEYCHAIN" -P "$KCIA_MAC_CERT_PASSWORD" -T /usr/bin/codesign -T /usr/bin/security
security list-keychains -d user -s "$KCIA_MAC_KEYCHAIN" "${old_keychains[@]}"
security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$keychain_password" "$KCIA_MAC_KEYCHAIN" >/dev/null
security find-identity -v -p codesigning "$KCIA_MAC_KEYCHAIN"
xcrun notarytool store-credentials "$KCIA_NOTARY_PROFILE" --keychain "$KCIA_MAC_KEYCHAIN" --key "$secret_dir/notary.p8" --key-id "$KCIA_NOTARY_KEY_ID" --issuer "$KCIA_NOTARY_ISSUER_ID"
rm -f "$secret_dir/developer.p12" "$secret_dir/notary.p8"
unset KCIA_MAC_CERT_P12_BASE64 KCIA_MAC_CERT_PASSWORD KCIA_NOTARY_KEY_BASE64 KCIA_NOTARY_KEY_ID KCIA_NOTARY_ISSUER_ID
python packaging/build_desktop.py --finish "$1" --out "$2" --signed
