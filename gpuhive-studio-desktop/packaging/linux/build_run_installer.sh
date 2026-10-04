#!/usr/bin/env bash
# ==============================================================================
# GPUHive Studio - Linux Self-Extracting Installer Generator (.run)
# Generates: GPUHiveStudio-Setup-Linux-x86_64.run
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DIST_DIR="${PKG_ROOT}/dist/GPUHiveStudio"
OUTPUT_DIR="${PKG_ROOT}/dist-installer"
mkdir -p "${OUTPUT_DIR}"

TARGET_INSTALLER="${OUTPUT_DIR}/GPUHiveStudio-Setup-Linux-x86_64.run"

if [ ! -d "${DIST_DIR}" ]; then
    echo "[ERROR] Dist directory not found at: ${DIST_DIR}"
    echo "Please build the standalone distribution first (e.g. python3 package_dist.py)"
    exit 1
fi

TEMP_DIR="$(mktemp -d)"
PAYLOAD_TAR="${TEMP_DIR}/payload.tar.gz"

echo "[*] Compressing GPUHive Studio standalone distribution..."
tar -czf "${PAYLOAD_TAR}" -C "${PKG_ROOT}/dist" GPUHiveStudio

echo "[*] Generating self-extracting .run installer..."

cat << 'EOF' > "${TARGET_INSTALLER}"
#!/usr/bin/env bash
# ==============================================================================
# GPUHive Studio - Self-Extracting Linux Installer
# ==============================================================================
set -e

APP_NAME="GPUHive Studio"
DEFAULT_INSTALL_DIR="${HOME}/.local/share/gpuhive"

echo "=================================================================="
echo "          GPUHive Studio Linux Application Installer              "
echo "=================================================================="

SILENT=false
LAUNCH_AFTER=true

for arg in "$@"; do
    case "$arg" in
        --silent|-s) SILENT=true ;;
        --no-launch) LAUNCH_AFTER=false ;;
        --dir=*) DEFAULT_INSTALL_DIR="${arg#*=}" ;;
    esac
done

if [ "${SILENT}" = false ]; then
    echo "This wizard will install ${APP_NAME} on your system."
    echo "Target Destination : ${DEFAULT_INSTALL_DIR}"
    echo "------------------------------------------------------------------"
    read -p "Proceed with installation? [Y/n]: " -r response
    case "$response" in
        [nN][oO]|[nN])
            echo "Installation cancelled."
            exit 0
            ;;
    esac
fi

echo "[*] Preparing target directory: ${DEFAULT_INSTALL_DIR}..."
mkdir -p "${DEFAULT_INSTALL_DIR}"

# Find payload offset
PAYLOAD_LINE=$(awk '/^__PAYLOAD_ARCHIVE_BELOW__/ {print NR + 1; exit 0; }' "$0")

echo "[*] Extracting application payload..."
tail -n +"${PAYLOAD_LINE}" "$0" | tar -xz -C "${DEFAULT_INSTALL_DIR}" --strip-components=1

EXECUTABLE="${DEFAULT_INSTALL_DIR}/GPUHiveStudio"
chmod +x "${EXECUTABLE}"

# Setup Desktop entry and icon
echo "[*] Creating application launcher shortcuts..."
ICON_DIR="${HOME}/.local/share/icons/hicolor/128x128/apps"
mkdir -p "${ICON_DIR}"
if [ -f "${DEFAULT_INSTALL_DIR}/static/img/gpuhive-icon.png" ]; then
    cp "${DEFAULT_INSTALL_DIR}/static/img/gpuhive-icon.png" "${ICON_DIR}/gpuhive-studio.png"
fi

APPS_DIR="${HOME}/.local/share/applications"
mkdir -p "${APPS_DIR}"

DESKTOP_ENTRY="${APPS_DIR}/gpuhive-studio.desktop"
cat << DESK_EOF > "${DESKTOP_ENTRY}"
[Desktop Entry]
Version=1.0
Type=Application
Name=GPUHive Studio
GenericName=Autonomous Multi-GPU Scheduler
Comment=Intelligent Reinforcement Learning Based Runtime Abstraction Layer for Transparent Multi-GPU CUDA Execution
Exec="${EXECUTABLE}" --silent
Icon=gpuhive-studio
Terminal=false
Categories=Development;Science;System;
StartupNotify=true
StartupWMClass=GPUHiveStudio
DESK_EOF
chmod +x "${DESKTOP_ENTRY}"

# Also copy to Desktop folder if present
if [ -d "${HOME}/Desktop" ]; then
    cp "${DESKTOP_ENTRY}" "${HOME}/Desktop/gpuhive-studio.desktop"
    chmod +x "${HOME}/Desktop/gpuhive-studio.desktop"
fi

echo "=================================================================="
echo "[OK] Installation Completed Successfully!"
echo "     Executable : ${EXECUTABLE}"
echo "     Shortcut   : ${DESKTOP_ENTRY}"
echo "=================================================================="

if [ "${LAUNCH_AFTER}" = true ]; then
    echo "[*] Launching ${APP_NAME}..."
    nohup "${EXECUTABLE}" --silent >/dev/null 2>&1 &
fi

exit 0

__PAYLOAD_ARCHIVE_BELOW__
EOF

cat "${PAYLOAD_TAR}" >> "${TARGET_INSTALLER}"
chmod +x "${TARGET_INSTALLER}"
rm -rf "${TEMP_DIR}"

echo "[OK] Successfully created self-extracting installer:"
echo "     ${TARGET_INSTALLER} ($(du -h "${TARGET_INSTALLER}" | cut -f1))"
