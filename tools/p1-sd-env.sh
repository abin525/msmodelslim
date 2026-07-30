# P1-SD verification environment for msmodelslim on Ascend.
# Usage (after conda activate ms_py310):
#   source /usr/local/Ascend/cann-8.5.0/set_env.sh
#   source /home/hongchuan/msmodelslim/tools/quant-env.sh
#   source /home/hongchuan/msmodelslim/tools/p1-sd-env.sh
#
# Requires:
#   - Qwen-Image-Edit infer tree with qwenimage_edit/ (modelers MindIE/Qwen-Image-Edit-2509)
#   - MindIE-SD editable install + built plugin:
#       cd MindIE-SD/build && ASCEND_INSTALL_PATH=/usr/local/Ascend/cann-8.5.0 bash ./build_plugin.sh
#       chmod 755 ../mindiesd/plugin/libPTAExtensionOPS.so
#   - pip: diffusers accelerate yunchang strenum (keep host torch/torch_npu; do NOT pip -r MindIE-SD/requirements.txt)

# Prefer conda libs over system libstdc++ when mixed with CANN.
export LD_LIBRARY_PATH="/home/hongchuan/miniconda3/envs/ms_py310/lib:${LD_LIBRARY_PATH:-}"

# Official MindIE Qwen-Image-Edit inference modules (qwenimage_edit).
_QIE_INFER="${P1_SD_QIE_INFER:-/home/hongchuan/deps/Qwen-Image-Edit-2509-infer}"
if [ ! -d "${_QIE_INFER}/qwenimage_edit" ]; then
  printf '%s\n' "p1-sd-env.sh: missing qwenimage_edit under ${_QIE_INFER}" >&2
  return 1 2>/dev/null || exit 1
fi

# Repo root must precede CANN python/site-packages: cann ships a namespace
# package named msmodelslim (tools/msmodelslim) without OLD_PACKAGE_NAME, which
# breaks `msmodelslim` console-script imports when set_env.sh is sourced.
_MS_ROOT="${P1_SD_MSMODELSLIM_ROOT:-/home/hongchuan/msmodelslim}"
if [ ! -d "${_MS_ROOT}/msmodelslim" ]; then
  printf '%s\n' "p1-sd-env.sh: missing msmodelslim package under ${_MS_ROOT}" >&2
  return 1 2>/dev/null || exit 1
fi

export PYTHONPATH="${_QIE_INFER}:${_MS_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

# Default model weights on this host.
export P1_SD_MODEL_PATH="${P1_SD_MODEL_PATH:-/data/models/Qwen-Image-Edit-2509}"

# Plugin permission check (MindIE-SD refuses >0755).
_PLUGIN_SO="${P1_SD_MINDIESD_PLUGIN:-/home/hongchuan/deps/MindIE-SD/mindiesd/plugin/libPTAExtensionOPS.so}"
if [ -f "${_PLUGIN_SO}" ]; then
  chmod 755 "${_PLUGIN_SO}" 2>/dev/null || true
fi

unset _QIE_INFER _MS_ROOT _PLUGIN_SO
