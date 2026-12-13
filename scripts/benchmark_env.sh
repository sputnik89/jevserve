# Resolve the checkout from this file when sourced in Bash or Zsh.
_jev_repo="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd -P)"
if [[ -n "${JEV_HOME:-}" ]]; then
  # Preserve the layout of existing shared stores.
  _jev_model="$JEV_HOME/models/nanojev"
  export JEV_DATA_DIR="${JEV_DATA_DIR:-$JEV_HOME/data}"
  _jev_streams="$JEV_DATA_DIR/experiment-inputs"
  _jev_suffix=/paper-inputs
else
  _jev_model="$_jev_repo/asset/nanojev"
  export JEV_DATA_DIR="${JEV_DATA_DIR:-$_jev_repo/benchmarks/data}"
  _jev_streams="$JEV_DATA_DIR"
  _jev_suffix=
fi
export HF_HOME="${HF_HOME:-${JEV_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/jevserve}/cache/huggingface}"
export JEV_CHECKPOINT="${JEV_CHECKPOINT:-${JEVBENCH_CHECKPOINT:-$_jev_model}}"
export JEV_SHORT_INPUTS="${JEV_SHORT_INPUTS:-$_jev_streams/short}"
export JEV_LONG_INPUTS="${JEV_LONG_INPUTS:-$_jev_streams/long}"
export JEV_SYNTHETIC_INPUTS="${JEV_SYNTHETIC_INPUTS:-$JEV_DATA_DIR/synthetic$_jev_suffix}"
export INPUTS="${INPUTS:-$JEV_DATA_DIR/scheduling$_jev_suffix}"
unset _jev_repo _jev_model _jev_streams _jev_suffix
