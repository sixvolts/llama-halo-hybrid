#!/bin/bash
# Halo regression suites. Runs on demand; every GPU step takes production down and restores it on exit.
#
#   tests/halo/run.sh base  [quick|smoke|full]            infra + APU (builds first unless --no-build)
#   tests/halo/run.sh gpu   <rdna2|rdna3|rdna4> [quick|full]  one card generation + the APU (uses the base build)
#   tests/halo/run.sh all   <rdna2|rdna3|rdna4> [quick|full]  base + gpu under one prod stop/restore and shared models
#   tests/halo/run.sh last  [n]                           the last n ledger lines
#
# options: --build <dir>   HIP build to build/use (default <repo>/build-halo)
#          --no-build      use the existing build as is
#          --all-targets   build all 5 cookbook GPU targets (overrides HALO_GPU_TARGETS)
#          --bless         gpu/all: record this machine's pre-flight references (GEMV probe, peer copies)
# Results: $HALO_RESULTS (default ~/.local/state/halo-test)/<date>-<commit>-<host>-<suite>/ (summary.md, verdict.json,
# per-step logs), one line per run in $HALO_RESULTS/ledger.jsonl. Exit 0 only on PASS.
set -u
. "$(dirname "$0")/lib/common.sh"

BUILD=$REPO/build-halo; NO_BUILD=0; BLESS=0; args=()
while [ $# -gt 0 ]; do
    case "$1" in
        --build) BUILD=$(realpath "$2"); shift 2;;
        --no-build) NO_BUILD=1; shift;;
        --all-targets) HALO_GPU_TARGETS="gfx1151;gfx1201;gfx1100;gfx1101;gfx1030"; shift;;
        --bless) BLESS=1; shift;;
        -h|--help) sed -n '2,15p' "$0"; exit 0;;
        *) args+=("$1"); shift;;
    esac
done
set -- "${args[@]}"

case "${1:-}" in
    base)
        . "$HALO_DIR/suites/base.sh"
        halo_init base "${2:-smoke}"
        suite_base;;
    gpu)
        GEN=${2:?gpu needs a generation: rdna2, rdna3 or rdna4}
        . "$HALO_DIR/suites/base.sh"   # shared helpers (gen_models, archs_dev)
        . "$HALO_DIR/suites/gpu.sh"
        CPU_BUILD=${CPU_BUILD:-$REPO/build-halo-cpu}
        halo_init "gpu-$GEN" "${3:-full}"
        suite_gpu;;
    all)
        GEN=${2:?all needs a generation: rdna2, rdna3 or rdna4}
        . "$HALO_DIR/suites/base.sh"
        . "$HALO_DIR/suites/gpu.sh"
        CPU_BUILD=${CPU_BUILD:-$REPO/build-halo-cpu}
        halo_init "all-$GEN" "${3:-full}"
        suite_base_steps && suite_gpu_steps 1
        halo_finish;;
    last)
        python3 "$HALO_DIR/lib/ledger.py" last "$HALO_RESULTS/ledger.jsonl" "${2:-10}";;
    *)
        sed -n '2,15p' "$0"; exit 2;;
esac
