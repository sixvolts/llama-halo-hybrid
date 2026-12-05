# gpu-rdna4 extra steps (sourced by suites/gpu.sh, card = ROCm0). RDNA4 (gfx1201, R9700) runs five fast paths by
# default on Qwen3.8 / hybrid graphs:
#   - QSA prefill attention WMMA GQA-12 kernel (fattn-wmma-gqa.cu)         GGML_CUDA_FA_GQA12_R4=0 turns it off
#   - unwritten sparse mask via prebuilt key lists (qsa_mask_skip)         GGML_CUDA_NO_QSA_MASK_LISTS=1
#   - attention output gate fused into QSA FA epilogue (fa_gate)           GGML_CUDA_NO_FA_GATE_FUSE=1
#   - GDN output norm+gate MMQ-only side copy (skipping F32 write)         GGML_CUDA_NO_MMQ_ONLY=1
#   - HC boundary fused inject projection                                  GGML_CUDA_NO_HC_INJECT_FUSE=1
# ops-card checks those paths against the CPU. This step re-runs the affected fused ops with all five off so the
# fallback paths stay correct on RDNA4 as well.
GEN_FALLBACK_OPS_QUICK=FA_GATE,QSA_MASK_ATTN,QWEN4EXP_HC_BOUNDARY,GATED_DELTA_NET
GEN_FALLBACK_OPS_FULL=$GEN_FALLBACK_OPS_QUICK,FLASH_ATTN_EXT

gen_steps() {
    if [ "${LEVEL:-full}" = quick ]; then
        step ops-card-fallback run_ops ROCm0 "$GEN_FALLBACK_OPS_QUICK" \
            GGML_CUDA_FA_GQA12_R4=0 GGML_CUDA_NO_QSA_MASK_LISTS=1 GGML_CUDA_NO_FA_GATE_FUSE=1 \
            GGML_CUDA_NO_MMQ_ONLY=1 GGML_CUDA_NO_HC_INJECT_FUSE=1
    else
        step ops-card-fallback run_ops ROCm0 "$GEN_FALLBACK_OPS_FULL" TBO_Q38_EVAL=1 \
            GGML_CUDA_FA_GQA12_R4=0 GGML_CUDA_NO_QSA_MASK_LISTS=1 GGML_CUDA_NO_FA_GATE_FUSE=1 \
            GGML_CUDA_NO_MMQ_ONLY=1 GGML_CUDA_NO_HC_INJECT_FUSE=1
    fi
}
