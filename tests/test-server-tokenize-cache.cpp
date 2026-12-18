#include "llama.h"
#include "common.h"
#include "server-common.h"

#include <cstdio>
#include <string>
#include <vector>

static int fail(const char * what) {
    fprintf(stderr, "test-server-tokenize-cache: FAIL: %s\n", what);
    return 1;
}

static std::string pieces(const llama_vocab * vocab, const llama_tokens & tokens) {
    std::string out;
    for (llama_token token : tokens) {
        out += common_token_to_piece(vocab, token, true);
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s MODEL.gguf\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;

    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (model == nullptr) {
        llama_backend_free();
        return fail("failed to load vocab");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    const std::string text = "A.\n\nB";

    // The model can sample 'A', '.' and '\n\n' as separate tokens; tokenizing the same
    // text in context picks 'A', '.', '\n', '\n', 'B' (ids from ggml-vocab-gpt-2.gguf).
    const llama_tokens cached = { 32, 13, 628 };
    if (pieces(vocab, cached) != "A.\n\n") {
        llama_model_free(model);
        llama_backend_free();
        return fail("unexpected cached pieces");
    }

    const llama_tokens normal = common_tokenize(vocab, text, true, true);
    const llama_tokens expected_normal = { 32, 13, 198, 198, 33 };
    if (normal != expected_normal) {
        llama_model_free(model);
        llama_backend_free();
        return fail("unexpected normal tokenization");
    }

    const server_tokens with_cache = tokenize_with_cache(vocab, text, { cached }, true, true);
    const llama_tokens expected_cached = { 32, 13, 628, 33 };
    if (with_cache.get_tokens() != expected_cached) {
        llama_model_free(model);
        llama_backend_free();
        return fail("cached prefix was not reused");
    }

    const server_tokens without_cache = tokenize_with_cache(vocab, text, {}, true, true);
    if (without_cache.get_tokens() != normal) {
        llama_model_free(model);
        llama_backend_free();
        return fail("empty cache did not fall back to normal tokenization");
    }

    const llama_tokens other_text = common_tokenize(vocab, "Other.\n\n", true, true);
    const server_tokens other = tokenize_with_cache(vocab, text, { other_text }, true, true);
    if (other.get_tokens() != normal) {
        llama_model_free(model);
        llama_backend_free();
        return fail("unrelated cache did not fall back to normal tokenization");
    }

    llama_model_free(model);
    llama_backend_free();

    printf("test-server-tokenize-cache: OK\n");
    return 0;
}
