#include "llama.h"
#include "common.h"
#include "server-common.h"

#include <cstdio>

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
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    // llama-spm tokenizes "<s>hello" as two BOS tokens, but a prompt cache generated
    // from "hello" has only one. The rendered text contains the BOS piece literally.
    const llama_token bos = llama_vocab_bos(vocab);
    const llama_tokens cached = { bos, 22172 };
    const std::string text = "<s>hello";
    const llama_tokens normal = common_tokenize(vocab, text, true, true);

    const server_tokens with_cache = tokenize_with_cache(vocab, text, { cached }, true, true);
    const bool ok = llama_vocab_get_add_bos(vocab)
                 && common_token_to_piece(vocab, bos, true) == "<s>"
                 && normal == llama_tokens({ bos, bos, 22172 })
                 && with_cache.get_tokens() == cached
                 && common_detokenize(vocab, with_cache.get_tokens(), true) == "<s> hello";

    llama_model_free(model);
    llama_backend_free();

    if (!ok) {
        fprintf(stderr, "test-server-tokenize-cache-bos: FAIL\n");
        return 1;
    }
    printf("test-server-tokenize-cache-bos: OK\n");
    return 0;
}
