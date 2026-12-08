/*
 * The engine from C: a load stopped midway (the GPU's memory back where it was), a model opened, a reply of 16 tokens told token by token, a second
 * reply stopped from its callback, tokens and text, the model closed (the GPU's memory back where it was before it). Exit 0 where all of it held.
 *
 *   cc -std=c99 -I include glyd-engine-c/examples/generate.c -L target/release -lglydengine -o generate
 *   LD_LIBRARY_PATH=target/release ./generate MODEL [LEVEL]
 */

#include "glyd_engine.h"

#include <stdio.h>
#include <string.h>

static int failed(const char *what) {
    fprintf(stderr, "generate: %s: %s\n", what, glyd_engine_last_error());
    return 1;
}

/* A load told as it goes; stopped once half of the weights are on the GPU where `user` asks for it. */
static int on_load(const glyd_engine_load_progress *p, void *user) {
    int stop_midway = *(const int *)user;
    fprintf(stderr, "  load: %s (%u of %u): %llu of %llu bytes\n", p->stage_name, p->stage, p->stages, (unsigned long long)p->bytes_done,
            (unsigned long long)p->bytes_total);
    if (stop_midway && p->stage == GLYD_ENGINE_STAGE_WEIGHTS && p->bytes_total > 0 && p->bytes_done * 2 >= p->bytes_total) {
        fprintf(stderr, "  load: stopped here\n");
        return 0;
    }
    return 1;
}

struct reply {
    unsigned tokens;
    unsigned stop_after; /* 0: never */
    unsigned prompt_events;
};

static int on_event(const glyd_engine_event *e, void *user) {
    struct reply *r = (struct reply *)user;
    if (e->kind == GLYD_ENGINE_EVENT_PROMPT) {
        r->prompt_events++;
        return 1;
    }
    r->tokens++;
    fwrite(e->text, 1, e->text_len, stdout);
    fflush(stdout);
    return r->stop_after == 0 || r->tokens < r->stop_after;
}

int main(int argc, char **argv) {
    glyd_engine_open_options o;
    glyd_engine_generate_options g;
    glyd_engine_generation out;
    glyd_engine_model *m = NULL;
    glyd_engine_message turn;
    struct reply r;
    int stop_midway = 1;
    uint64_t before, opened, replied;
    uint32_t ids[64];
    size_t n = 0, len = 0;
    char text[256];
    const char *sample = "The sea is wide.";

    if (argc < 2) {
        fprintf(stderr, "usage: generate MODEL [LEVEL]\n");
        return 2;
    }
    if (glyd_engine_abi_version() != GLYD_ENGINE_ABI_VERSION) {
        fprintf(stderr, "generate: the library's interface is %u, this program's %d\n", glyd_engine_abi_version(), GLYD_ENGINE_ABI_VERSION);
        return 1;
    }
    printf("glyd engine %s\n", glyd_engine_version());
    o = glyd_engine_open_options_default();
    o.level = argc > 2 ? argv[2] : NULL;

    /* A load stopped midway: cancelled, and the GPU's memory as it was. */
    before = glyd_engine_gpu_bytes();
    if (glyd_engine_open(argv[1], &o, on_load, &stop_midway, &m) != GLYD_ENGINE_CANCELLED || m != NULL) {
        return failed("a load stopped midway was not cancelled");
    }
    printf("load stopped midway: GPU memory %llu bytes before, %llu after\n", (unsigned long long)before, (unsigned long long)glyd_engine_gpu_bytes());
    if (glyd_engine_gpu_bytes() != before) {
        return failed("the stopped load left GPU memory held");
    }

    /* The model opened. */
    stop_midway = 0;
    if (glyd_engine_open(argv[1], &o, on_load, &stop_midway, &m) != GLYD_ENGINE_OK) {
        return failed("open");
    }
    opened = glyd_engine_gpu_bytes();
    printf("opened: %u tokens of context, %llu bytes of GPU memory\n", glyd_engine_context(m), (unsigned long long)opened);

    /* A reply of 16 tokens, told token by token. */
    g = glyd_engine_generate_options_default();
    g.max_tokens = 16;
    g.temperature = 0.0f;
    g.thinking = 0;
    turn.role = "user";
    turn.content = "Write one sentence about the sea.";
    memset(&r, 0, sizeof r);
    if (glyd_engine_chat(m, &turn, 1, &g, on_event, &r, &out) != GLYD_ENGINE_OK) {
        return failed("chat");
    }
    printf("\nreply: finish %u, %u prompt tokens, %u tokens told (%u prompt events)\n", out.finish, out.prompt_tokens, r.tokens, r.prompt_events);
    if (r.tokens != out.completion_tokens || (out.finish == GLYD_ENGINE_FINISH_LENGTH && r.tokens != 16)) {
        return failed("the reply's tokens are not the ones told");
    }

    /* A second reply, stopped from its callback at its fourth token: the GPU's memory as it was before it. */
    replied = glyd_engine_gpu_bytes();
    g.max_tokens = 64;
    memset(&r, 0, sizeof r);
    r.stop_after = 4;
    if (glyd_engine_generate(m, "Once upon a time", &g, on_event, &r, &out) != GLYD_ENGINE_OK) {
        return failed("generate");
    }
    printf("\nstopped reply: finish %u, %u tokens\n", out.finish, out.completion_tokens);
    if (out.finish != GLYD_ENGINE_FINISH_CANCELLED || out.completion_tokens != 4) {
        return failed("the reply was not stopped at its fourth token");
    }
    printf("GPU memory before the stopped reply %llu bytes, after %llu\n", (unsigned long long)replied, (unsigned long long)glyd_engine_gpu_bytes());
    if (glyd_engine_gpu_bytes() != replied) {
        return failed("the stopped reply left GPU memory held");
    }

    /* Tokens and text: the count asked first, then the ids, then the text back. */
    if (glyd_engine_tokenize(m, sample, strlen(sample), 0, NULL, 0, &n) != GLYD_ENGINE_TOO_SMALL || n == 0 || n > 64) {
        return failed("tokenize's count");
    }
    if (glyd_engine_tokenize(m, sample, strlen(sample), 0, ids, 64, &n) != GLYD_ENGINE_OK) {
        return failed("tokenize");
    }
    /* (a tokenizer may put a space before the text it gives back) */
    if (glyd_engine_detokenize(m, ids, n, 1, text, sizeof text, &len) != GLYD_ENGINE_OK || strstr(text, sample) == NULL) {
        return failed("detokenize");
    }
    printf("%zu tokens, back to \"%s\"\n", n, text);

    glyd_engine_close(m);
    printf("closed: GPU memory %llu bytes (%llu before the open)\n", (unsigned long long)glyd_engine_gpu_bytes(), (unsigned long long)before);
    if (glyd_engine_gpu_bytes() != before) {
        return failed("the closed model left GPU memory held");
    }
    printf("ok\n");
    return 0;
}
