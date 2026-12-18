#include "ggml-alloc.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-impl.h"
#include "ggml.h"

#include <algorithm>
#include <exception>
#include <memory>
#include <vector>

//
// dummy backend with configurable max_buffer_size, tracks allocations

uint8_t * const alloc_base = (uint8_t *) 16;

struct dummy_backend_context {
    size_t max_buffer_size = 64;
    size_t alignment       = 8;

    ggml_backend_buffer_i              buffer_interface;
    ggml_backend_device                device;
    ggml_backend                       backend;
    std::vector<ggml_backend_buffer_t> buffers;

    size_t peak = 0; // largest allocated_total() after an allocation
    size_t allocated_total() const {
        size_t n = 0;
        for (ggml_backend_buffer_t buf : buffers) {
            n += ggml_backend_buffer_get_size(buf);
        }
        return n;
    }
};

// ggml_backend_buffer_type interface

static const char * dummy_backend_buffer_type_get_name(ggml_backend_buffer_type_t) {
    return "dummy_buffer_type";
}

static ggml_backend_buffer_t dummy_backend_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    dummy_backend_context * ctx    = (dummy_backend_context *) buft->context;
    ggml_backend_buffer_t & buffer = ctx->buffers.emplace_back();
    buffer                         = ggml_backend_buffer_init(buft, ctx->buffer_interface, ctx, size);
    ctx->peak                      = std::max(ctx->peak, ctx->allocated_total());
    return buffer;
}

static size_t dummy_backend_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    dummy_backend_context * ctx = (dummy_backend_context *) buft->context;
    return ctx->alignment;
}

static size_t dummy_backend_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    dummy_backend_context * ctx = (dummy_backend_context *) buft->context;
    return ctx->max_buffer_size;
}

static bool dummy_backend_buffer_type_is_host(ggml_backend_buffer_type_t) {
    return true;
}

// ggml_backend_buffer interface

static void dummy_backend_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    dummy_backend_context * ctx = (dummy_backend_context *) buffer->context;

    auto i = std::find(ctx->buffers.begin(), ctx->buffers.end(), buffer);
    GGML_ASSERT(i != ctx->buffers.end());
    ctx->buffers.erase(i);
}

static void * dummy_backend_buffer_get_base(ggml_backend_buffer_t) {
    return alloc_base;
}

static ggml_status dummy_backend_buffer_init_tensor(ggml_backend_buffer_t, ggml_tensor *) {
    return GGML_STATUS_SUCCESS;
}

static void dummy_backend_buffer_memset_tensor(ggml_backend_buffer_t, ggml_tensor *, uint8_t, size_t, size_t) {}

static void dummy_backend_buffer_set_tensor(ggml_backend_buffer_t, ggml_tensor *, const void *, size_t, size_t) {}

static void dummy_backend_buffer_get_tensor(ggml_backend_buffer_t, const ggml_tensor *, void *, size_t, size_t) {}

static void dummy_backend_buffer_clear(ggml_backend_buffer_t, uint8_t) {}

// ggml_backend_device interface

static enum ggml_backend_dev_type dummy_backend_device_get_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_CPU;
}

static bool dummy_backend_device_supports_op(ggml_backend_dev_t, const ggml_tensor *) {
    return true;
}

static bool dummy_backend_device_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    return device->context == buft->context;
}

// ggml_backend interface

static const char * dummy_backend_get_name(ggml_backend_t) {
    return "dummy_backend";
}

// dummy_backend

struct dummy_backend {
    std::unique_ptr<dummy_backend_context> context;
    ggml_backend_buffer_type               buffer_type;
};

static dummy_backend dummy_backend_init(size_t max_buffer_size, size_t alignment = 8) {
    dummy_backend b{};
    b.context                  = std::make_unique<dummy_backend_context>();
    b.context->alignment       = alignment;
    b.context->max_buffer_size = max_buffer_size;

    b.context->buffer_interface.free_buffer   = dummy_backend_buffer_free_buffer;
    b.context->buffer_interface.get_base      = dummy_backend_buffer_get_base;
    b.context->buffer_interface.init_tensor   = dummy_backend_buffer_init_tensor;
    b.context->buffer_interface.memset_tensor = dummy_backend_buffer_memset_tensor;
    b.context->buffer_interface.set_tensor    = dummy_backend_buffer_set_tensor;
    b.context->buffer_interface.get_tensor    = dummy_backend_buffer_get_tensor;
    b.context->buffer_interface.clear         = dummy_backend_buffer_clear;

    b.context->device.context             = b.context.get();
    b.context->device.iface.get_type      = dummy_backend_device_get_type;
    b.context->device.iface.supports_op   = dummy_backend_device_supports_op;
    b.context->device.iface.supports_buft = dummy_backend_device_supports_buft;

    b.context->backend.context        = b.context.get();
    b.context->backend.device         = &b.context->device;
    b.context->backend.iface.get_name = dummy_backend_get_name;

    b.buffer_type.device              = &b.context->device;
    b.buffer_type.context             = b.context.get();
    b.buffer_type.iface.get_name      = dummy_backend_buffer_type_get_name;
    b.buffer_type.iface.alloc_buffer  = dummy_backend_buffer_type_alloc_buffer;
    b.buffer_type.iface.get_alignment = dummy_backend_buffer_type_get_alignment;
    b.buffer_type.iface.get_max_size  = dummy_backend_buffer_type_get_max_size;
    b.buffer_type.iface.is_host       = dummy_backend_buffer_type_is_host;
    return b;
}

//
// test utilities

struct test_context_with_graph {
    ggml_context *   ctx;
    ggml_cgraph *    graph;
    ggml_context_ptr ctx_ptr;
};

static test_context_with_graph make_context() {
    ggml_init_params params{};
    params.mem_size = 48 * ggml_tensor_overhead() + ggml_graph_overhead();
    params.no_alloc = true;

    ggml_context *   ctx     = ggml_init(params);
    ggml_context_ptr ctx_ptr = ggml_context_ptr(ctx);
    ggml_cgraph *    graph   = ggml_new_graph(ctx);
    return { ctx, graph, std::move(ctx_ptr) };
}

static ggml_tensor * make_input_1d(ggml_context * ctx, int64_t n_elements) {
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_elements);
    ggml_set_input(t);
    return t;
}

static ggml_tensor * make_input_with_size(ggml_context * ctx, size_t size_bytes) {
    GGML_ASSERT(size_bytes % 4 == 0);
    return make_input_1d(ctx, size_bytes / 4);
}

static void assign_names(ggml_context * ctx, const char * prefix = "x") {
    int i = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        ggml_format_name(t, "%s%d", prefix, i++);
    }
}

static int get_leaf_id(ggml_cgraph * graph, const char * tensor_name) {
    for (int i = 0; i < graph->n_leafs; ++i) {
        if (strncmp(graph->leafs[i]->name, tensor_name, GGML_MAX_NAME) == 0) {
            return i;
        }
    }
    fprintf(stderr, "leaf not found: %s\n", tensor_name);
    return -1;
}

static int get_node_id(ggml_cgraph * graph, const char * tensor_name) {
    for (int i = 0; i < graph->n_nodes; ++i) {
        if (strncmp(graph->nodes[i]->name, tensor_name, GGML_MAX_NAME) == 0) {
            return i;
        }
    }
    fprintf(stderr, "node not found: %s", tensor_name);
    return -1;
}

static ggml_gallocr_ptr allocate_graph(ggml_cgraph * graph, ggml_tensor * out, ggml_backend_buffer_type_t buft) {
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);

    ggml_gallocr_ptr galloc = ggml_gallocr_ptr(ggml_gallocr_new(buft));
    bool             result = ggml_gallocr_alloc_graph(galloc.get(), graph);
    GGML_ASSERT(result);
    return galloc;
}

//
// correctness checks for result allocations

static void check_all_allocated(ggml_cgraph * graph) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * t = ggml_graph_node(graph, i);
        GGML_ASSERT(t->buffer != nullptr);
        GGML_ASSERT(t->data != nullptr);
    }
}

static void check_max_size(ggml_context * ctx) {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        auto   buft     = ggml_backend_buffer_get_type(t->buffer);
        size_t max_size = ggml_backend_buft_get_max_size(buft);
        size_t offset   = (char *) t->data - (char *) ggml_backend_buffer_get_base(t->buffer);
        GGML_ASSERT(t->data >= ggml_backend_buffer_get_base(t->buffer));
        GGML_ASSERT((size_t) offset + ggml_nbytes(t) <= max_size);
    }
}

static bool can_reuse_memory(ggml_cgraph * graph, int current_i, ggml_tensor * current, ggml_tensor * other) {
    if (other->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    // Check if `other` is still "alive", ie. an input to any node after the `current` op
    for (int i = current_i; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * t = ggml_graph_node(graph, i);
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (t == current && ggml_op_can_inplace(t->op)) {
                continue;
            }
            if (t->src[s] == other) {
                return false;
            }
            if (t->src[s] && t->src[s]->view_src == other) {
                return false;
            }
        }
    }
    return true;
}

static bool memory_overlap(ggml_tensor * a, ggml_tensor * b) {
    if (a->buffer != b->buffer) {
        return false;
    }
    int64_t a0 = (int64_t) a->data;
    int64_t a1 = a0 + ggml_nbytes(a);
    int64_t b0 = (int64_t) b->data;
    int64_t b1 = b0 + ggml_nbytes(b);
    return a1 > b0 && b1 > a0;
}

static ggml_tensor * get_view_source(ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

static void check_no_overlap(ggml_cgraph * graph) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        for (int j = 0; j < i; ++j) {
            ggml_tensor * t = ggml_graph_node(graph, i);
            ggml_tensor * o = ggml_graph_node(graph, j);
            GGML_ASSERT(t != o);

            if (get_view_source(t) == get_view_source(o)) {
                continue;
            }
            if (memory_overlap(t, o)) {
                GGML_ASSERT(can_reuse_memory(graph, i, t, o));
            }
        }
    }
}

//
// test cases

// Scenario where the first backend buffer is completely exhausted and there are further
// tensors which require a second buffer
static void test_max_size_too_many_tensors() {
    dummy_backend backend      = dummy_backend_init(16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[7];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    x[2] = make_input_with_size(ctx, 8);
    x[3] = ggml_mul(ctx, x[0], x[1]);
    x[4] = ggml_add(ctx, x[1], x[2]);
    x[5] = ggml_add(ctx, x[3], x[0]);
    x[6] = ggml_add(ctx, x[4], x[5]);
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[6], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 16 + 16);
}

// Scenario where there is some space left in the first buffer, but not enough to accommodate
// a larger tensor, so a second buffer is required
static void test_max_size_tensor_too_large() {
    dummy_backend backend      = dummy_backend_init(32);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[3];
    x[0] = make_input_with_size(ctx, 16);    // chunk 0, [0 , 16)
    x[1] = make_input_with_size(ctx, 8);     // chunk 0, [16, 24)
    x[2] = ggml_concat(ctx, x[0], x[1], 0);  // chunk 1, [0 , 24)
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[2], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 32 + 24);
}

// Scenario where a single tensor exceeds the max buffer size - in this case the allocator
// should try to create a bigger buffer anyway, and wait for the backend to throw an error.
// Backends may report an artificially lower max size in some cases for compatibility reasons.
static void test_tensor_larger_than_max_size() {
    dummy_backend backend      = dummy_backend_init(16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 24);
    x[1] = ggml_scale(ctx, x[0], 2.0f);
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[1], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    GGML_ASSERT(backend.context->allocated_total() == 24);
}

// This test assumes a max of 16 buffer chunks, and tries to allocate tensors that would
// require more. Expectation is that the last buffer should grow to fit everything,
// leaving it to the backend to error out if it can't allocate that much.
static void test_not_enough_chunks() {
    const int max_chunks = 16;
    const int max_size   = 8;

    dummy_backend backend      = dummy_backend_init(max_size);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[max_chunks + 1];
    for (int i = 0; i < max_chunks + 1; ++i) {
        x[i] = make_input_with_size(ctx, max_size);
    }
    ggml_tensor * acc = x[0];
    for (int i = 0; i < max_chunks; ++i) {
        acc = ggml_add(ctx, acc, x[i + 1]);
    }
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, acc, &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    GGML_ASSERT(backend.context->allocated_total() > max_chunks * max_size);
}

// Fill up leftover unallocated space of a chunk after allocating a large tensor that
// requires a new chunk.
static void test_fill_leftover_space() {
    dummy_backend backend      = dummy_backend_init(16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[4];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = ggml_pad(ctx, x[0], 2, 0, 0, 0);
    x[3] = ggml_mean(ctx, x[1]);
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[3], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 12 + 16);
}

// Check that views don't require any extra memory
static void test_view_inplace() {
    dummy_backend backend      = dummy_backend_init(32);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[6];
    x[0] = make_input_1d(ctx, 4);                // chunk 0, [0, 16)
    x[1] = ggml_reshape_2d(ctx, x[0], 2, 2);     // view of x0
    x[2] = ggml_permute(ctx, x[1], 1, 0, 2, 3);  // view of x0
    x[3] = ggml_view_1d(ctx, x[2], 2, 4);        // view of x0
    x[4] = make_input_1d(ctx, 2);                // chunk 0, [16, 24)
    x[5] = ggml_add(ctx, x[3], x[4]);            // reuse (inplace add)
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[5], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 24);
}

static void test_reuse_and_free() {
    dummy_backend backend      = dummy_backend_init(40);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[9];
    x[0] = make_input_with_size(ctx, 24);
    x[1] = make_input_with_size(ctx, 8);
    x[2] = make_input_with_size(ctx, 8);
    x[3] = ggml_add(ctx, x[1], x[2]);        // reuse, free x2
    x[4] = ggml_pad(ctx, x[0], 2, 0, 0, 0);  // alloc new buffer, free x0
    x[5] = ggml_scale(ctx, x[4], 2.0f);      // alloc from free block
    x[6] = ggml_add(ctx, x[4], x[5]);        // reuse, free x5
    x[7] = ggml_view_1d(ctx, x[6], 2, 8);    // view
    x[8] = ggml_add(ctx, x[3], x[7]);        // reuse
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[8], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 40 + 32 + 32);
}

static void test_merge_free_block(size_t max_buffer_size) {
    dummy_backend backend      = dummy_backend_init(max_buffer_size);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[9];
    x[0] = make_input_with_size(ctx, 16);
    x[1] = make_input_with_size(ctx, 16);
    x[2] = make_input_with_size(ctx, 16);
    x[3] = ggml_mean(ctx, x[0]);
    x[4] = ggml_mean(ctx, x[1]);
    x[5] = ggml_pad(ctx, x[2], 2, 0, 0, 0);
    x[6] = ggml_add(ctx, x[3], x[4]);
    x[7] = ggml_pad(ctx, x[6], 5, 0, 0, 0);
    x[8] = ggml_add(ctx, x[5], x[7]);
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[8], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 32 + 32 + 24);
}

// Check that previously allocated but freed memory is preferred over allocating
// additional memory, even if the remaining space in a chunk would match tensor size better
static void test_prefer_already_allocated_memory() {
    dummy_backend backend      = dummy_backend_init(32, /*align*/ 4);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[3];
    x[0] = make_input_with_size(ctx, 24);  // [24b][8b unused]
    x[1] = ggml_mean(ctx, x[0]);           // [24b free][4b][4b unused]
    x[2] = ggml_mean(ctx, x[1]);           // should be allocated in the 24b block
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[2], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    GGML_ASSERT(backend.context->allocated_total() <= 28);
}

// test for allocating on multiple devices with some tensors in the graph
// allocated externally (not by gallocr).
static void test_multiple_buffer_types() {
    dummy_backend backend_a = dummy_backend_init(32);
    dummy_backend backend_b = dummy_backend_init(SIZE_MAX);

    auto [ctx_a, _a, ctx_a_ptr] = make_context();
    auto [ctx_b, _b, ctx_b_ptr] = make_context();
    auto [ctx, graph, ctx_ptr]  = make_context();

    ggml_tensor * a[2];
    a[0] = make_input_with_size(ctx_a, 16);
    a[1] = make_input_with_size(ctx_a, 16);
    assign_names(ctx_a, "a");

    ggml_tensor * b[2];
    b[0] = make_input_with_size(ctx_b, 24);
    b[1] = make_input_with_size(ctx_b, 4);
    assign_names(ctx_b, "b");

    ggml_tensor * x[9];
    x[0] = make_input_with_size(ctx, 16);
    x[1] = ggml_mul(ctx, x[0], a[0]);
    x[2] = ggml_pad(ctx, x[1], 2, 0, 0, 0);
    x[3] = ggml_mul(ctx, x[2], b[0]);
    x[4] = ggml_mean(ctx, x[3]);
    x[5] = ggml_add(ctx, x[4], b[1]);
    x[6] = ggml_pad(ctx, x[5], 3, 0, 0, 0);
    x[7] = ggml_add(ctx, x[6], a[1]);
    x[8] = ggml_scale(ctx, x[7], 2.0f);
    assign_names(ctx, "x");

    ggml_backend_buffer_ptr    buf_a(ggml_backend_alloc_ctx_tensors_from_buft(ctx_a, &backend_a.buffer_type));
    ggml_backend_buffer_ptr    buf_b(ggml_backend_alloc_ctx_tensors_from_buft(ctx_b, &backend_b.buffer_type));
    ggml_backend_buffer_type_t bufts[2] = { &backend_a.buffer_type, &backend_b.buffer_type };

    // assign buffer types manually to avoid extra complexity from backend scheduler
    ggml_set_output(x[8]);
    ggml_build_forward_expand(graph, x[8]);

    GGML_ASSERT(graph->n_leafs == 5);
    int leaf_buffer_ids[5];
    leaf_buffer_ids[get_leaf_id(graph, "a0")] = 0;
    leaf_buffer_ids[get_leaf_id(graph, "a1")] = 0;
    leaf_buffer_ids[get_leaf_id(graph, "b0")] = 1;
    leaf_buffer_ids[get_leaf_id(graph, "b1")] = 1;
    leaf_buffer_ids[get_leaf_id(graph, "x0")] = 0;

    GGML_ASSERT(graph->n_nodes == 8);
    int node_buffer_ids[8];
    node_buffer_ids[get_node_id(graph, "x1")] = 0;
    node_buffer_ids[get_node_id(graph, "x2")] = 0;
    node_buffer_ids[get_node_id(graph, "x3")] = 1;
    node_buffer_ids[get_node_id(graph, "x4")] = 1;
    node_buffer_ids[get_node_id(graph, "x5")] = 1;
    node_buffer_ids[get_node_id(graph, "x6")] = 1;
    node_buffer_ids[get_node_id(graph, "x7")] = 0;
    node_buffer_ids[get_node_id(graph, "x8")] = 0;

    ggml_gallocr_ptr galloc(ggml_gallocr_new_n(bufts, 2));
    ggml_gallocr_reserve_n(galloc.get(), graph, node_buffer_ids, leaf_buffer_ids);
    ggml_gallocr_alloc_graph(galloc.get(), graph);

    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend_a.context->allocated_total() <= 32 + 32 + 24);
    GGML_ASSERT(backend_b.context->allocated_total() <= 32 + 24);
}

static void test_buffer_size_zero() {
    dummy_backend backend_a    = dummy_backend_init(SIZE_MAX);
    dummy_backend backend_b    = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 16);
    x[1] = ggml_scale(ctx, x[0], 2.0f);

    ggml_set_output(x[1]);
    ggml_build_forward_expand(graph, x[1]);

    int leaf_buffer_ids[1] = { 0 };
    int node_buffer_ids[1] = { 0 };

    ggml_backend_buffer_type_t bufts[2] = { &backend_a.buffer_type, &backend_b.buffer_type };
    ggml_gallocr_ptr           galloc   = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, 2));
    bool                       res1     = ggml_gallocr_reserve_n(galloc.get(), graph, node_buffer_ids, leaf_buffer_ids);
    bool                       res2     = ggml_gallocr_alloc_graph(galloc.get(), graph);
    GGML_ASSERT(res1 && res2);

    check_all_allocated(graph);
    GGML_ASSERT(backend_a.context->allocated_total() == 16);
    GGML_ASSERT(backend_b.context->allocated_total() == 0);
}

// Test re-using gallocr for a different graph. The new graph has the same
// total size, but one of the chunks is larger, so reallocation is required.
static void test_reallocation() {
    dummy_backend    backend = dummy_backend_init(32, /*align*/ 4);
    ggml_gallocr_ptr galloc;
    {
        auto [ctx, graph, ctx_ptr] = make_context();
        ggml_tensor * x[4];
        x[0] = make_input_with_size(ctx, 24);
        x[1] = make_input_with_size(ctx, 16);
        x[2] = ggml_view_1d(ctx, x[0], 4, 0);
        x[3] = ggml_add(ctx, x[2], x[1]);
        assign_names(ctx);

        galloc = allocate_graph(graph, x[3], &backend.buffer_type);
        check_all_allocated(graph);
        GGML_ASSERT(backend.context->allocated_total() == 40);
    }
    {
        auto [ctx, graph, ctx_ptr] = make_context();
        ggml_tensor * x[3];
        x[0] = make_input_with_size(ctx, 20);
        x[1] = make_input_with_size(ctx, 20);
        x[2] = ggml_add(ctx, x[0], x[1]);
        assign_names(ctx);
        ggml_set_output(x[2]);
        ggml_build_forward_expand(graph, x[2]);

        bool result = ggml_gallocr_alloc_graph(galloc.get(), graph);
        GGML_ASSERT(result);
        check_all_allocated(graph);
        GGML_ASSERT(backend.context->allocated_total() == 40);
    }
}

// Several plans in one set of buffers: reserving a second graph keeps the layout of the first, so the first shape
// is allocated again without a reservation, at the addresses its reservation gave it.
static void test_multi_plans() {
    dummy_backend             backend_a = dummy_backend_init(SIZE_MAX);
    dummy_backend             backend_b = dummy_backend_init(SIZE_MAX);
    ggml_backend_buffer_type_t bufts[2] = { &backend_a.buffer_type, &backend_b.buffer_type };

    struct shape {
        ggml_context *   ctx;
        ggml_cgraph *    graph;
        ggml_context_ptr ctx_ptr;
        ggml_tensor *    t[3];
    };

    // two shapes of three tensors each, built again for every allocation so that each one sees a fresh graph
    auto build_a = [&]() {
        auto [ctx, graph, ctx_ptr] = make_context();
        shape s{ ctx, graph, std::move(ctx_ptr), {} };
        s.t[0] = make_input_with_size(ctx, 64);
        s.t[1] = ggml_scale(ctx, s.t[0], 2.0f);
        s.t[2] = ggml_scale(ctx, s.t[1], 2.0f);
        ggml_set_output(s.t[2]);
        ggml_build_forward_expand(graph, s.t[2]);
        return s;
    };
    auto build_b = [&]() {
        auto [ctx, graph, ctx_ptr] = make_context();
        shape s{ ctx, graph, std::move(ctx_ptr), {} };
        s.t[0] = make_input_with_size(ctx, 8);
        s.t[1] = ggml_scale(ctx, s.t[0], 2.0f);
        s.t[2] = ggml_add(ctx, s.t[1], s.t[1]); // another wiring
        ggml_set_output(s.t[2]);
        ggml_build_forward_expand(graph, s.t[2]);
        return s;
    };

    int a_nodes[3] = { 0, 0, 0 };
    int a_leafs[1] = { 0 };
    int b_nodes[3] = { 1, 1, 1 };
    int b_leafs[1] = { 1 };

    ggml_gallocr_ptr galloc(ggml_gallocr_new_n(bufts, 2));
    ggml_gallocr_set_max_plans(galloc.get(), 4);

    uint8_t * a_data[3] = {};
    uint8_t * b_data[3] = {};
    {
        shape a = build_a();
        GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), a.graph, a_nodes, a_leafs));
        GGML_ASSERT(ggml_gallocr_alloc_graph_n(galloc.get(), a.graph, a_nodes, a_leafs));
        for (int i = 0; i < 3; i++) {
            a_data[i] = (uint8_t *) a.t[i]->data;
        }
        GGML_ASSERT(backend_a.context->allocated_total() == 64);
    }
    {
        shape b = build_b();
        GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), b.graph, b_nodes, b_leafs));
        GGML_ASSERT(ggml_gallocr_alloc_graph_n(galloc.get(), b.graph, b_nodes, b_leafs));
        for (int i = 0; i < 3; i++) {
            b_data[i] = (uint8_t *) b.t[i]->data;
        }
        GGML_ASSERT(backend_b.context->allocated_total() == 16);
    }

    // both shapes again, without a reservation in between, at the same addresses
    for (int rep = 0; rep < 2; rep++) {
        {
            shape a = build_a();
            GGML_ASSERT(ggml_gallocr_alloc_graph_n(galloc.get(), a.graph, a_nodes, a_leafs));
            check_all_allocated(a.graph);
            for (int i = 0; i < 3; i++) {
                GGML_ASSERT(a.t[i]->data == a_data[i]);
            }
        }
        {
            shape b = build_b();
            GGML_ASSERT(ggml_gallocr_alloc_graph_n(galloc.get(), b.graph, b_nodes, b_leafs));
            check_all_allocated(b.graph);
            for (int i = 0; i < 3; i++) {
                GGML_ASSERT(b.t[i]->data == b_data[i]);
            }
        }
    }
    // each buffer holds what its largest graph needs (a: the input, the scales run in place)
    GGML_ASSERT(backend_a.context->allocated_total() == 64);
    GGML_ASSERT(backend_b.context->allocated_total() == 16);

    {
        // smaller tensors fit the plan
        shape b = build_b();
        b.t[0]->ne[0] = 2;
        GGML_ASSERT(ggml_gallocr_alloc_graph_n(galloc.get(), b.graph, b_nodes, b_leafs));
        for (int i = 0; i < 3; i++) {
            GGML_ASSERT(b.t[i]->data == b_data[i]);
        }
    }
    {
        // larger ones, or another buffer assignment, do not: a multi-buffer graph is reserved by its caller
        shape a = build_a();
        a.t[0]->ne[0] = 96;
        GGML_ASSERT(!ggml_gallocr_alloc_graph_n(galloc.get(), a.graph, a_nodes, a_leafs));
        a.t[0]->ne[0] = 64;
        int a_nodes_b[3] = { 0, 0, 1 };
        GGML_ASSERT(!ggml_gallocr_alloc_graph_n(galloc.get(), a.graph, a_nodes_b, a_leafs));
    }
    {
        // a graph whose tensors an earlier allocation placed is served by its plan as it is
        shape a = build_a();
        GGML_ASSERT(ggml_gallocr_alloc_graph_n(galloc.get(), a.graph, a_nodes, a_leafs));
        GGML_ASSERT(ggml_gallocr_alloc_graph_n(galloc.get(), a.graph, a_nodes, a_leafs));
        for (int i = 0; i < 3; i++) {
            GGML_ASSERT(a.t[i]->data == a_data[i]);
        }
    }
    {
        // reserving the first shape again refreshes its own plan; the other one is still there
        shape b = build_b();
        GGML_ASSERT(ggml_gallocr_alloc_graph_n(galloc.get(), b.graph, b_nodes, b_leafs));
        shape a = build_a();
        GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), a.graph, a_nodes, a_leafs));
        GGML_ASSERT(ggml_gallocr_alloc_graph_n(galloc.get(), a.graph, a_nodes, a_leafs));
        shape b2 = build_b();
        GGML_ASSERT(ggml_gallocr_alloc_graph_n(galloc.get(), b2.graph, b_nodes, b_leafs));
        for (int i = 0; i < 3; i++) {
            GGML_ASSERT(b2.t[i]->data == b_data[i]);
        }
    }

    {
        // a reservation of the same wiring that the plan already serves leaves the plan alone: the wider layout
        // stays for the wider graphs
        shape a = build_a();
        a.t[0]->ne[0] = 8;                          // narrower, same wiring
        GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), a.graph, a_nodes, a_leafs));
        shape a2 = build_a();
        GGML_ASSERT(ggml_gallocr_alloc_graph_n(galloc.get(), a2.graph, a_nodes, a_leafs));
        for (int i = 0; i < 3; i++) {
            GGML_ASSERT(a2.t[i]->data == a_data[i]);
        }
        // reserved narrow first, the wide reservation then re-lays the plan out
        shape b = build_b();
        b.t[0]->ne[0] = 2;
        GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), b.graph, b_nodes, b_leafs));
        shape b2 = build_b();
        GGML_ASSERT(ggml_gallocr_alloc_graph_n(galloc.get(), b2.graph, b_nodes, b_leafs));
        for (int i = 0; i < 3; i++) {
            GGML_ASSERT(b2.t[i]->data == b_data[i]);
        }
    }

    // one layout only (the default): the reservation of b replaced a's, so a must be reserved again
    ggml_gallocr_set_max_plans(galloc.get(), 1);
    {
        shape a = build_a();
        GGML_ASSERT(!ggml_gallocr_alloc_graph_n(galloc.get(), a.graph, a_nodes, a_leafs));
        GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), a.graph, a_nodes, a_leafs));
        GGML_ASSERT(ggml_gallocr_alloc_graph_n(galloc.get(), a.graph, a_nodes, a_leafs));
        shape b = build_b();
        GGML_ASSERT(!ggml_gallocr_alloc_graph_n(galloc.get(), b.graph, b_nodes, b_leafs));
    }
}

// both shapes in one chunked buffer: a reallocation keeps every chunk at least as large as any plan laid out in it,
// so the other plan is still allocated from it
static void test_multi_plans_chunks() {
    dummy_backend             backend = dummy_backend_init(32, /*align*/ 4);
    ggml_backend_buffer_type_t bufts[1] = { &backend.buffer_type };

    struct shape {
        ggml_context *   ctx;
        ggml_cgraph *    graph;
        ggml_context_ptr ctx_ptr;
        ggml_tensor *    t[4];
        int              n;
    };

    // 24 | 16 in two chunks of at most 32 bytes (the add runs in place in its second input)
    auto build_a = [&]() {
        auto [ctx, graph, ctx_ptr] = make_context();
        shape s{ ctx, graph, std::move(ctx_ptr), {}, 4 };
        s.t[0] = make_input_with_size(ctx, 24);
        s.t[1] = make_input_with_size(ctx, 16);
        s.t[2] = ggml_view_1d(ctx, s.t[0], 4, 0);
        s.t[3] = ggml_add(ctx, s.t[2], s.t[1]);
        ggml_set_output(s.t[3]);
        ggml_build_forward_expand(graph, s.t[3]);
        return s;
    };
    // 20 | 20
    auto build_c = [&]() {
        auto [ctx, graph, ctx_ptr] = make_context();
        shape s{ ctx, graph, std::move(ctx_ptr), {}, 3 };
        s.t[0] = make_input_with_size(ctx, 20);
        s.t[1] = make_input_with_size(ctx, 20);
        s.t[2] = ggml_add(ctx, s.t[0], s.t[1]);
        ggml_set_output(s.t[2]);
        ggml_build_forward_expand(graph, s.t[2]);
        return s;
    };
    auto in_buffer = [](const shape & s) {
        for (int i = 0; i < s.n; i++) {
            GGML_ASSERT((uint8_t *) s.t[i]->data + ggml_nbytes(s.t[i]) <=
                        (uint8_t *) ggml_backend_buffer_get_base(s.t[i]->buffer) + ggml_backend_buffer_get_size(s.t[i]->buffer));
        }
    };

    ggml_gallocr_ptr galloc(ggml_gallocr_new_n(bufts, 1));
    ggml_gallocr_set_max_plans(galloc.get(), 4);

    {
        shape a = build_a();
        GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), a.graph, nullptr, nullptr));
        GGML_ASSERT(ggml_gallocr_alloc_graph_n(galloc.get(), a.graph, nullptr, nullptr));
        check_all_allocated(a.graph);
        GGML_ASSERT(backend.context->allocated_total() == 40);
    }
    {
        // the second chunk grows to 20 and the first keeps 24
        shape c = build_c();
        GGML_ASSERT(ggml_gallocr_reserve_n(galloc.get(), c.graph, nullptr, nullptr));
        GGML_ASSERT(ggml_gallocr_alloc_graph_n(galloc.get(), c.graph, nullptr, nullptr));
        check_all_allocated(c.graph);
        in_buffer(c);
        GGML_ASSERT(backend.context->allocated_total() == 44);
    }
    {
        shape a = build_a();
        GGML_ASSERT(ggml_gallocr_alloc_graph_n(galloc.get(), a.graph, nullptr, nullptr));
        check_all_allocated(a.graph);
        in_buffer(a);
        GGML_ASSERT(backend.context->allocated_total() == 44);
    }
}

static void test_backend_graph_optimize(ggml_backend_t, ggml_cgraph * graph, ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(graph->n_nodes == 3);
    params->add_alloc_dep(params->user_data, graph->nodes[0], graph->nodes[2]);
}

static bool graph_reuses_allocation(bool add_alloc_dep) {
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[4];
    x[0] = make_input_with_size(ctx, 16);
    x[1] = ggml_scale(ctx, x[0], 2.0f);
    x[2] = ggml_scale(ctx, x[1], 2.0f);
    x[3] = ggml_scale(ctx, x[2], 2.0f);

    ggml_set_output(x[3]);
    ggml_build_forward_expand(graph, x[3]);

    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    if (add_alloc_dep) {
        backend.context->backend.iface.graph_optimize = test_backend_graph_optimize;
    }

    ggml_backend_t             backend_ptr = &backend.context->backend;
    ggml_backend_buffer_type_t buft        = &backend.buffer_type;
    ggml_backend_sched_ptr     sched(ggml_backend_sched_new(&backend_ptr, &buft, 1, 8, false, true));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));

    return x[1]->data == x[2]->data;
}

static void test_graph_optimize_alloc_dep() {
    GGML_ASSERT(graph_reuses_allocation(false));
    GGML_ASSERT(!graph_reuses_allocation(true));
}

// alloc_graph_n with no reservation before it takes the plan the reserve just created. The reserve adds that plan
// after the plans it keeps, so plans[0] can be another graph's plan. A plan records "no place" for a tensor that was
// placed from outside; using such a plan for a graph whose tensor needs allocation reads galloc->buffers[-1].
static void test_alloc_takes_the_reserved_plan() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    ggml_gallocr_ptr galloc(ggml_gallocr_new(&backend.buffer_type));
    ggml_gallocr_set_max_plans(galloc.get(), 4);

    int nodes[8] = { 0 };
    int leafs[2] = { 0 };

    static float outside[16] = {};

    // three nodes, its input placed from outside: the plan holds no place for that leaf
    auto alloc_wide = [&]() {
        auto [ctx, graph, ctx_ptr] = make_context();
        ggml_tensor * t = make_input_with_size(ctx, 64);
        t->data = outside;
        for (int i = 0; i < 3; i++) {
            t = ggml_scale(ctx, t, 2.0f);
        }
        ggml_set_output(t);
        ggml_build_forward_expand(graph, t);
        GGML_ASSERT(ggml_gallocr_alloc_graph_n(galloc.get(), graph, nodes, leafs));
    };
    // two nodes, its input is the allocator's to place
    auto alloc_narrow = [&](uint8_t ** data) {
        auto [ctx, graph, ctx_ptr] = make_context();
        ggml_tensor * t = make_input_with_size(ctx, 16);
        for (int i = 0; i < 2; i++) {
            t = ggml_scale(ctx, t, 2.0f);
        }
        ggml_set_output(t);
        ggml_build_forward_expand(graph, t);
        GGML_ASSERT(ggml_gallocr_alloc_graph_n(galloc.get(), graph, nodes, leafs));
        check_all_allocated(graph);
        for (int i = 0; i < graph->n_nodes; i++) {
            data[i] = (uint8_t *) graph->nodes[i]->data;
        }
    };

    uint8_t * narrow[2]  = {};
    uint8_t * narrow2[2] = {};

    alloc_wide();
    alloc_narrow(narrow);
    alloc_narrow(narrow2);

    for (int i = 0; i < 2; i++) {
        GGML_ASSERT(narrow[i] == narrow2[i]);
    }
}

static void run(const char * name, void (*f)()) {
    printf("%s ", name);
    fflush(stdout);
    f();
    printf("PASSED\n");
}

//
// schedulers that share compute buffers

static ggml_tensor * make_scale_graph(ggml_context * ctx, ggml_cgraph * graph, size_t size_bytes) {
    ggml_tensor * out = ggml_scale(ctx, make_input_with_size(ctx, size_bytes), 2.0f);
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);
    return out;
}

static ggml_backend_sched_ptr make_sched(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    return ggml_backend_sched_ptr(ggml_backend_sched_new(&backend, &buft, 1, 16, false, false));
}

static ggml_backend_sched_ptr make_child_sched(ggml_backend_sched_t parent, ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    return ggml_backend_sched_ptr(ggml_backend_sched_new_child(parent, &backend, &buft, 1, 16, false, false));
}

static void test_sched_share_buffers() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    ggml_backend_t             backend_ptr = &backend.context->backend;
    ggml_backend_buffer_type_t buft        = &backend.buffer_type;

    ggml_backend_sched_ptr sched_a = make_sched(backend_ptr, buft);
    ggml_backend_sched_ptr sched_b = make_child_sched(sched_a.get(), backend_ptr, buft);

    auto [ctx_a, graph_a, ctx_a_ptr] = make_context();
    ggml_tensor * out_a = make_scale_graph(ctx_a, graph_a, 64);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_a.get(), graph_a));
    const size_t size_a = backend.context->allocated_total();
    GGML_ASSERT(size_a > 0);

    // a smaller graph is allocated in the same buffer
    auto [ctx_b, graph_b, ctx_b_ptr] = make_context();
    ggml_tensor * out_b = make_scale_graph(ctx_b, graph_b, 16);

    GGML_ASSERT(!ggml_backend_sched_can_reuse(sched_b.get()));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_b.get(), graph_b));
    GGML_ASSERT(backend.context->allocated_total() == size_a);
    GGML_ASSERT(out_b->buffer == out_a->buffer);

    // both graphs stay allocated
    GGML_ASSERT(ggml_backend_sched_can_reuse(sched_a.get()));
    GGML_ASSERT(ggml_backend_sched_can_reuse(sched_b.get()));

    // a larger graph grows the shared buffer: the old one is freed first, and the graph of A is no longer allocated
    auto [ctx_c, graph_c, ctx_c_ptr] = make_context();
    ggml_tensor * out_c = make_scale_graph(ctx_c, graph_c, 256);

    ggml_backend_sched_reset(sched_b.get());
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_b.get(), graph_c));
    const size_t size_c = backend.context->allocated_total();
    GGML_ASSERT(size_c > size_a);
    GGML_ASSERT(backend.context->buffers.size() == 1);
    GGML_ASSERT(backend.context->peak == size_c);
    GGML_ASSERT(!ggml_backend_sched_can_reuse(sched_a.get()));
    GGML_ASSERT(ggml_backend_sched_can_reuse(sched_b.get()));

    // A builds its graph again (the old tensors point to the freed buffer) and allocates it in the grown buffer, B keeps its graph
    auto [ctx_a2, graph_a2, ctx_a2_ptr] = make_context();
    ggml_tensor * out_a2 = make_scale_graph(ctx_a2, graph_a2, 64);

    ggml_backend_sched_reset(sched_a.get());
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_a.get(), graph_a2));
    GGML_ASSERT(backend.context->allocated_total() == size_c);
    GGML_ASSERT(out_a2->buffer == out_c->buffer);
    GGML_ASSERT(ggml_backend_sched_can_reuse(sched_b.get()));

    // the buffer is freed with the last scheduler that uses it, the parent can go first
    sched_a.reset();
    GGML_ASSERT(backend.context->allocated_total() == size_c);
    GGML_ASSERT(ggml_backend_sched_can_reuse(sched_b.get()));
    sched_b.reset();
    GGML_ASSERT(backend.context->allocated_total() == 0);
}

static void dummy_backend_buffer_reset(ggml_backend_buffer_t /*buffer*/) {}

// when a reset of the buffer frees tensor state (e.g. extras), allocating a graph invalidates the graphs of the other schedulers
static void test_sched_share_buffers_reset() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    backend.context->buffer_interface.reset = dummy_backend_buffer_reset;
    ggml_backend_t             backend_ptr = &backend.context->backend;
    ggml_backend_buffer_type_t buft        = &backend.buffer_type;

    auto [ctx_a, graph_a, ctx_a_ptr] = make_context();
    make_scale_graph(ctx_a, graph_a, 64);
    auto [ctx_b, graph_b, ctx_b_ptr] = make_context();
    make_scale_graph(ctx_b, graph_b, 16);

    ggml_backend_sched_ptr sched_a = make_sched(backend_ptr, buft);
    ggml_backend_sched_ptr sched_b = make_child_sched(sched_a.get(), backend_ptr, buft);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_a.get(), graph_a));

    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_b.get(), graph_b));
    GGML_ASSERT(!ggml_backend_sched_can_reuse(sched_a.get()));
    GGML_ASSERT(ggml_backend_sched_can_reuse(sched_b.get()));

    // the tensors of graph_a are already allocated, so A builds its graph again
    auto [ctx_a2, graph_a2, ctx_a2_ptr] = make_context();
    make_scale_graph(ctx_a2, graph_a2, 64);

    ggml_backend_sched_reset(sched_a.get());
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_a.get(), graph_a2));
    GGML_ASSERT(ggml_backend_sched_can_reuse(sched_a.get()));
    GGML_ASSERT(!ggml_backend_sched_can_reuse(sched_b.get()));
}

static size_t test_alloc_limit = SIZE_MAX;

static ggml_backend_buffer_t dummy_backend_buffer_type_alloc_buffer_limited(ggml_backend_buffer_type_t buft, size_t size) {
    if (size > test_alloc_limit) {
        return nullptr;
    }
    return dummy_backend_buffer_type_alloc_buffer(buft, size);
}

// a child that fails to grow the shared buffer leaves it freed, the parent allocates it again
static void test_sched_share_buffers_grow_fail() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    backend.buffer_type.iface.alloc_buffer = dummy_backend_buffer_type_alloc_buffer_limited;
    ggml_backend_t             backend_ptr = &backend.context->backend;
    ggml_backend_buffer_type_t buft        = &backend.buffer_type;

    test_alloc_limit = 128;

    ggml_backend_sched_ptr sched_a = make_sched(backend_ptr, buft);
    ggml_backend_sched_ptr sched_b = make_child_sched(sched_a.get(), backend_ptr, buft);

    auto [ctx_a, graph_a, ctx_a_ptr] = make_context();
    make_scale_graph(ctx_a, graph_a, 64);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_a.get(), graph_a));

    auto [ctx_b, graph_b, ctx_b_ptr] = make_context();
    make_scale_graph(ctx_b, graph_b, 256);
    GGML_ASSERT(!ggml_backend_sched_alloc_graph(sched_b.get(), graph_b));
    GGML_ASSERT(!ggml_backend_sched_can_reuse(sched_a.get()));

    auto [ctx_a2, graph_a2, ctx_a2_ptr] = make_context();
    ggml_tensor * out_a2 = make_scale_graph(ctx_a2, graph_a2, 64);

    ggml_backend_sched_reset(sched_a.get());
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched_a.get(), graph_a2));
    GGML_ASSERT(out_a2->buffer != NULL);

    test_alloc_limit = SIZE_MAX;
}

int main() {
    run("test_max_size_too_many_tensors", test_max_size_too_many_tensors);
    run("test_max_size_tensor_too_large", test_max_size_tensor_too_large);
    run("test_tensor_larger_than_max_size", test_tensor_larger_than_max_size);
    run("test_not_enough_chunks", test_not_enough_chunks);
    run("test_fill_leftover_space", test_fill_leftover_space);
    run("test_view_inplace", test_view_inplace);
    run("test_reuse_and_free", test_reuse_and_free);
    run("test_merge_free_block(32)", []() { test_merge_free_block(32); });
    run("test_merge_free_block(SIZE_MAX)", []() { test_merge_free_block(SIZE_MAX); });
    run("test_prefer_already_allocated_memory", test_prefer_already_allocated_memory);
    run("test_multiple_buffer_types", test_multiple_buffer_types);
    run("test_buffer_size_zero", test_buffer_size_zero);
    run("test_reallocation", test_reallocation);
    run("test_graph_optimize_alloc_dep", test_graph_optimize_alloc_dep);
    run("test_sched_share_buffers", test_sched_share_buffers);
    run("test_sched_share_buffers_reset", test_sched_share_buffers_reset);
    run("test_sched_share_buffers_grow_fail", test_sched_share_buffers_grow_fail);
    run("test_multi_plans", test_multi_plans);
    run("test_multi_plans_chunks", test_multi_plans_chunks);
    run("test_alloc_takes_the_reserved_plan", test_alloc_takes_the_reserved_plan);
    return 0;
}
