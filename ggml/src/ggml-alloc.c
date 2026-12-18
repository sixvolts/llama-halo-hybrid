#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml.h"
#include "ggml-impl.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MAX_FREE_BLOCKS 256

//#define GGML_ALLOCATOR_DEBUG

//#define AT_PRINTF(...) GGML_LOG_DEBUG(__VA_ARGS__)
#define AT_PRINTF(...)

// ops that return true for this function must not use restrict pointers for their backend implementations
bool ggml_op_can_inplace(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FILL:
        case GGML_OP_SCALE:
        case GGML_OP_DIAG_MASK_ZERO:
        case GGML_OP_DIAG_MASK_INF:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_UNARY:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_SILU_BACK:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_CLAMP:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_SOFT_MAX_BACK:
            return true;

        default:
            return false;
    }
}

static size_t aligned_offset(const void * buffer, size_t offset, size_t alignment) {
    assert(alignment && !(alignment & (alignment - 1))); // power of 2
    size_t align = (alignment - (((uintptr_t)buffer + offset) % alignment)) % alignment;
    return offset + align;
}

// tallocr

struct ggml_tallocr ggml_tallocr_new(ggml_backend_buffer_t buffer) {
    void * base = ggml_backend_buffer_get_base(buffer);
    size_t align = ggml_backend_buffer_get_alignment(buffer);

    assert(align && !(align & (align - 1))); // power of 2

    struct ggml_tallocr talloc = (struct ggml_tallocr) {
        /*.buffer    = */ buffer,
        /*.base      = */ base,
        /*.alignment = */ align,
        /*.offset    = */ aligned_offset(base, 0, align),
    };
    return talloc;
}

enum ggml_status ggml_tallocr_alloc(struct ggml_tallocr * talloc, struct ggml_tensor * tensor) {
    size_t size = ggml_backend_buffer_get_alloc_size(talloc->buffer, tensor);
    size = GGML_PAD(size, talloc->alignment);

    if (talloc->offset + size > ggml_backend_buffer_get_size(talloc->buffer)) {
        GGML_LOG_ERROR("%s: not enough space in the buffer to allocate %s (needed %zu, available %zu)\n",
                __func__, tensor->name, size, ggml_backend_buffer_get_size(talloc->buffer) - talloc->offset);
        GGML_ABORT("not enough space in the buffer");
    }

    void * addr = (char *)ggml_backend_buffer_get_base(talloc->buffer) + talloc->offset;
    talloc->offset += size;

    assert(((uintptr_t)addr % talloc->alignment) == 0);

    return ggml_backend_tensor_alloc(talloc->buffer, tensor, addr);
}

// dynamic tensor allocator

#define GGML_VBUFFER_MAX_CHUNKS 16

// relative memory address within an allocation that can be split into multiple buffers (chunks)
struct buffer_address {
    int chunk;     // index of a backend buffer
    size_t offset; // local memory offset within the buffer
};

static const struct buffer_address GGML_BUFFER_ADDRESS_INVALID = { -1, SIZE_MAX };

static bool ggml_buffer_address_less(struct buffer_address a, struct buffer_address b) {
    return a.chunk != b.chunk ? a.chunk < b.chunk : a.offset < b.offset;
}

struct free_block {
    size_t offset;
    size_t size;
};

struct tallocr_chunk {
    struct free_block free_blocks[MAX_FREE_BLOCKS];
    int n_free_blocks;
    size_t max_size;
};

struct ggml_dyn_tallocr {
    size_t alignment;
    size_t max_chunk_size;
    struct tallocr_chunk * chunks[GGML_VBUFFER_MAX_CHUNKS];
    int n_chunks;

#ifdef GGML_ALLOCATOR_DEBUG
    struct {
        const struct ggml_tensor * tensor;
        struct buffer_address addr;
    } allocated_tensors[1024];
#endif
};

static void ggml_dyn_tallocr_insert_block(struct tallocr_chunk * chunk, size_t offset, size_t size) {
    GGML_ASSERT(chunk->n_free_blocks < MAX_FREE_BLOCKS && "out of free blocks");
    // insert the new block in the correct position to keep the array sorted by address (to make merging blocks faster)
    int insert_pos = 0;
    while (insert_pos < chunk->n_free_blocks && chunk->free_blocks[insert_pos].offset < offset) {
        insert_pos++;
    }
    // shift all blocks from insert_pos onward to make room for the new block
    for (int i = chunk->n_free_blocks; i > insert_pos; i--) {
        chunk->free_blocks[i] = chunk->free_blocks[i-1];
    }
    // insert the new block
    chunk->free_blocks[insert_pos].offset = offset;
    chunk->free_blocks[insert_pos].size = size;
    chunk->n_free_blocks++;
}

static void ggml_dyn_tallocr_remove_block(struct tallocr_chunk * chunk, int idx) {
    // shift all elements after idx by 1 to the left, overwriting the element at idx
    for (int i = idx; i < chunk->n_free_blocks - 1; i++) {
        chunk->free_blocks[i] = chunk->free_blocks[i+1];
    }
    chunk->n_free_blocks--;
}

static int ggml_dyn_tallocr_new_chunk(struct ggml_dyn_tallocr * alloc, size_t min_size) {
    if (alloc->n_chunks >= GGML_VBUFFER_MAX_CHUNKS) {
        return -1;
    }
    struct tallocr_chunk * chunk = calloc(1, sizeof(struct tallocr_chunk));
    chunk->n_free_blocks = 1;
    chunk->free_blocks[0].offset = 0;
    // available space in a chunk is limited to max_chunk_size, but can be higher if:
    // 1. a single tensor exceeds the maximum, and cannot fit any other way
    // 2. we are running out of chunks
    // backends will either manage to allocate the larger size, or report an error.
    chunk->free_blocks[0].size = MAX(min_size, alloc->max_chunk_size);
    if (alloc->n_chunks == GGML_VBUFFER_MAX_CHUNKS - 1) {
        chunk->free_blocks[0].size = SIZE_MAX/2;
    }
    alloc->chunks[alloc->n_chunks] = chunk;
    alloc->n_chunks++;
    return alloc->n_chunks - 1;
}

#ifdef GGML_ALLOCATOR_DEBUG
static void add_allocated_tensor(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, const struct ggml_tensor * tensor) {
    for (int i = 0; i < 1024; i++) {
        if (alloc->allocated_tensors[i].tensor == NULL) {
            alloc->allocated_tensors[i].tensor = tensor;
            alloc->allocated_tensors[i].addr = addr;
            return;
        }
    }
    GGML_ABORT("out of allocated_tensors");
}
static void remove_allocated_tensor(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, const struct ggml_tensor * tensor) {
    for (int i = 0; i < 1024; i++) {
        if (alloc->allocated_tensors[i].addr.chunk == addr.chunk && alloc->allocated_tensors[i].addr.offset == addr.offset) {
            alloc->allocated_tensors[i].tensor = NULL;
            return;
        }
    }
    GGML_ABORT("tried to free tensor %s not found\n", tensor->name);
}
#endif

static struct buffer_address ggml_dyn_tallocr_alloc(struct ggml_dyn_tallocr * alloc, size_t size, const struct ggml_tensor * tensor) {
    size = aligned_offset(NULL, size, alloc->alignment);

    AT_PRINTF("%s: allocating %s (%zu bytes) - ", __func__, tensor->name, size);

    int best_fit_chunk = -1;
    int best_fit_block = -1;
    size_t max_avail = 0;

    // find the best fitting free block besides the last block, within any chunk
    for (int c = 0; c < alloc->n_chunks; ++c) {
        struct tallocr_chunk * chunk = alloc->chunks[c];
        size_t best_fit_size = SIZE_MAX;
        for (int i = 0; i < chunk->n_free_blocks - 1; i++) {
            struct free_block * block = &chunk->free_blocks[i];
            max_avail = MAX(max_avail, block->size);
            if (block->size >= size && block->size <= best_fit_size) {
                best_fit_chunk = c;
                best_fit_block = i;
                best_fit_size = block->size;
            }
        }
    }

    if (best_fit_block == -1) {
        // no suitable block found, try the last block (this may grow a chunks size)
        int64_t best_reuse = INT64_MIN;
        for (int c = 0; c < alloc->n_chunks; ++c) {
            struct tallocr_chunk * chunk = alloc->chunks[c];
            if (chunk->n_free_blocks > 0) {
                struct free_block * block = &chunk->free_blocks[chunk->n_free_blocks - 1];
                max_avail = MAX(max_avail, block->size);
                int64_t reuse_factor = chunk->max_size - block->offset - size;
                // reuse_factor < 0 : amount of extra memory that needs to be allocated
                // reuse_factor = 0 : allocated free space exactly matches tensor size
                // reuse_factor > 0 : superfluous memory that will remain unused
                bool better_reuse = best_reuse < 0 && reuse_factor > best_reuse;
                bool better_fit = reuse_factor >= 0 && reuse_factor < best_reuse;
                if (block->size >= size && (better_reuse || better_fit)) {
                    best_fit_chunk = c;
                    best_fit_block = chunk->n_free_blocks - 1;
                    best_reuse = reuse_factor;
                }
            }
        }
    }

    if (best_fit_block == -1) {
        // none of the existing chunks have enough space left
        best_fit_chunk = ggml_dyn_tallocr_new_chunk(alloc, size);
        best_fit_block = 0;
    }
    if (best_fit_chunk == -1) {
        // since the last chunk always has virtually endless memory, this should never happen
        GGML_LOG_ERROR("%s: not enough space in the buffer to allocate %zu bytes, largest block available %zu bytes\n",
            __func__, size, max_avail);
        GGML_ABORT("graph allocation: failed to reserve memory");
    }

    struct tallocr_chunk * chunk = alloc->chunks[best_fit_chunk];
    struct free_block    * block = &chunk->free_blocks[best_fit_block];
    struct buffer_address  addr  = {.chunk = best_fit_chunk, .offset = block->offset };
    block->offset += size;
    block->size -= size;
    if (block->size == 0) {
        // remove block if empty
        ggml_dyn_tallocr_remove_block(chunk, best_fit_block);
    }

    AT_PRINTF("block %d, offset %zu, chunk %d\n", best_fit_block, addr.offset, addr.chunk);

#ifdef GGML_ALLOCATOR_DEBUG
    add_allocated_tensor(alloc, addr, tensor);
    size_t cur_max = addr.offset + size;
    if (cur_max > chunk->max_size) {
        // sort allocated_tensors by chunk/offset
        for (int i = 0; i < 1024; i++) {
            for (int j = i + 1; j < 1024; j++) {
                if (ggml_buffer_address_less(alloc->allocated_tensors[j].addr, alloc->allocated_tensors[i].addr)) {
                    const struct ggml_tensor * tmp_tensor = alloc->allocated_tensors[i].tensor;
                    struct buffer_address tmp_addr = alloc->allocated_tensors[i].addr;
                    alloc->allocated_tensors[i].tensor = alloc->allocated_tensors[j].tensor;
                    alloc->allocated_tensors[i].addr = alloc->allocated_tensors[j].addr;
                    alloc->allocated_tensors[j].tensor = tmp_tensor;
                    alloc->allocated_tensors[j].addr = tmp_addr;
                }
            }
        }
        GGML_LOG_DEBUG("max_size[%d] = %.2f MB: tensors: ", addr.chunk, cur_max / 1024.0 / 1024.0);
        for (int i = 0; i < 1024; i++) {
            if (alloc->allocated_tensors[i].tensor) {
                GGML_LOG_DEBUG("%s [%d: %zx-%zx] (%.2f MB) ", alloc->allocated_tensors[i].tensor->name,
                    alloc->allocated_tensors[i].addr.chunk,
                    alloc->allocated_tensors[i].addr.offset,
                    alloc->allocated_tensors[i].addr.offset + ggml_nbytes(alloc->allocated_tensors[i].tensor),
                    ggml_nbytes(alloc->allocated_tensors[i].tensor) / 1024.0 / 1024.0);
            }
        }
        GGML_LOG_DEBUG("\n");
    }
#endif

    chunk->max_size = MAX(chunk->max_size, addr.offset + size);

    return addr;

    GGML_UNUSED(tensor);
}

// this is a very naive implementation, but for our case the number of free blocks should be very small
static void ggml_dyn_tallocr_free_bytes(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, size_t size) {
    size = aligned_offset(NULL, size, alloc->alignment);

    struct tallocr_chunk * chunk = alloc->chunks[addr.chunk];

    // see if we can merge with an existing block
    for (int i = 0; i < chunk->n_free_blocks; i++) {
        struct free_block * block = &chunk->free_blocks[i];
        // check if ptr is at the end of the block
        if (block->offset + block->size == addr.offset) {
            block->size += size;
            // check if we can merge with the next block
            if (i < chunk->n_free_blocks - 1) {
                struct free_block * next = &chunk->free_blocks[i+1];
                if (block->offset + block->size == next->offset) {
                    block->size += next->size;
                    ggml_dyn_tallocr_remove_block(chunk, i+1);
                }
            }
            return;
        }
        // check if ptr is at the beginning of the block
        if (addr.offset + size == block->offset) {
            block->offset = addr.offset;
            block->size += size;
            // check if we can merge with the previous block
            if (i > 0) {
                struct free_block * prev = &chunk->free_blocks[i-1];
                if (prev->offset + prev->size == block->offset) {
                    prev->size += block->size;
                    ggml_dyn_tallocr_remove_block(chunk, i);
                }
            }
            return;
        }
    }
    // otherwise, add a new block
    ggml_dyn_tallocr_insert_block(chunk, addr.offset, size);
}

static void ggml_dyn_tallocr_reset(struct ggml_dyn_tallocr * alloc) {
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS; i++) {
        free(alloc->chunks[i]);
        alloc->chunks[i] = NULL;
    }
    alloc->n_chunks = 0;

#ifdef GGML_ALLOCATOR_DEBUG
    for (int i = 0; i < 1024; i++) {
        alloc->allocated_tensors[i].tensor = NULL;
    }
#endif
}

static struct ggml_dyn_tallocr * ggml_dyn_tallocr_new(size_t alignment, size_t max_buffer_size) {
    struct ggml_dyn_tallocr * alloc = (struct ggml_dyn_tallocr *)malloc(sizeof(struct ggml_dyn_tallocr));

    *alloc = (struct ggml_dyn_tallocr) {
        /*.alignment      = */ alignment,
        /*.max_chunk_size = */ MIN(max_buffer_size, SIZE_MAX/2), // clamp to avoid overflows
        /*.chunks         = */ {NULL},
        /*.n_chunks       = */ 0,
#ifdef GGML_ALLOCATOR_DEBUG
        /*.allocated_tensors = */ {{0}},
#endif
    };

    ggml_dyn_tallocr_reset(alloc);

    return alloc;
}

static void ggml_dyn_tallocr_free(struct ggml_dyn_tallocr * alloc) {
    for (int i = 0; i < alloc->n_chunks; ++i) {
        free(alloc->chunks[i]);
    }
    free(alloc);
}

static size_t ggml_dyn_tallocr_max_size(struct ggml_dyn_tallocr * alloc, int chunk) {
    return chunk < alloc->n_chunks ? alloc->chunks[chunk]->max_size : 0;
}


// virtual buffer with contiguous memory range, split into multiple backend buffers (chunks)

struct vbuffer {
    ggml_backend_buffer_t chunks[GGML_VBUFFER_MAX_CHUNKS];
};

static void ggml_vbuffer_free(struct vbuffer * buf) {
    if (buf == NULL) {
        return;
    }
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS; ++i) {
        ggml_backend_buffer_free(buf->chunks[i]);
    }
    free(buf);
}

static size_t ggml_vbuffer_chunk_size(struct vbuffer * buf, int chunk) {
    return buf->chunks[chunk] ? ggml_backend_buffer_get_size(buf->chunks[chunk]) : 0;
}

static size_t ggml_vbuffer_size(struct vbuffer * buf) {
    size_t size = 0;
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[i]; ++i) {
        size += ggml_backend_buffer_get_size(buf->chunks[i]);
    }
    return size;
}

// with min_sizes, every chunk n is at least min_sizes[n] bytes
static struct vbuffer * ggml_vbuffer_alloc(ggml_backend_buffer_type_t buft, const struct ggml_dyn_tallocr * talloc, const size_t * min_sizes, enum ggml_backend_buffer_usage usage) {
    struct vbuffer * buf = (struct vbuffer *)calloc(1, sizeof(struct vbuffer));
    if (buf == NULL) {
        return NULL;
    }

    for (int n = 0; n < GGML_VBUFFER_MAX_CHUNKS; n++) {
        size_t chunk_size = n < talloc->n_chunks ? talloc->chunks[n]->max_size : 0;
        if (min_sizes != NULL && min_sizes[n] > chunk_size) {
            chunk_size = min_sizes[n];
        }
        if (n >= talloc->n_chunks && chunk_size == 0) {
            break;
        }
        buf->chunks[n] = ggml_backend_buft_alloc_buffer(buft, chunk_size);
        if (buf->chunks[n] == NULL) {
            ggml_vbuffer_free(buf);
            return NULL;
        }
        ggml_backend_buffer_set_usage(buf->chunks[n], usage);
    }
    return buf;
}

static int ggml_vbuffer_n_chunks(struct vbuffer * buf) {
    int n = 0;
    while (n < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[n]) {
        n++;
    }
    return n;
}

static void ggml_vbuffer_tensor_alloc(struct vbuffer * buf, struct ggml_tensor * tensor, struct buffer_address buf_addr) {
    void * base = ggml_backend_buffer_get_base(buf->chunks[buf_addr.chunk]);
    void * addr = (char *)base + buf_addr.offset;
    ggml_backend_tensor_alloc(buf->chunks[buf_addr.chunk], tensor, addr);
}

static void ggml_vbuffer_reset(struct vbuffer * buf) {
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[i]; ++i) {
        ggml_backend_buffer_reset(buf->chunks[i]);
    }
}

// true if a reset frees state of the tensors in the buffer (e.g. tensor extras)
static bool ggml_vbuffer_has_reset(struct vbuffer * buf) {
    return buf->chunks[0] != NULL && buf->chunks[0]->iface.reset != NULL;
}


/////////////////////////////////////

// graph allocator

struct hash_node {
    int n_children;
    int n_views;
    int buffer_id;
    struct buffer_address addr;
    bool allocated;
};

struct tensor_alloc {
    int buffer_id;
    struct buffer_address addr;
    size_t size_max; // 0 = pre-allocated, unused, or view
};

struct leaf_alloc {
    struct tensor_alloc leaf;
};

struct node_alloc {
    struct tensor_alloc dst;
    struct tensor_alloc src[GGML_MAX_SRC];
};

// the compute buffers of an allocator and of its children, see ggml_gallocr_new_child
struct ggml_gallocr_buf_pool {
    int n_users; // the allocators that use the buffers
    struct vbuffer ** buffers; // [n_buffers]
    int n_buffers;
    uint64_t gen; // incremented when an allocator reallocates a buffer, or resets a buffer whose reset frees tensor state
};

// A reservation plan is the layout of one graph: per node and leaf the buffer, address and size it was reserved
// with. Several plans can share the buffers of a gallocr: each is a valid packing on its own and they overlap each
// other freely, because one graph is allocated at a time and the buffers of a plan are never smaller than they were
// when it was laid out. A graph is served by the first plan (most recently used first) that was reserved for a graph
// with the same wiring, i.e. the same ops, types, allocator-owned tensors and source positions, if that plan has the
// graph's buffer assignments and room for all its tensors. Graphs that alternate shapes (a prompt ubatch and a decode
// step, a draft ingest and a draft step) therefore no longer re-reserve each other, and the addresses a shape sees
// stay the same, which keeps captured device graphs valid.
// With one plan (the default) a reserve replaces the layout and a graph is checked against it only, as before.

#define GGML_GALLOCR_POS_NONE INT32_MIN // a source that is neither a node nor a leaf of the graph
#define GGML_GALLOCR_WIRE     (GGML_MAX_SRC + 2)

struct ggml_gallocr_plan {
    int      n_nodes;      // of the graph the plan was reserved for
    int      n_leafs;
    int      cap_nodes;    // of the arrays
    int      cap_leafs;

    uint64_t sig;          // hash of the wiring, to reject a plan without comparing it

    uint8_t * ops;         // [n_nodes]
    uint8_t * types;       // [n_nodes]
    int32_t * wire;        // [n_nodes * GGML_GALLOCR_WIRE]: owned (1) then the position of every source

    struct node_alloc * node_allocs; // [n_nodes]
    struct leaf_alloc * leaf_allocs; // [n_leafs]
};

struct ggml_gallocr {
    ggml_backend_buffer_type_t * bufts; // [n_buffers]
    struct ggml_gallocr_buf_pool * pool;
    struct vbuffer ** buffers; // [n_buffers], pool->buffers
    uint64_t alloc_gen; // pool->gen at the last ggml_gallocr_alloc_graph, UINT64_MAX if none
    struct ggml_dyn_tallocr ** buf_tallocs; // [n_buffers]
    int n_buffers;

    struct ggml_hash_set hash_set;
    struct hash_node * hash_values;  // [hash_set.size]
    int32_t * hash_index;            // [hash_set.size]: position of the tensor in the graph being wired

    struct ggml_gallocr_plan * plans; // [max_plans], most recently used first
    int max_plans;
    int n_plans;

    // wiring of the graph being matched, before it is compared with the plans or copied into one
    uint8_t * w_ops;
    uint8_t * w_types;
    int32_t * w_wire;
    int       w_cap;
};

static int get_node_buffer_id(const int * node_buffer_ids, int i) {
    return node_buffer_ids ? node_buffer_ids[i] : 0;
}

static void galloc_plan_release(struct ggml_gallocr_plan * plan) {
    free(plan->ops);
    free(plan->types);
    free(plan->wire);
    free(plan->node_allocs);
    free(plan->leaf_allocs);
    memset(plan, 0, sizeof(*plan));
}

// room for a graph of this size
static bool galloc_plan_fit(struct ggml_gallocr_plan * plan, int n_nodes, int n_leafs) {
    if (plan->cap_nodes < n_nodes) {
        free(plan->ops);
        free(plan->types);
        free(plan->wire);
        free(plan->node_allocs);
        plan->ops         = (uint8_t *) malloc(sizeof(uint8_t) * n_nodes);
        plan->types       = (uint8_t *) malloc(sizeof(uint8_t) * n_nodes);
        plan->wire        = (int32_t *)  malloc(sizeof(int32_t) * n_nodes * GGML_GALLOCR_WIRE);
        plan->node_allocs = (struct node_alloc *) malloc(sizeof(struct node_alloc) * n_nodes);
        plan->cap_nodes   = 0;
        if (plan->ops == NULL || plan->types == NULL || plan->wire == NULL || plan->node_allocs == NULL) {
            return false;
        }
        plan->cap_nodes = n_nodes;
    }
    if (plan->cap_leafs < n_leafs) {
        free(plan->leaf_allocs);
        plan->leaf_allocs = (struct leaf_alloc *) malloc(sizeof(struct leaf_alloc) * n_leafs);
        plan->cap_leafs   = 0;
        if (plan->leaf_allocs == NULL) {
            return false;
        }
        plan->cap_leafs = n_leafs;
    }
    plan->n_nodes = n_nodes;
    plan->n_leafs = n_leafs;

    return true;
}

// a tensor the graph defines itself, not a view: whether the allocator or an existing buffer holds it is a
// property of the plan entry, so a graph matches its plan before and after its tensors were placed
static bool galloc_owned(const struct ggml_tensor * t) {
    return t->view_src == NULL;
}

// whether two buffer ids denote the same memory: a buffer type that several backends share has one buffer
static bool galloc_same_buffer(ggml_gallocr_t galloc, int a, int b) {
    return a == b || (a >= 0 && b >= 0 && galloc->bufts[a] == galloc->bufts[b]);
}

// the position of a tensor in the graph being wired: node index, -1 - leaf index, or none
static int32_t galloc_pos(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    if (!ggml_hash_contains(&galloc->hash_set, t)) {
        return GGML_GALLOCR_POS_NONE;
    }
    return galloc->hash_index[ggml_hash_find(&galloc->hash_set, t)];
}

// describe the graph by its wiring - op, type, allocator ownership and the position of every source - in the scratch
// arrays, so a plan reserved for the same graph can be recognized whatever the tensor sizes; returns its hash
static uint64_t galloc_wire(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    if (galloc->w_cap < graph->n_nodes) {
        free(galloc->w_ops);
        free(galloc->w_types);
        free(galloc->w_wire);
        galloc->w_ops   = (uint8_t *) malloc(sizeof(uint8_t) * graph->n_nodes);
        galloc->w_types = (uint8_t *) malloc(sizeof(uint8_t) * graph->n_nodes);
        galloc->w_wire  = (int32_t *)  malloc(sizeof(int32_t) * graph->n_nodes * GGML_GALLOCR_WIRE);
        GGML_ASSERT(galloc->w_ops != NULL && galloc->w_types != NULL && galloc->w_wire != NULL);
        galloc->w_cap = graph->n_nodes;
    }

    uint64_t sig = 0xcbf29ce484222325ULL;
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int32_t * w = galloc->w_wire + i * GGML_GALLOCR_WIRE;

        galloc->w_ops[i]   = (uint8_t) node->op;
        galloc->w_types[i] = (uint8_t) node->type;
        w[0] = galloc_owned(node) ? 1 : 0;
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            w[1 + j] = galloc_pos(galloc, node->src[j]);
        }

        sig = (sig ^ galloc->w_ops[i]) * 0x100000001b3ULL;
        sig = (sig ^ galloc->w_types[i]) * 0x100000001b3ULL;
        for (int j = 0; j < GGML_GALLOCR_WIRE; j++) {
            sig = (sig ^ (uint32_t) w[j]) * 0x100000001b3ULL;
        }
    }
    for (int k = 0; k < graph->n_leafs; k++) {
        struct ggml_tensor * leaf = graph->leafs[k];
        sig = (sig ^ (uint8_t) leaf->type) * 0x100000001b3ULL;
        sig = (sig ^ (uint32_t) (galloc_owned(leaf) ? 1 : 0)) * 0x100000001b3ULL;
    }

    return sig;
}

// why a plan did not serve a graph (GGML_GALLOCR_DEBUG_PLAN): the first difference, or NULL
struct galloc_miss {
    int         node;     // position in the graph, -1: none
    const char * tensor;  // its name
    char        reason[128];
};

static void galloc_miss_note(struct galloc_miss * miss, int i, const char * name, const char * fmt, ...) {
    if (miss == NULL || miss->reason[0] != '\0') {
        return;
    }
    miss->node  = i;
    miss->tensor = name;
    va_list args;
    va_start(args, fmt);
    vsnprintf(miss->reason, sizeof(miss->reason), fmt, args);
    va_end(args);
}

static bool galloc_same_wiring(const struct ggml_gallocr_plan * plan, ggml_gallocr_t galloc, struct ggml_cgraph * graph,
        uint64_t sig, struct galloc_miss * miss) {
    if (plan->n_nodes != graph->n_nodes || plan->n_leafs != graph->n_leafs) {
        galloc_miss_note(miss, -1, "", "graph has %d nodes and %d leafs, the plan %d and %d",
                graph->n_nodes, graph->n_leafs, plan->n_nodes, plan->n_leafs);
        return false;
    }
    if (plan->sig != sig || memcmp(plan->ops, galloc->w_ops, graph->n_nodes) != 0 ||
            memcmp(plan->types, galloc->w_types, graph->n_nodes) != 0 ||
            memcmp(plan->wire, galloc->w_wire, graph->n_nodes * GGML_GALLOCR_WIRE * sizeof(int32_t)) != 0) {
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (plan->ops[i] != galloc->w_ops[i] || plan->types[i] != galloc->w_types[i] ||
                    memcmp(plan->wire + i * GGML_GALLOCR_WIRE, galloc->w_wire + i * GGML_GALLOCR_WIRE,
                        GGML_GALLOCR_WIRE * sizeof(int32_t)) != 0) {
                galloc_miss_note(miss, i, node->name, "wiring differs: %s here, the plan has %s",
                        ggml_op_name((enum ggml_op) galloc->w_ops[i]), ggml_op_name((enum ggml_op) plan->ops[i]));
                break;
            }
        }
        if (miss != NULL && miss->reason[0] == '\0') {
            galloc_miss_note(miss, -1, "", "the leafs differ");
        }
        return false;
    }
    return true;
}

// the plan this graph can be allocated from: same wiring, the buffer assignments the scheduler gives it now, and
// room for every tensor. The wiring of the graph must be in the scratch arrays.
static bool galloc_plan_matches(ggml_gallocr_t galloc, struct ggml_gallocr_plan * plan, struct ggml_cgraph * graph,
        const int * node_buffer_ids, const int * leaf_buffer_ids, uint64_t sig, struct galloc_miss * miss) {
    if (!galloc_same_wiring(plan, galloc, graph, sig, miss)) {
        return false;
    }

    // without the caller's assignment a plan's buffers are taken as they are
    const bool check_node = node_buffer_ids != NULL;
    const bool check_leaf = leaf_buffer_ids != NULL;

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * na = &plan->node_allocs[i];

        // placed by the plan: still to be placed now, or already placed by an earlier allocation of this graph
        if (galloc_owned(node) && node->data == NULL) {
            const int bid = na->dst.buffer_id;
            // no buffer: reserved without allocating (ggml_gallocr_reserve_n_size), or the buffer is gone
            if (bid < 0 || galloc->buffers[bid] == NULL) {
                return false;
            }
            // an op that runs in place takes its parent's buffer, whichever backend runs it
            const int bid_now = check_node ? get_node_buffer_id(node_buffer_ids, i) : bid;
            if (bid < 0 || !galloc_same_buffer(galloc, bid_now, bid)) {
                galloc_miss_note(miss, i, node->name, "(%s) is placed in buffer %d here, %d in the plan",
                        ggml_op_name(node->op), bid_now, bid);
                return false;
            }
            if (ggml_backend_buft_get_alloc_size(galloc->bufts[bid], node) > na->dst.size_max) {
                galloc_miss_note(miss, i, node->name, "(%s) needs %zu bytes, the plan reserved %zu",
                        ggml_op_name(node->op), ggml_backend_buft_get_alloc_size(galloc->bufts[bid], node), na->dst.size_max);
                return false;
            }
        }

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL || !galloc_owned(src) || src->data != NULL) {
                continue;
            }

            const int bid = na->src[j].buffer_id;
            if (bid < 0 || galloc->buffers[bid] == NULL) {
                // the plan holds no place for it
                galloc_miss_note(miss, i, src->name, "(%s) is a source the plan holds no place for", ggml_op_name(src->op));
                return false;
            }
            if (check_node) {
                // the buffer of this source in the graph at hand
                const int32_t pos = galloc->w_wire[i * GGML_GALLOCR_WIRE + 1 + j];
                int src_bid = -1;
                if (pos >= 0) {
                    src_bid = get_node_buffer_id(node_buffer_ids, pos);
                } else if (pos != GGML_GALLOCR_POS_NONE) {
                    src_bid = check_leaf ? get_node_buffer_id(leaf_buffer_ids, -1 - pos) : bid;
                }
                if (!galloc_same_buffer(galloc, src_bid, bid)) {
                    galloc_miss_note(miss, i, src->name, "(%s) is placed in buffer %d here, %d in the plan",
                            ggml_op_name(src->op), src_bid, bid);
                    return false;
                }
            }
            if (ggml_backend_buft_get_alloc_size(galloc->bufts[bid], src) > na->src[j].size_max) {
                galloc_miss_note(miss, i, src->name, "(%s) needs %zu bytes, the plan reserved %zu",
                        ggml_op_name(src->op), ggml_backend_buft_get_alloc_size(galloc->bufts[bid], src), na->src[j].size_max);
                return false;
            }
        }
    }

    for (int k = 0; k < graph->n_leafs; k++) {
        struct ggml_tensor * leaf = graph->leafs[k];
        struct leaf_alloc * la = &plan->leaf_allocs[k];

        if (galloc_owned(leaf) && leaf->data == NULL) {
            const int bid = la->leaf.buffer_id;
            if (bid < 0 || galloc->buffers[bid] == NULL) {
                return false;
            }
            const int bid_now = check_leaf ? get_node_buffer_id(leaf_buffer_ids, k) : bid;
            if (bid < 0 || !galloc_same_buffer(galloc, bid_now, bid)) {
                galloc_miss_note(miss, -2 - k, leaf->name, "is placed in buffer %d here, %d in the plan", bid_now, bid);
                return false;
            }
            if (ggml_backend_buft_get_alloc_size(galloc->bufts[bid], leaf) > la->leaf.size_max) {
                galloc_miss_note(miss, -2 - k, leaf->name, "(leaf) needs %zu bytes, the plan reserved %zu",
                        ggml_backend_buft_get_alloc_size(galloc->bufts[bid], leaf), la->leaf.size_max);
                return false;
            }
        }
    }

    return true;
}

// the first plan (most recently used first) that serves the graph and its buffer assignments, moved to the front;
// NULL if there is none, which includes every graph larger than any reserved one
static struct ggml_gallocr_plan * galloc_find_plan(ggml_gallocr_t galloc, struct ggml_cgraph * graph,
        const int * node_buffer_ids, const int * leaf_buffer_ids) {
    size_t min_hash_size = graph->n_nodes + graph->n_leafs;
    if (galloc->hash_set.size < min_hash_size + min_hash_size / 4) {
        return NULL;
    }

    // index the nodes and leafs for the source positions
    ggml_hash_set_reset(&galloc->hash_set);
    for (int i = 0; i < graph->n_nodes; i++) {
        galloc->hash_index[ggml_hash_insert(&galloc->hash_set, graph->nodes[i])] = i;
    }
    for (int k = 0; k < graph->n_leafs; k++) {
        galloc->hash_index[ggml_hash_insert(&galloc->hash_set, graph->leafs[k])] = -1 - k;
    }

    const uint64_t sig = galloc_wire(galloc, graph);

    struct ggml_gallocr_plan * match = NULL;
    for (int p = 0; p < galloc->n_plans; p++) {
        if (galloc_plan_matches(galloc, &galloc->plans[p], graph, node_buffer_ids, leaf_buffer_ids, sig, NULL)) {
            struct ggml_gallocr_plan plan = galloc->plans[p];
            memmove(&galloc->plans[1], &galloc->plans[0], p * sizeof(struct ggml_gallocr_plan));
            galloc->plans[0] = plan;
            match = &galloc->plans[0];
            break;
        }
    }

    // GGML_GALLOCR_DEBUG_PLAN=1: why each plan of the same size did not serve this graph
    static int debug_plan = -1;
    if (debug_plan < 0) {
        const char * env = getenv("GGML_GALLOCR_DEBUG_PLAN");
        debug_plan = env ? atoi(env) : 0;
    }
    if (match == NULL && debug_plan > 1) {
        fprintf(stderr, "galloc-plan: graph of %d nodes, %d leafs, sig %016llx; plans:", graph->n_nodes, graph->n_leafs,
                (unsigned long long) sig);
        for (int p = 0; p < galloc->n_plans; p++) {
            fprintf(stderr, " [%d: %d nodes, %d leafs, sig %016llx]", p, galloc->plans[p].n_nodes, galloc->plans[p].n_leafs,
                    (unsigned long long) galloc->plans[p].sig);
        }
        fprintf(stderr, "\n");
    }
    if (match == NULL && debug_plan) {
        for (int p = 0; p < galloc->n_plans; p++) {
            struct ggml_gallocr_plan * plan = &galloc->plans[p];
            if (plan->n_nodes != graph->n_nodes || plan->n_leafs != graph->n_leafs) {
                continue;
            }
            struct galloc_miss miss = { -1, "", "" };
            galloc_plan_matches(galloc, plan, graph, node_buffer_ids, leaf_buffer_ids, sig, &miss);
            fprintf(stderr, "galloc-plan: graph of %d nodes '%s' [%lld,%lld] fits no plan: plan %d: %s (at %d, '%s')\n",
                    graph->n_nodes, graph->nodes[0]->name, (long long) graph->nodes[0]->ne[0], (long long) graph->nodes[0]->ne[1],
                    p, miss.reason, miss.node, miss.tensor);
        }
    }

    return match;
}

// record the layout of the graph just packed in the hash table in a plan. A plan reserved for the same wiring
// serves this graph already when it has its buffer assignments and room for it: then it stays as it is (a
// narrower graph of the same wiring must not shrink it). Otherwise the layout goes into the least recently used
// plan of that wiring, or a new one in place of the least recently used plan.
static struct ggml_gallocr_plan * galloc_plan_for(ggml_gallocr_t galloc, struct ggml_cgraph * graph,
        const int * node_buffer_ids, const int * leaf_buffer_ids, bool * served) {
    // every tensor is in the hash table after the packing; only the positions of nodes and leafs are defined
    for (size_t i = 0; i < galloc->hash_set.size; i++) {
        galloc->hash_index[i] = GGML_GALLOCR_POS_NONE;
    }
    for (int i = 0; i < graph->n_nodes; i++) {
        galloc->hash_index[ggml_hash_find_or_insert(&galloc->hash_set, graph->nodes[i])] = i;
    }
    for (int k = 0; k < graph->n_leafs; k++) {
        galloc->hash_index[ggml_hash_find_or_insert(&galloc->hash_set, graph->leafs[k])] = -1 - k;
    }

    const uint64_t sig = galloc_wire(galloc, graph);

    int idx = -1;
    for (int p = galloc->n_plans - 1; p >= 0; p--) {
        if (!galloc_same_wiring(&galloc->plans[p], galloc, graph, sig, NULL)) {
            continue;
        }
        if (galloc_plan_matches(galloc, &galloc->plans[p], graph, node_buffer_ids, leaf_buffer_ids, sig, NULL)) {
            // served as it is: most recently used from here on
            if (p > 0) {
                struct ggml_gallocr_plan plan = galloc->plans[p];
                memmove(&galloc->plans[1], &galloc->plans[0], p * sizeof(struct ggml_gallocr_plan));
                galloc->plans[0] = plan;
            }
            *served = true;
            return &galloc->plans[0];
        }
        idx = p;
    }

    if (idx < 0) {
        idx = galloc->n_plans < galloc->max_plans ? galloc->n_plans++ : galloc->max_plans - 1;
        galloc_plan_release(&galloc->plans[idx]);
    } else if (idx > 0) {
        struct ggml_gallocr_plan plan = galloc->plans[idx];
        memmove(&galloc->plans[1], &galloc->plans[0], idx * sizeof(struct ggml_gallocr_plan));
        galloc->plans[0] = plan;
        idx = 0;
    }

    struct ggml_gallocr_plan * plan = &galloc->plans[idx];
    if (!galloc_plan_fit(plan, graph->n_nodes, graph->n_leafs)) {
        galloc_plan_release(plan);
        GGML_LOG_ERROR("%s: failed to allocate plan for a graph of %d nodes\n", __func__, graph->n_nodes);
        return NULL;
    }
    plan->sig = sig;
    memcpy(plan->ops,   galloc->w_ops,   graph->n_nodes);
    memcpy(plan->types, galloc->w_types, graph->n_nodes);
    memcpy(plan->wire,  galloc->w_wire,  graph->n_nodes * GGML_GALLOCR_WIRE * sizeof(int32_t));

    return plan;
}

static struct ggml_gallocr_buf_pool * ggml_gallocr_buf_pool_new(int n_bufs) {
    struct ggml_gallocr_buf_pool * pool = (struct ggml_gallocr_buf_pool *)calloc(1, sizeof(struct ggml_gallocr_buf_pool));
    GGML_ASSERT(pool != NULL);

    pool->buffers = calloc(n_bufs, sizeof(struct vbuffer *));
    GGML_ASSERT(pool->buffers != NULL);

    pool->n_buffers = n_bufs;
    pool->n_users   = 1;

    return pool;
}

static void ggml_gallocr_buf_pool_release(struct ggml_gallocr_buf_pool * pool) {
    if (--pool->n_users > 0) {
        return;
    }
    for (int i = 0; i < pool->n_buffers; i++) {
        // skip if already freed
        bool freed = false;
        for (int j = 0; j < i; j++) {
            if (pool->buffers[j] == pool->buffers[i]) {
                freed = true;
                break;
            }
        }
        if (!freed) {
            ggml_vbuffer_free(pool->buffers[i]);
        }
    }
    free(pool->buffers);
    free(pool);
}

bool ggml_gallocr_buf_pool_shared(ggml_gallocr_t galloc) {
    return galloc->pool->n_users > 1;
}

ggml_gallocr_t ggml_gallocr_new_n(ggml_backend_buffer_type_t * bufts, int n_bufs) {
    ggml_gallocr_t galloc = (ggml_gallocr_t)calloc(1, sizeof(struct ggml_gallocr));
    GGML_ASSERT(galloc != NULL);

    galloc->bufts = calloc(n_bufs, sizeof(ggml_backend_buffer_type_t));
    GGML_ASSERT(galloc->bufts != NULL);

    galloc->pool = ggml_gallocr_buf_pool_new(n_bufs);
    galloc->buffers = galloc->pool->buffers;
    galloc->alloc_gen = UINT64_MAX;

    galloc->buf_tallocs = calloc(n_bufs, sizeof(struct ggml_dyn_tallocr *));
    GGML_ASSERT(galloc->buf_tallocs != NULL);

    galloc->max_plans = 1;
    galloc->plans = (struct ggml_gallocr_plan *)calloc(1, sizeof(struct ggml_gallocr_plan));
    GGML_ASSERT(galloc->plans != NULL);

    for (int i = 0; i < n_bufs; i++) {
        galloc->bufts[i] = bufts[i];

        // check if the same buffer type is used multiple times and reuse the same allocator
        for (int j = 0; j < i; j++) {
            if (bufts[i] == bufts[j]) {
                galloc->buf_tallocs[i] = galloc->buf_tallocs[j];
                break;
            }
        }

        if (galloc->buf_tallocs[i] == NULL) {
            size_t alignment = ggml_backend_buft_get_alignment(bufts[i]);
            size_t max_size = ggml_backend_buft_get_max_size(bufts[i]);
            galloc->buf_tallocs[i] = ggml_dyn_tallocr_new(alignment, max_size);
        }
    }
    galloc->n_buffers = n_bufs;

    return galloc;
}

ggml_gallocr_t ggml_gallocr_new(ggml_backend_buffer_type_t buft) {
    return ggml_gallocr_new_n(&buft, 1);
}

ggml_gallocr_t ggml_gallocr_new_child(ggml_gallocr_t parent) {
    ggml_gallocr_t galloc = ggml_gallocr_new_n(parent->bufts, parent->n_buffers);

    ggml_gallocr_buf_pool_release(galloc->pool);

    galloc->pool = parent->pool;
    galloc->pool->n_users++;
    galloc->buffers = galloc->pool->buffers;

    return galloc;
}

bool ggml_gallocr_can_reuse(ggml_gallocr_t galloc) {
    return galloc->alloc_gen == galloc->pool->gen;
}

void ggml_gallocr_free(ggml_gallocr_t galloc) {
    if (galloc == NULL) {
        return;
    }

    if (galloc->pool != NULL) {
        ggml_gallocr_buf_pool_release(galloc->pool);
    }

    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buf_tallocs != NULL) {
            // skip if already freed
            bool freed = false;
            for (int j = 0; j < i; j++) {
                if (galloc->buf_tallocs[j] == galloc->buf_tallocs[i]) {
                    freed = true;
                    break;
                }
            }
            if (!freed) {
                ggml_dyn_tallocr_free(galloc->buf_tallocs[i]);
            }
        }
    }

    ggml_hash_set_free(&galloc->hash_set);
    free(galloc->hash_values);
    free(galloc->hash_index);
    for (int i = 0; i < galloc->n_plans; i++) {
        galloc_plan_release(&galloc->plans[i]);
    }
    free(galloc->plans);
    free(galloc->w_ops);
    free(galloc->w_types);
    free(galloc->w_wire);
    free(galloc->bufts);
    free(galloc->buf_tallocs);
    free(galloc);
}

void ggml_gallocr_set_max_plans(ggml_gallocr_t galloc, int max_plans) {
    GGML_ASSERT(galloc != NULL);
    max_plans = MAX(max_plans, 1);

    if (max_plans == galloc->max_plans) {
        return;
    }

    // keep the most recently used plans
    for (int i = max_plans; i < galloc->n_plans; i++) {
        galloc_plan_release(&galloc->plans[i]);
    }
    galloc->n_plans = MIN(galloc->n_plans, max_plans);

    struct ggml_gallocr_plan * plans = (struct ggml_gallocr_plan *)calloc(max_plans, sizeof(struct ggml_gallocr_plan));
    GGML_ASSERT(plans != NULL);
    memcpy(plans, galloc->plans, galloc->n_plans * sizeof(struct ggml_gallocr_plan));
    free(galloc->plans);
    galloc->plans = plans;
    galloc->max_plans = max_plans;
}

int ggml_gallocr_get_max_plans(ggml_gallocr_t galloc) {
    GGML_ASSERT(galloc != NULL);
    return galloc->max_plans;
}

typedef struct ggml_gallocr * ggml_gallocr_t;

static struct hash_node * ggml_gallocr_hash_get(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    size_t i = ggml_hash_find_or_insert(&galloc->hash_set, t);
    return &galloc->hash_values[i];
}

static bool ggml_gallocr_is_own(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    return ggml_gallocr_hash_get(galloc, t)->allocated;
}

static bool ggml_gallocr_is_allocated(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    return t->data != NULL // tensor data already set externally
        || t->buffer // tensor on external buffer (but not yet allocated)
        || ggml_gallocr_is_own(galloc, t); // tensor will be allocated by galloc
}

// free the extra space at the end if the new tensor is smaller
static void ggml_gallocr_free_extra_space(ggml_gallocr_t galloc, struct ggml_tensor * node, struct ggml_tensor * parent) {
    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
    struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);

    size_t parent_size = ggml_backend_buft_get_alloc_size(galloc->bufts[p_hn->buffer_id], parent);
    size_t node_size = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], node);

    GGML_ASSERT(parent_size >= node_size);

    // note: we want after the freeing the chunks to continue to be aligned
    struct ggml_dyn_tallocr * p_alloc = galloc->buf_tallocs[p_hn->buffer_id];
    parent_size = aligned_offset(NULL, parent_size, p_alloc->alignment);
    node_size = aligned_offset(NULL, node_size, p_alloc->alignment);

    if (parent_size > node_size) {
        struct buffer_address p_addr = p_hn->addr;
        p_addr.offset += node_size;
        size_t extra_size = parent_size - node_size;
        AT_PRINTF("freeing extra %zu bytes from parent %s for %s\n", extra_size, parent->name, node->name);
        ggml_dyn_tallocr_free_bytes(p_alloc, p_addr, extra_size);
    }
}

static void ggml_gallocr_allocate_node(ggml_gallocr_t galloc, struct ggml_tensor * node, int buffer_id) {
    GGML_ASSERT(buffer_id >= 0);
    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);

    if (!ggml_gallocr_is_allocated(galloc, node) && !ggml_impl_is_view(node)) {
        hn->allocated = true;
        assert(hn->addr.offset == 0);

        // try to reuse a parent's buffer (inplace)
        if (ggml_op_can_inplace(node->op)) {
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                struct ggml_tensor * parent = node->src[i];
                if (parent == NULL) {
                    continue;
                }

                // if the node's data is external, then we cannot re-use it
                if (!ggml_gallocr_is_own(galloc, parent)) {
                    AT_PRINTF("not reusing parent %s for %s as %p is external\n", parent->name, node->name, parent->data);
                    continue;
                }

                // outputs cannot be reused
                if (parent->flags & GGML_TENSOR_FLAG_OUTPUT || (parent->view_src != NULL && parent->view_src->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    AT_PRINTF("not reusing parent %s for %s as it is an output\n", parent->name, node->name);
                    continue;
                }

                if (!ggml_are_same_layout(node, parent)) {
                    AT_PRINTF("not reusing parent %s for %s as layouts are different\n", parent->name, node->name);
                    continue;
                }

                struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);
                if (p_hn->n_children == 1 && p_hn->n_views == 0) {
                    if (ggml_impl_is_view(parent)) {
                        struct ggml_tensor * view_src = parent->view_src;
                        struct hash_node * view_src_hn = ggml_gallocr_hash_get(galloc, view_src);
                        if (view_src_hn->n_views == 1 && view_src_hn->n_children == 0 && view_src->data == parent->data) {
                            AT_PRINTF("reusing view parent %s (%s) for %s\n", parent->name, view_src->name, node->name);
                            assert(view_src_hn->addr.chunk == p_hn->addr.chunk && view_src_hn->addr.offset == p_hn->addr.offset);
                            hn->buffer_id = p_hn->buffer_id;
                            hn->addr = p_hn->addr;
                            p_hn->allocated = false; // avoid freeing the parent
                            view_src_hn->allocated = false;
                            ggml_gallocr_free_extra_space(galloc, node, view_src);
                            return;
                        }
                    } else {
                        AT_PRINTF("reusing parent %s for %s\n", parent->name, node->name);
                        hn->buffer_id = p_hn->buffer_id;
                        hn->addr = p_hn->addr;
                        p_hn->allocated = false; // avoid freeing the parent
                        ggml_gallocr_free_extra_space(galloc, node, parent);
                        return;
                    }
                }
            }
        }
        // allocate tensor from the buffer
        struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[buffer_id];
        ggml_backend_buffer_type_t buft = galloc->bufts[buffer_id];
        size_t size = ggml_backend_buft_get_alloc_size(buft, node);
        hn->buffer_id = buffer_id;
        hn->addr = ggml_dyn_tallocr_alloc(alloc, size, node);
    }
}

static void ggml_gallocr_free_node(ggml_gallocr_t galloc, struct ggml_tensor * node) {
    // graph outputs are never freed
    if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
        AT_PRINTF("not freeing output %s\n", node->name);
        return;
    }

    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
    int buffer_id = hn->buffer_id;
    struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[buffer_id];
    ggml_backend_buffer_type_t buft = galloc->bufts[buffer_id];
    size_t size = ggml_backend_buft_get_alloc_size(buft, node);

    AT_PRINTF("%s: freeing %s at {chunk=%d, offset=%zu} (%zu bytes) - n_free_blocks = %d\n",
        __func__, node->name, hn->addr.chunk, hn->addr.offset, size, alloc->chunks[hn->addr.chunk]->n_free_blocks);
#ifdef GGML_ALLOCATOR_DEBUG
    remove_allocated_tensor(alloc, hn->addr, node);
#endif

    ggml_dyn_tallocr_free_bytes(alloc, hn->addr, size);
    hn->allocated = false;
}

static void ggml_gallocr_alloc_graph_impl(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    // clear hash tables
    ggml_hash_set_reset(&galloc->hash_set);
    memset(galloc->hash_values, 0, sizeof(struct hash_node) * galloc->hash_set.size);

    // allocate leafs
    // these may be tensors that the application is not using in the graph, but may still want to allocate for other purposes
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        ggml_gallocr_allocate_node(galloc, leaf, get_node_buffer_id(leaf_buffer_ids, i));
    }

    // count number of children and views
    // allocate other graph inputs and leafs first to avoid overwriting them
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];

        // TODO: better way to add external dependencies
        // GGML_OP_NONE does not appear normally in the graph nodes, but is used by ggml-backend to add dependencies to
        // control when some tensors are allocated and freed. in this case, the dependencies are in `src`, but the node
        // itself is never used and should not be considered a dependency
        if (ggml_impl_is_view(node) && node->op != GGML_OP_NONE) {
            struct ggml_tensor * view_src = node->view_src;
            ggml_gallocr_hash_get(galloc, view_src)->n_views += 1;
        }

        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            ggml_gallocr_allocate_node(galloc, graph->nodes[i], get_node_buffer_id(node_buffer_ids, i));
        }

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }

            ggml_gallocr_hash_get(galloc, src)->n_children += 1;

            // allocate explicit inputs
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                ggml_gallocr_allocate_node(galloc, src, get_node_buffer_id(node_buffer_ids, i));
            }
        }
    }

    // allocate tensors
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int buffer_id = get_node_buffer_id(node_buffer_ids, i);

        // allocate parents (only leafs need to be allocated at this point)
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            ggml_gallocr_allocate_node(galloc, parent, buffer_id);
        }

        // allocate node
        ggml_gallocr_allocate_node(galloc, node, buffer_id);

        AT_PRINTF("exec: %s (%s) <= ", ggml_op_desc(node), node->name);
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            AT_PRINTF("%s", parent->name);
            if (j < GGML_MAX_SRC - 1 && node->src[j + 1] != NULL) {
                AT_PRINTF(", ");
            }
        }
        AT_PRINTF("\n");

        // update parents
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);
            p_hn->n_children -= 1;

            AT_PRINTF("parent %s: %d children, %d views, allocated: %d\n",
                parent->name, p_hn->n_children, p_hn->n_views, p_hn->allocated);

            if (p_hn->n_children == 0 && p_hn->n_views == 0) {
                if (ggml_impl_is_view(parent)) {
                    struct ggml_tensor * view_src = parent->view_src;
                    struct hash_node * view_src_hn = ggml_gallocr_hash_get(galloc, view_src);
                    view_src_hn->n_views -= 1;
                    AT_PRINTF("view_src %s: %d children, %d views\n",
                        view_src->name, view_src_hn->n_children, view_src_hn->n_views);
                    if (view_src_hn->n_views == 0 && view_src_hn->n_children == 0 && view_src_hn->allocated) {
                        ggml_gallocr_free_node(galloc, view_src);
                    }
                }
                else if (p_hn->allocated) {
                    ggml_gallocr_free_node(galloc, parent);
                }
            }
            AT_PRINTF("\n");
        }
    }
}

static bool ggml_gallocr_reserve_n_impl(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, bool no_alloc) {
    size_t min_hash_size = graph->n_nodes + graph->n_leafs;
    // add 25% margin to avoid hash collisions
    min_hash_size += min_hash_size / 4;

    // initialize hash table
    if (galloc->hash_set.size < min_hash_size) {
        ggml_hash_set_free(&galloc->hash_set);
        galloc->hash_set = ggml_hash_set_new(min_hash_size);
        GGML_ASSERT(galloc->hash_set.keys != NULL);

        free(galloc->hash_values);
        galloc->hash_values = malloc(sizeof(struct hash_node) * galloc->hash_set.size);
        GGML_ASSERT(galloc->hash_values != NULL);

        free(galloc->hash_index);
        galloc->hash_index = malloc(sizeof(int32_t) * galloc->hash_set.size);
        GGML_ASSERT(galloc->hash_index != NULL);
    }

    // reset allocators
    for (int i = 0; i < galloc->n_buffers; i++) {
        ggml_dyn_tallocr_reset(galloc->buf_tallocs[i]);
    }

    // allocate in hash table
    ggml_gallocr_alloc_graph_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids);

    // the plan that takes the layout; one that serves the graph already keeps it
    bool served = false;
    struct ggml_gallocr_plan * plan = galloc_plan_for(galloc, graph, node_buffer_ids, leaf_buffer_ids, &served);
    if (plan == NULL) {
        return false;
    }
    if (served) {
        return true;
    }

    // set the node_allocs from the hash table
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &plan->node_allocs[i];
        if (node->view_src || node->data) {
            node_alloc->dst.buffer_id = -1;
            node_alloc->dst.addr = GGML_BUFFER_ADDRESS_INVALID;
            node_alloc->dst.size_max = 0;
        } else {
            struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
            node_alloc->dst.buffer_id = hn->buffer_id;
            node_alloc->dst.addr = hn->addr;
            node_alloc->dst.size_max  = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], node);
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (!src || src->view_src || src->data) {
                node_alloc->src[j].buffer_id = -1;
                node_alloc->src[j].addr = GGML_BUFFER_ADDRESS_INVALID;
                node_alloc->src[j].size_max = 0;
            } else {
                struct hash_node * hn = ggml_gallocr_hash_get(galloc, src);
                node_alloc->src[j].buffer_id = hn->buffer_id;
                node_alloc->src[j].addr = hn->addr;
                node_alloc->src[j].size_max = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], src);
            }
        }
    }
    for (int k = 0; k < graph->n_leafs; k++) {
        struct ggml_tensor * leaf = graph->leafs[k];
        struct leaf_alloc * leaf_alloc = &plan->leaf_allocs[k];
        if (leaf->view_src || leaf->data) {
            leaf_alloc->leaf.buffer_id = -1;
            leaf_alloc->leaf.addr = GGML_BUFFER_ADDRESS_INVALID;
            leaf_alloc->leaf.size_max = 0;
        } else {
            struct hash_node * hn = ggml_gallocr_hash_get(galloc, leaf);
            leaf_alloc->leaf.buffer_id = hn->buffer_id;
            leaf_alloc->leaf.addr = hn->addr;
            leaf_alloc->leaf.size_max = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], leaf);
        }
    }

    // reallocate buffers if needed. A chunk grows to the largest size any plan needs and is never shrunk, so the
    // layouts of the other plans stay within the buffers.
    for (int i = 0; i < galloc->n_buffers; i++) {
        // if the buffer type is used multiple times, we reuse the same buffer
        for (int j = 0; j < i; j++) {
            if (galloc->buf_tallocs[j] == galloc->buf_tallocs[i]) {
                galloc->buffers[i] = galloc->buffers[j];
                break;
            }
        }

        struct ggml_dyn_tallocr * ta = galloc->buf_tallocs[i];
        struct vbuffer * buf = galloc->buffers[i];

        // even if there are no tensors allocated in this buffer, we still need to allocate it to initialize views
        const bool shared = ggml_gallocr_buf_pool_shared(galloc);
        const bool keep   = galloc->max_plans > 1 || shared;
        const int  n_old = buf ? ggml_vbuffer_n_chunks(buf) : 0;
        const int  n_new = keep ? MAX(n_old, ta->n_chunks) : ta->n_chunks;
        size_t chunk_sizes[GGML_VBUFFER_MAX_CHUNKS] = { 0 };
        bool realloc = buf == NULL;
        size_t new_size = 0;
        for (int c = 0; c < n_new; c++) {
            const size_t cur = c < n_old ? ggml_vbuffer_chunk_size(buf, c) : 0;
            const size_t need = ggml_dyn_tallocr_max_size(ta, c);
            chunk_sizes[c] = keep ? MAX(cur, need) : need;
            new_size += chunk_sizes[c];
            if (chunk_sizes[c] > cur) {
                realloc = true;
            }
        }
        if (realloc && shared && no_alloc) {
            // only measuring, keep the buffer of the other allocators
            realloc = false;
        }
        if (realloc) {
#ifndef NDEBUG
            if (buf != NULL && ggml_vbuffer_size(buf) > 0) {
                GGML_LOG_DEBUG("%s: reallocating %s buffer from size %.02f MiB to %.02f MiB\n",
                        __func__, ggml_backend_buft_name(galloc->bufts[i]), ggml_vbuffer_size(buf) / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
            }
#endif
            ggml_vbuffer_free(galloc->buffers[i]);
            galloc->buffers[i] = NULL;
            // the tensors allocated in the old buffer are no longer valid
            galloc->pool->gen++;
            if (!no_alloc) {
                galloc->buffers[i] = ggml_vbuffer_alloc(galloc->bufts[i], ta, chunk_sizes, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
                if (galloc->buffers[i] == NULL) {
                    GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(galloc->bufts[i]), new_size);
                    return false;
                }
            }
        }
    }

    return true;
}

void ggml_gallocr_reserve_n_size(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, size_t * sizes) {
    GGML_ASSERT(ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ true));
    for (int i = 0; i < galloc->n_buffers; i++) {
        sizes[i] = 0;
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            sizes[i] += galloc->buf_tallocs[i]->chunks[c]->max_size;
        }
    }
}

bool ggml_gallocr_reserve_n(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    return ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ false);
}

bool ggml_gallocr_reserve(ggml_gallocr_t galloc, struct ggml_cgraph *graph) {
    return ggml_gallocr_reserve_n(galloc, graph, NULL, NULL);
}

static void ggml_gallocr_init_tensor(ggml_gallocr_t galloc, struct ggml_tensor * tensor, struct tensor_alloc * tensor_alloc) {
    int buffer_id = tensor_alloc->buffer_id;
    assert(tensor->data || tensor->view_src || ggml_backend_buft_get_alloc_size(galloc->bufts[buffer_id], tensor) <= tensor_alloc->size_max);

    if (tensor->view_src != NULL) {
        if (tensor->buffer == NULL) {
            assert(tensor_alloc->addr.offset == SIZE_MAX);
            if (tensor->view_src->buffer == NULL) {
                // this tensor was allocated without ggml-backend
                return;
            }
            ggml_backend_view_init(tensor);
        }
    } else {
        if (tensor->data == NULL) {
            assert(tensor_alloc->addr.offset != SIZE_MAX);
            assert(ggml_backend_buft_get_alloc_size(galloc->bufts[buffer_id], tensor) <= tensor_alloc->size_max);
            ggml_vbuffer_tensor_alloc(galloc->buffers[buffer_id], tensor, tensor_alloc->addr);
        } else {
            if (tensor->buffer == NULL) {
                // this tensor was allocated without ggml-backend
                return;
            }
        }
    }
}

bool ggml_gallocr_alloc_graph_n(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    struct ggml_gallocr_plan * plan = galloc_find_plan(galloc, graph, node_buffer_ids, leaf_buffer_ids);

    if (plan == NULL) {
        if (galloc->n_buffers != 1) {
            // cannot reallocate a multi-buffer graph automatically, reserve first
            return false;
        }
        // single buffer: lay the graph out, the buffers grow as needed
        if (!ggml_gallocr_reserve_n(galloc, graph, node_buffer_ids, leaf_buffer_ids)) {
            return false;
        }
        // the reserve puts a new layout after the plans it keeps, so plans[0] can be another graph's plan
        plan = galloc_find_plan(galloc, graph, node_buffer_ids, leaf_buffer_ids);
        if (plan == NULL) {
            return false;
        }
    }

    // reset buffers
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers[i] != NULL) {
            ggml_vbuffer_reset(galloc->buffers[i]);
            if (ggml_gallocr_buf_pool_shared(galloc) && ggml_vbuffer_has_reset(galloc->buffers[i])) {
                // the reset also freed the state of the tensors of the other allocators
                galloc->pool->gen++;
            }
        }
    }
    galloc->alloc_gen = galloc->pool->gen;

    // allocate the graph tensors from the plan
    // leafs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        struct leaf_alloc * leaf_alloc = &plan->leaf_allocs[i];
        ggml_gallocr_init_tensor(galloc, leaf, &leaf_alloc->leaf);
    }
    // nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &plan->node_allocs[i];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            ggml_gallocr_init_tensor(galloc, src, &node_alloc->src[j]);
        }
        ggml_gallocr_init_tensor(galloc, node, &node_alloc->dst);
    }

    return true;
}

bool ggml_gallocr_alloc_graph(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    return ggml_gallocr_alloc_graph_n(galloc, graph, NULL, NULL);
}

// halo-hybrid (diagnostic): fill every allocated compute buffer with `value` (GGML_SCHED_ZERO_BUFFERS); a result that
// changes with it reads memory before writing it
void ggml_gallocr_fill_buffers(ggml_gallocr_t galloc, uint8_t value, bool skip_remote) {
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers[i] == NULL) {
            continue;
        }
        bool dup = false;
        for (int j = 0; j < i; j++) {
            dup = dup || galloc->buffers[j] == galloc->buffers[i];
        }
        if (dup) {
            continue;
        }
        for (int c = 0; c < GGML_VBUFFER_MAX_CHUNKS; c++) {
            ggml_backend_buffer_t b = galloc->buffers[i]->chunks[c];
            if (b == NULL) {
                continue;
            }
            // an RPC buffer (the buffer-side form of ggml_backend_is_remote: its buffer type names start with "RPC")
            if (skip_remote && strncmp(ggml_backend_buffer_name(b), "RPC", 3) == 0) {
                continue;
            }
            ggml_backend_buffer_clear(b, value);
        }
    }
}

size_t ggml_gallocr_get_buffer_size(ggml_gallocr_t galloc, int buffer_id) {
    GGML_ASSERT(buffer_id >= 0 && buffer_id < galloc->n_buffers);

    if (galloc->buffers[buffer_id] == NULL) {
        return 0;
    }

    for (int i = 0; i < buffer_id; i++) {
        if (galloc->buffers[i] == galloc->buffers[buffer_id]) {
            // this buffer is the same as a previous one due to the same buffer type being used multiple times
            // only return the buffer size the first time it appears to avoid double counting
            return 0;
        }
    }

    return ggml_vbuffer_size(galloc->buffers[buffer_id]);
}

// utils

static void free_buffers(ggml_backend_buffer_t ** buffers, const size_t * n_buffers) {
    for (size_t i = 0; i < *n_buffers; i++) {
        ggml_backend_buffer_free((*buffers)[i]);
    }
    free(*buffers);
}

static bool alloc_tensor_range(struct ggml_context * ctx,
        struct ggml_tensor * first, struct ggml_tensor * last,
        ggml_backend_buffer_type_t buft, size_t size,
        ggml_backend_buffer_t ** buffers, size_t * n_buffers) {

    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, size);
    if (buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(buft), size);
        free_buffers(buffers, n_buffers);
        return false;
    }

    *buffers = realloc(*buffers, sizeof(ggml_backend_buffer_t) * (*n_buffers + 1));
    (*buffers)[(*n_buffers)++] = buffer;

    struct ggml_tallocr tallocr = ggml_tallocr_new(buffer);

    for (struct ggml_tensor * t = first; t != last; t = ggml_get_next_tensor(ctx, t)) {
        enum ggml_status status = GGML_STATUS_SUCCESS;
        if (t->data == NULL) {
            if (t->view_src == NULL) {
                status = ggml_tallocr_alloc(&tallocr, t);
            } else if (t->buffer == NULL) {
                status = ggml_backend_view_init(t);
            }
        } else {
            if (t->view_src != NULL && t->buffer == NULL) {
                // view of a pre-allocated tensor
                status = ggml_backend_view_init(t);
            }
        }
        if (status != GGML_STATUS_SUCCESS) {
            GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t->name);
            free_buffers(buffers, n_buffers);
            return false;
        }
    }

    return true;
}

static ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors_from_buft_impl(
        struct ggml_context * ctx, ggml_backend_buffer_type_t buft, size_t * nbytes_total, bool no_alloc) {
    GGML_ASSERT(ggml_get_no_alloc(ctx) == true);

    size_t alignment = ggml_backend_buft_get_alignment(buft);
    size_t max_size = ggml_backend_buft_get_max_size(buft);

    ggml_backend_buffer_t * buffers = NULL;
    size_t n_buffers = 0;
    *nbytes_total = 0;

    size_t cur_buf_size = 0;
    struct ggml_tensor * first = ggml_get_first_tensor(ctx);
    for (struct ggml_tensor * t = first; t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        size_t this_size = 0;
        if (t->data == NULL && t->view_src == NULL) {
            this_size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        }

        if (cur_buf_size > 0 && (cur_buf_size + this_size) > max_size) {
            // allocate tensors in the current buffer
            if (!no_alloc && !alloc_tensor_range(ctx, first, t, buft, cur_buf_size, &buffers, &n_buffers)) {
                return NULL;
            }
            first = t;
            *nbytes_total += cur_buf_size;
            cur_buf_size = this_size;
        } else {
            cur_buf_size += this_size;
        }
    }

    // allocate remaining tensors
    if (cur_buf_size > 0) {
        *nbytes_total += cur_buf_size;
        if (!no_alloc && !alloc_tensor_range(ctx, first, NULL, buft, cur_buf_size, &buffers, &n_buffers)) {
            return NULL;
        }
    }

    if (no_alloc) {
        return NULL;
    }

    if (n_buffers == 0) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: all tensors in the context are already allocated\n", __func__);
#endif
        GGML_ASSERT(!buffers);
        return NULL;
    }

    ggml_backend_buffer_t buffer;
    if (n_buffers == 1) {
        buffer = buffers[0];
    } else {
        buffer = ggml_backend_multi_buffer_alloc_buffer(buffers, n_buffers);
    }
    if (buffers) {
        free(buffers); // can be NULL if context is empty or no_alloc
    }
    return buffer;
}

size_t ggml_backend_alloc_ctx_tensors_from_buft_size(struct ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    size_t nbytes_total = 0;
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft_impl(ctx, buft, &nbytes_total, /*no_alloc=*/ true);
    GGML_ASSERT(!buf);
    return nbytes_total;
}

ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors_from_buft(struct ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    size_t nbytes_total = 0;
    if (ggml_backend_buft_is_meta(buft)) {
        return ggml_backend_meta_alloc_ctx_tensors_from_buft(ctx, buft);
    }
    return ggml_backend_alloc_ctx_tensors_from_buft_impl(ctx, buft, &nbytes_total, /*no_alloc =*/ false);
}

ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors(struct ggml_context * ctx, ggml_backend_t backend) {
    return ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_get_default_buffer_type(backend));
}
