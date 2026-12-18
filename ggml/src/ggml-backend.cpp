// Note: porting this file to C++ is a work in progress

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

#include "ggml-backend.h"
#include "ggml-env.h"   // halo-hybrid
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-impl.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <unordered_map>
#include <vector>

#ifdef __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#endif


// backend buffer type

const char * ggml_backend_buft_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_name(buft);
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_ASSERT(buft);
    if (size == 0) {
        // return a dummy buffer for zero-sized allocations
        return ggml_backend_buffer_init(buft, {}, NULL, 0);
    }
    return buft->iface.alloc_buffer(buft, size);
}

size_t ggml_backend_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_alignment(buft);
}

size_t ggml_backend_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    // get_max_size is optional, defaults to SIZE_MAX
    if (buft->iface.get_max_size) {
        return buft->iface.get_max_size(buft);
    }
    return SIZE_MAX;
}

size_t ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    GGML_ASSERT(buft);
    // get_alloc_size is optional, defaults to ggml_nbytes
    if (buft->iface.get_alloc_size) {
        size_t size = buft->iface.get_alloc_size(buft, tensor);
        assert(size >= ggml_nbytes(tensor));

        // [TAG_ALLOC_SIZE_EXPAND]
        // if you hit this assert, update ggml_backend_op_alloc_size_may_expand() accordingly
        GGML_ASSERT(size <= ggml_nbytes(tensor) ||
                    ggml_op_is_empty(tensor->op) ||
                    ggml_is_quantized(tensor->type) || // [TAG_ALLOC_SIZE_EXPAND]
                    ggml_op_alloc_size_may_expand(tensor->op));

        return size;
    }
    return ggml_nbytes(tensor);
}

bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    if (buft->iface.is_host) {
        return buft->iface.is_host(buft);
    }
    return false;
}

ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->device;
}

// backend buffer

ggml_backend_buffer_t ggml_backend_buffer_init(
               ggml_backend_buffer_type_t buft,
        struct ggml_backend_buffer_i      iface,
               void *                     context,
               size_t                     size) {
    ggml_backend_buffer_t buffer = new ggml_backend_buffer {
        /* .interface = */ iface,
        /* .buft      = */ buft,
        /* .context   = */ context,
        /* .size      = */ size,
        /* .usage     = */ GGML_BACKEND_BUFFER_USAGE_ANY
    };

    return buffer;
}

const char * ggml_backend_buffer_name(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_name(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer == NULL) {
        return;
    }

    if (buffer->iface.free_buffer != NULL) {
        buffer->iface.free_buffer(buffer);
    }
    delete buffer;
}

size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->size;
}

void * ggml_backend_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    // get_base is optional if the buffer is zero-sized
    if (!ggml_backend_buffer_is_meta(buffer) && buffer->size == 0) {
        return NULL;
    }

    // FIXME JG: a multi_buffer has a non-zero size, according to the above comment get_base is not optional,
    //     I don't know whether the above comment is correct
    if (!buffer->iface.get_base) {
        return NULL;
    }

    void * base = buffer->iface.get_base(buffer);

    GGML_ASSERT(base != NULL && "backend buffer base cannot be NULL");

    return base;
}

enum ggml_status ggml_backend_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    GGML_ASSERT(buffer);
    // init_tensor is optional
    if (buffer->iface.init_tensor) {
        return buffer->iface.init_tensor(buffer, tensor);
    }
    return GGML_STATUS_SUCCESS;
}

void ggml_backend_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    // clear is optional if the buffer is zero-sized
    if (buffer->size == 0) {
        return;
    }

    buffer->iface.clear(buffer, value);
}

size_t ggml_backend_buffer_get_alignment(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_alignment(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_max_size(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_max_size(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor) {
    return ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(buffer), tensor);
}

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_is_host(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    buffer->usage = usage;

    // FIXME: add a generic callback to the buffer interface
    if (ggml_backend_buffer_is_multi_buffer(buffer)) {
        ggml_backend_multi_buffer_set_usage(buffer, usage);
    } else if (ggml_backend_buffer_is_meta(buffer)) {
        ggml_backend_meta_buffer_set_usage(buffer, usage);
    }
}

enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->usage;
}

ggml_backend_buffer_type_t ggml_backend_buffer_get_type(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->buft;
}

void ggml_backend_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    if (buffer->iface.reset) {
        buffer->iface.reset(buffer);
    }
}

bool ggml_backend_buffer_copy_tensor(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (dst_buf->iface.cpy_tensor) {
        return dst_buf->iface.cpy_tensor(dst_buf, src, dst);
    }
    return false;
}

// backend

ggml_guid_t ggml_backend_guid(ggml_backend_t backend) {
    if (backend == NULL) {
        return NULL;
    }
    return backend->guid;
}

const char * ggml_backend_name(ggml_backend_t backend) {
    if (backend == NULL) {
        return "NULL";
    }
    return backend->iface.get_name(backend);
}

void ggml_backend_free(ggml_backend_t backend) {
    if (backend == NULL) {
        return;
    }

    backend->iface.free(backend);
}

ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_buffer_type(backend->device);
}

ggml_backend_buffer_t ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size) {
    return ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), size);
}

size_t ggml_backend_get_alignment(ggml_backend_t backend) {
    return ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(backend));
}

size_t ggml_backend_get_max_size(ggml_backend_t backend) {
    return ggml_backend_buft_get_max_size(ggml_backend_get_default_buffer_type(backend));
}

void ggml_backend_tensor_set_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    if (backend->iface.set_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_set(tensor, data, offset, size);
    } else {
        backend->iface.set_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_get_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    if (backend->iface.get_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(tensor, data, offset, size);
    } else {
        backend->iface.get_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_set_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.set_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set_async(backend, tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    backend->iface.set_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.get_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get_async(backend, tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");
    backend->iface.get_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_get(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_set_2d(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.set_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set(tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.get_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get(tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_memset(struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (size == 0) {
        return;
    }

    GGML_ASSERT(buf != NULL && "tensor buffer not set");
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    GGML_ASSERT(buf->iface.memset_tensor != NULL && "memset not implemented by backend buffer");

    buf->iface.memset_tensor(buf, tensor, value, offset, size);
}

void ggml_backend_synchronize(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    if (backend->iface.synchronize == NULL) {
        return;
    }

    backend->iface.synchronize(backend);
}

ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_create != NULL);

    return backend->iface.graph_plan_create(backend, cgraph);
}

void ggml_backend_graph_plan_free(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_free != NULL);

    backend->iface.graph_plan_free(backend, plan);
}

enum ggml_status ggml_backend_graph_plan_compute(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_compute != NULL);

    return backend->iface.graph_plan_compute(backend, plan);
}

enum ggml_status ggml_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    enum ggml_status err = ggml_backend_graph_compute_async(backend, cgraph);
    ggml_backend_synchronize(backend);
    return err;
}

enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    return backend->iface.graph_compute(backend, cgraph);
}

bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_op(backend->device, op);
}

bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_buft(backend->device, buft);
}

bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_offload_op(backend->device, op);
}

ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return backend->device;
}

// backend copy

void ggml_backend_tensor_copy(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    const ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    const ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (ggml_backend_buffer_is_host(buf_src)) {
        ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
    } else if (ggml_backend_buffer_is_host(buf_dst)) {
        ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
    } else if (!ggml_backend_buffer_copy_tensor(src, dst)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: warning: slow copy from %s to %s\n", __func__, ggml_backend_buffer_name(src->buffer), ggml_backend_buffer_name(dst->buffer));
#endif // NDEBUG
        size_t nbytes = ggml_nbytes(src);
        void * data = malloc(nbytes);
        ggml_backend_tensor_get(src, data, 0, nbytes);
        ggml_backend_tensor_set(dst, data, 0, nbytes);
        free(data);
    }
}

void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    GGML_ASSERT(backend_dst);
    if (backend_dst->iface.cpy_tensor_async != NULL) {
        if (backend_dst->iface.cpy_tensor_async(backend_src, backend_dst, src, dst)) {
            return;
        }
    }

    // an async copy would normally happen after all the queued operations on both backends are completed
    // to simulate the same behavior, we need to synchronize both backends first, and do a blocking copy
    ggml_backend_synchronize(backend_src);
    ggml_backend_synchronize(backend_dst);
    ggml_backend_tensor_copy(src, dst);
}

// events

ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device) {
    // null device is allowed for the transition period to the device interface
    if (device == NULL || device->iface.event_new == NULL) {
        return NULL;
    }
    return device->iface.event_new(device);
}

void ggml_backend_event_free(ggml_backend_event_t event) {
    if (event == NULL) {
        return;
    }
    event->device->iface.event_free(event->device, event);
}

void ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_record != NULL);

    backend->iface.event_record(backend, event);
}

void ggml_backend_event_synchronize(ggml_backend_event_t event) {
    GGML_ASSERT(event);
    GGML_ASSERT(event->device->iface.event_synchronize);

    event->device->iface.event_synchronize(event->device, event);
}

void ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_wait != NULL);

    backend->iface.event_wait(backend, event);
}

static void ggml_backend_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(backend);
    if (backend->iface.graph_optimize != NULL) {
        backend->iface.graph_optimize(backend, cgraph, params);
    }
}

// Backend device

const char * ggml_backend_dev_name(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_name(device);
}

const char * ggml_backend_dev_description(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_description(device);
}

void ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total) {
    GGML_ASSERT(device);
    device->iface.get_memory(device, free, total);
}

enum ggml_backend_dev_type ggml_backend_dev_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_type(device);
}

void ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props) {
    GGML_ASSERT(device);
    memset(props, 0, sizeof(*props));
    device->iface.get_props(device, props);
}

ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->reg;
}

ggml_backend_t ggml_backend_dev_init(ggml_backend_dev_t device, const char * params) {
    GGML_ASSERT(device);
    return device->iface.init_backend(device, params);
}

ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_buffer_type(device);
}

ggml_backend_buffer_type_t ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    if (device->iface.get_host_buffer_type == NULL) {
        return NULL;
    }

    return device->iface.get_host_buffer_type(device);
}

ggml_backend_buffer_t ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_ASSERT(device);
    return device->iface.buffer_from_host_ptr(device, ptr, size, max_tensor_size);
}

bool ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    // a flash attention mask with strided rows is read through its strides by the CPU and CUDA/ROCm/MUSA kernels only
    if (op->op == GGML_OP_FLASH_ATTN_EXT && op->src[3] && !ggml_is_contiguous(op->src[3])) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
        const char * name = reg ? ggml_backend_reg_name(reg) : "";
        if (strcmp(name, "CPU") != 0 && strcmp(name, "CUDA") != 0 && strcmp(name, "ROCm") != 0 && strcmp(name, "MUSA") != 0) {
            return false;
        }
    }
    return device->iface.supports_op(device, op);
}

bool ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(device);
    return device->iface.supports_buft(device, buft);
}

bool ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    if (device->iface.offload_op != NULL) {
        return device->iface.offload_op(device, op);
    }

    return false;
}

// Backend (reg)

const char * ggml_backend_reg_name(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_name(reg);
}

size_t ggml_backend_reg_dev_count(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_device_count(reg);
}

ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(reg);
    return reg->iface.get_device(reg, index);
}

void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_ASSERT(reg);
    if (!reg->iface.get_proc_address) {
        return NULL;
    }
    return reg->iface.get_proc_address(reg, name);
}

// multi-buffer buffer

struct ggml_backend_multi_buffer_context {
    ggml_backend_buffer_t * buffers;
    size_t n_buffers;
};

static void ggml_backend_multi_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_free(ctx->buffers[i]);
    }

    free(ctx->buffers);
    free(ctx);
}

static void ggml_backend_multi_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_clear(ctx->buffers[i], value);
    }
}

static const struct ggml_backend_buffer_i ggml_backend_multi_buffer_i = {
    /* .free_buffer     = */ ggml_backend_multi_buffer_free_buffer,
    /* .get_base        = */ NULL,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ NULL,
    /* .get_tensor      = */ NULL,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_multi_buffer_clear,
    /* .reset           = */ NULL,
};

ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(ggml_backend_buffer_t * buffers, size_t n_buffers) {
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) malloc(sizeof(struct ggml_backend_multi_buffer_context));
    ctx->n_buffers = n_buffers;
    ctx->buffers = (ggml_backend_buffer_t *) malloc(n_buffers * sizeof(ggml_backend_buffer_t));

    GGML_ASSERT(ctx->buffers != NULL);

    size_t total_size = 0;
    for (size_t i = 0; i < n_buffers; i++) {
        ctx->buffers[i] = buffers[i];
        total_size += ggml_backend_buffer_get_size(buffers[i]);
    }

    return ggml_backend_buffer_init(buffers[0]->buft, ggml_backend_multi_buffer_i, ctx, total_size);
}

bool ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->iface.free_buffer == ggml_backend_multi_buffer_free_buffer;
}

void ggml_backend_multi_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer));
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_set_usage(ctx->buffers[i], usage);
    }
}

// creates a copy of the tensor with the same memory layout
static struct ggml_tensor * ggml_dup_tensor_layout(struct ggml_context * ctx, const struct ggml_tensor * tensor) {
    struct ggml_tensor * dup = ggml_dup_tensor(ctx, tensor);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        dup->nb[i] = tensor->nb[i];
    }
    return dup;
}

static bool ggml_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

// scheduler

#ifndef GGML_SCHED_MAX_BACKENDS
#define GGML_SCHED_MAX_BACKENDS 16
#endif

#ifndef GGML_SCHED_MAX_SPLIT_INPUTS
#define GGML_SCHED_MAX_SPLIT_INPUTS 30
#endif

#ifndef GGML_SCHED_MAX_COPIES
#define GGML_SCHED_MAX_COPIES 4
#endif

// eager cross-backend copies: events per backend, must exceed the copies queued between two host synchronizations
#define GGML_SCHED_COPY_EVENTS 512

// host staging slot for one split input that crosses to or from a remote backend
struct ggml_backend_sched_stage {
    void * data;
    size_t cap;
    ggml_backend_event_t ev;
};

struct ggml_backend_sched_split {
    int backend_id;
    int i_start;
    int i_end;
    struct ggml_tensor ** inputs;
    int n_inputs;
    int inputs_capacity;
    // per input: event recorded on the producer backend after an eager copy of this input (NULL: copy lazily)
    ggml_backend_event_t * input_events;
    // per input: host staging for a remote (RPC) producer or consumer (ggml_backend_sched_set_remote_fetch);
    // ev != NULL: the producer's queue marker after the eager fetch into data
    struct ggml_backend_sched_stage * stages;
    // halo-hybrid: copies that are views of another input's copy (no data of their own; see split_graph)
    struct ggml_tensor * view_copies[8];
    int n_view_copies;
    // graph view of this split
    struct ggml_cgraph graph;
};

// halo-hybrid: what this tree adds to the scheduler, in one place (details at each function).
//   Terms: a lane is one of two schedulers sharing the same backends and streams (llama-context's two-lane prefill);
//     a remote backend is an RPC device (ggml_backend_sched_backend_is_rpc); an eager copy is a cross-backend copy
//     issued right behind its producer split instead of when its consumer is submitted.
//   Mechanisms, each with its kill switch (halo-cookbook/configuration.md): split events for local GPUs and the APU
//     (GGML_SCHED_NO_EVENTS, GGML_SCHED_IGPU_EVENTS), eager copies batched per consumer (GGML_SCHED_NO_COPY_BATCH) and
//     allocated at the producer (GGML_SCHED_NO_EAGER_PRODUCER_ALLOC), the overlap cut (GGML_SCHED_OVERLAP_CUT), one
//     copy per crossing root instead of per view (GGML_SCHED_NO_VIEW_ROUTE), remote input order
//     (GGML_SCHED_NO_INPUT_ORDER), remote fetch and the head/tail pipeline (llama-context), the lane pair with its
//     hazard model (GGML_SCHED_PAIR_HAZARD), output events re-recorded after async reads (record_output_events).
//   State owners: the per-split input events, stages and view copies belong to split_graph's allocation; the copy
//     event pool and out_ev are per backend and live as long as the scheduler; pipe_state exists between head and tail.
//   Lifecycle per graph: split_graph -> alloc_graph -> compute (single, pair, or head ... tail) -> the caller's async
//     output reads -> record_output_events -> synchronize (or synchronize_local) before inputs change.
//   Coverage: tests/halo sched_check.py (rpc loopback, card + APU, lanes on/off, hazard self-test), test-peer-copy-batch.
//   Parsed log lines: the pair guard's (see ggml_backend_sched_pair_log_level) and llama-context's "LLAMA_PREFILL_LANES
//     ignored" are read by tests/halo/lib/sched_check.py; keep their text.
struct ggml_backend_sched {
    bool is_reset; // true if the scheduler has been reset since the last graph split
    bool is_alloc;

    int n_backends;

    ggml_backend_t backends[GGML_SCHED_MAX_BACKENDS];
    ggml_backend_buffer_type_t bufts[GGML_SCHED_MAX_BACKENDS];
    ggml_gallocr_t galloc;

    // hash map of the nodes in the graph
    struct ggml_hash_set  hash_set;
    int                 * hv_tensor_backend_ids; // [hash_set.size]
    int                 * hv_tensor_split_ids;   // [hash_set.size] split that produced the tensor (overlap cut, boundary flagging)
    struct ggml_tensor ** hv_tensor_copies;      // [hash_set.size][n_backends][n_copies]

    int * node_backend_ids; // [graph_size]
    int * leaf_backend_ids; // [graph_size]

    int * prev_node_backend_ids; // [graph_size]
    int * prev_leaf_backend_ids; // [graph_size]

    // graph inputs explicitly placed on a device backend
    std::unordered_map<ggml_tensor *, ggml_backend_t> input_backends;

    // copy of the graph with modified inputs
    struct ggml_cgraph graph;

    // graph splits
    struct ggml_backend_sched_split * splits;
    int n_splits;
    int splits_capacity;

    // pipeline parallelism support
    int n_copies;
    int cur_copy;

    // copy graph inputs that live in host memory to the split backend with a stream-ordered async copy
    // instead of a host wait + synchronous copy; the caller guarantees the host data is not modified
    // before the graph has been computed (ggml_backend_sched_synchronize)
    bool async_inputs;

    // see ggml_backend_sched_set_eager_copies
    bool eager_copies;
    // see ggml_backend_sched_set_overlap_cut
    bool overlap_cut_ok;
    // see ggml_backend_sched_set_remote_fetch
    bool remote_fetch;
    // see ggml_backend_sched_set_local_sync
    bool local_sync;
    // split loop state between ggml_backend_sched_graph_compute_async_head and _tail
    struct ggml_backend_sched_compute_state * pipe_state;
    bool trace_split_sends; // GGML_SCHED_TRACE_SPLITS, one graph
    int pipe_cut_split; // the split ggml_backend_sched_graph_compute_async_head stops after (the last remote split)
    ggml_backend_event_t copy_events[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_COPY_EVENTS];
    int copy_event_next[GGML_SCHED_MAX_BACKENDS];
    int copy_event_used[GGML_SCHED_MAX_BACKENDS]; // taken since the last sched synchronize (ring wrap guard)
    int next_copy;
    ggml_backend_event_t events[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];
    // halo-hybrid: the backend's event was re-recorded behind the caller's output reads (record_output_events) and an eager
    // copy into it from another stream has not waited on it yet in this graph
    bool out_ev_pending[GGML_SCHED_MAX_BACKENDS];
    // its own events per backend, recorded only there: waiting on the split event instead could bind (HIP binds a
    // stream wait to the latest record at execution) to a record later in this graph that depends on the copy itself.
    // A ring of three, one per record, for the same reason across graphs: with the host a graph or two ahead, a wait
    // queued for graph N must not see graph N+1's re-record of the event it waits on
    ggml_backend_event_t out_ev[GGML_SCHED_MAX_BACKENDS][3];
    int                  out_ev_last[GGML_SCHED_MAX_BACKENDS]; // ring slot of the latest record
    struct ggml_tensor ** graph_inputs;
    int n_graph_inputs;
    int graph_inputs_capacity;

    struct ggml_context * ctx;

    ggml_backend_sched_eval_callback callback_eval;
    void * callback_eval_user_data;

    ggml_backend_sched_copy_callback callback_copy;
    void * callback_copy_user_data;

    ggml_backend_sched_realloc_callback callback_realloc;
    void * callback_realloc_user_data;
    char * context_buffer;
    size_t context_buffer_size;

    bool op_offload;

    int debug;

    // graph size of the current and the previous scheduling, used by the realloc callback and for debugging
    // graph reallocations [GGML_SCHED_DEBUG_REALLOC]
    // ref: https://github.com/ggml-org/llama.cpp/pull/17617
    int graph_size;
    int prev_graph_size;

    int debug_realloc;

    // inputs of the next split read from the backend of the current split before it computes, see ggml_backend_sched_prefetch_inputs
    ggml_backend_event_t prefetch_events[GGML_SCHED_MAX_BACKENDS]; // created on first use, NULL if the backend has no events
    bool                 prefetch_tried [GGML_SCHED_MAX_BACKENDS];
    struct ggml_tensor * prefetched[GGML_SCHED_MAX_SPLIT_INPUTS];
    int n_prefetched;
    int prefetch_split;     // the split that reads the prefetched inputs
    int prefetch_backend_id; // the backend that copies them
};

#define hash_id(tensor) ggml_hash_find_or_insert(&sched->hash_set, tensor)
#define tensor_backend_id(tensor) sched->hv_tensor_backend_ids[hash_id(tensor)]
#define tensor_id_copy(id, backend_id, copy_id) sched->hv_tensor_copies[(id) * sched->n_backends * sched->n_copies + (backend_id) * sched->n_copies + (copy_id)]
#define tensor_copy(tensor, backend_id, copy_id) tensor_id_copy(hash_id(tensor), backend_id, copy_id)

static void ggml_backend_sched_split_inputs_grow(struct ggml_backend_sched_split * split) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (split->inputs_capacity > 0) {
        new_cap = 2*split->inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing split inputs capacity from %d to %d\n", __func__, split->inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) split->inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow split inputs container");
    }
    split->inputs = pnew;
    auto * enew = (ggml_backend_event_t *) realloc((void *) split->input_events, new_cap * sizeof(ggml_backend_event_t));
    if (enew == NULL) {
        GGML_ABORT("failed to grow split input events container");
    }
    memset(enew + split->inputs_capacity, 0, (new_cap - split->inputs_capacity) * sizeof(ggml_backend_event_t));
    split->input_events = enew;
    auto * snew = (struct ggml_backend_sched_stage *) realloc((void *) split->stages, new_cap * sizeof(struct ggml_backend_sched_stage));
    if (snew == NULL) {
        GGML_ABORT("failed to grow split stages container");
    }
    memset(snew + split->inputs_capacity, 0, (new_cap - split->inputs_capacity) * sizeof(struct ggml_backend_sched_stage));
    split->stages = snew;
    split->inputs_capacity = new_cap;
}

// drop the queue markers of a split's staging slots (the host memory is kept for reuse)
static void ggml_backend_sched_split_reset_stages(struct ggml_backend_sched_split * split) {
    if (split->stages == NULL) {
        return;
    }
    for (int k = 0; k < split->inputs_capacity; k++) {
        if (split->stages[k].ev != NULL) {
            ggml_backend_event_free(split->stages[k].ev);
            split->stages[k].ev = NULL;
        }
    }
}

static void * ggml_backend_sched_stage_reserve(struct ggml_backend_sched_stage * st, size_t size) {
    if (st->cap < size) {
        free(st->data);
        st->data = malloc(size);
        GGML_ASSERT(st->data != NULL);
        st->cap = size;
    }
    return st->data;
}

// halo-hybrid: two different questions the scheduler's fork paths ask about a backend.
// is_rpc: its queue lives on another host (the RPC backend). Synchronizing it drains that host's queue, and what it
//     computes reaches this process only through explicit copies (BOUNDARY flags, input order, remote fetch, the
//     two-host pipeline and local-only synchronization).
// unordered_copies: a GPU backend without this scheduler's stream-ordered copy contract (cpy_tensor_async_nowait:
//     local CUDA/HIP have it; RPC, Vulkan, Metal and SYCL do not), so the overlap cut and the event fences that rely on
//     it stay off there. The CPU and integrated GPUs count as ordered, as before.
// (One predicate, the second, used to answer both, which also treated Vulkan/Metal/SYCL dGPUs as remote.)
static bool ggml_backend_sched_backend_is_rpc(ggml_backend_t backend) {
    ggml_backend_dev_t dev = backend->device;
    return dev != NULL && strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "RPC") == 0;
}

static bool ggml_backend_sched_backend_unordered_copies(ggml_backend_t backend) {
    ggml_backend_dev_t dev = backend->device;
    return dev != NULL && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU &&
        backend->iface.cpy_tensor_async_nowait == NULL;
}

static void ggml_backend_sched_graph_inputs_grow(ggml_backend_sched_t sched) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (sched->graph_inputs_capacity > 0) {
        new_cap = 2*sched->graph_inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing graph inputs capacity from %d to %d\n", __func__, sched->graph_inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) sched->graph_inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow graph inputs container");
    }
    sched->graph_inputs = pnew;
    sched->graph_inputs_capacity = new_cap;
}

// returns the priority of the backend, lower id is higher priority
static int ggml_backend_sched_backend_id(ggml_backend_sched_t sched, ggml_backend_t backend) {
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->backends[i] == backend) {
            return i;
        }
    }
    return -1;
}

static int ggml_backend_sched_backend_from_buffer(ggml_backend_sched_t sched, const struct ggml_tensor * tensor, const struct ggml_tensor * op) {
    ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (buffer == NULL) {
        return -1;
    }

    // find highest prio backend that supports the buffer type and the op
    for (int i = 0; i < sched->n_backends; i++) {
        if (ggml_backend_supports_buft(sched->backends[i], buffer->buft) &&
            ggml_backend_supports_op(sched->backends[i], op)) {
            return i;
        }
    }

#ifndef NDEBUG
    GGML_LOG_DEBUG("%s: warning: no backend supports op %s with a weight with buffer type %s used in tensor %s, the weight will need to be copied\n",
        __func__, ggml_op_desc(tensor), ggml_backend_buffer_name(buffer), tensor->name);
#endif

    return -1;
}

#if 0
#define GGML_SCHED_MAX_SPLITS_DEBUG 4096
static char causes[GGML_DEFAULT_GRAPH_SIZE*16 + GGML_SCHED_MAX_SPLITS_DEBUG*GGML_SCHED_MAX_SPLIT_INPUTS][128]; // debug only
#define SET_CAUSE(node, ...) sprintf(causes[hash_id(node)], __VA_ARGS__)
#define GET_CAUSE(node) causes[hash_id(node)]
#else
#define SET_CAUSE(node, ...)
#define GET_CAUSE(node) ""
#endif

// returns the backend that should be used for the node based on the current locations
static int ggml_backend_sched_backend_id_from_cur(ggml_backend_sched_t sched, struct ggml_tensor * tensor) {
    // assign pre-allocated nodes to their backend
    int cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor, tensor);
    if (cur_backend_id != -1) {
        SET_CAUSE(tensor, "1.dst");
        return cur_backend_id;
    }

    // view_src
    if (tensor->view_src != NULL) {
        cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor->view_src, tensor);
        if (cur_backend_id != -1) {
            SET_CAUSE(tensor, "1.vsrc");
            return cur_backend_id;
        }
    }

    if (tensor->buffer || (tensor->view_src && tensor->view_src->buffer)) {
        // since the tensor is pre-allocated, it cannot be moved to another backend
        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        GGML_ABORT("pre-allocated tensor (%s) in a buffer (%s) that cannot run the operation (%s)", tensor->name, ggml_backend_buffer_name(buffer), ggml_op_name(tensor->op));
    }

    // graph input
    if (tensor->flags & GGML_TENSOR_FLAG_INPUT) {
        auto it = sched->input_backends.find(tensor);
        if (it != sched->input_backends.end()) {
            cur_backend_id = ggml_backend_sched_backend_id(sched, it->second);
            if (cur_backend_id >= 0) {
                SET_CAUSE(tensor, "1.dev_inp");
                return cur_backend_id;
            }
        }
        cur_backend_id = sched->n_backends - 1; // last backend (assumed CPU)
        SET_CAUSE(tensor, "1.inp");
        return cur_backend_id;
    }

    // operations with weights are preferably run on the same backend as the weights
    // TODO: there are exceptions (see below) - not an ideal solution
    bool allow = true;

    // skip ROPE since the rope freqs tensor is too small to choose a backend based on it
    allow = allow && tensor->op != GGML_OP_ROPE;

    // skip FLASH_ATTN_EXT since the sinks tensor is too small to choose a based based on it
    allow = allow && tensor->op != GGML_OP_FLASH_ATTN_EXT;

    if (allow) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const struct ggml_tensor * src = tensor->src[i];
            if (src == NULL) {
                continue;
            }
            // a view of a weight has no buffer of its own at this point (hyper-connection scales, sliced
            // projections); without looking through it the op falls to the priority rules and can land on
            // another device, which costs a synchronous copy per token when that device is an RPC hop away
            ggml_backend_buffer_t src_buf = src->buffer ? src->buffer : (src->view_src ? src->view_src->buffer : NULL);
            if (src_buf != NULL && src_buf->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                int src_backend_id = ggml_backend_sched_backend_from_buffer(sched, src, tensor);
                // check if a backend with higher prio wants to offload the op
                if (sched->op_offload && src_backend_id == sched->n_backends - 1 && ggml_backend_buffer_is_host(src_buf)) {
                    for (int b = 0; b < src_backend_id; b++) {
                        if (ggml_backend_supports_op(sched->backends[b], tensor) && ggml_backend_offload_op(sched->backends[b], tensor)) {
                            SET_CAUSE(tensor, "1.off");
                            return b;
                        }
                    }
                }
                SET_CAUSE(tensor, "1.wgt%d", i);
                return src_backend_id;
            }
        }
    }

    return -1;
}

static char * fmt_size(size_t size) {
    static char buffer[128];
    if (size >= 1024*1024) {
        snprintf(buffer, sizeof(buffer), "%zuM", size/1024/1024);
    } else {
        snprintf(buffer, sizeof(buffer), "%zuK", size/1024);
    }
    return buffer;
}

static void ggml_backend_sched_print_assignments(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    int cur_split = 0;
    for (int i = 0; i < graph->n_nodes; i++) {
        if (cur_split < sched->n_splits && i == sched->splits[cur_split].i_start) {
            ggml_backend_t split_backend = sched->backends[sched->splits[cur_split].backend_id];
            GGML_LOG_DEBUG("\n## SPLIT #%d: %s # %d inputs", cur_split, ggml_backend_name(split_backend),
                sched->splits[cur_split].n_inputs);
            for (int j = 0; j < sched->splits[cur_split].n_inputs; j++) {
                if (j == 0) {
                    GGML_LOG_DEBUG(": ");
                }
                GGML_LOG_DEBUG("[%s (%5.5s)] ", sched->splits[cur_split].inputs[j]->name,
                    fmt_size(ggml_nbytes(sched->splits[cur_split].inputs[j])));
            }
            GGML_LOG_DEBUG("\n");
            cur_split++;
        }
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        if (sched->debug > 1) {
            ggml_backend_t tensor_backend = ggml_backend_sched_get_tensor_backend(sched, node);
            GGML_LOG_DEBUG("node #%3d (%10.10s): %20.20s (%5.5s) [%5.5s %8.8s] use=%d,c=%d:", i, ggml_op_desc(node), node->name,
                fmt_size(ggml_nbytes(node)), tensor_backend ? ggml_backend_name(tensor_backend) : "NULL", GET_CAUSE(node),
                graph->use_counts[ggml_hash_find(&graph->visited_hash_set, node)], node->flags & GGML_TENSOR_FLAG_COMPUTE ? 1 : 0);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                ggml_backend_t src_backend = ggml_backend_sched_get_tensor_backend(sched, src);
                GGML_LOG_DEBUG(" %20.20s (%5.5s) [%5.5s %8.8s]", src->name,
                    fmt_size(ggml_nbytes(src)), src_backend ? ggml_backend_name(src_backend) : "NULL", GET_CAUSE(src));
            }
            GGML_LOG_DEBUG("\n");
        }
    }
}

static bool ggml_backend_sched_buffer_supported(ggml_backend_sched_t sched, struct ggml_tensor * t, int backend_id) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    ggml_backend_buffer_type_t buft = NULL;

    if (buf) {
        // the tensor is already allocated
        buft = buf->buft;
    } else {
        // see if the tensor already has a backend assigned, and use the buffer type of that backend
        int tensor_backend_id = tensor_backend_id(t);
        if (tensor_backend_id == -1 && t->view_src) {
            tensor_backend_id = tensor_backend_id(t->view_src);
        }
        if (tensor_backend_id != -1) {
            buft = sched->bufts[tensor_backend_id];
        }
    }

    return buft != NULL && ggml_backend_supports_buft(sched->backends[backend_id], buft);
}

static void ggml_backend_sched_set_if_supported(ggml_backend_sched_t sched, struct ggml_tensor * node, int cur_backend_id, int * node_backend_id) {
    if (ggml_backend_supports_op(sched->backends[cur_backend_id], node)) {
        *node_backend_id = cur_backend_id;
        SET_CAUSE(node, "2.sup");
    }
}

// assigns backends to ops and splits the graph into subgraphs that can be computed on the same backend
static bool ggml_backend_sched_is_input(const struct ggml_tensor * t);

void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    // reset splits
    sched->n_splits = 0;
    sched->n_graph_inputs = 0;
    sched->is_reset = false;

    struct ggml_init_params params = {
        /* .mem_size =   */ sched->context_buffer_size,
        /* .mem_buffer = */ sched->context_buffer,
        /* .no_alloc =   */ true
    };

    ggml_free(sched->ctx);

    sched->ctx = ggml_init(params);
    if (sched->ctx == NULL) {
        GGML_ABORT("%s: failed to initialize context\n", __func__);
    }

    graph->uid = ggml_graph_next_uid();

    // pass 1: assign backends to ops with pre-allocated inputs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        int * leaf_backend_id = &tensor_backend_id(leaf);
        // do not overwrite user assignments
        if (*leaf_backend_id == -1) {
            *leaf_backend_id = ggml_backend_sched_backend_id_from_cur(sched, leaf);
        }
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * node_backend_id = &tensor_backend_id(node);
        // do not overwrite user assignments
        if (*node_backend_id == -1) {
            *node_backend_id = ggml_backend_sched_backend_id_from_cur(sched, node);

#if 0
            // src
            if (node->op == GGML_OP_NONE) {
                continue;
            }

            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                int * src_backend_id = &tensor_backend_id(src);
                if (*src_backend_id == -1) {
                    *src_backend_id = ggml_backend_sched_backend_id_from_cur(sched, src);
                }
            }
#endif
        }
    }

    // pass 2: expand current backend assignments
    // assign the same backend to adjacent nodes
    // expand gpu backends (i.e. non last prio) up and down, ignoring cpu (the lowest priority backend)
    // thus, cpu will never be used unless weights are on cpu, or there are no gpu ops between cpu ops
    // ops unsupported by the backend being expanded will be left unassigned so that they can be assigned later when the locations of its inputs are known
    // expand gpu down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand gpu up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }

    // pass 3: upgrade nodes to higher prio backends with compatible buffer types
    // if the tensor is already in the same buffer type (*) as another higher priority backend, we should move it there
    // however, we also need to verify that the sources are in compatible buffer types
    // (*) the actual requirement is more relaxed, the buffer type of the backend should be supported by all the users of this tensor further down the graph
    // however, this is slow to verify, so we have a more strict requirement that the buffer type is the same
    // this is not uncommon since multiple backends can use host memory, with the same buffer type (eg. BLAS and CPU)
    // additionally, set remaining unassigned nodes to the backend with the most supported inputs
    // only nodes that could not be assigned during expansion due to the backend not supporting the op should be unassigned at this point
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        int * node_backend_id = &tensor_backend_id(node);
        if (*node_backend_id == -1) {
            // unassigned node: find the backend with the most supported inputs
            int n_supported_best = -1;
            for (int b = 0; b < sched->n_backends; b++) {
                if (ggml_backend_supports_op(sched->backends[b], node)) {
                    int n_supported = 0;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if ((tensor_backend_id(src) != -1 || tensor_backend_id(src->view_src) != -1) && ggml_backend_sched_buffer_supported(sched, src, b)) {
                            n_supported++;
                        }
                    }
                    if (n_supported > n_supported_best) {
                        n_supported_best = n_supported;
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.best");
                    }
                }
            }
        } else {
            // assigned node: upgrade to higher prio backend if possible
            for (int b = 0; b < *node_backend_id; b++) {
                if (sched->bufts[b] == sched->bufts[*node_backend_id] && ggml_backend_supports_op(sched->backends[b], node)) {
                    bool supported = true;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if (!ggml_backend_sched_buffer_supported(sched, src, b)) {
                            supported = false;
                            break;
                        }
                    }
                    if (supported) {
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.upg");
                        break;
                    }
                }
            }
        }
    }

    // pass 4: assign backends to remaining src from dst and view_src
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * cur_backend_id = &tensor_backend_id(node);
        if (node->view_src != NULL && *cur_backend_id == -1) {
            *cur_backend_id = tensor_backend_id(node->view_src);
            SET_CAUSE(node, "4.vsrc");
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            int * src_backend_id = &tensor_backend_id(src);
            if (*src_backend_id == -1) {
                if (src->view_src != NULL) {
                    // views are always on the same backend as the source
                    *src_backend_id = tensor_backend_id(src->view_src);
                    SET_CAUSE(src, "4.vsrc");
                } else {
                    *src_backend_id = *cur_backend_id;
                    SET_CAUSE(src, "4.cur");
                }
            }
        }
        // if the node is still unassigned, assign it to the first backend that supports it
        for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
            ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
        }
        GGML_ASSERT(*cur_backend_id != -1);
    }

    // pass 5: split graph, find tensors that need to be copied
    {
        int i_split = 0;
        struct ggml_backend_sched_split * split = &sched->splits[0];
        // find the backend of the first split, skipping view ops
        int i = 0;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (!ggml_is_view_op(node->op)) {
                split->backend_id = tensor_backend_id(node);
                break;
            }
        }
        split->i_start = 0;
        split->n_inputs = 0;
        split->n_view_copies = 0;
        if (split->input_events) { memset(split->input_events, 0, split->inputs_capacity * sizeof(ggml_backend_event_t)); }
        ggml_backend_sched_split_reset_stages(split);
        int cur_backend_id = split->backend_id;
        bool split_has_nodes = false;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];

            if (ggml_is_view_op(node->op)) {
                continue;
            }

            const int node_backend_id = tensor_backend_id(node);

            GGML_ASSERT(node_backend_id != -1); // all nodes should be assigned by now, this can happen if there is no CPU fallback

            // check if we should start a new split based on the sources of the current node
            // this also applies to a split without inputs, e.g. one that follows a split that only writes to a host buffer
            bool need_new_split = false;
            // halo-hybrid: a split waits for ALL of its cross-backend inputs before any of it runs. When a node consumes
            // an activation that the immediately preceding split produced on another LOCAL device, and the current split
            // already holds at least GGML_SCHED_OVERLAP_CUT (default 4, 0 disables) non-view nodes of work that does
            // not depend on it, cut the split here so that work is enqueued and overlaps the producer instead of
            // queueing behind the wait. No remote splits: every cut costs a split boundary (an unconditional cut was a
            // net loss). Target: the shared-expert FFN, which ran on the card only after the card waited ~1.8 ms for
            // the APU's routed experts.
            static const int overlap_cut = (int) ggml_env_int("GGML_SCHED_OVERLAP_CUT", 4); // default on (4 nodes); 0 disables
            // only on one backend (default 0, the card): the APU's own expert split gains nothing from a cut
            static const int overlap_cut_be = (int) ggml_env_int("GGML_SCHED_OVERLAP_CUT_BACKEND", 0);
            if (overlap_cut > 0 && sched->overlap_cut_ok && node_backend_id == cur_backend_id && i > split->i_start &&
                    cur_backend_id == overlap_cut_be && !ggml_backend_sched_backend_unordered_copies(sched->backends[cur_backend_id])) {
                int n_work = 0;
                for (int k = split->i_start; k < i; k++) {
                    if (!ggml_is_view_op(graph->nodes[k]->op)) {
                        n_work++;
                    }
                }
                if (n_work >= overlap_cut) {
                    for (int j = 0; j < GGML_MAX_SRC && !need_new_split; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL || (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) {
                            continue;
                        }
                        const size_t sid = hash_id(src);
                        const int src_backend_id = sched->hv_tensor_backend_ids[sid];
                        if (src_backend_id == -1 || src_backend_id == cur_backend_id || sched->hv_tensor_split_ids[sid] != i_split - 1 ||
                                ggml_backend_sched_backend_unordered_copies(sched->backends[src_backend_id]) ||
                                ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                            continue;
                        }
                        bool already_input = false;
                        for (int k = 0; k < split->n_inputs; k++) {
                            if (split->inputs[k] == src) {
                                already_input = true;
                                break;
                            }
                        }
                        need_new_split = !already_input;
                    }
                }
            }
            if (node_backend_id == cur_backend_id && split_has_nodes) {
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    struct ggml_tensor * src = node->src[j];
                    if (src == NULL) {
                        continue;
                    }
                    // check if a weight is on a different and incompatible backend
                    // by starting a new split, the memory of the previously offloaded weights can be reused
                    if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        int src_backend_id = tensor_backend_id(src);
                        if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                            need_new_split = true;
                            break;
                        }
                    }
                }
            }

            if (node_backend_id != cur_backend_id || need_new_split) {
                split->i_end = i;
                i_split++;
                if (i_split >= sched->splits_capacity) {
                    int old_cap = sched->splits_capacity;
                    sched->splits_capacity *= 2;
                    sched->splits = (ggml_backend_sched_split *)
                        realloc(sched->splits, sched->splits_capacity * sizeof(struct ggml_backend_sched_split));
                    GGML_ASSERT(sched->splits != NULL);
                    for (int k = old_cap; k < sched->splits_capacity; k++) {
                        memset(&sched->splits[k], 0, sizeof(struct ggml_backend_sched_split));
                    }
                }
                split = &sched->splits[i_split];
                split->backend_id = node_backend_id;
                split->i_start = i;
                split->n_inputs = 0;
                split->n_view_copies = 0;
        if (split->input_events) { memset(split->input_events, 0, split->inputs_capacity * sizeof(ggml_backend_event_t)); }
                ggml_backend_sched_split_reset_stages(split);
                cur_backend_id = node_backend_id;
            }
            split_has_nodes = true;

            sched->hv_tensor_split_ids[hash_id(node)] = i_split;

            // find inputs that are not on the same backend
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }

                size_t src_id = hash_id(src);
                const int src_backend_id = sched->hv_tensor_backend_ids[src_id];
                GGML_ASSERT(src_backend_id != -1); // all inputs should be assigned by now

                // halo-hybrid: a tensor produced by an EARLIER split on a remote backend that runs its own scheduler
                // (rpc composite) and read by a later split with no copy in between (same backend, or a consumer
                // that can read the buffer): the server keeps unpinned intermediates in its own buffers and writes
                // back only BOUNDARY/OUTPUT tensors, so without the flag the reader gets whatever an earlier graph
                // left at the client address (the history-dependent prefill of 2026-09-22/23)
                {
                    struct ggml_tensor * root = src;
                    while (root->view_src) {
                        root = root->view_src;
                    }
                    const int ps = sched->hv_tensor_split_ids[hash_id(root)];
                    if (ps >= 0 && ps != i_split && ps < i_split &&
                            ggml_backend_sched_backend_is_rpc(sched->backends[sched->splits[ps].backend_id]) &&
                            !(root->flags & GGML_TENSOR_FLAG_BOUNDARY)) {
                        // (a debug line, and only for a reader without a copy: a copied input is fetched anyway)
                        const bool copied = src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id);
                        static int n_logged = 0;
                        if (!copied && n_logged < 16) {
                            n_logged++;
                            GGML_LOG_DEBUG("%s: %s (from remote split %d) read by split %d on %s without a copy: flagged BOUNDARY\n",
                                __func__, root->name, ps, i_split, ggml_backend_name(sched->backends[cur_backend_id]));
                        }
                        root->flags |= GGML_TENSOR_FLAG_BOUNDARY;
                        src->flags  |= GGML_TENSOR_FLAG_BOUNDARY;
                    }
                }

                if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                    // halo-hybrid: a full-size view (reshape/permute) of a tensor that crosses to this backend: copy the
                    // root once and read a view of that copy, instead of copying the same bytes once per view (the
                    // hyper-connection mixer reads the residual as [n_embd, hc, n] and as [n_embd*hc, n]: 2 x 64 MiB
                    // per 1024-token ubatch over the host link before this)
                    static const bool no_view_route = ggml_env_flag("GGML_SCHED_NO_VIEW_ROUTE", false);
                    // only pure view ops with an element-size nb[0] qualify: the routed view is rebuilt with
                    // ggml_view_4d (nb[0] = element size), so a transpose that moves dim 0 would read wrong strides,
                    // and the RESULT of an in-place op (cpy, set_rows, *_inplace) has view_src too but new contents,
                    // which a root copy made before the write would not carry
                    const bool pure_view = src->op == GGML_OP_VIEW || src->op == GGML_OP_RESHAPE || src->op == GGML_OP_PERMUTE || src->op == GGML_OP_TRANSPOSE;
                    if (!no_view_route && sched->n_copies == 1 && src->view_src != NULL && pure_view && src->nb[0] == ggml_type_size(src->type) &&
                            tensor_id_copy(src_id, cur_backend_id, 0) == NULL && split->n_view_copies < 8) {
                        struct ggml_tensor * root = src->view_src;
                        while (root->view_src) {
                            root = root->view_src;
                        }
                        const size_t root_id = hash_id(root);
                        const int root_backend_id = sched->hv_tensor_backend_ids[root_id];
                        if (root != src && src->type == root->type && ggml_nbytes(src) == ggml_nbytes(root) &&
                                root_backend_id != -1 && root_backend_id != cur_backend_id &&
                                !ggml_backend_sched_buffer_supported(sched, root, cur_backend_id)) {
                            if (tensor_id_copy(root_id, cur_backend_id, 0) == NULL) {
                                // register the root as this split's input (same as the plain path below)
                                ggml_backend_t backend = sched->backends[cur_backend_id];
                                struct ggml_tensor * root_copy = ggml_dup_tensor_layout(sched->ctx, root);
                                ggml_format_name(root_copy, "%s#%s#%d", ggml_backend_name(backend), root->name, 0);
                                tensor_id_copy(root_id, cur_backend_id, 0) = root_copy;
                                SET_CAUSE(root_copy, "4.cpy");
                                int n_inputs = split->n_inputs++;
                                if (n_inputs >= split->inputs_capacity) {
                                    ggml_backend_sched_split_inputs_grow(split);
                                }
                                split->inputs[n_inputs] = root;
                                root->flags |= GGML_TENSOR_FLAG_BOUNDARY;
                            }
                            struct ggml_tensor * root_copy = tensor_id_copy(root_id, cur_backend_id, 0);
                            struct ggml_tensor * view_copy = ggml_view_4d(sched->ctx, root_copy, src->ne[0], src->ne[1], src->ne[2], src->ne[3],
                                    src->nb[1], src->nb[2], src->nb[3], src->view_offs);
                            ggml_format_name(view_copy, "%s#%s#v", ggml_backend_name(sched->backends[cur_backend_id]), src->name);
                            tensor_id_copy(src_id, cur_backend_id, 0) = view_copy;
                            split->view_copies[split->n_view_copies++] = view_copy;
                            SET_CAUSE(view_copy, "4.vcp");
                            node->src[j] = view_copy;
                            continue;
                        }
                    }
                    // create a copy of the input in the split's backend
                    if (tensor_id_copy(src_id, cur_backend_id, 0) == NULL) {
                        ggml_backend_t backend = sched->backends[cur_backend_id];
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                            ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                            if (sched->n_copies > 1) {
                                ggml_set_input(tensor_copy);
                                ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                            }
                            tensor_id_copy(src_id, cur_backend_id, c) = tensor_copy;
                            SET_CAUSE(tensor_copy, "4.cpy");
                        }
                        int n_inputs = split->n_inputs++;
                        if (n_inputs >= split->inputs_capacity) {
                            ggml_backend_sched_split_inputs_grow(split);
                        }
                        split->inputs[n_inputs] = src;
                        // halo-hybrid: the producing backend may be an rpc-server running its own scheduler; it must
                        // keep this tensor at the address the client will read it from (see rpc_server::graph_compute)
                        src->flags |= GGML_TENSOR_FLAG_BOUNDARY;
                    }
                    node->src[j] = tensor_id_copy(src_id, cur_backend_id, sched->cur_copy);
                }
            }
        }
        split->i_end = graph->n_nodes;
        sched->n_splits = i_split + 1;
    }

    if (sched->debug) {
        ggml_backend_sched_print_assignments(sched, graph);
    }

    // pass 6: collect all input tensors into graph_inputs
    //         this includes inputs not consumed by any node (e.g. the embeddings input of a text-only batch) so that
    //         the graph composition does not depend on which inputs are used, which would otherwise cause graph
    //         reallocations when switching between different types of batches [GGML_SCHED_DEBUG_REALLOC]
    if (sched->n_copies > 1) {
        for (int i = 0; i < graph->n_leafs; i++) {
            struct ggml_tensor * leaf = graph->leafs[i];
            if ((leaf->flags & GGML_TENSOR_FLAG_INPUT) == 0) {
                continue;
            }

            const size_t leaf_id = hash_id(leaf);
            const int leaf_backend_id = tensor_backend_id(leaf);
            GGML_ASSERT(leaf_backend_id != -1); // all leafs should be assigned by now

            if (tensor_id_copy(leaf_id, leaf_backend_id, 0) == NULL) {
                ggml_backend_t backend = sched->backends[leaf_backend_id];
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * tensor_copy;
                    if (c == sched->cur_copy) {
                        tensor_copy = leaf; // use the original tensor as the current copy
                    } else {
                        tensor_copy = ggml_dup_tensor_layout(sched->ctx, leaf);
                        ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), leaf->name, c);
                    }
                    ggml_set_input(tensor_copy);
                    ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                    auto it_dev = sched->input_backends.find(leaf);
                    if (it_dev != sched->input_backends.end()) {
                        sched->input_backends[tensor_copy] = it_dev->second;
                    }
                    tensor_id_copy(leaf_id, leaf_backend_id, c) = tensor_copy;
                    SET_CAUSE(tensor_copy, "6.cpy");
                }
            }

            int n_graph_inputs = sched->n_graph_inputs++;
            if (n_graph_inputs >= sched->graph_inputs_capacity) {
                ggml_backend_sched_graph_inputs_grow(sched);
            }
            sched->graph_inputs[n_graph_inputs] = leaf;
        }
    }

    // swap node_backend_ids and leaf _backend_ids with prevs
    {
        int * tmp = sched->node_backend_ids;
        sched->node_backend_ids = sched->prev_node_backend_ids;
        sched->prev_node_backend_ids = tmp;

        tmp = sched->leaf_backend_ids;
        sched->leaf_backend_ids = sched->prev_leaf_backend_ids;
        sched->prev_leaf_backend_ids = tmp;
    }

    // optimize the split graphs and collect the allocation dependencies added by the backends
    // this needs to happen before we make graph_copy, so they are in sync
    // TODO: this may create many small allocations in the scheduler, restructure to use a flat array
    std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> alloc_deps;

    struct ggml_backend_graph_optimize_params opt_params = {
        /* .add_alloc_dep = */ [](void * user_data, ggml_tensor * tensor, ggml_tensor * until) {
            auto & deps = *(std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> *) user_data;
            std::vector<ggml_tensor *> & keep = deps[until];
            if (std::find(keep.begin(), keep.end(), tensor) == keep.end()) {
                keep.push_back(tensor);
            }
        },
        /* .user_data     = */ &alloc_deps,
    };

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        split->graph = ggml_graph_view(graph, split->i_start, split->i_end);

        ggml_backend_graph_optimize(sched->backends[split->backend_id], &split->graph, &opt_params);
    }

    // each dep is added to graph_copy as a GGML_OP_NONE node with the kept tensors as srcs
    int n_dep_nodes = 0;
    for (const auto & it : alloc_deps) {
        n_dep_nodes += (it.second.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC;
    }

    int total_inputs = sched->n_graph_inputs;
    for (int i = 0; i < sched->n_splits; i++) {
        total_inputs += sched->splits[i].n_inputs;
    }
    int total_view_copies = 0;
    for (int i = 0; i < sched->n_splits; i++) {
        total_view_copies += sched->splits[i].n_view_copies;
    }
    int graph_size = std::max(graph->n_nodes, graph->n_leafs) + total_inputs * 2 * sched->n_copies + total_view_copies + n_dep_nodes;

    // remember the actual graph_size for performing reallocation checks later
    sched->prev_graph_size = sched->graph_size;
    sched->graph_size = graph_size;

    if (sched->graph.size < graph_size) {
        sched->graph.size = graph_size;
        sched->graph.nodes = (ggml_tensor **) realloc(sched->graph.nodes, graph_size * sizeof(struct ggml_tensor *));
        sched->graph.leafs = (ggml_tensor **) realloc(sched->graph.leafs, graph_size * sizeof(struct ggml_tensor *));
        GGML_ASSERT(sched->graph.nodes != NULL);
        GGML_ASSERT(sched->graph.leafs != NULL);
    }
    sched->graph.n_nodes = 0;
    sched->graph.n_leafs = 0;

    struct ggml_cgraph * graph_copy = &sched->graph;

    int n_dep_nodes_added = 0;

    // Eager copies (ggml_backend_sched_compute_splits) write a consumer split's input copy right after its producer
    // split, on the source stream. An input copy allocated at the consumer's position may share memory with tensors
    // of the destination splits in between, which would then overwrite it (write-after-read against the reusable
    // buffer; the ordinary copies at consumer time are ordered by the data dependencies of the alternating layout).
    // Allocate such copies at the producer's position instead: their live range then spans producer -> consumer and
    // nothing in between can alias them. GGML_SCHED_NO_EAGER_PRODUCER_ALLOC=1 restores the consumer-position allocation.
    // eager_producer[c][k] is the producer split of consumer split c's input k, or -1 when the copy stays at the consumer.
    std::vector<std::vector<int>> eager_producer;
    static const bool no_producer_alloc = ggml_env_flag("GGML_SCHED_NO_EAGER_PRODUCER_ALLOC", false);
    if (sched->eager_copies && !no_producer_alloc) {
        eager_producer.resize(sched->n_splits);
        for (int c = 0; c < sched->n_splits; c++) {
            struct ggml_backend_sched_split * cs = &sched->splits[c];
            eager_producer[c].assign(cs->n_inputs, -1);
            for (int k = 0; k < cs->n_inputs; k++) {
                struct ggml_tensor * x = cs->inputs[k];
                if (ggml_backend_sched_is_input(x) || ggml_nbytes(x) == 0) {
                    continue;
                }
                if (x->buffer != NULL && ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                    continue;
                }
                struct ggml_tensor * root = x;
                while (root->view_src) {
                    root = root->view_src;
                }
                const int ps = sched->hv_tensor_split_ids[hash_id(root)];
                if (ps < 0 || ps >= c || sched->splits[ps].backend_id == cs->backend_id) {
                    continue;
                }
                if (sched->backends[sched->splits[ps].backend_id]->iface.cpy_tensor_async_nowait == NULL) {
                    continue;
                }
                eager_producer[c][k] = ps;
            }
        }
    }

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];

        // add inputs to the graph copy so that they are allocated by ggml-alloc at the start of the split
        for (int j = 0; j < split->n_inputs; j++) {
            assert(graph_copy->size > (graph_copy->n_nodes + 1));

            struct ggml_tensor * input = split->inputs[j];
            const size_t input_id = hash_id(input);
            struct ggml_tensor * input_cpy = tensor_id_copy(input_id, split->backend_id, sched->cur_copy);

            // add a dependency to the input source so that it is not freed before the copy is done
            struct ggml_tensor * input_dep = ggml_view_tensor(sched->ctx, input);
            input_dep->src[0] = input;
            sched->node_backend_ids[graph_copy->n_nodes] = sched->hv_tensor_backend_ids[input_id];
            graph_copy->nodes[graph_copy->n_nodes++] = input_dep;

            // add a dependency to the input copy so that it is allocated at the start of the split
            // (eager-copied inputs were already placed after their producer split)
            if (eager_producer.empty() || eager_producer[i][j] < 0) {
                sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
            }
        }
        // halo-hybrid: views of input copies, after the copies they view (ggml-alloc initializes them as views)
        for (int j = 0; j < split->n_view_copies; j++) {
            assert(graph_copy->size > graph_copy->n_nodes);
            sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
            graph_copy->nodes[graph_copy->n_nodes++] = split->view_copies[j];
        }

        for (int j = split->i_start; j < split->i_end; j++) {
            assert(graph_copy->size > graph_copy->n_nodes);
            sched->node_backend_ids[graph_copy->n_nodes] = tensor_backend_id(graph->nodes[j]);
            graph_copy->nodes[graph_copy->n_nodes++] = graph->nodes[j];

            if (alloc_deps.empty()) {
                continue;
            }

            // add a dependency node so that the kept tensors are not freed before this node is computed
            auto it = alloc_deps.find(graph->nodes[j]);
            if (it != alloc_deps.end()) {
                const std::vector<ggml_tensor *> & keep = it->second;
                for (size_t k = 0; k < keep.size(); k += GGML_MAX_SRC) {
                    struct ggml_tensor * dep = ggml_view_tensor(sched->ctx, keep[k]);
                    for (size_t s = 0; s < GGML_MAX_SRC && k + s < keep.size(); s++) {
                        dep->src[s] = keep[k + s];
                    }
                    assert(graph_copy->size > graph_copy->n_nodes);
                    sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                    graph_copy->nodes[graph_copy->n_nodes++] = dep;
                    n_dep_nodes_added++;
                }
            }
        }
        // input copies of later splits that this split produces and that will be eager-copied: allocate them here
        if (!eager_producer.empty()) {
            for (int c = i + 1; c < sched->n_splits; c++) {
                struct ggml_backend_sched_split * cs = &sched->splits[c];
                for (int k = 0; k < cs->n_inputs; k++) {
                    if (eager_producer[c][k] != i) {
                        continue;
                    }
                    assert(graph_copy->size > graph_copy->n_nodes);
                    struct ggml_tensor * input_cpy = tensor_id_copy(hash_id(cs->inputs[k]), cs->backend_id, sched->cur_copy);
                    sched->node_backend_ids[graph_copy->n_nodes] = cs->backend_id;
                    graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
                }
            }
        }
    }

    // a mismatch means a backend added a dep with an `until` tensor that is not a node of the optimized graph
    GGML_ASSERT(n_dep_nodes_added == n_dep_nodes);

    if (sched->n_copies > 1) {
        // add input copies as leafs so that they are allocated first
        for (int i = 0; i < sched->n_graph_inputs; i++) {
            struct ggml_tensor * input = sched->graph_inputs[i];
            size_t id = hash_id(input);
            int backend_id = tensor_backend_id(input);
            for (int c = 0; c < sched->n_copies; c++) {
                struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                assert(graph_copy->size > graph_copy->n_leafs);
                graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
            }
        }

        for (int i = 0; i < sched->n_splits; i++) {
            struct ggml_backend_sched_split * split = &sched->splits[i];
            int backend_id = split->backend_id;
            for (int j = 0; j < split->n_inputs; j++) {
                struct ggml_tensor * input = split->inputs[j];
                size_t id = hash_id(input);
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                    sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                    assert(graph_copy->size > graph_copy->n_leafs);
                    graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
                }
            }
        }
    }

    // add leafs from the original graph
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        sched->leaf_backend_ids[graph_copy->n_leafs] = tensor_backend_id(leaf);
        assert(graph_copy->size > graph_copy->n_leafs);
        graph_copy->leafs[graph_copy->n_leafs++] = leaf;
    }

    // set ids for all splits
    for (int i = 0; i < sched->n_splits; ++i) {
        sched->splits[i].graph.uid = ggml_graph_next_uid();
    }
}

static void ggml_backend_sched_on_realloc(ggml_backend_sched_t sched, bool backend_ids_changed, bool graph_size_changed) {
    if (sched->callback_realloc != NULL) {
        sched->callback_realloc(sched, &sched->graph, backend_ids_changed, graph_size_changed, sched->callback_realloc_user_data);
    }

    if (sched->debug_realloc > 0) {
        // we are interested only in situations where the graph was reallocated even though its size remained the same [GGML_SCHED_DEBUG_REALLOC]
        // example: https://github.com/ggml-org/llama.cpp/pull/17143
        const bool unexpected = !backend_ids_changed && !graph_size_changed;

        if (unexpected || sched->debug_realloc > 1) {
            GGML_ABORT("%s: unexpected graph reallocation (graph size = %d, nodes = %d, leafs = %d), debug_realloc = %d\n", __func__,
                    sched->graph_size, sched->graph.n_nodes, sched->graph.n_leafs, sched->debug_realloc);
        }
    }
}

static size_t ggml_backend_sched_get_buffers_size(ggml_backend_sched_t sched) {
    size_t size = 0;
    for (int i = 0; i < sched->n_backends; i++) {
        size += ggml_gallocr_get_buffer_size(sched->galloc, i);
    }
    return size;
}

static bool ggml_backend_sched_alloc_splits(ggml_backend_sched_t sched) {
    bool backend_ids_changed = false;
    for (int i = 0; i < sched->graph.n_nodes; i++) {
        if (sched->node_backend_ids[i] != sched->prev_node_backend_ids[i] &&
            sched->bufts[sched->node_backend_ids[i]] != sched->bufts[sched->prev_node_backend_ids[i]]) {
            backend_ids_changed = true;
            break;
        }
    }
    if (!backend_ids_changed) {
        for (int i = 0; i < sched->graph.n_leafs; i++) {
            if (sched->leaf_backend_ids[i] != sched->prev_leaf_backend_ids[i] &&
                sched->bufts[sched->leaf_backend_ids[i]] != sched->bufts[sched->prev_leaf_backend_ids[i]]) {
                backend_ids_changed = true;
                break;
            }
        }
    }

    // allocate graph
    // with several plans the match against a plan requires the graph's buffer assignments, so a changed assignment
    // is covered; with a single plan any change re-reserves (upstream)
    const bool single_plan = ggml_gallocr_get_max_plans(sched->galloc) <= 1;
    if ((single_plan && backend_ids_changed) || !ggml_gallocr_alloc_graph_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: failed to allocate graph, reserving (backend_ids_changed = %d)\n", __func__, backend_ids_changed);
#endif
        static const bool reserve_log = ggml_env_flag("GGML_SCHED_RESERVE_LOG", false);
        if (reserve_log) {
            GGML_LOG_INFO("sched re-reserve: %d nodes, %d splits, backend_ids_changed %d, first '%s' ne[%lld,%lld,%lld]\n",
                    sched->graph.n_nodes, sched->n_splits, backend_ids_changed,
                    sched->graph.nodes[0]->name,
                    (long long) sched->graph.nodes[0]->ne[0], (long long) sched->graph.nodes[0]->ne[1],
                    (long long) sched->graph.nodes[0]->ne[2]);
        }

        // a reallocation with an unchanged graph size means that the previous reservation was not sufficient
        const bool graph_size_changed = sched->prev_graph_size != sched->graph_size;

        // a scheduler that shares its buffers plans each new graph in buffers sized for the graphs of all its users,
        // so only a growth of the buffers is a reallocation
        const bool shared = ggml_gallocr_buf_pool_shared(sched->galloc);
        if (!shared) {
            ggml_backend_sched_on_realloc(sched, backend_ids_changed, graph_size_changed);
        }

        // the re-allocation may cause the split inputs to be moved to a different address
        // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
        // halo-hybrid (local_sync): with a remote backend this wait covers the remote's whole command queue,
        // which in the prefill pipeline holds the OTHER lane's graph (1.5-2 s per 1024 tokens): the growing
        // shapes of a long prompt re-plan the allocation every ubatch, so the pipeline serialized here. This
        // scheduler's own remote work is complete (its outputs were fetched) and any pending reads of its
        // remote buffer are ordered ahead of a re-allocation by the queue, so only the local devices need it.
        for (int i = 0; i < sched->n_backends; i++) {
            if (sched->local_sync && ggml_backend_sched_backend_is_rpc(sched->backends[i])) {
                continue;
            }
            ggml_backend_synchronize(sched->backends[i]);
        }

        const size_t size_prev = shared ? ggml_backend_sched_get_buffers_size(sched) : 0;

        if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
            GGML_LOG_ERROR("%s: failed to reserve graph buffers\n", __func__);
            return false;
        }

        if (shared && ggml_backend_sched_get_buffers_size(sched) > size_prev) {
            ggml_backend_sched_on_realloc(sched, backend_ids_changed, graph_size_changed);
        }
        if (!ggml_gallocr_alloc_graph_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
            GGML_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            return false;
        }
    }

    return true;
}

static bool ggml_backend_sched_is_host_weight(const struct ggml_tensor * t) {
    return t->buffer != NULL &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// a graph input, or a view of one (views do not carry the flag; e.g. a slice of the output-row selector)
static bool ggml_backend_sched_is_input(const struct ggml_tensor * t) {
    while (t) {
        if (t->flags & GGML_TENSOR_FLAG_INPUT) {
            return true;
        }
        t = t->view_src;
    }
    return false;
}

static ggml_backend_event_t ggml_backend_sched_next_copy_event(ggml_backend_sched_t sched, int backend_id) {
    ggml_backend_event_t & ev = sched->copy_events[backend_id][sched->copy_event_next[backend_id]];
    sched->copy_event_next[backend_id] = (sched->copy_event_next[backend_id] + 1) % GGML_SCHED_COPY_EVENTS;
    const bool wrapped = ++sched->copy_event_used[backend_id] > GGML_SCHED_COPY_EVENTS;
    if (ev == NULL) {
        ev = ggml_backend_event_new(sched->backends[backend_id]->device);
    } else if (wrapped) {
        // the ring wrapped without a synchronize: a wait may still be queued on this slot's previous record, and a
        // re-record would rebind it (HIP binds a wait to the latest record) - let the old record complete first
        ggml_backend_event_synchronize(ev);
    }
    return ev;
}

// per-run state of the split loop, kept outside so two schedulers can interleave their splits
struct ggml_backend_sched_compute_state {
    int prev_backend_id = -1;
    // GGML_SCHED_TRACE_WAITS=1: count the host-blocking points of the split loop
    int n_wait_noinput = 0;  // split without cross-backend inputs -> host wait for the previous backend
    int n_wait_input   = 0;  // user input copied synchronously
    int n_wait_cpyfail = 0;  // async copy unavailable -> sync copy
    int64_t t_submit_us = 0; // host time spent submitting
    int64_t t_copy_us   = 0; // ... of which in the input copies (event waits + cpy_tensor_async)
    int64_t t_comp_us   = 0; // ... of which in graph_compute_async
    // remote fetch: local->remote sends (time waiting for the local producer) and remote->local fetch waits
    int n_remote_send = 0; int64_t t_remote_send_us = 0;
    int n_remote_wait = 0; int64_t t_remote_wait_us = 0;
    int n_remote_fetch = 0;
    // eager copies: inputs pushed, batched calls among them, host time in the eager loop
    int n_eager = 0; int n_eager_batch = 0; int64_t t_eager_us = 0;
    std::vector<int> eager_k;
    std::vector<const ggml_tensor *> eager_src;
    std::vector<ggml_tensor *> eager_dst;
};

static bool ggml_backend_sched_trace_waits() {
    static const bool v = ggml_env_flag("GGML_SCHED_TRACE_WAITS", false);
    return v;
}

static void ggml_backend_sched_trace_report(const char * tag, ggml_backend_sched_t sched, const ggml_backend_sched_compute_state & st) {
    if (ggml_backend_sched_trace_waits()) {
        GGML_LOG_INFO("sched-trace %s: splits %d, host waits: no-input %d, input-copy %d, sync-copy %d, submit %.1f ms (copies %.1f, compute %.1f); remote send %d (%.1f ms), fetch %d, fetch-wait %d (%.1f ms); eager %d in %d batches (%lld us)\n",
            tag, sched->n_splits, st.n_wait_noinput, st.n_wait_input, st.n_wait_cpyfail, st.t_submit_us/1000.0, st.t_copy_us/1000.0, st.t_comp_us/1000.0,
            st.n_remote_send, st.t_remote_send_us/1000.0, st.n_remote_fetch, st.n_remote_wait, st.t_remote_wait_us/1000.0,
            st.n_eager, st.n_eager_batch, (long long) st.t_eager_us);
    }
}

// the inputs of the next split that are computed on the backend of this split before it, and copied to host memory,
// are copied before this split computes, so that the next split waits for these copies instead of this split
// e.g. a CPU split runs while a GPU split computes, if it reads only the results of the earlier splits
static void ggml_backend_sched_prefetch_inputs(ggml_backend_sched_t sched, int split_id) {
    sched->n_prefetched = 0;
    if (split_id + 1 >= sched->n_splits) {
        return;
    }
    struct ggml_backend_sched_split * split = &sched->splits[split_id];
    struct ggml_backend_sched_split * next  = &sched->splits[split_id + 1];
    const int backend_id = split->backend_id;
    ggml_backend_t backend = sched->backends[backend_id];
    if (backend->iface.get_tensor_async == NULL) {
        return;
    }

    for (int i = 0; i < next->n_inputs && sched->n_prefetched < GGML_SCHED_MAX_SPLIT_INPUTS; i++) {
        struct ggml_tensor * input = next->inputs[i];
        if ((input->flags & GGML_TENSOR_FLAG_INPUT) || tensor_backend_id(input) != backend_id) {
            continue;
        }
        struct ggml_tensor * input_cpy = tensor_copy(input, next->backend_id, sched->cur_copy);
        if (input_cpy->buffer == NULL || !ggml_backend_buffer_is_host(input_cpy->buffer)) {
            continue;
        }

        // only results of earlier splits, the copy callback of this split runs later and can write other tensors (e.g. the MoE cache)
        const struct ggml_tensor * base = input->view_src ? input->view_src : input;
        if (base->buffer == NULL || ggml_backend_buffer_get_usage(base->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            continue;
        }

        // not if this split computes or writes the input
        bool written = false;
        for (int j = 0; j < split->graph.n_nodes && !written; j++) {
            const struct ggml_tensor * node = split->graph.nodes[j];
            written = !ggml_is_view_op(node->op) && (node == base || node->view_src == base);
        }
        if (written) {
            continue;
        }

        if (!sched->prefetch_tried[backend_id]) {
            sched->prefetch_tried[backend_id]  = true;
            sched->prefetch_events[backend_id] = ggml_backend_event_new(backend->device);
        }
        if (sched->prefetch_events[backend_id] == NULL) {
            return;
        }

        ggml_backend_tensor_get_async(backend, input, input_cpy->data, 0, ggml_nbytes(input));
        sched->prefetched[sched->n_prefetched++] = input;
    }

    if (sched->n_prefetched > 0) {
        sched->prefetch_split      = split_id + 1;
        sched->prefetch_backend_id = backend_id;
        ggml_backend_event_record(sched->prefetch_events[backend_id], backend);
    }
}

static enum ggml_status ggml_backend_sched_compute_split(ggml_backend_sched_t sched, int split_id, ggml_backend_sched_compute_state & st) {
    int & prev_backend_id = st.prev_backend_id;

    const int64_t t_split_start = ggml_time_us();
    {
        struct ggml_backend_sched_split * split = &sched->splits[split_id];
        int split_backend_id = split->backend_id;
        ggml_backend_t split_backend = sched->backends[split_backend_id];

        // ensure the previous split's async work has completed before we start
        // this split, the allocator may have reused buffer regions across splits
        // halo-hybrid (GGML_SCHED_OVERLAP_CUT): between two local devices a split without cross-backend inputs is
        // exactly the one that should overlap the previous split on the other device; its own stream order
        // protects the memory it touches and its peer copies wait for the destination's progress, so skip the
        // host-side wait
        static const bool overlap_cut = ggml_env_int("GGML_SCHED_OVERLAP_CUT", 4) > 0;   // the node count read above; 0 disables
        const bool skip_noinput_wait = overlap_cut && sched->overlap_cut_ok && prev_backend_id >= 0 &&
                !ggml_backend_sched_backend_unordered_copies(sched->backends[prev_backend_id]) &&
                !ggml_backend_sched_backend_unordered_copies(split_backend);
        if (!skip_noinput_wait && split->n_inputs == 0 && prev_backend_id >= 0 && prev_backend_id != split_backend_id) {
            st.n_wait_noinput++;
            if (sched->events[prev_backend_id][sched->cur_copy] != NULL) {
                ggml_backend_event_synchronize(sched->events[prev_backend_id][sched->cur_copy]);
            } else {
                ggml_backend_synchronize(sched->backends[prev_backend_id]);
            }
        }

        // copy the input tensors to the split backend
        const int64_t t_copy_start = ggml_time_us();
        const bool trace_sends = sched->trace_split_sends && ggml_backend_sched_backend_is_rpc(split_backend) && split->n_inputs <= 24;
        int64_t send_offs[25];
        // halo-hybrid: for a remote split, send the host-resident graph inputs (positions, pool tables: ready at graph
        // start, fire-and-forget) BEFORE the tensors produced by earlier splits, whose copy blocks on their producer;
        // the server then receives and unpacks the small messages while the local devices still compute, and only
        // the produced tensor is left on the critical path. GGML_SCHED_NO_INPUT_ORDER=1 restores graph order.
        static const bool no_input_order = ggml_env_flag("GGML_SCHED_NO_INPUT_ORDER", false);
        std::vector<int> ord(split->n_inputs);
        for (int i = 0; i < split->n_inputs; i++) { ord[i] = i; }
        if (!no_input_order && ggml_backend_sched_backend_is_rpc(split_backend) && split->n_inputs > 1) {
            std::stable_partition(ord.begin(), ord.end(), [&](int i) {
                const struct ggml_tensor * t = split->inputs[i];
                return ggml_backend_sched_is_input(t) && t->buffer && ggml_backend_buffer_is_host(t->buffer);
            });
        }
        // the weights in host memory are copied last, so that the copy callback can read the other inputs of the split
        if (split->n_inputs > 1) {
            std::stable_partition(ord.begin(), ord.end(), [&](int i) {
                return !ggml_backend_sched_is_host_weight(split->inputs[i]);
            });
        }
        ggml_backend_event_t last_input_ev = NULL;
        bool prefetched_next = false;
        for (int oi = 0; oi < split->n_inputs; oi++) {
            const int input_id = ord[oi];
            if (trace_sends) { send_offs[oi] = ggml_time_us() - t_copy_start; }
            ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, split->inputs[input_id]);
            struct ggml_tensor * input = split->inputs[input_id];
            struct ggml_tensor * input_cpy = tensor_copy(input, split_backend_id, sched->cur_copy);

            // after the non-weight copies, before host weights whose copy callback may queue large uploads
            if (!prefetched_next && ggml_backend_sched_is_host_weight(input)) {
                ggml_backend_sched_prefetch_inputs(sched, split_id);
                prefetched_next = true;
            }

            // read before the previous split, wait for the copy only
            if (split == &sched->splits[sched->prefetch_split]) {
                bool was_prefetched = false;
                for (int pi = 0; pi < sched->n_prefetched; pi++) {
                    if (sched->prefetched[pi] == input) {
                        ggml_backend_event_synchronize(sched->prefetch_events[sched->prefetch_backend_id]);
                        was_prefetched = true;
                        break;
                    }
                }
                if (was_prefetched) {
                    continue;
                }
            }

            if (ggml_nbytes(input) == 0) {
                // nothing to copy (e.g. an output selector for a ubatch without outputs) - and no reason to wait
                continue;
            }

            if (split->input_events && split->input_events[input_id] != NULL) {
                // already copied right after its producer (eager copies): only order this backend after that copy.
                // A batched eager copy shares one event among the inputs it moved: wait on it once.
                if (split->input_events[input_id] != last_input_ev) {
                    ggml_backend_event_wait(split_backend, split->input_events[input_id]);
                    last_input_ev = split->input_events[input_id];
                }
                split->input_events[input_id] = NULL;
                continue;
            }

            if (split->stages && split->stages[input_id].ev != NULL) {
                // fetched from a remote producer right behind its graph (remote fetch): wait for that queue
                // position only, then a stream-ordered upload on this backend
                struct ggml_backend_sched_stage * stg = &split->stages[input_id];
                const int64_t t_w0 = ggml_time_us();
                ggml_backend_event_synchronize(stg->ev);
                st.n_remote_wait++; st.t_remote_wait_us += ggml_time_us() - t_w0;
                ggml_backend_event_free(stg->ev);
                stg->ev = NULL;
                ggml_backend_tensor_set_async(split_backend, input_cpy, stg->data, 0, ggml_nbytes(input));
                continue;
            }

            if (sched->remote_fetch && split->stages && ggml_backend_sched_backend_is_rpc(split_backend) &&
                    !ggml_backend_buffer_is_host(input->buffer) &&
                    ggml_backend_buffer_get_usage(input->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                    !ggml_backend_sched_backend_is_rpc(input_backend) && split_backend->iface.set_tensor_async) {
                // a local device's output for the remote split: download it (waits for the local producer only),
                // then queue the upload behind the remote's in-flight commands instead of draining its queue
                struct ggml_backend_sched_stage * stg = &split->stages[input_id];
                void * data = ggml_backend_sched_stage_reserve(stg, ggml_nbytes(input));
                const int64_t t_s0 = ggml_time_us();
                ggml_backend_tensor_get_async(input_backend, input, data, 0, ggml_nbytes(input));
                ggml_backend_synchronize(input_backend);
                st.n_remote_send++; st.t_remote_send_us += ggml_time_us() - t_s0;
                if (ggml_backend_sched_trace_waits()) {
                    static int n_logged = 0;
                    if (n_logged < 32) {
                        n_logged++;
                        GGML_LOG_INFO("sched-trace remote-send: %s [%s] %zu bytes %s -> %s (split %d) waited %.1f ms\n",
                            input->name, ggml_op_desc(input), ggml_nbytes(input), ggml_backend_name(input_backend), ggml_backend_name(split_backend),
                            split_id, (ggml_time_us() - t_s0) / 1000.0);
                    }
                }
                ggml_backend_tensor_set_async(split_backend, input_cpy, data, 0, ggml_nbytes(input));
                continue;
            }

            if (ggml_backend_sched_is_input(input) && sched->async_inputs &&
                    ggml_backend_buffer_is_host(input->buffer) && split_backend->iface.set_tensor_async &&
                    ggml_is_contiguous(input) && ggml_nbytes(input) > 0) {
                // stream-ordered: the previous reader of input_cpy on this backend precedes it in the stream
                ggml_backend_tensor_set_async(split_backend, input_cpy, input->data, 0, ggml_nbytes(input));
            } else if (input->flags & GGML_TENSOR_FLAG_INPUT) {
                st.n_wait_input++;
                if (ggml_backend_sched_trace_waits()) {
                    static int n_logged = 0;
                    if (n_logged < 48) {
                        n_logged++;
                        GGML_LOG_INFO("sched-trace input-copy: %s [%s] %zu bytes %s -> %s (split %d, %d nodes, first %s)\n",
                            input->name, ggml_op_desc(input), ggml_nbytes(input), ggml_backend_name(input_backend), ggml_backend_name(split_backend),
                            split_id, split->graph.n_nodes, split->graph.n_nodes > 0 ? split->graph.nodes[0]->name : "-");
                    }
                }
                // inputs from the user must be copied immediately to prevent the user overwriting the data before the copy is done
                // halo-hybrid: the host writes input_cpy directly, so everything QUEUED on this backend must be done, not
                // only its last split: the peer copies that split's outputs take to later splits on other backends are
                // issued on this stream after the split's event (and wait there for the destination's progress), and
                // read memory the allocator may have given input_cpy (Qwen3.8 hybrid, upstream #28432's alloc deps moved
                // the card's layout: the experts' input x overwritten by attn_inp_k_idxs before its copy to the APU,
                // KLD 0.04 -> 0.24). A host synchronize of the stream covers them; the split event did not.
                ggml_backend_synchronize(split_backend);
                ggml_backend_tensor_copy(input, input_cpy);
            } else {
                // wait for the split backend to finish using the input before overwriting it
                if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                    ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
                } else {
                    ggml_backend_synchronize(split_backend);
                }

                if (sched->callback_copy != NULL && ggml_backend_sched_is_host_weight(input) &&
                    sched->callback_copy(split_backend, input, input_cpy, &split->graph, sched->callback_copy_user_data)) {
                    continue;
                }
                {
                    // try async copy, but if not possible, we can still use a sync copy without synchronizing the dst backend, since we handle the synchronization here with multiple copies and events
                    // TODO: add public function to facilitate this, since applications do not have direct access to the backend interface
                    // halo-hybrid (GGML_SCHED_OVERLAP_CUT): a cut split may still be running on this destination, and the
                    // copy's buffer may alias memory it uses; the copy runs on the source's queue, so make that queue
                    // wait for everything already queued here (decode graphs with the cut only)
                    // The same write-after-read hazard exists whenever this split backend has scheduler events: the wait
                    // above then only orders the destination's own stream, while the copy is issued on the source's
                    // stream and can overwrite input_cpy (or memory the allocator aliased with it) while the destination
                    // still reads it. Without events the host synchronize above covered it. With the APU on events
                    // (9375f16ec) a server-side scheduler (card + APU behind ggml-rpc, no overlap cut) had the card
                    // overwrite the APU's expert ids mid-read: out-of-range experts, APU page faults at GLM decode.
                    {
                        static const bool oc = ggml_env_int("GGML_SCHED_OVERLAP_CUT", 4) > 0;
                        // (scoped to an integrated-GPU destination, the case 9375f16ec moved onto events; discrete-GPU
                        // destinations have run on events since before the lanes and keep their measured ordering)
                        const bool dst_events = sched->events[split_backend_id][sched->cur_copy] != NULL && split_backend->device != NULL &&
                                ggml_backend_dev_type(split_backend->device) == GGML_BACKEND_DEVICE_TYPE_IGPU;
                        if (((oc && sched->overlap_cut_ok) || dst_events) && input_backend != split_backend &&
                                !ggml_backend_sched_backend_unordered_copies(input_backend) &&
                                !ggml_backend_sched_backend_unordered_copies(split_backend) &&
                                input_backend->iface.event_wait != NULL) {
                            ggml_backend_event_t ev = ggml_backend_sched_next_copy_event(sched, split_backend_id);
                            if (ev != NULL) {
                                ggml_backend_event_record(ev, split_backend);
                                ggml_backend_event_wait(input_backend, ev);
                            }
                        }
                    }
                    if (!split_backend->iface.cpy_tensor_async || !split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy)) {
                        st.n_wait_cpyfail++;
                        if (ggml_backend_sched_trace_waits()) {
                            static int n_logged = 0;
                            if (n_logged < 256) {
                                n_logged++;
                                GGML_LOG_INFO("sched-trace sync-copy: %s [%s] %zu bytes %s -> %s (split %d, first %s)\n",
                                    input->name, ggml_op_desc(input), ggml_nbytes(input), ggml_backend_name(input_backend), ggml_backend_name(split_backend),
                                    split_id, split->graph.n_nodes > 0 ? split->graph.nodes[0]->name : "-");
                            }
                        }
                        ggml_backend_synchronize(input_backend);
                        // (all queued work, not the split event: see the user-input copy above)
                        ggml_backend_synchronize(split_backend);
                        ggml_backend_tensor_copy(input, input_cpy);
                    }
                }
            }
        }
        if (!prefetched_next) {
            ggml_backend_sched_prefetch_inputs(sched, split_id);
        }

        st.t_copy_us += ggml_time_us() - t_copy_start;
        if (trace_sends) {
            send_offs[split->n_inputs] = ggml_time_us() - t_copy_start;
            char buf[512]; int p = snprintf(buf, sizeof(buf), "sched-sends split %d (%d inputs, %.0f us):", split_id, split->n_inputs, (double) send_offs[split->n_inputs]);
            for (int i = 0; i < split->n_inputs && p < (int) sizeof(buf) - 40; i++) {
                p += snprintf(buf + p, sizeof(buf) - p, " %s=%lld", split->inputs[ord[i]]->name, (long long) (send_offs[i + 1] - send_offs[i]));
            }
            GGML_LOG_INFO("%s\n", buf);
        }

        if (!sched->callback_eval) {
            const int64_t t_comp_start = ggml_time_us();
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            st.t_comp_us += ggml_time_us() - t_comp_start;
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
        } else {
            // similar to ggml_backend_compare_graph_backend
            for (int j0 = 0; j0 < split->graph.n_nodes; j0++) {
                struct ggml_tensor * t = split->graph.nodes[j0];

                // check if the user needs data from this node
                bool need = sched->callback_eval(t, true, sched->callback_eval_user_data);

                int j1 = j0;

                // determine the range [j0, j1] of nodes that can be computed together
                while (!need && j1 < split->graph.n_nodes - 1) {
                    t = split->graph.nodes[++j1];
                    need = sched->callback_eval(t, true, sched->callback_eval_user_data);
                }

                struct ggml_cgraph gv = ggml_graph_view(&split->graph, j0, j1 + 1);

                enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &gv);
                if (ec != GGML_STATUS_SUCCESS) {
                    return ec;
                }

                // TODO: pass backend to the callback, then the user can decide if they want to synchronize
                ggml_backend_synchronize(split_backend);

                if (need && !sched->callback_eval(t, false, sched->callback_eval_user_data)) {
                    break;
                }

                j0 = j1;
            }
        }

        // remote fetch: queue the download of this remote split's outputs that later local splits consume right
        // behind its graph, and leave the consumer a queue marker to wait on (instead of draining the queue)
        if (sched->remote_fetch && ggml_backend_sched_backend_is_rpc(split_backend)) {
            for (int c = split_id + 1; c < sched->n_splits; c++) {
                struct ggml_backend_sched_split * cs = &sched->splits[c];
                if (cs->backend_id == split_backend_id || cs->stages == NULL ||
                        ggml_backend_sched_backend_is_rpc(sched->backends[cs->backend_id]) ||
                        !sched->backends[cs->backend_id]->iface.set_tensor_async) {
                    continue;
                }
                for (int k = 0; k < cs->n_inputs; k++) {
                    struct ggml_tensor * x = cs->inputs[k];
                    if (ggml_backend_sched_is_input(x) || ggml_nbytes(x) == 0 || cs->stages[k].ev != NULL) {
                        continue;
                    }
                    struct ggml_tensor * root = x;
                    while (root->view_src) {
                        root = root->view_src;
                    }
                    if (sched->hv_tensor_split_ids[hash_id(root)] != split_id) {
                        continue;
                    }
                    if (ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        continue;
                    }
                    struct ggml_backend_sched_stage * stg = &cs->stages[k];
                    void * data = ggml_backend_sched_stage_reserve(stg, ggml_nbytes(x));
                    ggml_backend_tensor_get_async(split_backend, x, data, 0, ggml_nbytes(x));
                    ggml_backend_event_t ev = ggml_backend_event_new(split_backend->device);
                    if (ev == NULL) {
                        // no events: fall back to the lazy sync copy at the consumer
                        continue;
                    }
                    ggml_backend_event_record(ev, split_backend);
                    stg->ev = ev;
                    st.n_remote_fetch++;
                }
            }
        }

        // eager copies: push this split's outputs that later splits on other backends consume, now, on this
        // backend's queue (right behind their producer), and leave the consumer an event to wait on.
        // Batched (cpy_tensors_async_nowait): all the inputs of one consumer split go in one call (CUDA: one peer copy
        // kernel) behind ONE event record shared by those inputs; the consumer waits on it once. At a MoE boundary
        // (ffn_norm output, expert weights, ids -> the expert device) that is 1 launch + 1 record + 1 wait instead of
        // 3 + 3 + 3; on gfx1201 -> gfx1151 each record/wait pair costs ~10 us of queue time even when the host is ahead
        // (producer end -> expert start 45.6 -> 25.9 us, test-peer-copy-batch perf). The event is recorded once and
        // only this consumer split waits on it, so sharing it does not create the re-record serialisation of a
        // per-device event. GGML_SCHED_NO_COPY_BATCH=1 disables it.
        if (sched->eager_copies && split_backend->iface.cpy_tensor_async_nowait) {
            static const bool no_batch = ggml_env_flag("GGML_SCHED_NO_COPY_BATCH", false);
            const bool batch = !no_batch && split_backend->iface.cpy_tensors_async_nowait != NULL;
            const int64_t t_eager_start = ggml_time_us();
            for (int c = split_id + 1; c < sched->n_splits; c++) {
                struct ggml_backend_sched_split * cs = &sched->splits[c];
                if (cs->backend_id == split_backend_id) {
                    continue;
                }
                ggml_backend_t dst_backend = sched->backends[cs->backend_id];
                // an eager copy runs on this (source) stream and can land on memory the destination's pending output
                // reads still use (a differently allocated next graph): wait on the destination's output-read event once.
                // Integrated-GPU destinations only, as in the copy path above: a discrete destination's reads are
                // ordered by its own stream ahead of this graph's first split there, which every eager source depends on
                static const bool no_eager_fence = ggml_env_flag_unsafe("GGML_SCHED_NO_EAGER_FENCE", false,
                        "lets eager copies onto an integrated GPU overwrite memory its pending output reads still use");
                ggml_backend_event_t out_ev = sched->out_ev[cs->backend_id][sched->out_ev_last[cs->backend_id]];
                if (!no_eager_fence && sched->out_ev_pending[cs->backend_id] && out_ev != NULL &&
                        dst_backend->device != NULL && ggml_backend_dev_type(dst_backend->device) == GGML_BACKEND_DEVICE_TYPE_IGPU &&
                        split_backend->iface.event_wait != NULL) {
                    ggml_backend_event_wait(split_backend, out_ev);
                    sched->out_ev_pending[cs->backend_id] = false;
                }
                st.eager_k.clear();
                for (int k = 0; k < cs->n_inputs; k++) {
                    struct ggml_tensor * x = cs->inputs[k];
                    if (ggml_backend_sched_is_input(x) || ggml_nbytes(x) == 0 || cs->input_events[k] != NULL) {
                        continue;
                    }
                    // the producer of a view is the viewed tensor's producer
                    struct ggml_tensor * root = x;
                    while (root->view_src) {
                        root = root->view_src;
                    }
                    if (sched->hv_tensor_split_ids[hash_id(root)] != split_id) {
                        continue;
                    }
                    if (ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        continue;
                    }
                    st.eager_k.push_back(k);
                }
                const int n_k = (int) st.eager_k.size();
                if (n_k == 0) {
                    continue;
                }
                if (batch && n_k > 1) {
                    ggml_backend_event_t ev = ggml_backend_sched_next_copy_event(sched, split_backend_id);
                    if (ev != NULL) {
                        st.eager_src.resize(n_k);
                        st.eager_dst.resize(n_k);
                        for (int i = 0; i < n_k; i++) {
                            st.eager_src[i] = cs->inputs[st.eager_k[i]];
                            st.eager_dst[i] = tensor_copy(cs->inputs[st.eager_k[i]], cs->backend_id, sched->cur_copy);
                        }
                        if (split_backend->iface.cpy_tensors_async_nowait(split_backend, dst_backend, n_k,
                                st.eager_src.data(), st.eager_dst.data())) {
                            ggml_backend_event_record(ev, split_backend);
                            for (int i = 0; i < n_k; i++) {
                                cs->input_events[st.eager_k[i]] = ev;
                            }
                            st.n_eager += n_k;
                            st.n_eager_batch++;
                            continue;
                        }
                    }
                }
                for (int i = 0; i < n_k; i++) {
                    const int k = st.eager_k[i];
                    struct ggml_tensor * x = cs->inputs[k];
                    ggml_backend_event_t ev = ggml_backend_sched_next_copy_event(sched, split_backend_id);
                    if (ev == NULL) {
                        continue;
                    }
                    struct ggml_tensor * input_cpy = tensor_copy(x, cs->backend_id, sched->cur_copy);
                    if (!split_backend->iface.cpy_tensor_async_nowait(split_backend, dst_backend, x, input_cpy)) {
                        continue;
                    }
                    ggml_backend_event_record(ev, split_backend);
                    cs->input_events[k] = ev;
                    st.n_eager++;
                }
            }
            st.t_eager_us += ggml_time_us() - t_eager_start;
        }

        // record the event of this split
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
        }

        prev_backend_id = split_backend_id;
    }
    st.t_submit_us += ggml_time_us() - t_split_start;

    return GGML_STATUS_SUCCESS;
}

// halo-hybrid: GGML_SCHED_TRACE_SPLITS=N lists the split structure of the first N graphs with 40+ splits computed on
// the single path (a two-host decode step), and times the input sends of their remote splits
static int ggml_backend_sched_trace_splits_n() {
    static const int n = (int) ggml_env_int("GGML_SCHED_TRACE_SPLITS", 0);
    return n;
}
static bool ggml_backend_sched_trace_splits_now(ggml_backend_sched_t sched) {
    static int logged = 0;
    if (logged >= ggml_backend_sched_trace_splits_n() || sched->n_splits < 40) {
        return false;
    }
    logged++;
    return true;
}

// halo-hybrid: input events are set by eager copies at their producer and consumed (reset) by the consumer split; an
// aborted compute can leave some set, and a reused graph would then wait on a stale event and skip its copy - clear
// them at every compute entry
static void ggml_backend_sched_clear_input_events(ggml_backend_sched_t sched) {
    for (int i = 0; i < sched->n_splits; i++) {
        ggml_backend_sched_split & sp = sched->splits[i];
        if (sp.input_events) { memset(sp.input_events, 0, sp.inputs_capacity * sizeof(ggml_backend_event_t)); }
    }
}

static enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    ggml_backend_sched_clear_input_events(sched);
    ggml_backend_sched_compute_state st;
    if (ggml_backend_sched_trace_splits_now(sched)) {
        for (int i = 0; i < sched->n_splits; i++) {
            const struct ggml_backend_sched_split * sp = &sched->splits[i];
            GGML_LOG_INFO("sched-splits %2d: %-28s nodes %5d (%s .. %s) inputs %d:%s%s%s%s\n", i,
                ggml_backend_name(sched->backends[sp->backend_id]), sp->graph.n_nodes,
                sp->graph.n_nodes > 0 ? sp->graph.nodes[0]->name : "-",
                sp->graph.n_nodes > 0 ? sp->graph.nodes[sp->graph.n_nodes - 1]->name : "-", sp->n_inputs,
                sp->n_inputs > 0 ? " " : "", sp->n_inputs > 0 ? sp->inputs[0]->name : "",
                sp->n_inputs > 1 ? " " : "", sp->n_inputs > 1 ? sp->inputs[1]->name : "");
        }
        sched->trace_split_sends = true;
    }
    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
        enum ggml_status ec = ggml_backend_sched_compute_split(sched, split_id, st);
        if (ec != GGML_STATUS_SUCCESS) {
            return ec;
        }
    }
    ggml_backend_sched_trace_report("single", sched, st);
    sched->trace_split_sends = false;
    return GGML_STATUS_SUCCESS;
}

// halo-hybrid: data hazards on the persistent state two lanes share (KV / recurrent caches: buffers that are neither
// weights nor compute). The alternating submission a0 b0 a1 b1 ... orders a's split j before b's split i only when both
// run on the same backend stream and j <= i, so every write of a to a cache tensor must reach b's reads and writes of
// it that way, and every read of a must precede b's writes the same way. Per whole cache tensor (conservative). Returns
// the number of violations, logging the first n_log.
// The pair guard's per-pair lines are debug output unless GGML_SCHED_PAIR_DEBUG is set (then warnings, as the
// tests/halo scheduler checks parse them: keep their text); the first serialised pair logs one warning per process
// (llama-server hides library INFO lines by default, and a lost overlap costs prefill speed).
static enum ggml_log_level ggml_backend_sched_pair_log_level(void) {
    static const bool pair_debug = ggml_env_flag("GGML_SCHED_PAIR_DEBUG", false);
    return pair_debug ? GGML_LOG_LEVEL_WARN : GGML_LOG_LEVEL_DEBUG;
}

static int ggml_backend_sched_pair_hazards(ggml_backend_sched_t sa, ggml_backend_sched_t sb, int n_log, int * n_shared = nullptr, int a_shift = 0, int * n_cross = nullptr) {
    struct acc { int split; int backend; bool write; };
    std::unordered_map<const ggml_tensor *, std::vector<acc>> use[2];
    auto root = [](const ggml_tensor * t) {
        while (t->view_src) {
            t = t->view_src;
        }
        return t;
    };
    auto cache = [](const ggml_tensor * r) {
        return r->buffer != nullptr && ggml_backend_buffer_get_usage(r->buffer) == GGML_BACKEND_BUFFER_USAGE_ANY;
    };
    ggml_backend_sched_t lanes[2] = { sa, sb };
    for (int l = 0; l < 2; l++) {
        ggml_backend_sched_t s = lanes[l];
        for (int i = 0; i < s->n_splits; i++) {
            const ggml_backend_sched_split & sp = s->splits[i];
            for (int k = 0; k < sp.n_inputs; k++) {   // an input copied in from another backend: read at this split
                const ggml_tensor * r = root(sp.inputs[k]);
                if (cache(r)) {
                    use[l][r].push_back({ i + (l == 0 ? a_shift : 0), sp.backend_id, false });
                }
            }
            for (int n = 0; n < sp.graph.n_nodes; n++) {
                const ggml_tensor * t = sp.graph.nodes[n];
                if (ggml_op_is_empty(t->op) || ggml_is_empty(t)) {
                    continue;
                }
                const ggml_tensor * r = root(t);
                const int si = i + (l == 0 ? a_shift : 0);   // a_shift: self-test, delays a so hazards must show
                if (cache(r)) {
                    use[l][r].push_back({ si, sp.backend_id, true });
                }
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (t->src[j] && cache(root(t->src[j]))) {
                        use[l][root(t->src[j])].push_back({ si, sp.backend_id, false });
                    }
                }
            }
        }
    }
    int n_bad = 0;
    if (n_shared) {
        *n_shared = 0;
    }
    if (n_cross) {
        *n_cross = 0;
    }
    for (const auto & [r, ua] : use[0]) {
        const auto it = use[1].find(r);
        if (it == use[1].end()) {
            continue;
        }
        if (n_shared) {
            (*n_shared)++;
        }
        for (const acc & x : ua) {
            for (const acc & y : it->second) {
                if (!x.write && !y.write) {
                    continue;
                }
                if (x.split <= y.split && x.backend == y.backend) {
                    continue;
                }
                if (n_cross && x.backend != y.backend) {
                    (*n_cross)++;
                }
                if (n_bad++ < n_log) {
                    ggml_log_internal(ggml_backend_sched_pair_log_level(), "  pair hazard on %s: a %s at split %d (%s) | b %s at split %d (%s)\n", r->name,
                        x.write ? "writes" : "reads", x.split, ggml_backend_name(sa->backends[x.backend]),
                        y.write ? "writes" : "reads", y.split, ggml_backend_name(sb->backends[y.backend]));
                }
            }
        }
    }
    return n_bad;
}

enum ggml_status ggml_backend_sched_graph_compute_async_pair(ggml_backend_sched_t sched_a, ggml_backend_sched_t sched_b) {
    GGML_ASSERT(sched_a && sched_b && sched_a != sched_b);
    GGML_ASSERT(sched_a->is_alloc && sched_b->is_alloc);
    GGML_ASSERT(!sched_a->callback_eval && !sched_b->callback_eval);
    GGML_ASSERT(sched_a->n_backends == sched_b->n_backends);
    for (int i = 0; i < sched_a->n_backends; i++) {
        GGML_ASSERT(sched_a->backends[i] == sched_b->backends[i]);
    }
    ggml_backend_sched_clear_input_events(sched_a);
    ggml_backend_sched_clear_input_events(sched_b);

    // halo-hybrid: the interleaving below is only safe when both lanes have the same split structure (split i of a
    // and of b cover the same layers on the same backend, so a's writes to the KV / recurrent state of a layer are
    // queued before b's reads). Different structures (e.g. a different ubatch width changing placement) fall back to
    // running a completely, then b - still correct, just without overlap.
    bool by_hazard = false; // admitted by the hazard check, which models the alternating order only
    {
        // same layers per split = same backend and the same first and last node (by name); node COUNTS may differ
        // legitimately (e.g. Qwen3.8's QSA indexer scoring only exists once a lane's ubatch sees > 2051 KV cells)
        auto node_name = [](const ggml_backend_sched_split & sp, bool last) -> const char * {
            return sp.graph.n_nodes > 0 ? sp.graph.nodes[last ? sp.graph.n_nodes - 1 : 0]->name : "";
        };
        bool same = sched_a->n_splits == sched_b->n_splits;
        for (int i = 0; same && i < sched_a->n_splits; i++) {
            const ggml_backend_sched_split & xa = sched_a->splits[i];
            const ggml_backend_sched_split & xb = sched_b->splits[i];
            same = xa.backend_id == xb.backend_id && strcmp(node_name(xa, false), node_name(xb, false)) == 0 &&
                   strcmp(node_name(xa, true), node_name(xb, true)) == 0;
        }
        // a pair whose split names differ still interleaves when it has no cache hazards (a batch that starts a sequence:
        // 2 x 4096 tokens 4.8 -> 3.1 s; GGML_SCHED_PAIR_HAZARD=0 keeps the name guard alone);
        // GGML_SCHED_PAIR_DEBUG=1 counts the cache hazards of every pair (accepted or not)
        static const bool pair_debug  = ggml_env_flag("GGML_SCHED_PAIR_DEBUG", false);
        static const bool pair_hazard = ggml_env_flag("GGML_SCHED_PAIR_HAZARD", true);
        // the name guard's argument (a's accesses to a layer's cache are queued on the same stream ahead of b's) needs
        // every cache tensor to stay on one backend. A split on another backend breaks it: an op the GPU kernels do not
        // take at that shape reads a cache the GPU writes (the random-weight glm5next: MLA flash attention and
        // DSV4_HC_MIX on the CPU, 2026-10-10), or a layout puts a cache reader on the other device. So with hazard
        // checking on, a pair is admitted only without cache hazards whether its names match or not (~0.2-0.5 ms per
        // pair; Swift's and GLM-5.3's production pairs have none). Quiet unless it refuses, then it names the tensors.
        // A names-match pair is refused only for a hazard that crosses backends (the case the check was added for:
        // a CPU split, or a cache reader on the other device). A same-backend reorder (a's access at a later split
        // than b's on one stream) is what the name guard always admitted: in the soak layout (two slots, one lane a
        // generating ubatch beside the other slot's prompt ubatch) every such pair showed 4 same-stream reorders on a
        // recurrent state and no cross-backend hazard, and refusing them serialised the pair under every short
        // answer (2026-10-11: short-answer decode 44 -> 36 t/s). Those lanes touch disjoint cells (different
        // sequences), so the reorder is benign, as it was before the check.
        bool refused = false; // names match, but the lanes leave cross-backend cache hazards
        if (pair_debug || pair_hazard) {
            static int n_hz_logged      = 0;
            static int n_refused_logged = 0;
            static int n_reorder_logged = 0;
            const bool log_hz      = (pair_debug || !same) && n_hz_logged < 8;
            const bool log_refusal = pair_debug || n_refused_logged < 4;
            int n_shared = 0;
            int n_cross  = 0;
            // per-hazard lines only with the pair's own line, or for a pair that would be refused (names match), so a
            // serialised names-differ pair never prints orphan lines in production
            const int n_bad = ggml_backend_sched_pair_hazards(sched_a, sched_b, (log_hz || (same && log_refusal)) ? 8 : 0, &n_shared, 0, &n_cross);
            if (log_hz) {
                n_hz_logged++;
                ggml_log_internal(ggml_backend_sched_pair_log_level(), "%s: names %s, %d vs %d splits, %d cache tensors shared, %d cache hazards\n", __func__,
                    same ? "match" : "differ", sched_a->n_splits, sched_b->n_splits, n_shared, n_bad);
                if (ggml_env_int("GGML_SCHED_PAIR_DEBUG", 0) >= 2) {
                    ggml_log_internal(ggml_backend_sched_pair_log_level(), "%s: self-test, a delayed one split: %d cache hazards\n", __func__,
                        ggml_backend_sched_pair_hazards(sched_a, sched_b, 2, nullptr, 1));
                }
            }
            if (pair_hazard && !same && n_bad == 0) {
                same      = true;
                by_hazard = true;
            } else if (pair_hazard && same && n_cross > 0) {
                same    = false;
                refused = true;
                if (log_refusal) {
                    n_refused_logged++;
                    ggml_log_internal(ggml_backend_sched_pair_log_level(), "%s: the lanes match but leave %d cache hazards (%d across backends): running them one after the other\n",
                        __func__, n_bad, n_cross);
                }
            } else if (pair_hazard && same && n_bad > 0 && (pair_debug || n_reorder_logged++ < 4)) {
                ggml_log_internal(ggml_backend_sched_pair_log_level(), "%s: the lanes match with %d same-stream reorders and no cross-backend hazard: interleaving (name guard)\n",
                    __func__, n_bad);
            }
        }
        if (!same) {
            static bool told = false;
            if (!told) {
                told = true;
                GGML_LOG_WARN("%s: a prefill lane pair ran one lane after the other (%s), so its devices did not overlap; "
                    "GGML_SCHED_PAIR_DEBUG=1 logs every pair\n", __func__, refused ? "cross-backend cache hazards" : "the split structures differ");  // (not the parsed texts)
            }
            static int n_logged = 0;
            if (!refused && n_logged++ < 4) {
                ggml_log_internal(ggml_backend_sched_pair_log_level(), "%s: the two lanes have different split structures (%d vs %d splits): running them one after the other\n",
                    __func__, sched_a->n_splits, sched_b->n_splits);
                const int n = std::max(sched_a->n_splits, sched_b->n_splits);
                for (int i = 0; i < n; i++) {
                    const ggml_backend_sched_split * xa = i < sched_a->n_splits ? &sched_a->splits[i] : nullptr;
                    const ggml_backend_sched_split * xb = i < sched_b->n_splits ? &sched_b->splits[i] : nullptr;
                    const bool diff = !xa || !xb || xa->backend_id != xb->backend_id ||
                        (xa->graph.n_nodes && xb->graph.n_nodes && (strcmp(xa->graph.nodes[0]->name, xb->graph.nodes[0]->name) != 0 ||
                         strcmp(xa->graph.nodes[xa->graph.n_nodes-1]->name, xb->graph.nodes[xb->graph.n_nodes-1]->name) != 0));
                    if (diff) {
                        ggml_log_internal(ggml_backend_sched_pair_log_level(), "  split %d: a %s %d nodes (%s .. %s) | b %s %d nodes (%s .. %s)\n", i,
                            xa ? ggml_backend_name(sched_a->backends[xa->backend_id]) : "-", xa ? xa->i_end - xa->i_start : 0,
                            xa && xa->graph.n_nodes ? xa->graph.nodes[0]->name : "-", xa && xa->graph.n_nodes ? xa->graph.nodes[xa->graph.n_nodes-1]->name : "-",
                            xb ? ggml_backend_name(sched_b->backends[xb->backend_id]) : "-", xb ? xb->i_end - xb->i_start : 0,
                            xb && xb->graph.n_nodes ? xb->graph.nodes[0]->name : "-", xb && xb->graph.n_nodes ? xb->graph.nodes[xb->graph.n_nodes-1]->name : "-");
                    }
                }
            }
            ggml_backend_sched_compute_state st;
            for (int split_id = 0; split_id < sched_a->n_splits; split_id++) {
                enum ggml_status ec = ggml_backend_sched_compute_split(sched_a, split_id, st);
                if (ec != GGML_STATUS_SUCCESS) {
                    return ec;
                }
            }
            ggml_backend_sched_compute_state st2;
            for (int split_id = 0; split_id < sched_b->n_splits; split_id++) {
                enum ggml_status ec = ggml_backend_sched_compute_split(sched_b, split_id, st2);
                if (ec != GGML_STATUS_SUCCESS) {
                    return ec;
                }
            }
            return GGML_STATUS_SUCCESS;
        }
    }

    // Splits are submitted alternately: a0 b0 a1 b1 ... Each backend runs its own in-order stream, so
    // while a1 (say, the experts on the second device) waits for a0, b0 already runs on the first device.
    // Cross-graph ordering (b reads the KV/recurrent state a writes at the same layer) follows from a's
    // split i being queued on the shared stream before b's split i.
    ggml_backend_sched_compute_state st_a, st_b;

    // With a remote backend (RPC: asynchronous, serial on its own host, no stream-ordered copies) the
    // alternating order runs both lanes in lockstep: they reach their remote split together, queue behind
    // each other on the remote host, and the local devices idle meanwhile. Instead run lane a through its
    // remote split (submitted asynchronously), then lane b's local splits while the remote host computes a,
    // then the tails. Cross-lane ordering still holds: every split of a precedes the same split of b on
    // every backend. GGML_SCHED_PAIR_LOCKSTEP=1 restores the alternating order. A pair admitted by the hazard check
    // keeps that guarantee only with the remote split at the same index in both lanes (else b's splits between them
    // would run before a's): otherwise it alternates, the order the check validated.
    static const bool lockstep = ggml_env_flag("GGML_SCHED_PAIR_LOCKSTEP", false);
    const int ra = ggml_backend_sched_first_remote_split(sched_a);
    const int rb = ggml_backend_sched_first_remote_split(sched_b);
    if (!lockstep && ra >= 0 && rb >= 0 && !(by_hazard && ra != rb)) {
        struct phase { ggml_backend_sched_t sched; int from; int to; ggml_backend_sched_compute_state * st; };
        const phase phases[4] = {
            { sched_a, 0,      ra + 1,             &st_a },
            { sched_b, 0,      rb + 1,             &st_b },
            { sched_a, ra + 1, sched_a->n_splits,  &st_a },
            { sched_b, rb + 1, sched_b->n_splits,  &st_b },
        };
        for (const phase & ph : phases) {
            for (int split_id = ph.from; split_id < ph.to; split_id++) {
                enum ggml_status ec = ggml_backend_sched_compute_split(ph.sched, split_id, *ph.st);
                if (ec != GGML_STATUS_SUCCESS) {
                    return ec;
                }
            }
        }
        ggml_backend_sched_trace_report("pair-a", sched_a, st_a);
        ggml_backend_sched_trace_report("pair-b", sched_b, st_b);
        return GGML_STATUS_SUCCESS;
    }

    const int n = std::max(sched_a->n_splits, sched_b->n_splits);
    for (int split_id = 0; split_id < n; split_id++) {
        if (split_id < sched_a->n_splits) {
            enum ggml_status ec = ggml_backend_sched_compute_split(sched_a, split_id, st_a);
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
        }
        if (split_id < sched_b->n_splits) {
            enum ggml_status ec = ggml_backend_sched_compute_split(sched_b, split_id, st_b);
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
        }
    }
    ggml_backend_sched_trace_report("pair-a", sched_a, st_a);
    ggml_backend_sched_trace_report("pair-b", sched_b, st_b);
    return GGML_STATUS_SUCCESS;
}

ggml_backend_sched_t ggml_backend_sched_new(
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(n_backends > 0);
    GGML_ASSERT(n_backends <= GGML_SCHED_MAX_BACKENDS);
    GGML_ASSERT(ggml_backend_dev_type(ggml_backend_get_device(backends[n_backends - 1])) == GGML_BACKEND_DEVICE_TYPE_CPU);

    struct ggml_backend_sched * sched = new ggml_backend_sched{};

    const char * GGML_SCHED_DEBUG = getenv("GGML_SCHED_DEBUG");
    sched->debug = GGML_SCHED_DEBUG ? atoi(GGML_SCHED_DEBUG) : 0;

    sched->debug_realloc = 0;
#ifdef GGML_SCHED_NO_REALLOC
    sched->debug_realloc = 1;
#endif
    const char * GGML_SCHED_DEBUG_REALLOC = getenv("GGML_SCHED_DEBUG_REALLOC");
    sched->debug_realloc = GGML_SCHED_DEBUG_REALLOC ? atoi(GGML_SCHED_DEBUG_REALLOC) : sched->debug_realloc;

    sched->n_backends = n_backends;
    sched->n_copies = parallel ? GGML_SCHED_MAX_COPIES : 1;

    // initialize hash table
    // FIXME: needs to be size*2 to account for leafs (do it in graph_split instead)
    sched->hash_set    = ggml_hash_set_new(graph_size);
    sched->hv_tensor_backend_ids = (int *) malloc(sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
    sched->hv_tensor_split_ids   = (int *) malloc(sched->hash_set.size * sizeof(sched->hv_tensor_split_ids[0]));
    sched->hv_tensor_copies      = (ggml_tensor **) malloc(sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));

    const size_t ggml_sched_max_splits = graph_size; // at most there is one split for each node in the graph
    const size_t nodes_size = graph_size + ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2;
    sched->node_backend_ids = (int *) calloc(nodes_size, sizeof(sched->node_backend_ids[0]));
    sched->leaf_backend_ids = (int *) calloc(nodes_size, sizeof(sched->leaf_backend_ids[0]));
    sched->prev_node_backend_ids = (int *) calloc(nodes_size, sizeof(sched->prev_node_backend_ids[0]));
    sched->prev_leaf_backend_ids = (int *) calloc(nodes_size, sizeof(sched->prev_leaf_backend_ids[0]));

    sched->graph_size      = 0;
    sched->prev_graph_size = 0;

    sched->context_buffer_size = ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2*sizeof(struct ggml_tensor) + ggml_graph_overhead_custom(graph_size, false);
    sched->context_buffer = (char *) malloc(sched->context_buffer_size);

    const int initial_splits_capacity = 16;
    sched->splits = (ggml_backend_sched_split *) calloc(initial_splits_capacity, sizeof(sched->splits[0]));
    sched->splits_capacity = initial_splits_capacity;

    sched->graph_inputs_capacity = GGML_SCHED_MAX_SPLIT_INPUTS;
    sched->graph_inputs = (struct ggml_tensor **) calloc(sched->graph_inputs_capacity, sizeof(struct ggml_tensor *));

    for (int b = 0; b < n_backends; b++) {
        sched->backends[b] = backends[b];
        sched->bufts[b] = bufts ? bufts[b] : ggml_backend_get_default_buffer_type(backends[b]);
        GGML_ASSERT(ggml_backend_supports_buft(backends[b], sched->bufts[b]));

        // Events are used for GPU-side synchronization between splits. They were only
        // created with n_copies > 1 (pipeline parallelism), so any other multi-backend
        // configuration fell back to a host-blocking ggml_backend_synchronize at every
        // split boundary -- on a 2-GPU MoE layout with -ot that is ~100 blocking syncs
        // per token. An event costs nothing here and event_new returns NULL for devices
        // without support, which every call site already handles.
        // GGML_SCHED_NO_EVENTS=1 restores the old behavior (for A/B measurement).
        // Only backends that implement the stream-ordered copy contract of this scheduler
        // (cpy_tensor_async_nowait: local CUDA/HIP) get them. The RPC backend advertises events
        // but has no async copy; a scheduler event on it stood in for the full synchronize the
        // split loop relied on and the client read stale results back (GLM-5.3-Flash over
        // ggml-rpc: garbage from token one, 2026-09-06). Such backends keep upstream's host
        // synchronize unless pipeline parallelism asks for events.
        static const bool no_events = ggml_env_flag("GGML_SCHED_NO_EVENTS", false);
        ggml_backend_dev_t dev = backends[b]->device;
        // halo-hybrid: an integrated GPU (the Strix Halo APU reports IGPU) is the same local HIP backend with the same
        // stream-ordered copies, but was left without events, so every split reading an input on it did a host
        // hipStreamSynchronize of its stream. On by default (hybrid decode +6%, greedy text and perplexity identical);
        // GGML_SCHED_IGPU_EVENTS=0 restores the old behaviour. Remote (RPC) backends stay excluded: no cpy_tensor_async_nowait.
        static const bool igpu_events = ggml_env_flag("GGML_SCHED_IGPU_EVENTS", true);
        const bool eligible = dev != NULL && (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU ||
            (igpu_events && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU)) &&
            backends[b]->iface.cpy_tensor_async_nowait != NULL;
        if (sched->n_copies > 1 || (!no_events && eligible)) {
            for (int c = 0; c < sched->n_copies; c++) {
                sched->events[b][c] = ggml_backend_event_new(dev);
            }
        }
    }

    sched->galloc = ggml_gallocr_new_n(sched->bufts, n_backends);

    // keep a layout per graph shape in the compute buffers (see ggml_gallocr_set_max_plans): the prompt ubatches, the
    // decode steps of a speculative verifier and the draft's own graphs then stop re-reserving each other and each
    // shape keeps its addresses, so captured device graphs stay valid in between.
    ggml_gallocr_set_max_plans(sched->galloc, 16);
    sched->op_offload = op_offload;

    ggml_backend_sched_reset(sched);

    return sched;
}

void ggml_backend_sched_free(ggml_backend_sched_t sched) {
    if (sched == NULL) {
        return;
    }
    for (int b = 0; b < sched->n_backends; b++) {
        for (int c = 0; c < sched->n_copies; c++) {
            ggml_backend_event_free(sched->events[b][c]);
        }
        for (int k = 0; k < 3; k++) {
            if (sched->out_ev[b][k] != NULL) {
                ggml_backend_event_free(sched->out_ev[b][k]);
            }
        }
        ggml_backend_event_free(sched->prefetch_events[b]);
    }
    ggml_gallocr_free(sched->galloc);
    ggml_free(sched->ctx);
    ggml_hash_set_free(&sched->hash_set);
    for (int i = 0; i < sched->splits_capacity; i++) {
        free(sched->splits[i].inputs);
        free(sched->splits[i].input_events);
        if (sched->splits[i].stages) {
            ggml_backend_sched_split_reset_stages(&sched->splits[i]);
            for (int k = 0; k < sched->splits[i].inputs_capacity; k++) {
                free(sched->splits[i].stages[k].data);
            }
            free(sched->splits[i].stages);
        }
    }
    delete sched->pipe_state;
    for (int b = 0; b < sched->n_backends; b++) {
        for (int c = 0; c < GGML_SCHED_COPY_EVENTS; c++) {
            ggml_backend_event_free(sched->copy_events[b][c]);
        }
    }
    free(sched->splits);
    free(sched->graph_inputs);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_split_ids);
    free(sched->hv_tensor_copies);
    free(sched->node_backend_ids);
    free(sched->leaf_backend_ids);
    free(sched->prev_node_backend_ids);
    free(sched->prev_leaf_backend_ids);
    free(sched->context_buffer);
    free(sched->graph.nodes);
    free(sched->graph.leafs);
    delete sched;
}

void ggml_backend_sched_reset(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    // reset state for the next run
    if (!sched->is_reset) {
        ggml_hash_set_reset(&sched->hash_set);
        memset(sched->hv_tensor_backend_ids, -1, sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
        memset(sched->hv_tensor_split_ids,   -1, sched->hash_set.size * sizeof(sched->hv_tensor_split_ids[0]));
        memset(sched->hv_tensor_copies,       0, sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
        sched->is_reset = true;
    }
    sched->is_alloc = false;
}

void ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);
    GGML_ASSERT(sizes);

    ggml_backend_sched_reset(sched);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    ggml_gallocr_reserve_n_size(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes);
}

bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
        return false;
    }

    ggml_backend_sched_reset(sched);

    return true;
}

ggml_backend_sched_t ggml_backend_sched_new_child(
        ggml_backend_sched_t parent,
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(parent && n_backends == parent->n_backends);

    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, n_backends, graph_size, parallel, op_offload);

    for (int i = 0; i < n_backends; i++) {
        GGML_ASSERT(ggml_backend_get_device(sched->backends[i]) == ggml_backend_get_device(parent->backends[i]));
        GGML_ASSERT(sched->bufts[i] == parent->bufts[i]);
    }

    ggml_gallocr_free(sched->galloc);
    sched->galloc = ggml_gallocr_new_child(parent->galloc);

    return sched;
}

bool ggml_backend_sched_can_reuse(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->is_alloc && ggml_gallocr_can_reuse(sched->galloc);
}

bool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= graph->n_nodes + graph->n_leafs);
    GGML_ASSERT(!sched->is_alloc);

    sched->cur_copy = sched->next_copy;
    sched->next_copy = (sched->next_copy + 1) % sched->n_copies;

    // debug: GGML_SCHED_TIME=1 prints the split and allocation time of every graph that takes over 1 ms
    static const bool sched_time = ggml_env_flag("GGML_SCHED_TIME", false);
    const int64_t ts0 = sched_time ? ggml_time_us() : 0;

    ggml_backend_sched_split_graph(sched, graph);

    const int64_t ts1 = sched_time ? ggml_time_us() : 0;

    if (!ggml_backend_sched_alloc_splits(sched)) {
        return false;
    }

    if (sched_time) {
        const int64_t ts2 = ggml_time_us();
        if (ts2 - ts0 > 1000) {
            GGML_LOG_INFO("sched-time: %d nodes, %d splits: split %lld us, alloc %lld us\n", graph->n_nodes, sched->n_splits,
                (long long) (ts1 - ts0), (long long) (ts2 - ts1));
        }
    }

    // halo-hybrid (diagnostic): GGML_SCHED_ZERO_BUFFERS=1 zeroes the local compute buffers after every allocation
    // (=2 the remote ones as well); a result that changes reads compute memory before writing it
    static const int zero_bufs = (int) ggml_env_int("GGML_SCHED_ZERO_BUFFERS", 0);
    if (zero_bufs) {
        ggml_backend_sched_synchronize_local(sched);
        ggml_gallocr_fill_buffers(sched->galloc, 0, zero_bufs < 2);
    }

    sched->is_alloc = true;

    return true;
}

enum ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    enum ggml_status err = ggml_backend_sched_graph_compute_async(sched, graph);
    ggml_backend_sched_synchronize(sched);
    return err;
}

enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    if (!sched->is_reset && !sched->is_alloc) {
        ggml_backend_sched_reset(sched);
    }

    if (!sched->is_alloc) {
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    return ggml_backend_sched_compute_splits(sched);
}

void ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
        sched->copy_event_used[i] = 0;
    }
    if (!sched->is_alloc) {
        // if the graph is not already allocated, always use copy 0 after a synchronization
        // this ensures that during generation the same copy is used every time,
        // which avoids changes in the graph that could cause CUDA or other graphs to be disabled
        sched->next_copy = 0;
    }
}

void ggml_backend_sched_record_output_events(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    // only the backends that hold one of the graph's output tensors, the only ones the caller reads from
    bool has_out[GGML_SCHED_MAX_BACKENDS] = { false };
    for (int i = 0; i < sched->n_splits; i++) {
        const struct ggml_backend_sched_split * sp = &sched->splits[i];
        if (has_out[sp->backend_id]) {
            continue;
        }
        for (int j = 0; j < sp->graph.n_nodes; j++) {
            if (sp->graph.nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT) {
                has_out[sp->backend_id] = true;
                break;
            }
        }
    }
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_event_t ev = sched->events[i][sched->cur_copy];
        if (ev != NULL && has_out[i]) {
            ggml_backend_event_record(ev, sched->backends[i]);
            // the eager-copy fence (compute_splits): only needed when another stream can write into this backend
            const int slot = (sched->out_ev_last[i] + 1) % 3;
            if (sched->out_ev[i][slot] == NULL && sched->backends[i]->device != NULL) {
                sched->out_ev[i][slot] = ggml_backend_event_new(sched->backends[i]->device);
            }
            if (sched->out_ev[i][slot] != NULL) {
                ggml_backend_event_record(sched->out_ev[i][slot], sched->backends[i]);
                sched->out_ev_last[i]    = slot;
                sched->out_ev_pending[i] = true;
            }
        }
    }
}

void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_eval = callback;
    sched->callback_eval_user_data = user_data;
}

void ggml_backend_sched_set_copy_callback(ggml_backend_sched_t sched, ggml_backend_sched_copy_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_copy = callback;
    sched->callback_copy_user_data = user_data;
}

void ggml_backend_sched_set_realloc_callback(ggml_backend_sched_t sched, ggml_backend_sched_realloc_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_realloc = callback;
    sched->callback_realloc_user_data = user_data;
}
int ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_splits;
}

int ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_copies;
}

void ggml_backend_sched_set_async_inputs(ggml_backend_sched_t sched, bool enable) {
    GGML_ASSERT(sched);
    sched->async_inputs = enable;
}

void ggml_backend_sched_set_input_backend(ggml_backend_sched_t sched, ggml_tensor * input, ggml_backend_t backend) {
    GGML_ASSERT(sched && input && backend);
    GGML_ASSERT(ggml_backend_sched_backend_id(sched, backend) >= 0 && "input backend is not in this scheduler");
    sched->input_backends[input] = backend;
}

void ggml_backend_sched_set_overlap_cut(ggml_backend_sched_t sched, bool enable) {
    sched->overlap_cut_ok = enable;
}

void ggml_backend_sched_set_eager_copies(ggml_backend_sched_t sched, bool enable) {
    GGML_ASSERT(sched);
    sched->eager_copies = enable;
}

void ggml_backend_sched_set_remote_fetch(ggml_backend_sched_t sched, bool enable) {
    GGML_ASSERT(sched);
    sched->remote_fetch = enable;
}

void ggml_backend_sched_set_local_sync(ggml_backend_sched_t sched, bool enable) {
    GGML_ASSERT(sched);
    sched->local_sync = enable;
}

int ggml_backend_sched_first_remote_split(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    for (int i = 0; i < sched->n_splits; i++) {
        if (ggml_backend_sched_backend_is_rpc(sched->backends[sched->splits[i].backend_id])) {
            return i;
        }
    }
    return -1;
}

int ggml_backend_sched_last_remote_split(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    for (int i = sched->n_splits - 1; i >= 0; i--) {
        if (ggml_backend_sched_backend_is_rpc(sched->backends[sched->splits[i].backend_id])) {
            return i;
        }
    }
    return -1;
}

enum ggml_status ggml_backend_sched_graph_compute_async_head(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched && sched->is_alloc && !sched->callback_eval);
    GGML_ASSERT(sched->pipe_state == NULL && "head called twice without tail");
    ggml_backend_sched_clear_input_events(sched);
    // cut after the LAST remote split: GLM's graph emits a six-node recurrent-state split for the first remote
    // layer before the last local layer's expert tail, so the first remote split is not the heavy one. A local
    // split between two remote splits only stalls the head if it consumes a remote output (fetch-wait; the
    // trace counts them), which the current graphs do not.
    const int r = ggml_backend_sched_last_remote_split(sched);
    GGML_ASSERT(r >= 0 && "no remote split");
    sched->pipe_state = new ggml_backend_sched_compute_state;
    sched->pipe_cut_split = r;
    if (ggml_backend_sched_trace_waits()) {
        // one-time picture of the split structure the pipeline is cutting
        static int n_logged = 0;
        if (n_logged < 2) {
            n_logged++;
            for (int i = 0; i < sched->n_splits; i++) {
                const struct ggml_backend_sched_split * sp = &sched->splits[i];
                GGML_LOG_INFO("sched-trace split %2d: %-28s nodes %5d (%s .. %s) inputs %d:%s%s%s%s\n", i,
                    ggml_backend_name(sched->backends[sp->backend_id]), sp->graph.n_nodes,
                    sp->graph.n_nodes > 0 ? sp->graph.nodes[0]->name : "-",
                    sp->graph.n_nodes > 0 ? sp->graph.nodes[sp->graph.n_nodes - 1]->name : "-", sp->n_inputs,
                    sp->n_inputs > 0 ? " " : "", sp->n_inputs > 0 ? sp->inputs[0]->name : "",
                    sp->n_inputs > 1 ? " " : "", sp->n_inputs > 1 ? sp->inputs[1]->name : "");
            }
        }
    }
    for (int split_id = 0; split_id <= r; split_id++) {
        enum ggml_status ec = ggml_backend_sched_compute_split(sched, split_id, *sched->pipe_state);
        if (ec != GGML_STATUS_SUCCESS) {
            delete sched->pipe_state;
            sched->pipe_state = NULL;
            return ec;
        }
    }
    return GGML_STATUS_SUCCESS;
}

// halo-hybrid: the paired head of the four-lane remote pipeline. Its admission is NOT compute_async_pair's: it
// interleaves the local splits before the first remote split whenever both lanes place them on the same backends,
// without the lane-name guard or the cache-hazard check, and relies on the shared in-order stream per backend for the
// KV and recurrent-state order. Only a two-host layout reaches it; the RPC loopback cases in tests/halo
// (split-composite-lanes, LLAMA_PREFILL_LANES=4) check its output.
enum ggml_status ggml_backend_sched_graph_compute_async_head_pair(ggml_backend_sched_t sa, ggml_backend_sched_t sb) {
    GGML_ASSERT(sa && sb && sa != sb && sa->is_alloc && sb->is_alloc && !sa->callback_eval && !sb->callback_eval);
    GGML_ASSERT(sa->pipe_state == NULL && sb->pipe_state == NULL && "head called twice without tail");
    GGML_ASSERT(sa->n_backends == sb->n_backends);
    ggml_backend_sched_clear_input_events(sa);
    ggml_backend_sched_clear_input_events(sb);
    const int ra = ggml_backend_sched_last_remote_split(sa);
    const int rb = ggml_backend_sched_last_remote_split(sb);
    const int fa = ggml_backend_sched_first_remote_split(sa);
    const int fb = ggml_backend_sched_first_remote_split(sb);
    GGML_ASSERT(ra >= 0 && rb >= 0 && fa >= 0 && fb >= 0 && "no remote split");

    // Interleaving is only safe when split i of both lanes runs on the same backend: lane b reads the KV and
    // recurrent state lane a writes at the same layer, and that order is kept by the shared in-order stream.
    bool same_shape = fa == fb;
    for (int i = 0; same_shape && i < fa; i++) {
        same_shape = sa->splits[i].backend_id == sb->splits[i].backend_id;
    }

    sa->pipe_state = new ggml_backend_sched_compute_state;
    sa->pipe_cut_split = ra;
    sb->pipe_state = new ggml_backend_sched_compute_state;
    sb->pipe_cut_split = rb;
    auto fail = [&](enum ggml_status ec) {
        delete sa->pipe_state; sa->pipe_state = NULL;
        delete sb->pipe_state; sb->pipe_state = NULL;
        return ec;
    };

    enum ggml_status ec = GGML_STATUS_SUCCESS;
    if (same_shape) {
        for (int i = 0; i < fa; i++) {
            if ((ec = ggml_backend_sched_compute_split(sa, i, *sa->pipe_state)) != GGML_STATUS_SUCCESS) { return fail(ec); }
            if ((ec = ggml_backend_sched_compute_split(sb, i, *sb->pipe_state)) != GGML_STATUS_SUCCESS) { return fail(ec); }
        }
        // then each lane through its remote cut, a before b: the remote host runs them in submission order
        for (int i = fa; i <= ra; i++) {
            if ((ec = ggml_backend_sched_compute_split(sa, i, *sa->pipe_state)) != GGML_STATUS_SUCCESS) { return fail(ec); }
        }
        for (int i = fb; i <= rb; i++) {
            if ((ec = ggml_backend_sched_compute_split(sb, i, *sb->pipe_state)) != GGML_STATUS_SUCCESS) { return fail(ec); }
        }
    } else {
        for (int i = 0; i <= ra; i++) {
            if ((ec = ggml_backend_sched_compute_split(sa, i, *sa->pipe_state)) != GGML_STATUS_SUCCESS) { return fail(ec); }
        }
        for (int i = 0; i <= rb; i++) {
            if ((ec = ggml_backend_sched_compute_split(sb, i, *sb->pipe_state)) != GGML_STATUS_SUCCESS) { return fail(ec); }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status ggml_backend_sched_graph_compute_async_tail(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched && sched->pipe_state != NULL && "tail without head");
    enum ggml_status ec = GGML_STATUS_SUCCESS;
    for (int split_id = sched->pipe_cut_split + 1; split_id < sched->n_splits; split_id++) {
        ec = ggml_backend_sched_compute_split(sched, split_id, *sched->pipe_state);
        if (ec != GGML_STATUS_SUCCESS) {
            break;
        }
    }
    ggml_backend_sched_trace_report("pipe", sched, *sched->pipe_state);
    delete sched->pipe_state;
    sched->pipe_state = NULL;
    return ec;
}

void ggml_backend_sched_synchronize_local(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    for (int i = 0; i < sched->n_backends; i++) {
        if (!ggml_backend_sched_backend_is_rpc(sched->backends[i])) {
            ggml_backend_synchronize(sched->backends[i]);
            sched->copy_event_used[i] = 0;
        }
    }
    if (!sched->is_alloc) {
        sched->next_copy = 0;
    }
}

bool ggml_backend_is_remote(ggml_backend_t backend) {
    return backend != NULL && ggml_backend_sched_backend_is_rpc(backend);
}

int ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_backends;
}

ggml_backend_t ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i) {
    GGML_ASSERT(sched);
    GGML_ASSERT(i >= 0 && i < sched->n_backends);
    return sched->backends[i];
}

ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return sched->bufts[backend_index];
}

size_t ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return ggml_gallocr_get_buffer_size(sched->galloc, backend_index);
}

void ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    tensor_backend_id(node) = backend_index;
    SET_CAUSE(node, "usr");
    sched->is_reset = false;
}

ggml_backend_t ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node) {
    GGML_ASSERT(sched);
    int backend_index = tensor_backend_id(node);
    if (backend_index == -1) {
        return NULL;
    }
    return sched->backends[backend_index];
}

// utils

bool ggml_op_alloc_size_may_expand(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_CUMSUM:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
            return true;
        default:
            return false;
    }
}

enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->view_src != NULL);
    GGML_ASSERT(tensor->view_src->buffer != NULL);
    GGML_ASSERT(tensor->view_src->data != NULL);

    tensor->buffer = tensor->view_src->buffer;
    tensor->data = (char *)tensor->view_src->data + tensor->view_offs;
    return ggml_backend_buffer_init_tensor(tensor->buffer, tensor);
}

enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->data == NULL);
    GGML_ASSERT(tensor->view_src == NULL);
    GGML_ASSERT(addr >= ggml_backend_buffer_get_base(buffer));
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer) ||
        (char *) addr + ggml_backend_buffer_get_alloc_size(buffer, tensor) <=
        (char *) ggml_backend_buffer_get_base(buffer) + ggml_backend_buffer_get_size(buffer));

    tensor->buffer = buffer;
    tensor->data = addr;
    return ggml_backend_buffer_init_tensor(buffer, tensor);
}

static struct ggml_tensor * graph_copy_dup_tensor(struct ggml_hash_set hash_set, struct ggml_tensor ** node_copies,
    struct ggml_context * ctx_allocated, struct ggml_context * ctx_unallocated, struct ggml_tensor * src) {

    GGML_ASSERT(src != NULL);
    GGML_ASSERT(src->data && "graph must be allocated");

    size_t id = ggml_hash_insert(&hash_set, src);
    if (id == GGML_HASHSET_ALREADY_EXISTS) {
        return node_copies[ggml_hash_find(&hash_set, src)];
    }

    struct ggml_tensor * dst = ggml_dup_tensor_layout(src->data && !src->view_src ? ctx_allocated : ctx_unallocated, src);
    if (src->view_src != NULL) {
        dst->view_src = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, src->view_src);
        dst->view_offs = src->view_offs;
    }
    dst->op = src->op;
    dst->flags = src->flags;
    memcpy(dst->op_params, src->op_params, sizeof(dst->op_params));
    ggml_set_name(dst, src->name);

    // copy src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        dst->src[i] = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, s);
    }

    node_copies[id] = dst;
    return dst;
}

static void graph_copy_init_tensor(struct ggml_hash_set * hash_set, struct ggml_tensor ** node_copies, bool * node_init, struct ggml_tensor * src) {
    size_t id = ggml_hash_find(hash_set, src);
    if (node_init[id]) {
        return;
    }
    node_init[id] = true;

    struct ggml_tensor * dst = node_copies[id];
    if (dst->view_src != NULL) {
        graph_copy_init_tensor(hash_set, node_copies, node_init, src->view_src);
        enum ggml_status status = ggml_backend_view_init(dst);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    }
    else {
        ggml_backend_tensor_copy(src, dst);
    }

    // init src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        graph_copy_init_tensor(hash_set, node_copies, node_init, s);
    }
}

struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph) {
    GGML_ASSERT(graph);
    struct ggml_hash_set hash_set = ggml_hash_set_new(graph->visited_hash_set.size);
    struct ggml_tensor ** node_copies = (ggml_tensor **) calloc(hash_set.size, sizeof(node_copies[0])); // NOLINT
    bool * node_init = (bool *) calloc(hash_set.size, sizeof(node_init[0]));

    struct ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead()*hash_set.size + ggml_graph_overhead_custom(graph->size, false),
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true
    };

    struct ggml_context * ctx_allocated = ggml_init(params);
    struct ggml_context * ctx_unallocated = ggml_init(params);

    if (ctx_allocated == NULL || ctx_unallocated == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate context for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    // dup nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, node);
    }

    // allocate nodes
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx_allocated, backend);
    if (buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    //printf("copy buffer size: %zu MB\n", ggml_backend_buffer_get_size(buffer) / 1024 / 1024);

    // copy data and init views
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_init_tensor(&hash_set, node_copies, node_init, node);
    }

    // build graph copy
    struct ggml_cgraph * graph_copy = ggml_new_graph_custom(ctx_allocated, graph->size, false);
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct ggml_tensor * node_copy = node_copies[ggml_hash_find(&hash_set, node)];
        graph_copy->nodes[i] = node_copy;
    }
    graph_copy->n_nodes = graph->n_nodes;

    ggml_hash_set_free(&hash_set);
    free(node_copies);
    free(node_init);

    return {
        /* .buffer           = */ buffer,
        /* .ctx_allocated    = */ ctx_allocated,
        /* .ctx_unallocated  = */ ctx_unallocated,
        /* .graph            = */ graph_copy,
    };
}

void ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy) {
    ggml_backend_buffer_free(copy.buffer);
    ggml_free(copy.ctx_allocated);
    ggml_free(copy.ctx_unallocated);
}

bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes) {
    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(backend2, graph);
    if (copy.buffer == NULL) {
        return false;
    }

    struct ggml_cgraph * g1 = graph;
    struct ggml_cgraph * g2 = copy.graph;

    assert(g1->n_nodes == g2->n_nodes);

    if (num_test_nodes != 0) {
        GGML_ASSERT(test_nodes);
        // Compute the whole graph and only test the output for specific tensors
        ggml_backend_graph_compute(backend1, g1);
        ggml_backend_graph_compute(backend2, g2);

        bool verified = false;
        for (int i = 0; i < g1->n_nodes; i++) {
            for (size_t j = 0; j < num_test_nodes; ++j) {
                if (g1->nodes[i] == test_nodes[j]) {
                    callback(i, g1->nodes[i], g2->nodes[i], user_data);
                    verified = true;
                }
            }
        }
        GGML_ASSERT(verified);
    } else {
        for (int i = 0; i < g1->n_nodes; i++) {
            struct ggml_tensor * t1 = g1->nodes[i];
            struct ggml_tensor * t2 = g2->nodes[i];

            assert(t1->op == t2->op && ggml_are_same_layout(t1, t2));

            struct ggml_cgraph g1v = ggml_graph_view(g1, i, i + 1);
            struct ggml_cgraph g2v = ggml_graph_view(g2, i, i + 1);

            ggml_backend_graph_compute(backend1, &g1v);
            ggml_backend_graph_compute(backend2, &g2v);

            if (ggml_is_view_op(t1->op)) {
                continue;
            }

            // compare results, calculate rms etc
            if (!callback(i, t1, t2, user_data)) {
                break;
            }
        }
    }
    ggml_backend_graph_copy_free(copy);

    return true;
}

// CPU backend - buffer

static void * ggml_backend_cpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    uintptr_t data = (uintptr_t)buffer->context;

    // align the buffer
    if (data % TENSOR_ALIGNMENT != 0) {
        data = GGML_PAD(data, TENSOR_ALIGNMENT);
    }

    return (void *)data;
}

static void ggml_backend_cpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_aligned_free(buffer->context, buffer->size);
}

static void ggml_backend_cpu_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memset((char *)tensor->data + offset, value, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy((char *)tensor->data + offset, data, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy(data, (const char *)tensor->data + offset, size);

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cpu_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(src);
    if (ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    memset(buffer->context, value, buffer->size);
}

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_i = {
    /* .free_buffer     = */ ggml_backend_cpu_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
};

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_from_ptr_i = {
    /* .free_buffer     = */ NULL, // ptr is not owned by the buffer, so it does not need to be freed
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
};

// CPU backend buffer type

// this buffer type is defined here to make it available to all backends

static const char * ggml_backend_cpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = ggml_aligned_malloc(size);

    if (data == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer of size %zu\n", __func__, size);
        return NULL;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_cpu_buffer_i, data, size);
}

static size_t ggml_backend_cpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

static bool ggml_backend_cpu_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name         = */ ggml_backend_cpu_buffer_type_get_name,
            /* .alloc_buffer     = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ NULL, // defaults to ggml_nbytes
            /* .is_host          = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

static const char * ggml_backend_cpu_buffer_from_ptr_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_Mapped";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_cpu_buffer_from_ptr_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name         = */ ggml_backend_cpu_buffer_from_ptr_type_get_name,
            /* .alloc_buffer     = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ NULL, // defaults to ggml_nbytes
            /* .is_host          = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

ggml_backend_buffer_t ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size) {
    GGML_ASSERT((uintptr_t)ptr % TENSOR_ALIGNMENT == 0 && "buffer pointer must be aligned");
    return ggml_backend_buffer_init(ggml_backend_cpu_buffer_from_ptr_type(), ggml_backend_cpu_buffer_from_ptr_i, ptr, size);
}
