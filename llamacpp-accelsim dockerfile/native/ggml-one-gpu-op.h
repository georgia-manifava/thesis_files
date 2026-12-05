// Included only by ggml-backend.cpp. Opt-in, process-wide, one-shot dispatch.
#pragma once

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-impl.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

namespace ggml_one_gpu_op {

struct resources {
    ggml_backend_t backend = nullptr;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;

    ~resources() {
        if (backend) {
            ggml_backend_synchronize(backend);
        }
        if (buffer) {
            ggml_backend_buffer_free(buffer);
        }
        if (ctx) {
            ggml_free(ctx);
        }
        if (backend) {
            ggml_backend_free(backend);
        }
    }
};

static ggml_status fail(const char * reason) {
    std::fprintf(stderr, "[one-gpu-op] ERROR: %s\n", reason);
    return GGML_STATUS_FAILED;
}

static ggml_status compute_matmul(ggml_tensor * node) {
    if (node->op != GGML_OP_MUL_MAT || !node->src[0] || !node->src[1] || node->src[2]) {
        return fail("selected tensor must be a plain GGML_OP_MUL_MAT");
    }
    for (const ggml_tensor * t : {node->src[0], node->src[1], node}) {
        if (!ggml_is_contiguous(t) || !t->buffer || !ggml_backend_buffer_is_host(t->buffer)) {
            return fail("selected operation requires contiguous tensors in ordinary CPU memory");
        }
        // Repacked CPU weights are not the original GGUF byte layout.
        const char * buffer_name = ggml_backend_buffer_name(t->buffer);
        if (std::strcmp(buffer_name, "CPU") != 0 && std::strcmp(buffer_name, "CPU_Mapped") != 0) {
            return fail("nonstandard CPU buffer; run with --no-repack --device none");
        }
    }

    const char * device_name = std::getenv("GGML_ONE_GPU_DEVICE");
    if (!device_name || !device_name[0]) {
        device_name = "CUDA0";
    }
    ggml_backend_dev_t device = ggml_backend_dev_by_name(device_name);
    if (!device || ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_GPU ||
            std::strncmp(device_name, "CUDA", 4) != 0) {
        return fail("requested CUDA GPU is unavailable; use a CUDA build and expose the GPU to Docker");
    }

    resources r;
    r.backend = ggml_backend_dev_init(device, nullptr);
    if (!r.backend) {
        return fail("could not initialize the CUDA backend");
    }
    r.ctx = ggml_init({3 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true});
    if (!r.ctx) {
        return GGML_STATUS_ALLOC_FAILED;
    }

    ggml_tensor * a = ggml_dup_tensor(r.ctx, node->src[0]);
    ggml_tensor * b = ggml_dup_tensor(r.ctx, node->src[1]);
    ggml_tensor * result = ggml_mul_mat(r.ctx, a, b);
    std::memcpy(result->op_params, node->op_params, sizeof(node->op_params));
    ggml_set_name(result, ggml_get_name(node));
    if (!ggml_are_same_layout(result, node)) {
        return fail("isolated result does not match the original tensor layout");
    }

    r.buffer = ggml_backend_alloc_ctx_tensors(r.ctx, r.backend);
    if (!r.buffer) {
        return GGML_STATUS_ALLOC_FAILED;
    }
    if (!ggml_backend_supports_op(r.backend, result)) {
        return fail("CUDA backend does not support the selected matrix multiplication");
    }

    //logging begins
    const char * one_gpu_debug = std::getenv("GGML_ONE_GPU_DEBUG");
    if (one_gpu_debug && std::strcmp(one_gpu_debug, "1") == 0) {
        auto dump_tensor = [](const char * label, const ggml_tensor * t) {
            std::fprintf(stderr,
                "[one-gpu-op][metadata] %s\n"
                "  host_ptr=%p\n"
                "  buffer=%s buffer_size=%zu\n"
                "  type=%d\n"
                "  ne=[%lld,%lld,%lld,%lld]\n"
                "  nb=[%zu,%zu,%zu,%zu]\n"
                "  nbytes=%zu\n",
                label,
                (void *) t->data,
                ggml_backend_buffer_name(t->buffer),
                ggml_backend_buffer_get_size(t->buffer),
                (int) t->type,
                (long long) t->ne[0],
                (long long) t->ne[1],
                (long long) t->ne[2],
                (long long) t->ne[3],
                (size_t) t->nb[0],
                (size_t) t->nb[1],
                (size_t) t->nb[2],
                (size_t) t->nb[3],
                ggml_nbytes(t));
        };

        dump_tensor("A", a);
        dump_tensor("B", b);
        dump_tensor("RESULT", result);

        std::fprintf(stderr,
            "[one-gpu-op][metadata] node_name=%s device=%s\n",
            ggml_get_name(node),
            device_name);
        std::fprintf(stderr,
            "[one-gpu-op][metadata] source_A=%s source_B=%s\n",
            ggml_get_name(node->src[0]),
            ggml_get_name(node->src[1]));
    }
    //logging ends

    const char * b_dump_path = std::getenv("GGML_ONE_GPU_B_DUMP");
    if (b_dump_path && b_dump_path[0]) {
        const ggml_tensor * b_source = node->src[1];
        std::FILE * dump_file = std::fopen(b_dump_path, "wb");
        if (!dump_file) {
            std::fprintf(stderr, "[one-gpu-op][dump] could not open B dump path=%s\n", b_dump_path);
            return fail("could not open B dump file");
        }
        const size_t expected_bytes = ggml_nbytes(b_source);
        const size_t written_bytes = std::fwrite(b_source->data, 1, expected_bytes, dump_file);
        const int close_status = std::fclose(dump_file);
        if (written_bytes != expected_bytes || close_status != 0) {
            std::fprintf(stderr,
                "[one-gpu-op][dump] incomplete B dump path=%s expected=%zu written=%zu\n",
                b_dump_path, expected_bytes, written_bytes);
            return fail("could not write complete B dump file");
        }
        std::fprintf(stderr,
            "[one-gpu-op][dump] B source=%s type=%d bytes=%zu path=%s\n",
            ggml_get_name(b_source), (int) b_source->type, expected_bytes, b_dump_path);
    }

    ggml_backend_tensor_copy(node->src[0], a);
    ggml_backend_tensor_copy(node->src[1], b);
    ggml_cgraph * isolated = ggml_new_graph_custom(r.ctx, 8, false);
    ggml_build_forward_expand(isolated, result);
    if (ggml_graph_n_nodes(isolated) != 1) {
        return fail("isolated GPU graph must contain exactly one operation");
    }

    // This is the only GPU graph submission. Transfers and this logical matrix
    // operation may launch several CUDA kernels internally.
    ggml_status status = ggml_backend_graph_compute(r.backend, isolated);
    if (status != GGML_STATUS_SUCCESS) {
        return status;
    }
    ggml_backend_tensor_copy(result, node);
    std::fprintf(stderr,
            "[one-gpu-op] completed count=1 tensor=%s device=%s op=MUL_MAT\n",
            ggml_get_name(node), device_name);
    return GGML_STATUS_SUCCESS;
}

static ggml_status compute(ggml_backend_t backend, ggml_cgraph * graph) {
    static const char * target = std::getenv("GGML_ONE_GPU_OP");
    static std::atomic<bool> claimed{false};
    if (!target || !target[0]) {
        return ggml_backend_graph_compute_async(backend, graph);
    }
    // Reject an accidentally offloaded model even after the one-shot operation.
    if (ggml_backend_dev_type(ggml_backend_get_device(backend)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        return fail("all scheduled graphs must use CPU; disable layer, KV, and operation offloading");
    }
    if (claimed.load()) {
        return ggml_backend_graph_compute_async(backend, graph);
    }

    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * node = ggml_graph_node(graph, i);
        if (std::strcmp(ggml_get_name(node), target) != 0) {
            continue;
        }
        bool expected = false;
        if (!claimed.compare_exchange_strong(expected, true)) {
            return ggml_backend_graph_compute_async(backend, graph);
        }

        // Execute the prefix, excluding the selected node. Its inputs must be
        // ready before copying them to CUDA. The CPU never executes this node
        // on this pass, and the suffix consumes the copied-back GPU result.
        ggml_backend_synchronize(backend);
        if (i > 0) {
            ggml_cgraph prefix = ggml_graph_view(graph, 0, i);
            ggml_status status = ggml_backend_graph_compute(backend, &prefix);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
        }
        ggml_status status = compute_matmul(node);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
        if (i + 1 < ggml_graph_n_nodes(graph)) {
            ggml_cgraph suffix = ggml_graph_view(graph, i + 1, ggml_graph_n_nodes(graph));
            return ggml_backend_graph_compute_async(backend, &suffix);
        }
        return GGML_STATUS_SUCCESS;
    }
    return ggml_backend_graph_compute_async(backend, graph);
}

} // namespace ggml_one_gpu_op
