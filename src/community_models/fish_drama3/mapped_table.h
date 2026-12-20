#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/io/binary.h"

#include <ggml.h>
#include <gguf.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace engine::models::fish_drama3 {

// Read-only memory-mapped view of a 2-D tensor inside a GGUF file, for large lookup tables
// (such as embed_tokens or codebook_embeddings) where only a few rows are read per step.
// Reading rows directly from the file mapping avoids holding hundreds of MiB of anonymous
// or device memory while producing bit-identical FP32 rows.
class MappedTable {
public:
    MappedTable() = default;
    MappedTable(MappedTable &&) noexcept = default;
    MappedTable & operator=(MappedTable &&) noexcept = default;
    MappedTable(const MappedTable &) = delete;
    MappedTable & operator=(const MappedTable &) = delete;

    static std::optional<MappedTable> try_open(
        const assets::TensorSource & source,
        std::string_view tensor_name,
        int64_t expected_rows,
        int64_t expected_cols) {
        const auto file_name = source.file_tensor_name(tensor_name);
        if (!file_name || expected_rows <= 0 || expected_cols <= 0) return std::nullopt;
        const auto & path = source.source_path();
        if (path.empty()) return std::nullopt;
        struct ContextDeleter { void operator()(ggml_context * ctx) const noexcept { if (ctx) ggml_free(ctx); } };
        struct HeaderDeleter { void operator()(gguf_context * ctx) const noexcept { if (ctx) gguf_free(ctx); } };
        ggml_context * raw_ctx = nullptr;
        std::unique_ptr<gguf_context, HeaderDeleter> header(gguf_init_from_file(path.string().c_str(), {true, &raw_ctx}));
        std::unique_ptr<ggml_context, ContextDeleter> context(raw_ctx);
        if (!header || !context) return std::nullopt;

        const auto names_key = gguf_find_key(header.get(), "audiocpp.tensor_names");
        const auto count = gguf_get_n_tensors(header.get());
        const bool has_logical = names_key >= 0 &&
            gguf_get_kv_type(header.get(), names_key) == GGUF_TYPE_ARRAY &&
            gguf_get_arr_type(header.get(), names_key) == GGUF_TYPE_STRING &&
            gguf_get_arr_n(header.get(), names_key) == static_cast<size_t>(count);

        for (int64_t i = 0; i < count; ++i) {
            const char * physical = gguf_get_tensor_name(header.get(), i);
            const std::string_view logical = has_logical ? gguf_get_arr_str(header.get(), names_key, i) : physical;
            if (logical != *file_name) continue;
            const auto * tensor = ggml_get_tensor(context.get(), physical);
            if (!tensor || tensor->ne[0] != expected_cols || tensor->ne[1] != expected_rows ||
                tensor->ne[2] != 1 || tensor->ne[3] != 1) {
                return std::nullopt;
            }
            const ggml_type type = tensor->type;
            const bool supported = type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 ||
                (ggml_get_type_traits(type) != nullptr && ggml_get_type_traits(type)->to_float != nullptr);
            if (!supported) return std::nullopt;
            const size_t row_bytes = ggml_row_size(type, expected_cols);
            const size_t byte_size = static_cast<size_t>(gguf_get_tensor_size(header.get(), i));
            if (byte_size != row_bytes * static_cast<size_t>(expected_rows)) return std::nullopt;
            const size_t offset = static_cast<size_t>(gguf_get_data_offset(header.get()) + gguf_get_tensor_offset(header.get(), i));
            try {
                auto blob = io::read_binary_blob(path, true);
                if (offset > blob.size() || byte_size > blob.size() - offset) return std::nullopt;
                MappedTable table;
                table.blob_ = std::move(blob);
                table.data_ = table.blob_.data() + offset;
                table.type_ = type;
                table.rows_ = expected_rows;
                table.cols_ = expected_cols;
                table.row_bytes_ = row_bytes;
                table.total_bytes_ = byte_size;
                return table;
            } catch (...) {
                return std::nullopt;
            }
        }
        return std::nullopt;
    }

    void read_row(int64_t row, float * dst) const {
        if (row < 0 || row >= rows_) {
            throw std::runtime_error("MappedTable row index out of range");
        }
        const void * src = data_ + static_cast<size_t>(row) * row_bytes_;
        if (type_ == GGML_TYPE_F32) {
            std::memcpy(dst, src, static_cast<size_t>(cols_) * sizeof(float));
        } else if (type_ == GGML_TYPE_F16) {
            ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t *>(src), dst, cols_);
        } else if (type_ == GGML_TYPE_BF16) {
            ggml_bf16_to_fp32_row(static_cast<const ggml_bf16_t *>(src), dst, cols_);
        } else {
            ggml_get_type_traits(type_)->to_float(src, dst, cols_);
        }
    }

    void add_row(int64_t row, float * dst) const {
        if (row < 0 || row >= rows_) {
            throw std::runtime_error("MappedTable row index out of range");
        }
        const void * src = data_ + static_cast<size_t>(row) * row_bytes_;
        if (type_ == GGML_TYPE_F32) {
            const auto * vals = static_cast<const float *>(src);
            for (int64_t c = 0; c < cols_; ++c) dst[c] += vals[c];
            return;
        }
        if (type_ == GGML_TYPE_F16) {
            const auto * vals = static_cast<const ggml_fp16_t *>(src);
            for (int64_t c = 0; c < cols_; ++c) dst[c] += ggml_fp16_to_fp32(vals[c]);
            return;
        }
        if (type_ == GGML_TYPE_BF16) {
            const auto * vals = static_cast<const ggml_bf16_t *>(src);
            for (int64_t c = 0; c < cols_; ++c) dst[c] += ggml_bf16_to_fp32(vals[c]);
            return;
        }
        std::vector<float> tmp(static_cast<size_t>(cols_));
        ggml_get_type_traits(type_)->to_float(src, tmp.data(), cols_);
        for (int64_t c = 0; c < cols_; ++c) dst[c] += tmp[static_cast<size_t>(c)];
    }

    size_t bytes() const noexcept { return total_bytes_; }
    int64_t rows() const noexcept { return rows_; }
    int64_t cols() const noexcept { return cols_; }

private:
    io::BinaryBlob blob_;
    const std::byte * data_ = nullptr;
    ggml_type type_ = GGML_TYPE_F32;
    int64_t rows_ = 0;
    int64_t cols_ = 0;
    size_t row_bytes_ = 0;
    size_t total_bytes_ = 0;
};

}  // namespace engine::models::fish_drama3
