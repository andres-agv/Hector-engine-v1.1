// src/io/file_rows.cpp

#include "file_rows.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <iostream>

namespace helios {

FileRows::~FileRows() {
    if (asked_) std::cerr << "[ple] filas por lectura directa: " << read_ << " leídas de " << asked_ << " pedidas" << std::endl;
}

bool FileRows::open(const std::string& path, uint64_t offset, size_t row_bytes, size_t rows) {
    if (!row_bytes || !file_.open(path)) return false;
    offset_ = offset;
    row_bytes_ = row_bytes;
    rows_ = rows;
    tags_.assign(kCached, -1);
    cache_.resize(kCached * row_bytes);
    return true;
}

bool FileRows::copy(const int32_t* ids, size_t n, uint8_t* out) {
    missing_.clear();
    for (size_t k = 0; k < n; ++k) {
        if (ids[k] < 0 || size_t(ids[k]) >= rows_) return false;
        const size_t at = place(ids[k]);
        if (tags_[at] == ids[k]) std::memcpy(out + k * row_bytes_, &cache_[at * row_bytes_], row_bytes_);
        else missing_.push_back(k);
    }
    asked_ += n;
    if (missing_.empty()) return true;
    // Las repetidas de una tanda se leen una vez: quedan juntas y las demás copian de la primera.
    std::sort(missing_.begin(), missing_.end(), [&](size_t a, size_t b) { return ids[a] != ids[b] ? ids[a] < ids[b] : a < b; });
    std::vector<size_t> first;
    for (size_t m = 0; m < missing_.size(); ++m)
        if (m == 0 || ids[missing_[m]] != ids[missing_[m - 1]]) first.push_back(m);
    std::atomic<bool> ok{true};
    readers_.run(int(first.size()), [&](int j) {
        const size_t k = missing_[first[size_t(j)]];
        if (!file_.read(offset_ + uint64_t(ids[k]) * row_bytes_, out + k * row_bytes_, row_bytes_)) ok = false;
    });
    if (!ok) return false;
    read_ += first.size();
    for (size_t j = 0; j < first.size(); ++j) {
        const size_t k = missing_[first[j]], end = j + 1 < first.size() ? first[j + 1] : missing_.size();
        for (size_t m = first[j] + 1; m < end; ++m) std::memcpy(out + missing_[m] * row_bytes_, out + k * row_bytes_, row_bytes_);
        const size_t at = place(ids[k]);
        tags_[at] = ids[k];
        std::memcpy(&cache_[at * row_bytes_], out + k * row_bytes_, row_bytes_);
    }
    return true;
}

}  // namespace helios
