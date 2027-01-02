// SPDX-License-Identifier: Apache-2.0
// Included by _swap_native.cpp. Compose sparse adjacent-swap maps in the
// same insertion and arithmetic order as _compose_swap_metadata_python.
#pragma once

namespace composition {
struct Term {
    Int dst, src;
    size_t original;  // shape lives in the first Python table
    double weight;
};

static std::vector<Term> read_table(py::tuple table) {
    std::vector<Term> result;
    result.reserve(table.size());
    for (py::handle item : table) {
        if (!PyTuple_Check(item.ptr()) || PyTuple_GET_SIZE(item.ptr()) != 4)
            throw py::value_error("Expected four fields in swap metadata");
        const auto dst = PyLong_AsLongLong(PyTuple_GET_ITEM(item.ptr(), 0));
        const auto src = PyLong_AsLongLong(PyTuple_GET_ITEM(item.ptr(), 1));
        const double weight = PyFloat_AsDouble(PyTuple_GET_ITEM(item.ptr(), 3));
        if (PyErr_Occurred()) throw py::error_already_set();
        if (!result.empty() && dst < result.back().dst)
            throw py::value_error("Swap destinations must be ordered");
        result.push_back({dst, src, result.size(), weight});
    }
    return result;
}

struct Row {
    size_t begin, end, offset, count;
};

static bool multiply(std::vector<Term>& left, const std::vector<Term>& right,
                     size_t budget, int workers) {
    // All terms contributing to one destination are contiguous.
    std::unordered_map<Int, std::pair<size_t, size_t>> incoming;
    incoming.reserve(left.size());
    for (size_t i = 0; i < left.size(); ++i)
        incoming.try_emplace(left[i].dst, i, 0).first->second.second = i + 1;

    std::vector<std::pair<size_t, size_t>> ranges(right.size());
    std::vector<Row> rows;
    size_t products = 0;
    for (size_t i = 0; i < right.size(); ++i) {
        if (!i || right[i].dst != right[i-1].dst)
            rows.push_back({i, i, products, 0});
        rows.back().end = i + 1;
        auto it = incoming.find(right[i].src);
        if (it == incoming.end()) continue;
        ranges[i] = it->second;
        products += it->second.second - it->second.first;
        if (products > 4 * budget) return false;
    }

    // One disjoint scratch region per row, bounded by the product budget.
    // No Python objects, allocations or cross-thread reductions in the loop.
    std::vector<Term> out(products);
    std::vector<size_t> slots(2 * products, 0);
    const int team = products >= 4096 ? std::min(workers, static_cast<int>(rows.size())) : 1;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(team) if(team > 1)
#endif
    for (Int r = 0; r < static_cast<Int>(rows.size()); ++r) {
        auto& row = rows[r];
        const size_t limit = r+1 == static_cast<Int>(rows.size()) ? products : rows[r+1].offset;
        const size_t capacity = 2 * (limit - row.offset);
        if (!capacity) continue;
        for (size_t j = row.begin; j < row.end; ++j) {
            for (size_t i = ranges[j].first; i < ranges[j].second; ++i) {
                const auto& a = left[i];
                // Hash offsets with aligned low bits, retain first appearance.
                uint64_t hash = static_cast<uint64_t>(a.src) * 11400714819323198485ULL;
                size_t k = (hash ^ (hash >> 32)) % capacity;
                const size_t base = 2 * row.offset;
                while (slots[base+k] && out[slots[base+k]-1].src != a.src)
                    k = k+1 == capacity ? 0 : k+1;
                auto& slot = slots[base+k];
                const double value = a.weight * right[j].weight;
                if (slot) {
                    out[slot-1].weight += value;
                } else {
                    slot = row.offset + (++row.count);
                    out[slot-1] = {right[j].dst, a.src, a.original, value};
                }
            }
        }
    }

    // Count keys before removing exact cancellations, as in Python.
    left.clear();
    size_t keys = 0;
    for (const auto& row : rows) {
        keys += row.count;
        if (keys > budget) return false;
        for (size_t i = row.offset; i < row.offset + row.count; ++i)
            if (out[i].weight != 0.) left.push_back(out[i]);
    }
    return true;
}

static py::object compose(py::tuple tables, Int budget, int workers) {
    if (tables.size() < 2 || budget < 1 || budget > 65536 || workers < 1 || workers > 1024)
        throw py::value_error("Invalid composition parameters");
    py::tuple first = tables[0].cast<py::tuple>();
    auto left = read_table(first);
    for (size_t i = 1; i < tables.size(); ++i) {
        auto right = read_table(tables[i].cast<py::tuple>());
        bool ok;
        {
            py::gil_scoped_release release;
            ok = multiply(left, right, budget, workers);
        }
        if (!ok) return py::none();
    }
    py::tuple result(left.size());
    for (size_t i = 0; i < left.size(); ++i) {
        const auto& t = left[i];
        py::tuple original = first[t.original].cast<py::tuple>();
        result[i] = py::make_tuple(t.dst, t.src, original[2], t.weight);
    }
    return result;
}
} // namespace composition
