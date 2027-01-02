// SPDX-License-Identifier: Apache-2.0
// Optional SU2xU1 adjacent-swap planner. OpenMP matching and sparse composition.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace py = pybind11;
using Int = std::int64_t;
using Array = py::array_t<Int, py::array::c_style>;
using Key = std::vector<Int>;
using Spins = std::array<Int, 6>;

struct Hash {
    template<class Row>
    size_t operator()(const Row& row) const noexcept {
        size_t h = 0;
        for (auto v : row)
            h ^= static_cast<size_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

// A row contains both the original external charges and the intermediate
// (2*j, q) pairs. The output's external labels are restored to input order.
struct Rows {
    const Int *charges;
    const Int width, count;
    std::vector<Int> paths;

    Rows(const Array& t, const py::tuple& channels, Int rank)
        : charges(t.data()), width(2 * (rank - 2)), count(t.shape(0)) {
        if (static_cast<Int>(channels.size()) != count)
            throw py::value_error("Unexpected channel count");
        paths.reserve(static_cast<size_t>(count) * width);
        for (py::handle item : channels) {
            if (!PyTuple_Check(item.ptr()) || PyTuple_GET_SIZE(item.ptr()) != width)
                throw py::value_error("Invalid SU2xU1 channel");
            for (Int j = 0; j < width; ++j) {
                Int v = PyLong_AsLongLong(PyTuple_GET_ITEM(item.ptr(), j));
                if (v == -1 && PyErr_Occurred()) throw py::error_already_set();
                paths.push_back(v);
            }
        }
    }

    void key(Key& key, Int row, Int pos, bool swap, bool cyclic = false) const noexcept {
        const Int n = width + 4;
        std::copy_n(charges + row*n, n, key.begin());
        if (cyclic) {
            // Invert the cyclic order (1, 2, 0) of an F move.
            std::rotate(key.begin(), key.begin()+4, key.begin()+6);
        } else if (swap) {
            std::swap(key[2*pos], key[2*pos+2]);
            std::swap(key[2*pos+1], key[2*pos+3]);
        }
        // Only the channel immediately below the swapped pair can change.
        if (width) std::copy_n(paths.data() + row*width, width, key.begin()+n);
        if (pos) key[n + 2*(pos-1)] = key[n + 2*(pos-1)+1] = 0;
    }

    Int spin(Int row, Int channel) const {
        return paths[row*width + 2*channel];
    }
};

template<bool cyclic>
static py::tuple plan(const Array& old_t, const py::tuple& old_channels,
                      const Array& new_t, const py::tuple& new_channels,
                      const Array& slices, const Array& dims, const Array& new_slices,
                      Int pos, Int total, bool trivial, py::function coefficient, int workers) {
    if (old_t.ndim()!=3 || new_t.ndim()!=3 || old_t.shape(2)!=2 || new_t.shape(2)!=2 ||
        old_t.shape(1)!=new_t.shape(1) || pos<0 || pos>=old_t.shape(1)-1 ||
        workers<1 || workers>1024)
        throw py::value_error("Invalid SU2xU1 swap");
    const Int rank = old_t.shape(1);
    if (cyclic && (pos != 1 || rank < 3))
        throw py::value_error("F move requires the first three legs");
    const Rows src(old_t, old_channels, rank), dst(new_t, new_channels, rank);
    auto matrix = [](const Array& a, Int rows, Int cols) {
        return a.ndim()==2 && a.shape(0)==rows && a.shape(1)==cols;
    };
    if (!matrix(slices, src.count, 2) || !matrix(dims, src.count, rank) ||
        !matrix(new_slices, dst.count, 2))
        throw py::value_error("Invalid swap offsets or dimensions");

    // Reverse insertion makes the linked lists follow the original block order.
    std::vector<Int> next(src.count, -1), head(dst.count, -1);
    {
        py::gil_scoped_release release;
        std::unordered_map<Key, Int, Hash> index;
        index.reserve(src.count);
        Key key(2*rank + src.width);
        for (Int i=src.count; i-- > 0;) {
            src.key(key, i, pos, false);
            auto it = index.try_emplace(key, -1).first;
            next[i] = it->second;
            it->second = i;
        }
        const auto& lookup = index;
        const int team = dst.count >= 4096 ? workers : 1;
        std::vector<Key> scratch(team, Key(key.size()));
        // Partition into disjoint ranges. No Python calls or allocations here.
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(team) if(team > 1)
#endif
        for (int p=0; p<team; ++p) {
            auto& out = scratch[p];
            for (Int j=dst.count*p/team; j<dst.count*(p+1)/team; ++j) {
                dst.key(out, j, pos, true, cyclic);
                auto it = lookup.find(out);
                if (it != lookup.end()) head[j] = it->second;
            }
        }
    }

    // A masked F move may omit an entire external charge or just one
    // suffix. Let the reference path distinguish those two cases.
    if (cyclic && std::find(head.begin(), head.end(), -1) != head.end())
        return py::tuple();

    // Both tables already obey the oriented U1 sums for every path. Matching
    // external charges and unchanged channels leaves just the SU2 coefficient.
    // Ask YASTN once per distinct spin tuple, retaining its exact F-symbols.
    std::unordered_map<Spins, double, Hash> values;
    // A source block may contribute to many destination channels.
    std::vector<py::tuple> shapes(src.count, py::tuple(static_cast<py::ssize_t>(0)));
    py::list terms, keep;
    Int offset = 0;
    for (Int j=0; j<dst.count; ++j) {
        if (head[j] < 0) continue;
        py::int_ destination(offset);
        bool used = false;
        for (Int i=head[j]; i>=0; i=next[i]) {
            const Int* t = src.charges + 2*rank*i;
            const Int a=t[2*pos], b=t[2*pos+2];
            double c;
            if (pos == 0) {
                const Int z = rank == 2 ? total : src.spin(i,0);
                // Only bit 1 matters for the parity of (a+b-z)/2.
                const auto phase = static_cast<std::uint64_t>(a) + b - z;
                c = !trivial && (phase & 2) ? -1.0 : 1.0;
            } else {
                const Int x = pos == 1 ? t[0] : src.spin(i,pos-2);
                const Int z = pos == rank-2 ? total : src.spin(i,pos);
                Spins spins{x, a, b, z, src.spin(i,pos-1), dst.spin(j,pos-1)};
                auto [it, fresh] = values.try_emplace(spins, 0.0);
                if (fresh)
                    it->second = coefficient(x,a,b,z,spins[4],spins[5]).cast<double>();
                c = it->second;
            }
            if (!cyclic && std::abs(c) < 1e-15) continue;
            auto& shape = shapes[i];
            if (shape.size() == 0) {
                shape = py::tuple(rank);
                for (Int k=0; k<rank; ++k)
                    shape[k] = py::int_(dims.data()[rank*i+k]);
            }
            terms.append(py::make_tuple(destination, slices.data()[2*i], shape, c));
            used = true;
        }
        if (used) {
            keep.append(j);
            const auto lo=new_slices.data()[2*j], hi=new_slices.data()[2*j+1];
            if (lo<0 || hi<lo || hi-lo>std::numeric_limits<Int>::max()-offset)
                throw py::value_error("Invalid destination slice");
            offset += hi-lo;
        }
    }
    return py::make_tuple(py::tuple(terms), keep, offset);
}

#include "_swap_composition.hpp"
#include "_fusion_paths.hpp"
#include "_fusion_prefix.hpp"

PYBIND11_MODULE(_swap_native, module) {
    module.def("plan", &plan<false>);
    module.def("f_move", &plan<true>);
    module.def("prefix", &fusion::prefix);
    module.def("topology", &fusion::topology);
    module.def("spin_paths", &fusion::spin_paths);
    module.def("compose", &composition::compose);
#ifdef _OPENMP
    module.attr("openmp") = true;
#else
    module.attr("openmp") = false;
#endif
}
