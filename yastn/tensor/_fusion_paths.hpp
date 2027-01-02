// SPDX-License-Identifier: Apache-2.0
// Left-associated SU2xU1 paths, in the same order as sym_SU2.fusion_paths.
#pragma once

namespace fusion {
constexpr Int max_rank = 32;
constexpr Int label_limit = std::numeric_limits<Int>::max() / (4 * max_rank);
constexpr Int max_paths = 1 << 20;

// The remaining spins, together with the target, bound each partial spin.
// Enumerating in increasing order preserves the Python channel numbering.
struct Tree {
    Int rank, target;
    std::array<Int, max_rank> spin, charge, bound;
    std::array<Int, 2 * max_rank> path;

    void prepare() {
        Int remaining = target;
        for (Int i = rank-1; i >= 0; --i) {
            bound[i] = remaining;
            remaining += spin[i];
        }
    }

    template<class Emit>
    bool walk(Int i, Int left, Emit& emit) {
        const Int right = spin[i];
        if (i == rank-1) {
            if (std::abs(left-right) <= target && target <= left+right
                    && (left+right-target) % 2 == 0) return emit(path);
            return true;
        }
        path[2*i-1] = charge[i];
        const Int hi = std::min(left+right, bound[i]);
        for (Int j = std::abs(left-right); j <= hi; j += 2) {
            path[2*i-2] = j;
            if (!walk(i+1, j, emit)) return false;
        }
        return true;
    }
};

// The public spin-only cache shares paths across U1 sectors.
static py::object spin_paths(py::tuple spins, Int target) {
    if (spins.size() < 3 || spins.size() > max_rank || target < 0 || target > label_limit)
        return py::none();
    Tree tree{};
    tree.rank = spins.size();
    tree.target = target;
    for (Int k=0; k<tree.rank; ++k) {
        tree.spin[k] = spins[k].cast<Int>();
        if (tree.spin[k] < 0 || tree.spin[k] > label_limit) return py::none();
    }
    tree.prepare();
    py::list result;
    auto emit = [&](const auto& path) {
        py::tuple row(tree.rank-2);
        for (Int i=0; i<tree.rank-2; ++i) row[i] = path[2*i];
        result.append(row);
        return true;
    };
    tree.walk(1, tree.spin[0], emit);
    return py::tuple(result);
}

// Process one bounded batch. Count first so that each thread writes a
// disjoint range, including for rows with many different fusion channels.
static py::object topology(const Array& charges, py::tuple signs, Int target, Int q, int workers) {
    if (charges.ndim()!=3 || charges.shape(2)!=2 || workers<1 || workers>1024 ||
            static_cast<Int>(signs.size()) != charges.shape(1))
        throw py::value_error("Invalid topology arguments");
    const Int n = charges.shape(0), rank = charges.shape(1);
    if (rank<3 || rank>max_rank || target<0 || target>label_limit || n>4096) return py::none();
    std::array<Int,max_rank> orientation;
    for (Int k=0; k<rank; ++k) {
        orientation[k] = signs[k].cast<Int>();
        if (orientation[k]!=1 && orientation[k]!=-1)
            throw py::value_error("Invalid signature");
    }
    const auto* data = charges.data();
    const Int width = 2*(rank-2);
    std::vector<Int> offsets(n+1);
    std::vector<Int> output;
    const int team = n >= 1024 ? workers : 1;
    {
        py::gil_scoped_release release;
        for (int pass=0; pass<2; ++pass) {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(team) if(team > 1)
#endif
            for (Int i=0; i<n; ++i) {
                Tree tree{};
                tree.rank = rank;
                tree.target = target;
                Int sum = 0;
                bool valid = true;
                for (Int k=0; k<rank; ++k) {
                    const Int j = data[2*(rank*i+k)], u = data[2*(rank*i+k)+1];
                    if (j<0 || j>label_limit || u < -label_limit || u>label_limit) {
                        valid = false;
                        break;
                    }
                    tree.spin[k] = j;
                    sum += u*orientation[k];
                    tree.charge[k] = sum;
                }
                if (!valid) {
                    if (!pass) offsets[i+1] = -1;
                    continue;
                }
                if (sum != q) continue;
                tree.prepare();
                Int count = 0;
                auto emit = [&](const auto& path) {
                    if (pass && offsets[i]+count >= offsets[i+1]) return false;
                    if (pass) std::copy_n(path.data(), width, output.data()+(offsets[i]+count)*width);
                    return ++count <= max_paths;
                };
                tree.walk(1, tree.spin[0], emit);
                if (!pass) offsets[i+1] = count;
            }
            if (!pass) {
                bool ok = true;
                for (Int i=1; i<=n; ++i) {
                    if (offsets[i]<0 || (offsets[i]+=offsets[i-1]) > max_paths) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) { offsets.clear(); break; }
                output.resize(offsets.back()*width);
            }
        }
    }
    if (offsets.empty()) return py::none();
    py::tuple counts(n), rows(offsets.back());
    for (Int i=0; i<n; ++i) counts[i] = offsets[i+1] - offsets[i];
    for (Int i=0; i<offsets.back(); ++i) {
        py::tuple row(width);
        for (Int j=0; j<width; ++j) row[j] = output[i*width+j];
        rows[i] = row;
    }
    return py::make_tuple(counts, rows);
}
} // namespace fusion
