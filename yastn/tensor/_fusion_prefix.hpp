// SPDX-License-Identifier: Apache-2.0
// Canonical prefix fusion. The Python caller supplies the leg decompositions
// and effective charges and handles masks and backend-specific packing.
#pragma once
#include <numeric>

namespace fusion {
static py::object prefix(const Array& old_t, py::tuple channels, const Array& dims,
                         const Array& slices, const Array& effective, const Array& new_t,
                         py::tuple new_channels, const Array& records, Int sign, int workers) {
    if (old_t.ndim()!=3 || old_t.shape(2)!=2 || new_t.ndim()!=3 || new_t.shape(2)!=2 ||
            (sign!=1 && sign!=-1) || workers<1 || workers>1024)
        throw py::value_error("Invalid prefix fusion arguments");
    const Int n = old_t.shape(0), rank = old_t.shape(1), reduced = new_t.shape(1);
    const Int k = rank-reduced+1, keysize = 2+2*k+2*(k-2);
    if (reduced<2 || k<2 || records.ndim()!=2 || records.shape(1)!=keysize+3 ||
            dims.ndim()!=2 || dims.shape(0)!=n || dims.shape(1)!=rank ||
            slices.ndim()!=2 || slices.shape(0)!=n || slices.shape(1)!=2 ||
            effective.ndim()!=3 || effective.shape(0)!=n || effective.shape(1)!=reduced ||
            effective.shape(2)!=2)
        throw py::value_error("Invalid prefix fusion tables");
    const Rows src(old_t, channels, rank), dst(new_t, new_channels, reduced);
    const Int width = 2 + rank + 3*reduced;
    Array metadata({n,width}), indices(n);
    auto* out = metadata.mutable_data();
    auto* index = indices.mutable_data();
    const auto *eff = effective.data(), *slc = slices.data(), *d = dims.data();
    const int team = n >= 4096 ? workers : 1;
    bool valid = true;
    {
        py::gil_scoped_release release;
        std::unordered_map<Key,Int,Hash> destinations, decomposition;
        destinations.reserve(dst.count);
        decomposition.reserve(records.shape(0));
        Key target(2*reduced + dst.width);
        for (Int j=0; j<dst.count; ++j) {
            dst.key(target, j, 0, false);
            if (!destinations.emplace(target, j).second) valid = false;
        }
        for (Int r=0; r<records.shape(0); ++r) {
            const Int* p = records.data()+r*(keysize+3);
            if (!decomposition.emplace(Key(p,p+keysize), r).second) valid = false;
        }

        // Match the stable sort on (effective charges, original charges, path).
        std::vector<Int> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](Int a, Int b) {
            for (auto [base, len] : {std::pair<const Int*,Int>{eff,2*reduced},
                                     {src.charges,2*rank}, {src.paths.data(),src.width}}) {
                for (Int i=0; i<len; ++i) {
                    const Int x = base[a*len+i], y = base[b*len+i];
                    if (x != y) return x < y;
                }
            }
            return false;
        });

        const auto& targets = destinations;
        const auto& lookup = decomposition;
        std::vector<Key> keys(team,Key(keysize)), targets_buf(team,target);
        int failed = 0;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(team) if(team > 1) reduction(|:failed)
#endif
        for (int p=0; p<team; ++p) {
            auto& key = keys[p];
            auto& dest = targets_buf[p];
            for (Int j=n*p/team; j<n*(p+1)/team; ++j) {
                const Int i = order[j];
                const auto* path = src.paths.data()+i*src.width;
                std::copy_n(eff+2*reduced*i, 2*reduced, dest.begin());
                if (dst.width) std::copy_n(path+2*(k-1), dst.width, dest.begin()+2*reduced);
                auto pos = targets.find(dest);
                std::copy_n(dest.begin(), 2, key.begin());
                std::copy_n(src.charges+2*rank*i, 2*k, key.begin()+2);
                for (Int a=0; a<2*(k-2); ++a) {
                    if ((a%2) && sign<0 && path[a]==std::numeric_limits<Int>::min()) {
                        failed = 1;
                        break;
                    }
                    key[2+2*k+a] = a%2 ? sign*path[a] : path[a];
                }
                auto record = lookup.find(key);
                if (pos == targets.end() || record == lookup.end()) {
                    failed = 1;
                    continue;
                }
                index[j] = pos->second;
                const Int* rec = records.data()+record->second*(keysize+3)+keysize;
                Int* row = out+j*width;
                std::copy_n(slc+2*i, 2, row);
                std::copy_n(d+rank*i, rank, row+2);
                Int* sub = row+2+rank;
                sub[0] = rec[0];
                sub[1] = rec[1];
                sub[2*reduced] = rec[2];
                for (Int a=1; a<reduced; ++a) {
                    sub[2*a] = 0;
                    sub[2*a+1] = sub[2*reduced+a] = d[rank*i+k+a-1];
                }
            }
        }
        if (failed) valid = false;
    }
    if (!valid) return py::none();
    return py::make_tuple(metadata, indices);
}
} // namespace fusion
