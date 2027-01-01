/*
 * Native ANSI C99 64-Bit Bitwise & Hardware POPCNT / CTZ Pricing Kernels for PRISM.
 * Compiled automatically per platform/arch via clang/gcc (-O3 -shared -fPIC) and loaded via ctypes.
 * Executes ZERO Datalog operations online: uses hardware __builtin_popcountll and __builtin_ctzll
 * for O(popcount) linear accumulation, 64-bit word-inclusion conjunction checks, and allocation-free CSR merging.
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

double prism_price_bitset_uniform(
    const uint64_t *masks,
    int32_t num_words,
    const int32_t *q_ids,
    int32_t n_q,
    double uniform_scale
) {
    if (n_q <= 0 || num_words <= 0) return 0.0;
    int64_t total_pop = 0;
    if (n_q == 1) {
        const uint64_t *row = masks + ((size_t)q_ids[0] * (size_t)num_words);
        for (int32_t w = 0; w < num_words; ++w) {
            total_pop += __builtin_popcountll(row[w]);
        }
    } else if (n_q == 2) {
        const uint64_t *r0 = masks + ((size_t)q_ids[0] * (size_t)num_words);
        const uint64_t *r1 = masks + ((size_t)q_ids[1] * (size_t)num_words);
        for (int32_t w = 0; w < num_words; ++w) {
            total_pop += __builtin_popcountll(r0[w] | r1[w]);
        }
    } else {
        for (int32_t w = 0; w < num_words; ++w) {
            uint64_t acc = 0ULL;
            for (int32_t i = 0; i < n_q; ++i) {
                acc |= masks[(size_t)q_ids[i] * (size_t)num_words + (size_t)w];
            }
            total_pop += __builtin_popcountll(acc);
        }
    }
    return uniform_scale * (double)total_pop;
}

double prism_price_from_hit_words(
    const uint64_t *hw,
    int32_t num_words,
    const double *padded_weights,
    const uint64_t *virt_masks,
    const double *gamma,
    int32_t num_conj,
    double syn_cap,
    int32_t has_syn_cap
) {
    double base_val = 0.0;
    for (int32_t w = 0; w < num_words; ++w) {
        uint64_t word = hw[w];
        int32_t base_off = w << 6;
        while (word != 0ULL) {
            int bit = __builtin_ctzll(word);
            base_val += padded_weights[base_off + bit];
            word &= (word - 1ULL);
        }
    }
    if (num_conj <= 0) {
        return base_val;
    }
    double syn_val = 0.0;
    for (int32_t c = 0; c < num_conj; ++c) {
        const uint64_t *vm = virt_masks + ((size_t)c * (size_t)num_words);
        int fired = 1;
        for (int32_t w = 0; w < num_words; ++w) {
            if ((vm[w] & hw[w]) != vm[w]) {
                fired = 0;
                break;
            }
        }
        if (fired) {
            syn_val += gamma[c];
            if (has_syn_cap && syn_val >= syn_cap) {
                syn_val = syn_cap;
                break;
            }
        }
    }
    if (has_syn_cap && syn_val > syn_cap) {
        syn_val = syn_cap;
    }
    return base_val + syn_val;
}

double prism_price_bitset_general(
    const uint64_t *masks,
    int32_t num_words,
    const int32_t *q_ids,
    int32_t n_q,
    const double *padded_weights,
    const uint64_t *virt_masks,
    const double *gamma,
    int32_t num_conj,
    double syn_cap,
    int32_t has_syn_cap
) {
    if (n_q <= 0 || num_words <= 0) return 0.0;
    if (n_q == 1) {
        const uint64_t *hw = masks + ((size_t)q_ids[0] * (size_t)num_words);
        return prism_price_from_hit_words(
            hw, num_words, padded_weights, virt_masks, gamma, num_conj, syn_cap, has_syn_cap
        );
    }
    uint64_t stack_hw[64];
    uint64_t *hw = stack_hw;
    if (num_words <= 64) {
        for (int32_t w = 0; w < num_words; ++w) {
            uint64_t acc = 0ULL;
            for (int32_t i = 0; i < n_q; ++i) {
                acc |= masks[(size_t)q_ids[i] * (size_t)num_words + (size_t)w];
            }
            hw[w] = acc;
        }
        return prism_price_from_hit_words(
            hw, num_words, padded_weights, virt_masks, gamma, num_conj, syn_cap, has_syn_cap
        );
    }
    /* Fallback for m > 4096 cuts (>64 words): word-by-word base accumulation + conjunction pass */
    double base_val = 0.0;
    for (int32_t w = 0; w < num_words; ++w) {
        uint64_t word = 0ULL;
        for (int32_t i = 0; i < n_q; ++i) {
            word |= masks[(size_t)q_ids[i] * (size_t)num_words + (size_t)w];
        }
        int32_t base_off = w << 6;
        while (word != 0ULL) {
            int bit = __builtin_ctzll(word);
            base_val += padded_weights[base_off + bit];
            word &= (word - 1ULL);
        }
    }
    if (num_conj <= 0) return base_val;
    double syn_val = 0.0;
    for (int32_t c = 0; c < num_conj; ++c) {
        const uint64_t *vm = virt_masks + ((size_t)c * (size_t)num_words);
        int fired = 1;
        for (int32_t w = 0; w < num_words; ++w) {
            uint64_t need = vm[w];
            if (need == 0ULL) continue;
            uint64_t acc = 0ULL;
            for (int32_t i = 0; i < n_q; ++i) {
                acc |= masks[(size_t)q_ids[i] * (size_t)num_words + (size_t)w];
            }
            if ((acc & need) != need) {
                fired = 0;
                break;
            }
        }
        if (fired) {
            syn_val += gamma[c];
            if (has_syn_cap && syn_val >= syn_cap) {
                syn_val = syn_cap;
                break;
            }
        }
    }
    return base_val + syn_val;
}

/* Allocation-free CSR sorted-cut union + linear weight sum (eliminates Python set/list GC spikes at P99) */
static void isort_int32(int32_t *arr, int32_t n) {
    for (int32_t i = 1; i < n; ++i) {
        int32_t key = arr[i];
        int32_t j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            --j;
        }
        arr[j + 1] = key;
    }
}

int32_t prism_csr_collect_unique_cuts(
    const int32_t *indptr,
    const int32_t *indices,
    const int32_t *q_ids,
    int32_t n_q,
    int32_t *out_cuts,
    int32_t max_out
) {
    int32_t pos = 0;
    for (int32_t i = 0; i < n_q; ++i) {
        int32_t fid = q_ids[i];
        int32_t s = indptr[fid];
        int32_t e = indptr[fid + 1];
        for (int32_t k = s; k < e; ++k) {
            if (pos >= max_out) return -1;
            out_cuts[pos++] = indices[k];
        }
    }
    if (pos <= 1) return pos;
    if (pos <= 64) {
        isort_int32(out_cuts, pos);
    } else {
        /* Shell sort for medium query cut lists */
        for (int32_t gap = pos >> 1; gap > 0; gap >>= 1) {
            for (int32_t i = gap; i < pos; ++i) {
                int32_t temp = out_cuts[i];
                int32_t j = i;
                while (j >= gap && out_cuts[j - gap] > temp) {
                    out_cuts[j] = out_cuts[j - gap];
                    j -= gap;
                }
                out_cuts[j] = temp;
            }
        }
    }
    int32_t uniq = 1;
    for (int32_t i = 1; i < pos; ++i) {
        if (out_cuts[i] != out_cuts[uniq - 1]) {
            out_cuts[uniq++] = out_cuts[i];
        }
    }
    return uniq;
}

double prism_price_csr_linear(
    const int32_t *indptr,
    const int32_t *indices,
    const double *weights,
    const int32_t *q_ids,
    int32_t n_q
) {
    if (n_q <= 0) return 0.0;
    if (n_q == 1) {
        int32_t fid = q_ids[0];
        int32_t s = indptr[fid];
        int32_t e = indptr[fid + 1];
        double sum = 0.0;
        for (int32_t k = s; k < e; ++k) sum += weights[indices[k]];
        return sum;
    }
    int32_t buf[8192];
    int32_t u = prism_csr_collect_unique_cuts(indptr, indices, q_ids, n_q, buf, 8192);
    if (u < 0) return -1.0; /* Signal Python fallback if >8192 raw cut hits */
    double sum = 0.0;
    for (int32_t i = 0; i < u; ++i) {
        sum += weights[buf[i]];
    }
    return sum;
}

static int bsearch_int32(const int32_t *arr, int32_t lo, int32_t hi, int32_t target) {
    while (lo <= hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        int32_t v = arr[mid];
        if (v == target) return 1;
        if (v < target) lo = mid + 1;
        else hi = mid - 1;
    }
    return 0;
}

/* Native allocation-free C99 CSR linear + anchored-conjunction pricing with global outer syn_cap.
 * Returns -1.0 to trigger Python fallback ONLY if total raw cut hits exceed 8192. */
double prism_price_csr_general(
    const int32_t *indptr,
    const int32_t *indices,
    const double *weights,
    const int32_t *q_ids,
    int32_t n_q,
    const int32_t *conj_anchor_indptr,
    const int32_t *conj_rest_indptr,
    const int32_t *conj_rest_cuts,
    const double *conj_gamma,
    double syn_cap,
    int32_t has_syn_cap
) {
    if (n_q <= 0) return 0.0;
    int32_t buf[8192];
    int32_t u = prism_csr_collect_unique_cuts(indptr, indices, q_ids, n_q, buf, 8192);
    if (u < 0) return -1.0;
    if (u == 0) return 0.0;

    double base_val = 0.0;
    for (int32_t i = 0; i < u; ++i) {
        base_val += weights[buf[i]];
    }
    if (conj_anchor_indptr == NULL) {
        return base_val;
    }

    double syn_val = 0.0;
    for (int32_t i = 0; i < u; ++i) {
        int32_t c_anc = buf[i];
        int32_t v_s = conj_anchor_indptr[c_anc];
        int32_t v_e = conj_anchor_indptr[c_anc + 1];
        for (int32_t v = v_s; v < v_e; ++v) {
            int32_t r_s = conj_rest_indptr[v];
            int32_t r_e = conj_rest_indptr[v + 1];
            int fired = 1;
            for (int32_t p = r_s; p < r_e; ++p) {
                if (!bsearch_int32(buf, i + 1, u - 1, conj_rest_cuts[p])) {
                    fired = 0;
                    break;
                }
            }
            if (fired) {
                syn_val += conj_gamma[v];
                if (has_syn_cap && syn_val >= syn_cap) {
                    return base_val + syn_cap;
                }
            }
        }
    }
    if (has_syn_cap && syn_val > syn_cap) {
        syn_val = syn_cap;
    }
    return base_val + syn_val;
}

/* Exact CSR Dowling-Gallier linear-time Horn forward closure utility U(S) = sum_{f in Cl_R(S)} v[f]
 * using compact uint16_t premise counters + SIMD memcpy/memset and monotone early exit at u_full_cap. */
double prism_dg_closure_utility(
    int32_t k_loc,
    int32_t num_derivs,
    const double *v_loc,
    const int32_t *prem_indptr,
    const int32_t *prem_derivs,
    const int32_t *heads_loc,
    const uint16_t *init_rem,
    const int64_t *seed_nodes,
    int32_t n_seeds,
    double u_full_cap,
    uint8_t *in_cl_buf,
    uint16_t *rem_buf,
    int32_t *stack_buf
) {
    if (n_seeds <= 0 || k_loc <= 0) return 0.0;
    memset(in_cl_buf, 0, (size_t)k_loc);
    if (num_derivs > 0) {
        memcpy(rem_buf, init_rem, (size_t)num_derivs * sizeof(uint16_t));
    }
    int32_t sp = 0;
    double tot_u = 0.0;
    const int has_cap = (u_full_cap > 0.0);
    const double cap_thr = u_full_cap - 1e-12;

    for (int32_t i = 0; i < n_seeds; ++i) {
        int32_t x = (int32_t)seed_nodes[i];
        if (!in_cl_buf[x]) {
            in_cl_buf[x] = 1;
            tot_u += v_loc[x];
            stack_buf[sp++] = x;
        }
    }
    if (has_cap && tot_u >= cap_thr) return tot_u;
    for (int32_t idx = 0; idx < sp; ++idx) {
        int32_t u_node = stack_buf[idx];
        int32_t s = prem_indptr[u_node];
        int32_t e = prem_indptr[u_node + 1];
        for (int32_t p = s; p < e; ++p) {
            int32_t d_i = prem_derivs[p];
            if (--rem_buf[d_i] == 0) {
                int32_t h = heads_loc[d_i];
                if (!in_cl_buf[h]) {
                    in_cl_buf[h] = 1;
                    tot_u += v_loc[h];
                    stack_buf[sp++] = h;
                    if (has_cap && tot_u >= cap_thr) return tot_u;
                }
            }
        }
    }
    return tot_u;
}

/* Exact coupled finite-difference U(S_common U delta_up) - U(S_common U delta_lo):
 * Propagates S_common ONCE (branchless hot loop + SIMD uint16_t reset), then incrementally propagates
 * only delta_up (1-2 nodes, O(delta) undo) and delta_lo (1-2 nodes, no tail undo needed!). */
double prism_dg_pair_diff(
    int32_t k_loc,
    int32_t num_derivs,
    const double *v_loc,
    const int32_t *prem_indptr,
    const int32_t *prem_derivs,
    const int32_t *heads_loc,
    const uint16_t *init_rem,
    const int64_t *common_nodes,
    int32_t n_common,
    const int64_t *up_nodes,
    int32_t n_up,
    const int64_t *lo_nodes,
    int32_t n_lo,
    double u_full_cap,
    uint8_t *in_cl_buf,
    uint16_t *rem_buf,
    int32_t *stack_buf,
    int32_t *delta_dec_buf
) {
    if (k_loc <= 0) return 0.0;
    memset(in_cl_buf, 0, (size_t)k_loc);
    if (num_derivs > 0) {
        memcpy(rem_buf, init_rem, (size_t)num_derivs * sizeof(uint16_t));
    }
    int32_t sp0 = 0;
    double u0 = 0.0;
    const int has_cap = (u_full_cap > 0.0);
    const double cap_thr = u_full_cap - 1e-12;

    /* 1. Propagate S_common */
    for (int32_t i = 0; i < n_common; ++i) {
        int32_t x = (int32_t)common_nodes[i];
        if (!in_cl_buf[x]) {
            in_cl_buf[x] = 1;
            u0 += v_loc[x];
            stack_buf[sp0++] = x;
        }
    }
    if (has_cap && u0 >= cap_thr) return 0.0;
    for (int32_t idx = 0; idx < sp0; ++idx) {
        int32_t u_node = stack_buf[idx];
        int32_t s = prem_indptr[u_node];
        int32_t e = prem_indptr[u_node + 1];
        for (int32_t p = s; p < e; ++p) {
            int32_t d_i = prem_derivs[p];
            if (--rem_buf[d_i] == 0) {
                int32_t h = heads_loc[d_i];
                if (!in_cl_buf[h]) {
                    in_cl_buf[h] = 1;
                    u0 += v_loc[h];
                    stack_buf[sp0++] = h;
                    if (has_cap && u0 >= cap_thr) return 0.0;
                }
            }
        }
    }

    /* 2. Incremental propagation of delta_up */
    double u_up = u0;
    int32_t sp1 = sp0;
    int32_t ndec1 = 0;
    for (int32_t i = 0; i < n_up; ++i) {
        int32_t x = (int32_t)up_nodes[i];
        if (!in_cl_buf[x]) {
            in_cl_buf[x] = 1;
            u_up += v_loc[x];
            stack_buf[sp1++] = x;
        }
    }
    if (sp1 > sp0 && (!has_cap || u_up < cap_thr)) {
        for (int32_t idx = sp0; idx < sp1; ++idx) {
            int32_t u_node = stack_buf[idx];
            int32_t s = prem_indptr[u_node];
            int32_t e = prem_indptr[u_node + 1];
            for (int32_t p = s; p < e; ++p) {
                int32_t d_i = prem_derivs[p];
                delta_dec_buf[ndec1++] = d_i;
                if (--rem_buf[d_i] == 0) {
                    int32_t h = heads_loc[d_i];
                    if (!in_cl_buf[h]) {
                        in_cl_buf[h] = 1;
                        u_up += v_loc[h];
                        stack_buf[sp1++] = h;
                        if (has_cap && u_up >= cap_thr) goto undo_up;
                    }
                }
            }
        }
    }
undo_up:
    for (int32_t i = sp0; i < sp1; ++i) in_cl_buf[stack_buf[i]] = 0;
    for (int32_t i = 0; i < ndec1; ++i) ++rem_buf[delta_dec_buf[i]];

    /* 3. Incremental propagation of delta_lo (no tail undo needed; next call resets via SIMD memcpy) */
    double u_lo = u0;
    int32_t sp2 = sp0;
    for (int32_t i = 0; i < n_lo; ++i) {
        int32_t x = (int32_t)lo_nodes[i];
        if (!in_cl_buf[x]) {
            in_cl_buf[x] = 1;
            u_lo += v_loc[x];
            stack_buf[sp2++] = x;
        }
    }
    if (sp2 > sp0 && (!has_cap || u_lo < cap_thr)) {
        for (int32_t idx = sp0; idx < sp2; ++idx) {
            int32_t u_node = stack_buf[idx];
            int32_t s = prem_indptr[u_node];
            int32_t e = prem_indptr[u_node + 1];
            for (int32_t p = s; p < e; ++p) {
                int32_t d_i = prem_derivs[p];
                if (--rem_buf[d_i] == 0) {
                    int32_t h = heads_loc[d_i];
                    if (!in_cl_buf[h]) {
                        in_cl_buf[h] = 1;
                        u_lo += v_loc[h];
                        stack_buf[sp2++] = h;
                        if (has_cap && u_lo >= cap_thr) return u_up - u_lo;
                    }
                }
            }
        }
    }
    return u_up - u_lo;
}

/* Allocation-free O(|touched|) dirty-reset C99 Dowling-Gallier forward closure sum for apples-to-apples
 * C99-vs-C99 online UnitProp benchmarking against CloPrice's closure-free bitwise kernel. */
double prism_dg_sparse_closure_sum(
    const double *unit_w,
    const int32_t *prem_indptr,
    const int32_t *prem_derivs,
    const int32_t *deriv_heads,
    const uint16_t *init_rem,
    const int32_t *q_ids,
    int32_t n_q,
    uint8_t *in_cl_buf,
    uint16_t *rem_buf,
    int32_t *touched_f_buf,
    int32_t *touched_d_buf
) {
    if (n_q <= 0) return 0.0;
    double total = 0.0;
    int32_t n_tf = 0;
    int32_t n_td = 0;
    for (int32_t i = 0; i < n_q; ++i) {
        int32_t u = q_ids[i];
        if (!in_cl_buf[u]) {
            in_cl_buf[u] = 1;
            total += unit_w[u];
            touched_f_buf[n_tf++] = u;
        }
    }
    for (int32_t idx = 0; idx < n_tf; ++idx) {
        int32_t u = touched_f_buf[idx];
        int32_t s = prem_indptr[u];
        int32_t e = prem_indptr[u + 1];
        for (int32_t p = s; p < e; ++p) {
            int32_t d = prem_derivs[p];
            uint16_t r_cur = rem_buf[d];
            if (r_cur == init_rem[d]) {
                touched_d_buf[n_td++] = d;
            }
            if (--r_cur == 0) {
                rem_buf[d] = 0;
                int32_t h = deriv_heads[d];
                if (!in_cl_buf[h]) {
                    in_cl_buf[h] = 1;
                    total += unit_w[h];
                    touched_f_buf[n_tf++] = h;
                }
            } else {
                rem_buf[d] = r_cur;
            }
        }
    }
    for (int32_t i = 0; i < n_tf; ++i) in_cl_buf[touched_f_buf[i]] = 0;
    for (int32_t i = 0; i < n_td; ++i) {
        int32_t d = touched_d_buf[i];
        rem_buf[d] = init_rem[d];
    }
    return total;
}

/*
 * Thread-safe SBMS (Submodular Capped-Modular Base + Monotone Envelope / Capped Posiform Synergy)
 * C99 pricing kernels using hardware __builtin_ctzll and __builtin_popcountll.
 * Zero static mutable state: 100% safe for concurrent multi-threaded online reads.
 */
double prism_price_from_hit_words_sbms(
    const uint64_t *hw,
    int32_t num_words,
    const double *padded_weights,
    const uint64_t *sub_masks,
    const double *sub_caps,
    const double *sub_betas,
    int32_t num_sub,
    const uint64_t *virt_masks,
    const double *gamma,
    int32_t num_conj,
    double syn_cap,
    int32_t has_syn_cap,
    int32_t maxitive_mode
) {
    if (num_words <= 0 || hw == NULL) return 0.0;

    /* 1. Linear base via hardware CTZ */
    double base_val = 0.0;
    if (padded_weights != NULL) {
        for (int32_t w = 0; w < num_words; ++w) {
            uint64_t word = hw[w];
            int32_t base_off = w << 6;
            while (word != 0ULL) {
                int bit = __builtin_ctzll(word);
                base_val += padded_weights[base_off + bit];
                word &= (word - 1ULL);
            }
        }
    }

    /* 2. Capped-modular submodular base via hardware POPCNT */
    if (num_sub > 0 && sub_masks != NULL && sub_caps != NULL && sub_betas != NULL) {
        for (int32_t r = 0; r < num_sub; ++r) {
            const uint64_t *sm = sub_masks + ((size_t)r * (size_t)num_words);
            int64_t pop = 0;
            for (int32_t w = 0; w < num_words; ++w) {
                pop += __builtin_popcountll(hw[w] & sm[w]);
            }
            if (pop > 0) {
                double pop_d = (double)pop;
                double cap = sub_caps[r];
                base_val += sub_betas[r] * (pop_d < cap ? pop_d : cap);
            }
        }
    }

    /* 3. Synergy: maxitive descending early-exit OR legacy capped sum */
    if (num_conj <= 0 || virt_masks == NULL || gamma == NULL) {
        return base_val;
    }

    double syn_val = 0.0;
    if (maxitive_mode != 0) {
        for (int32_t c = 0; c < num_conj; ++c) {
            const uint64_t *vm = virt_masks + ((size_t)c * (size_t)num_words);
            int fired = 1;
            for (int32_t w = 0; w < num_words; ++w) {
                if ((vm[w] & hw[w]) != vm[w]) {
                    fired = 0;
                    break;
                }
            }
            if (fired) {
                syn_val = gamma[c];
                if (has_syn_cap && syn_val > syn_cap) {
                    syn_val = syn_cap;
                }
                break;
            }
        }
    } else {
        for (int32_t c = 0; c < num_conj; ++c) {
            const uint64_t *vm = virt_masks + ((size_t)c * (size_t)num_words);
            int fired = 1;
            for (int32_t w = 0; w < num_words; ++w) {
                if ((vm[w] & hw[w]) != vm[w]) {
                    fired = 0;
                    break;
                }
            }
            if (fired) {
                syn_val += gamma[c];
                if (has_syn_cap && syn_val >= syn_cap) {
                    syn_val = syn_cap;
                    break;
                }
            }
        }
        if (has_syn_cap && syn_val > syn_cap) {
            syn_val = syn_cap;
        }
    }
    return base_val + syn_val;
}

double prism_price_bitset_sbms(
    const uint64_t *masks,
    int32_t num_words,
    const int32_t *q_ids,
    int32_t n_q,
    const double *padded_weights,
    const uint64_t *sub_masks,
    const double *sub_caps,
    const double *sub_betas,
    int32_t num_sub,
    const uint64_t *virt_masks,
    const double *gamma,
    int32_t num_conj,
    double syn_cap,
    int32_t has_syn_cap,
    int32_t maxitive_mode
) {
    if (n_q <= 0 || num_words <= 0 || masks == NULL || q_ids == NULL) return 0.0;

    if (n_q == 1) {
        const uint64_t *hw = masks + ((size_t)q_ids[0] * (size_t)num_words);
        return prism_price_from_hit_words_sbms(
            hw, num_words, padded_weights,
            sub_masks, sub_caps, sub_betas, num_sub,
            virt_masks, gamma, num_conj,
            syn_cap, has_syn_cap, maxitive_mode
        );
    }

    if (num_words <= 64) {
        uint64_t stack_hw[64];
        if (n_q == 2) {
            const uint64_t *r0 = masks + ((size_t)q_ids[0] * (size_t)num_words);
            const uint64_t *r1 = masks + ((size_t)q_ids[1] * (size_t)num_words);
            for (int32_t w = 0; w < num_words; ++w) {
                stack_hw[w] = r0[w] | r1[w];
            }
        } else {
            for (int32_t w = 0; w < num_words; ++w) {
                uint64_t acc = 0ULL;
                for (int32_t i = 0; i < n_q; ++i) {
                    acc |= masks[(size_t)q_ids[i] * (size_t)num_words + (size_t)w];
                }
                stack_hw[w] = acc;
            }
        }
        return prism_price_from_hit_words_sbms(
            stack_hw, num_words, padded_weights,
            sub_masks, sub_caps, sub_betas, num_sub,
            virt_masks, gamma, num_conj,
            syn_cap, has_syn_cap, maxitive_mode
        );
    }

    /* Arbitrary num_words > 64: thread-safe heap buffer with allocation-free fallback */
    uint64_t *heap_hw = (uint64_t *)malloc((size_t)num_words * sizeof(uint64_t));
    if (heap_hw != NULL) {
        if (n_q == 2) {
            const uint64_t *r0 = masks + ((size_t)q_ids[0] * (size_t)num_words);
            const uint64_t *r1 = masks + ((size_t)q_ids[1] * (size_t)num_words);
            for (int32_t w = 0; w < num_words; ++w) {
                heap_hw[w] = r0[w] | r1[w];
            }
        } else {
            for (int32_t w = 0; w < num_words; ++w) {
                uint64_t acc = 0ULL;
                for (int32_t i = 0; i < n_q; ++i) {
                    acc |= masks[(size_t)q_ids[i] * (size_t)num_words + (size_t)w];
                }
                heap_hw[w] = acc;
            }
        }
        double res = prism_price_from_hit_words_sbms(
            heap_hw, num_words, padded_weights,
            sub_masks, sub_caps, sub_betas, num_sub,
            virt_masks, gamma, num_conj,
            syn_cap, has_syn_cap, maxitive_mode
        );
        free(heap_hw);
        return res;
    }

    /* Allocation-free fallback for num_words > 64 if malloc fails */
    double base_val = 0.0;
    if (padded_weights != NULL) {
        for (int32_t w = 0; w < num_words; ++w) {
            uint64_t word = 0ULL;
            for (int32_t i = 0; i < n_q; ++i) {
                word |= masks[(size_t)q_ids[i] * (size_t)num_words + (size_t)w];
            }
            int32_t base_off = w << 6;
            while (word != 0ULL) {
                int bit = __builtin_ctzll(word);
                base_val += padded_weights[base_off + bit];
                word &= (word - 1ULL);
            }
        }
    }
    if (num_sub > 0 && sub_masks != NULL && sub_caps != NULL && sub_betas != NULL) {
        for (int32_t r = 0; r < num_sub; ++r) {
            const uint64_t *sm = sub_masks + ((size_t)r * (size_t)num_words);
            int64_t pop = 0;
            for (int32_t w = 0; w < num_words; ++w) {
                uint64_t mask_w = sm[w];
                if (mask_w == 0ULL) continue;
                uint64_t acc = 0ULL;
                for (int32_t i = 0; i < n_q; ++i) {
                    acc |= masks[(size_t)q_ids[i] * (size_t)num_words + (size_t)w];
                }
                pop += __builtin_popcountll(acc & mask_w);
            }
            if (pop > 0) {
                double pop_d = (double)pop;
                double cap = sub_caps[r];
                base_val += sub_betas[r] * (pop_d < cap ? pop_d : cap);
            }
        }
    }
    if (num_conj <= 0 || virt_masks == NULL || gamma == NULL) {
        return base_val;
    }
    double syn_val = 0.0;
    if (maxitive_mode != 0) {
        for (int32_t c = 0; c < num_conj; ++c) {
            const uint64_t *vm = virt_masks + ((size_t)c * (size_t)num_words);
            int fired = 1;
            for (int32_t w = 0; w < num_words; ++w) {
                uint64_t need = vm[w];
                if (need == 0ULL) continue;
                uint64_t acc = 0ULL;
                for (int32_t i = 0; i < n_q; ++i) {
                    acc |= masks[(size_t)q_ids[i] * (size_t)num_words + (size_t)w];
                }
                if ((acc & need) != need) {
                    fired = 0;
                    break;
                }
            }
            if (fired) {
                syn_val = gamma[c];
                if (has_syn_cap && syn_val > syn_cap) {
                    syn_val = syn_cap;
                }
                break;
            }
        }
    } else {
        for (int32_t c = 0; c < num_conj; ++c) {
            const uint64_t *vm = virt_masks + ((size_t)c * (size_t)num_words);
            int fired = 1;
            for (int32_t w = 0; w < num_words; ++w) {
                uint64_t need = vm[w];
                if (need == 0ULL) continue;
                uint64_t acc = 0ULL;
                for (int32_t i = 0; i < n_q; ++i) {
                    acc |= masks[(size_t)q_ids[i] * (size_t)num_words + (size_t)w];
                }
                if ((acc & need) != need) {
                    fired = 0;
                    break;
                }
            }
            if (fired) {
                syn_val += gamma[c];
                if (has_syn_cap && syn_val >= syn_cap) {
                    syn_val = syn_cap;
                    break;
                }
            }
        }
        if (has_syn_cap && syn_val > syn_cap) {
            syn_val = syn_cap;
        }
    }
    return base_val + syn_val;
}
