#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAX_N 80
#define MAX_E 240
#define MIN_ATOMS_C 6
#define MAX_DIST 8
#define MAX_FRAGS 8192
#define HT_SIZE 16384
#define HT_MASK (HT_SIZE - 1)
#define MAX_MOTIF_K 16

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline int min_v0(int elem) {
    switch (elem) {
        case 0: return 4;
        case 1: return 3;
        case 2: return 2;
        case 3: return 1;
        case 4: return 3;
        case 5: return 2;
        case 6: return 1;
        case 7: return 1;
        case 8: return 1;
        default: return -1;
    }
}

static inline int smallest_fit_v(int elem, int bsum) {
    if (bsum < 0) return -1;
    switch (elem) {
        case 0: return bsum <= 4 ? 4 : -1;
        case 1: return bsum <= 3 ? 3 : -1;
        case 2: return bsum <= 2 ? 2 : -1;
        case 3:
        case 6:
        case 7: return bsum <= 1 ? 1 : -1;
        case 4: return bsum <= 3 ? 3 : (bsum <= 5 ? 5 : -1);
        case 5: return bsum <= 2 ? 2 : (bsum <= 4 ? 4 : (bsum <= 6 ? 6 : -1));
        case 8: return bsum <= 1 ? 1 : (bsum <= 3 ? 3 : (bsum <= 5 ? 5 : -1));
        default: return -1;
    }
}

static inline int ihd_ok(int delta_ihd, int target_dihd, int allow_overshoot) {
    if (delta_ihd == 0) return 1;
    if (delta_ihd > 0) {
        return (target_dihd >= 1 - allow_overshoot) && (delta_ihd <= target_dihd + allow_overshoot);
    }
    return (target_dihd <= allow_overshoot - 1) && (delta_ihd >= target_dihd - allow_overshoot);
}

typedef struct {
    uint64_t lo;
    uint64_t hi;
} bs128;

static inline bs128 bs_zero(void) {
    bs128 r = {0ULL, 0ULL};
    return r;
}

static inline bs128 bs_bit(int i) {
    bs128 r;
    if (i < 64) {
        r.lo = 1ULL << i;
        r.hi = 0ULL;
    } else {
        r.lo = 0ULL;
        r.hi = 1ULL << (i - 64);
    }
    return r;
}

static inline int bs_get(bs128 a, int i) {
    if (i < 64) return (int)((a.lo >> i) & 1ULL);
    return (int)((a.hi >> (i - 64)) & 1ULL);
}

static inline bs128 bs_or(bs128 a, bs128 b) {
    bs128 r = {a.lo | b.lo, a.hi | b.hi};
    return r;
}

static inline bs128 bs_and(bs128 a, bs128 b) {
    bs128 r = {a.lo & b.lo, a.hi & b.hi};
    return r;
}

static inline bs128 bs_xor(bs128 a, bs128 b) {
    bs128 r = {a.lo ^ b.lo, a.hi ^ b.hi};
    return r;
}

static inline bs128 bs_andnot(bs128 a, bs128 b) {
    bs128 r = {a.lo & ~b.lo, a.hi & ~b.hi};
    return r;
}

static inline int bs_any(bs128 a) {
    return (a.lo | a.hi) != 0ULL;
}

static inline int bs_popcnt(bs128 a) {
    return __builtin_popcountll(a.lo) + __builtin_popcountll(a.hi);
}

static inline int bs_ctz(bs128 a) {
    if (a.lo) return __builtin_ctzll(a.lo);
    return 64 + __builtin_ctzll(a.hi);
}

static inline void sort_u64(uint64_t *arr, int len) {
    for (int i = 1; i < len; ++i) {
        uint64_t key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            --j;
        }
        arr[j + 1] = key;
    }
}

static inline int count_distinct_u64(const uint64_t *arr, int n) {
    if (n <= 0) return 0;
    uint64_t tmp[MAX_N];
    memcpy(tmp, arr, (size_t)n * sizeof(uint64_t));
    sort_u64(tmp, n);
    int cnt = 1;
    for (int i = 1; i < n; ++i) {
        if (tmp[i] != tmp[i - 1]) ++cnt;
    }
    return cnt;
}

int compute_hydrogens_c(
    int n,
    const uint8_t *atoms,
    const uint8_t *bonds,
    int8_t *hydrogens,
    int8_t *bsum_out
) {
    int total_h = 0;
    for (int i = 0; i < n; ++i) {
        int s = 0;
        const uint8_t *row = bonds + i * n;
        for (int j = 0; j < n; ++j) s += row[j];
        int v = smallest_fit_v(atoms[i], s);
        if (v < 0) return -1;
        hydrogens[i] = (int8_t)(v - s);
        if (bsum_out) bsum_out[i] = (int8_t)s;
        total_h += (v - s);
    }
    return total_h;
}

uint64_t wl_kekule_invariant_c(
    int n,
    const uint8_t *atoms,
    const uint8_t *bonds,
    const int8_t *hydrogens,
    uint64_t *wl2_sorted_out,
    uint64_t *wl3_colors_out
) {
    if (n <= 0 || n > MAX_N) return 0ULL;
    uint64_t cur[MAX_N];
    uint64_t nxt[MAX_N];
    uint64_t nbrs[MAX_N];
    for (int i = 0; i < n; ++i) {
        cur[i] = splitmix64(((uint64_t)atoms[i] << 8) | (uint64_t)(uint8_t)hydrogens[i]);
    }
    int prev_cnt = count_distinct_u64(cur, n);
    for (int iter = 1; iter <= 16; ++iter) {
        for (int i = 0; i < n; ++i) {
            int cnt = 0;
            const uint8_t *row = bonds + i * n;
            for (int j = 0; j < n; ++j) {
                uint8_t bo = row[j];
                if (bo > 0) {
                    uint64_t t = cur[j];
                    if (bo == 3) t ^= 0xD6E8FEB86659FD93ULL;
                    nbrs[cnt++] = splitmix64(t);
                }
            }
            sort_u64(nbrs, cnt);
            uint64_t h = splitmix64(cur[i] ^ ((uint64_t)iter * 0x517CC1B727220A95ULL));
            for (int k = 0; k < cnt; ++k) {
                h = splitmix64(h ^ (nbrs[k] + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2)));
            }
            nxt[i] = h;
        }
        memcpy(cur, nxt, (size_t)n * sizeof(uint64_t));
        if (iter == 2 && wl2_sorted_out) {
            memcpy(wl2_sorted_out, cur, (size_t)n * sizeof(uint64_t));
            sort_u64(wl2_sorted_out, n);
        }
        int cur_cnt = count_distinct_u64(cur, n);
        if (iter >= 3 && cur_cnt == prev_cnt) break;
        prev_cnt = cur_cnt;
    }
    if (wl3_colors_out) {
        memcpy(wl3_colors_out, cur, (size_t)n * sizeof(uint64_t));
    }
    uint64_t sorted[MAX_N];
    memcpy(sorted, cur, (size_t)n * sizeof(uint64_t));
    sort_u64(sorted, n);
    uint64_t gh = 0xA0761D6478BD642FULL ^ (uint64_t)n;
    for (int i = 0; i < n; ++i) {
        gh = splitmix64(gh ^ sorted[i]);
    }
    return gh;
}

uint64_t rooted_wl_hash_c(
    int k,
    const uint8_t *atoms,
    const uint8_t *bonds,
    const int8_t *hydrogens,
    int root
) {
    if (k <= 0 || k > MAX_MOTIF_K || root < 0 || root >= k) return 0ULL;
    uint64_t cur[MAX_MOTIF_K];
    uint64_t nxt[MAX_MOTIF_K];
    uint64_t nbrs[MAX_MOTIF_K];
    for (int i = 0; i < k; ++i) {
        uint64_t base = ((uint64_t)atoms[i] << 8) | (uint64_t)(uint8_t)hydrogens[i];
        if (i == root) base ^= 0xF00DCAFEBABE1234ULL;
        cur[i] = splitmix64(base);
    }
    for (int iter = 1; iter <= 4; ++iter) {
        for (int i = 0; i < k; ++i) {
            int cnt = 0;
            const uint8_t *row = bonds + i * k;
            for (int j = 0; j < k; ++j) {
                uint8_t bo = row[j];
                if (bo > 0) {
                    uint64_t t = cur[j];
                    if (bo == 3) t ^= 0xD6E8FEB86659FD93ULL;
                    nbrs[cnt++] = splitmix64(t);
                }
            }
            sort_u64(nbrs, cnt);
            uint64_t h = splitmix64(cur[i] ^ ((uint64_t)iter * 0x517CC1B727220A95ULL));
            for (int c = 0; c < cnt; ++c) {
                h = splitmix64(h ^ (nbrs[c] + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2)));
            }
            nxt[i] = h;
        }
        memcpy(cur, nxt, (size_t)k * sizeof(uint64_t));
    }
    uint64_t root_c = cur[root];
    uint64_t sorted[MAX_MOTIF_K];
    memcpy(sorted, cur, (size_t)k * sizeof(uint64_t));
    sort_u64(sorted, k);
    uint64_t gh = splitmix64(0xB16B00B5CAFEBABEULL ^ (uint64_t)k ^ root_c);
    for (int i = 0; i < k; ++i) {
        gh = splitmix64(gh ^ sorted[i]);
    }
    return gh;
}

double wl2_jaccard_c(int na, const uint64_t *a, int nb, const uint64_t *b) {
    int i = 0, j = 0, inter = 0;
    while (i < na && j < nb) {
        if (a[i] == b[j]) {
            ++inter;
            ++i;
            ++j;
        } else if (a[i] < b[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    int uni = na + nb - inter;
    return uni > 0 ? (double)inter / (double)uni : 0.0;
}

static void build_adj_bs(int n, const uint8_t *bonds, bs128 *adj) {
    for (int i = 0; i < n; ++i) adj[i] = bs_zero();
    for (int i = 0; i < n; ++i) {
        const uint8_t *row = bonds + i * n;
        for (int j = i + 1; j < n; ++j) {
            if (row[j] > 0) {
                adj[i] = bs_or(adj[i], bs_bit(j));
                adj[j] = bs_or(adj[j], bs_bit(i));
            }
        }
    }
}

static int compute_structure_c(
    int n,
    const uint8_t *bonds,
    int16_t *edge_u,
    int16_t *edge_v,
    uint8_t *edge_ord,
    uint8_t *bridge,
    uint64_t *xor1,
    uint64_t *xor2,
    bs128 *sides,
    uint8_t *dists_out
) {
    if (n <= 0 || n > MAX_N) return -3;
    int m = 0;
    int edge_idx[MAX_N][MAX_N];
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) edge_idx[i][j] = -1;
    }
    for (int i = 0; i < n; ++i) {
        const uint8_t *row = bonds + i * n;
        for (int j = i + 1; j < n; ++j) {
            if (row[j] > 0) {
                if (m >= MAX_E) return -4;
                edge_u[m] = (int16_t)i;
                edge_v[m] = (int16_t)j;
                edge_ord[m] = row[j];
                edge_idx[i][j] = m;
                edge_idx[j][i] = m;
                ++m;
            }
        }
    }
    bs128 adj[MAX_N];
    build_adj_bs(n, bonds, adj);

    int order[MAX_N];
    int parent[MAX_N];
    int via[MAX_N];
    uint8_t seen[MAX_N];
    memset(seen, 0, (size_t)n);
    for (int i = 0; i < n; ++i) {
        parent[i] = -1;
        via[i] = -1;
    }
    int head = 0, tail = 0;
    order[tail++] = 0;
    seen[0] = 1;
    while (head < tail) {
        int u = order[head++];
        bs128 nb = adj[u];
        while (bs_any(nb)) {
            int v = bs_ctz(nb);
            nb = bs_andnot(nb, bs_bit(v));
            if (!seen[v]) {
                seen[v] = 1;
                parent[v] = u;
                via[v] = edge_idx[u][v];
                order[tail++] = v;
            }
        }
    }
    if (tail != n) return -1;

    bs128 subtree[MAX_N];
    for (int i = 0; i < n; ++i) subtree[i] = bs_bit(i);
    for (int idx = n - 1; idx >= 1; --idx) {
        int a = order[idx];
        int p = parent[a];
        subtree[p] = bs_or(subtree[p], subtree[a]);
    }

    uint8_t is_tree[MAX_E];
    memset(is_tree, 0, (size_t)m);
    for (int e = 0; e < m; ++e) {
        xor1[e] = 0ULL;
        xor2[e] = 0ULL;
        sides[e] = bs_zero();
        bridge[e] = 0;
    }
    for (int idx = 1; idx < n; ++idx) {
        int a = order[idx];
        int e = via[a];
        is_tree[e] = 1;
        sides[e] = subtree[a];
    }

    uint64_t lseq = 1ULL;
    for (int e = 0; e < m; ++e) {
        if (!is_tree[e]) {
            uint64_t h1 = splitmix64(lseq * 0x9E3779B97F4A7C15ULL) | 1ULL;
            uint64_t h2 = splitmix64((lseq + 0x10000ULL) * 0xBF58476D1CE4E5B9ULL) | 1ULL;
            ++lseq;
            xor1[e] = h1;
            xor2[e] = h2;
            int u = edge_u[e];
            int v = edge_v[e];
            for (int te = 0; te < m; ++te) {
                if (is_tree[te]) {
                    int in_u = bs_get(sides[te], u);
                    int in_v = bs_get(sides[te], v);
                    if (in_u ^ in_v) {
                        xor1[te] ^= h1;
                        xor2[te] ^= h2;
                    }
                }
            }
        }
    }
    for (int e = 0; e < m; ++e) {
        if (is_tree[e] && xor1[e] == 0ULL && xor2[e] == 0ULL) {
            bridge[e] = 1;
        }
    }

    if (dists_out) {
        for (int s = 0; s < n; ++s) {
            uint8_t *drow = dists_out + s * n;
            for (int j = 0; j < n; ++j) drow[j] = (uint8_t)(MAX_DIST + 1);
            drow[s] = 0;
            bs128 visited = bs_bit(s);
            bs128 frontier = visited;
            for (int step = 1; step <= MAX_DIST; ++step) {
                bs128 nxt = bs_zero();
                bs128 f = frontier;
                while (bs_any(f)) {
                    int u = bs_ctz(f);
                    f = bs_andnot(f, bs_bit(u));
                    nxt = bs_or(nxt, adj[u]);
                }
                nxt = bs_andnot(nxt, visited);
                if (!bs_any(nxt)) break;
                visited = bs_or(visited, nxt);
                frontier = nxt;
                bs128 cur = nxt;
                while (bs_any(cur)) {
                    int v = bs_ctz(cur);
                    cur = bs_andnot(cur, bs_bit(v));
                    drow[v] = (uint8_t)step;
                }
            }
        }
    }
    return m;
}

static inline int has_path_le4(int n, const bs128 *adj, int src, int dst) {
    (void)n;
    bs128 vis = bs_bit(src);
    bs128 fr = vis;
    for (int step = 1; step <= 4; ++step) {
        bs128 nxt = bs_zero();
        while (bs_any(fr)) {
            int u = bs_ctz(fr);
            fr = bs_andnot(fr, bs_bit(u));
            nxt = bs_or(nxt, adj[u]);
        }
        if (step == 1) nxt = bs_andnot(nxt, bs_bit(dst));
        if (bs_get(nxt, dst)) return 1;
        nxt = bs_andnot(nxt, vis);
        if (!bs_any(nxt)) return 0;
        vis = bs_or(vis, nxt);
        fr = nxt;
    }
    return 0;
}

static inline int edge_eq(int a, int b, int u, int v) {
    return (a == u && b == v) || (a == v && b == u);
}

static inline int post_bond_order(
    int n,
    const uint8_t *bonds,
    int a,
    int b,
    int dec_u1,
    int dec_v1,
    int dec_u2,
    int dec_v2,
    int add_u,
    int add_v
) {
    int bo = bonds[a * n + b];
    if (dec_u1 >= 0 && edge_eq(a, b, dec_u1, dec_v1)) --bo;
    if (dec_u2 >= 0 && edge_eq(a, b, dec_u2, dec_v2)) --bo;
    if (add_u >= 0 && edge_eq(a, b, add_u, add_v)) ++bo;
    return bo;
}

static inline int check_geom_add(
    int n,
    const uint8_t *atoms,
    const uint8_t *bonds,
    const bs128 *adj,
    bs128 oxy_mask,
    int x,
    int y,
    int old_ord,
    int new_ord,
    int rem_u1,
    int rem_v1,
    int rem_u2,
    int rem_v2,
    int dec_u1,
    int dec_v1,
    int dec_u2,
    int dec_v2,
    int add_u,
    int add_v
) {
    bs128 ax = adj[x];
    bs128 ay = adj[y];
    if (rem_u1 >= 0) {
        if (x == rem_u1) ax = bs_andnot(ax, bs_bit(rem_v1));
        else if (x == rem_v1) ax = bs_andnot(ax, bs_bit(rem_u1));
        if (y == rem_u1) ay = bs_andnot(ay, bs_bit(rem_v1));
        else if (y == rem_v1) ay = bs_andnot(ay, bs_bit(rem_u1));
    }
    if (rem_u2 >= 0) {
        if (x == rem_u2) ax = bs_andnot(ax, bs_bit(rem_v2));
        else if (x == rem_v2) ax = bs_andnot(ax, bs_bit(rem_u2));
        if (y == rem_u2) ay = bs_andnot(ay, bs_bit(rem_v2));
        else if (y == rem_v2) ay = bs_andnot(ay, bs_bit(rem_u2));
    }
    if (add_u >= 0) {
        if (x == add_u) ax = bs_or(ax, bs_bit(add_v));
        else if (x == add_v) ax = bs_or(ax, bs_bit(add_u));
        if (y == add_u) ay = bs_or(ay, bs_bit(add_v));
        else if (y == add_v) ay = bs_or(ay, bs_bit(add_u));
    }
    bs128 common = bs_and(ax, ay);
    if (new_ord == 3) {
        if (bs_any(common)) return 0;
        bs128 adj_mod[MAX_N];
        memcpy(adj_mod, adj, (size_t)n * sizeof(bs128));
        if (rem_u1 >= 0) {
            adj_mod[rem_u1] = bs_andnot(adj_mod[rem_u1], bs_bit(rem_v1));
            adj_mod[rem_v1] = bs_andnot(adj_mod[rem_v1], bs_bit(rem_u1));
        }
        if (rem_u2 >= 0) {
            adj_mod[rem_u2] = bs_andnot(adj_mod[rem_u2], bs_bit(rem_v2));
            adj_mod[rem_v2] = bs_andnot(adj_mod[rem_v2], bs_bit(rem_u2));
        }
        if (add_u >= 0) {
            adj_mod[add_u] = bs_or(adj_mod[add_u], bs_bit(add_v));
            adj_mod[add_v] = bs_or(adj_mod[add_v], bs_bit(add_u));
        }
        adj_mod[x] = bs_andnot(adj_mod[x], bs_bit(y));
        adj_mod[y] = bs_andnot(adj_mod[y], bs_bit(x));
        if (has_path_le4(n, adj_mod, x, y)) return 0;
    }
    if (new_ord == 2 && bs_any(common)) {
        if (atoms[x] == 2 || atoms[y] == 2 || bs_any(bs_and(common, oxy_mask))) {
            return 0;
        }
    }
    if (old_ord == 0 && bs_any(common)) {
        if (bs_popcnt(common) >= 2) return 0;
        int z = bs_ctz(common);
        bs128 az = adj[z];
        if (rem_u1 >= 0) {
            if (z == rem_u1) az = bs_andnot(az, bs_bit(rem_v1));
            else if (z == rem_v1) az = bs_andnot(az, bs_bit(rem_u1));
        }
        if (rem_u2 >= 0) {
            if (z == rem_u2) az = bs_andnot(az, bs_bit(rem_v2));
            else if (z == rem_v2) az = bs_andnot(az, bs_bit(rem_u2));
        }
        if (add_u >= 0) {
            if (z == add_u) az = bs_or(az, bs_bit(add_v));
            else if (z == add_v) az = bs_or(az, bs_bit(add_u));
        }
        if (bs_any(bs_and(ax, az)) || bs_any(bs_and(ay, az))) return 0;
        if (atoms[x] == 2 || atoms[y] == 2 || atoms[z] == 2) {
            int bxz = post_bond_order(n, bonds, x, z, dec_u1, dec_v1, dec_u2, dec_v2, add_u, add_v);
            int byz = post_bond_order(n, bonds, y, z, dec_u1, dec_v1, dec_u2, dec_v2, add_u, add_v);
            if (bxz >= 2 || byz >= 2) return 0;
        }
    }
    return 1;
}

static inline int check_geom_add_contract(
    int n,
    const uint8_t *atoms,
    const uint8_t *bonds,
    const bs128 *adj,
    int a,
    int b,
    int u,
    int rem_c,
    int rem_d
) {
    bs128 aa = bs_andnot(adj[a], bs_bit(u));
    bs128 ab = bs_andnot(adj[b], bs_bit(u));
    bs128 common = bs_and(aa, ab);
    if (!bs_any(common)) return 1;
    if (bs_popcnt(common) >= 2) return 0;
    int z = bs_ctz(common);
    bs128 az = adj[z];
    if (rem_c >= 0) {
        if (z == rem_c) az = bs_andnot(az, bs_bit(rem_d));
        else if (z == rem_d) az = bs_andnot(az, bs_bit(rem_c));
    }
    if (bs_any(bs_and(aa, az)) || bs_any(bs_and(ab, az))) return 0;
    if (atoms[a] == 2 || atoms[b] == 2 || atoms[z] == 2) {
        if (bonds[a * n + z] >= 2 || bonds[b * n + z] >= 2) return 0;
    }
    return 1;
}

static inline int atom_ok_as_oxygen(
    int n,
    const uint8_t *bonds,
    const bs128 *adj,
    int u
) {
    bs128 nb = adj[u];
    while (bs_any(nb)) {
        int x = bs_ctz(nb);
        nb = bs_andnot(nb, bs_bit(x));
        bs128 tri = bs_and(nb, adj[x]);
        while (bs_any(tri)) {
            int y = bs_ctz(tri);
            tri = bs_andnot(tri, bs_bit(y));
            if (bonds[u * n + x] >= 2 || bonds[u * n + y] >= 2 || bonds[x * n + y] >= 2) {
                return 0;
            }
        }
    }
    return 1;
}

static inline int check_geom_inc_existing(
    int n,
    const uint8_t *atoms,
    const bs128 *adj,
    bs128 oxy_mask,
    int a,
    int b,
    int new_ord
) {
    bs128 common = bs_and(adj[a], adj[b]);
    if (new_ord == 2) {
        if (bs_any(common) && (atoms[a] == 2 || atoms[b] == 2 || bs_any(bs_and(common, oxy_mask)))) {
            return 0;
        }
        return 1;
    }
    if (new_ord == 3) {
        if (bs_any(common)) return 0;
        bs128 adj_mod[MAX_N];
        memcpy(adj_mod, adj, (size_t)n * sizeof(bs128));
        adj_mod[a] = bs_andnot(adj_mod[a], bs_bit(b));
        adj_mod[b] = bs_andnot(adj_mod[b], bs_bit(a));
        if (has_path_le4(n, adj_mod, a, b)) return 0;
        return 1;
    }
    return 1;
}

typedef struct {
    int n;
    const uint8_t *atoms;
    const uint8_t *bonds;
    const bs128 *adj;
    bs128 oxy_mask;
    const int *v_curr;
    const int *v_p1;
    int16_t *ws_out;
    int max_ws;
    int *n_ws;
    int path[9];
} conj_ctx;

static void conj_dfs(conj_ctx *ctx, int depth, bs128 used) {
    int cur = ctx->path[depth];
    int n = ctx->n;
    const uint8_t *row = ctx->bonds + cur * n;
    if ((depth & 1) == 0) {
        if (depth >= 4 && ctx->v_p1[cur] == ctx->v_curr[cur]) {
            int k = depth >> 1;
            int idx = (*ctx->n_ws)++;
            if (idx < ctx->max_ws) {
                int16_t *dst = ctx->ws_out + idx * 12;
                dst[0] = 1;
                dst[1] = (int16_t)k;
                for (int i = 0; i <= depth; ++i) dst[2 + i] = (int16_t)ctx->path[i];
                for (int i = depth + 1; i < 9; ++i) dst[2 + i] = -1;
                dst[11] = -1;
            }
        }
        if (depth == 8) return;
        bs128 nb = bs_andnot(ctx->adj[cur], used);
        while (bs_any(nb)) {
            int nxt = bs_ctz(nb);
            nb = bs_andnot(nb, bs_bit(nxt));
            if (row[nxt] >= 2) {
                ctx->path[depth + 1] = nxt;
                conj_dfs(ctx, depth + 1, bs_or(used, bs_bit(nxt)));
            }
        }
    } else {
        bs128 nb = bs_andnot(ctx->adj[cur], used);
        while (bs_any(nb)) {
            int nxt = bs_ctz(nb);
            nb = bs_andnot(nb, bs_bit(nxt));
            int bo = row[nxt];
            if (bo == 1 || bo == 2) {
                if (!check_geom_inc_existing(n, ctx->atoms, ctx->adj, ctx->oxy_mask, cur, nxt, bo + 1)) {
                    continue;
                }
                ctx->path[depth + 1] = nxt;
                conj_dfs(ctx, depth + 1, bs_or(used, bs_bit(nxt)));
            }
        }
    }
}

static inline int connected_after_2rem_2add(
    int b1,
    int b2,
    uint8_t br1,
    uint8_t br2,
    uint64_t x1a,
    uint64_t x2a,
    uint64_t x1b,
    uint64_t x2b,
    bs128 s1,
    bs128 s2,
    int p1,
    int q1,
    int p2,
    int q2
) {
    int r1_breaks = (b1 == 1);
    int r2_breaks = (b2 == 1);
    if (!r1_breaks && !r2_breaks) return 1;
    if (r1_breaks && !r2_breaks) {
        if (!br1) return 1;
        return (bs_get(s1, p1) ^ bs_get(s1, q1)) || (bs_get(s1, p2) ^ bs_get(s1, q2));
    }
    if (!r1_breaks && r2_breaks) {
        if (!br2) return 1;
        return (bs_get(s2, p1) ^ bs_get(s2, q1)) || (bs_get(s2, p2) ^ bs_get(s2, q2));
    }
    if (!br1 && !br2) {
        if (x1a != x1b || x2a != x2b) return 1;
        bs128 comp = bs_xor(s1, s2);
        return (bs_get(comp, p1) ^ bs_get(comp, q1)) || (bs_get(comp, p2) ^ bs_get(comp, q2));
    }
    if (br1 && !br2) {
        return (bs_get(s1, p1) ^ bs_get(s1, q1)) || (bs_get(s1, p2) ^ bs_get(s1, q2));
    }
    if (!br1 && br2) {
        return (bs_get(s2, p1) ^ bs_get(s2, q1)) || (bs_get(s2, p2) ^ bs_get(s2, q2));
    }
    int c1a = (bs_get(s1, p1) << 1) | bs_get(s2, p1);
    int c1b = (bs_get(s1, q1) << 1) | bs_get(s2, q1);
    int c2a = (bs_get(s1, p2) << 1) | bs_get(s2, p2);
    int c2b = (bs_get(s1, q2) << 1) | bs_get(s2, q2);
    if (c1a == c1b || c2a == c2b) return 0;
    int lo1 = c1a < c1b ? c1a : c1b;
    int hi1 = c1a < c1b ? c1b : c1a;
    int lo2 = c2a < c2b ? c2a : c2b;
    int hi2 = c2a < c2b ? c2b : c2a;
    return (lo1 != lo2) || (hi1 != hi2);
}

static inline int connected_after_2rem_1add(
    int b1,
    int b2,
    uint8_t br1,
    uint8_t br2,
    uint64_t x1a,
    uint64_t x2a,
    uint64_t x1b,
    uint64_t x2b,
    bs128 s1,
    bs128 s2,
    int p1,
    int q1
) {
    int r1_breaks = (b1 == 1);
    int r2_breaks = (b2 == 1);
    if (!r1_breaks && !r2_breaks) return 1;
    if (r1_breaks && !r2_breaks) {
        if (!br1) return 1;
        return bs_get(s1, p1) ^ bs_get(s1, q1);
    }
    if (!r1_breaks && r2_breaks) {
        if (!br2) return 1;
        return bs_get(s2, p1) ^ bs_get(s2, q1);
    }
    if (!br1 && !br2) {
        if (x1a != x1b || x2a != x2b) return 1;
        bs128 comp = bs_xor(s1, s2);
        return bs_get(comp, p1) ^ bs_get(comp, q1);
    }
    if (br1 && !br2) return bs_get(s1, p1) ^ bs_get(s1, q1);
    if (!br1 && br2) return bs_get(s2, p1) ^ bs_get(s2, q1);
    return 0;
}

int analyze_and_enumerate_c(
    int n,
    const uint8_t *atoms,
    const uint8_t *bonds,
    int8_t *hydrogens,
    int16_t *edge_u,
    int16_t *edge_v,
    uint8_t *edge_ord,
    uint8_t *bridge_out,
    uint64_t *sides_lo_out,
    uint64_t *sides_hi_out,
    uint8_t *dists_out,
    uint8_t *transfer_dec_valid,
    uint8_t *transfer_inc_mask,
    int16_t *switch_out,
    int max_switches,
    int16_t *hyper_out,
    int max_hyper,
    int16_t *unit_out,
    int max_units,
    int16_t *ws_out,
    int max_ws,
    int has_xform,
    const int16_t *target_df_heavy,
    int target_dihd,
    int n_motifs,
    const int16_t *motif_n,
    const int16_t *motif_ihd,
    const uint8_t *motif_root_elem,
    const int16_t *motif_f_heavy,
    const uint64_t *motif_hashes,
    int16_t *xf_out,
    int max_xf,
    int *counts_out
) {
    if (n <= 0 || n > MAX_N) return -3;
    int8_t bsum[MAX_N];
    int total_h = compute_hydrogens_c(n, atoms, bonds, hydrogens, bsum);
    if (total_h < 0) return -1;

    uint64_t xor1[MAX_E], xor2[MAX_E];
    bs128 sides[MAX_E];
    int m = compute_structure_c(
        n, bonds, edge_u, edge_v, edge_ord, bridge_out, xor1, xor2, sides, dists_out
    );
    if (m < 0) return -2;

    for (int e = 0; e < m; ++e) {
        sides_lo_out[e] = sides[e].lo;
        sides_hi_out[e] = sides[e].hi;
    }

    if (has_xform < 0) {
        counts_out[0] = m;
        counts_out[1] = 0;
        counts_out[2] = 0;
        counts_out[3] = 0;
        counts_out[4] = 0;
        counts_out[5] = 0;
        counts_out[6] = 0;
        return total_h;
    }

    bs128 adj[MAX_N];
    build_adj_bs(n, bonds, adj);
    bs128 oxy_mask = bs_zero();
    bs128 all_mask = bs_zero();
    int deg[MAX_N];
    int v_curr[MAX_N];
    int v_p1[MAX_N], v_m1[MAX_N], v_p2[MAX_N], v_m2[MAX_N];
    for (int i = 0; i < n; ++i) {
        all_mask = bs_or(all_mask, bs_bit(i));
        if (atoms[i] == 2) oxy_mask = bs_or(oxy_mask, bs_bit(i));
        deg[i] = bs_popcnt(adj[i]);
        v_curr[i] = smallest_fit_v(atoms[i], bsum[i]);
        v_p1[i] = smallest_fit_v(atoms[i], bsum[i] + 1);
        v_m1[i] = smallest_fit_v(atoms[i], bsum[i] - 1);
        v_p2[i] = smallest_fit_v(atoms[i], bsum[i] + 2);
        v_m2[i] = smallest_fit_v(atoms[i], bsum[i] - 2);
    }

    int edge_idx[MAX_N][MAX_N];
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) edge_idx[i][j] = -1;
    }
    for (int e = 0; e < m; ++e) {
        edge_idx[edge_u[e]][edge_v[e]] = e;
        edge_idx[edge_v[e]][edge_u[e]] = e;
    }

    int n_pairs = n * (n - 1) / 2;
    int pair_x[MAX_N * (MAX_N - 1) / 2];
    int pair_y[MAX_N * (MAX_N - 1) / 2];
    int pidx = 0;
    for (int x = 0; x < n; ++x) {
        for (int y = x + 1; y < n; ++y) {
            pair_x[pidx] = x;
            pair_y[pidx] = y;
            ++pidx;
        }
    }

    memset(transfer_dec_valid, 0, (size_t)m);
    memset(transfer_inc_mask, 0, (size_t)m * (size_t)n_pairs);
    int n_transfers = 0;

    for (int e = 0; e < m; ++e) {
        int u = edge_u[e];
        int v = edge_v[e];
        int bo = edge_ord[e];
        int need_straddle = (bo == 1 && bridge_out[e]);
        int rem_u = (bo == 1) ? u : -1;
        int rem_v = (bo == 1) ? v : -1;
        int u_m1_ok = (v_m1[u] == v_curr[u]);
        int v_m1_ok = (v_m1[v] == v_curr[v]);
        uint8_t *row_mask = transfer_inc_mask + (size_t)e * (size_t)n_pairs;
        int valid_e = 0;
        for (int p = 0; p < n_pairs; ++p) {
            int x = pair_x[p];
            int y = pair_y[p];
            if (x == u && y == v) continue;
            int old_xy = bonds[x * n + y];
            if (old_xy >= 3) continue;
            int share_u = (x == u || y == u);
            int share_v = (x == v || y == v);
            if (!share_u && !u_m1_ok) continue;
            if (!share_v && !v_m1_ok) continue;
            if (x != u && x != v && v_p1[x] != v_curr[x]) continue;
            if (y != u && y != v && v_p1[y] != v_curr[y]) continue;
            if (need_straddle && !(bs_get(sides[e], x) ^ bs_get(sides[e], y))) continue;
            if (!check_geom_add(
                    n, atoms, bonds, adj, oxy_mask, x, y, old_xy, old_xy + 1,
                    rem_u, rem_v, -1, -1, u, v, -1, -1, -1, -1
                )) {
                continue;
            }
            row_mask[p] = 1;
            ++valid_e;
        }
        if (valid_e > 0) {
            transfer_dec_valid[e] = 1;
            n_transfers += valid_e;
        }
    }

    int n_sw = 0;
    for (int e1 = 0; e1 < m; ++e1) {
        int u = edge_u[e1];
        int v = edge_v[e1];
        int b1 = edge_ord[e1];
        int ru1 = (b1 == 1) ? u : -1;
        int rv1 = (b1 == 1) ? v : -1;
        for (int e2 = e1 + 1; e2 < m; ++e2) {
            int x = edge_u[e2];
            int y = edge_v[e2];
            if (u == x || u == y || v == x || v == y) continue;
            int b2 = edge_ord[e2];
            int ru2 = (b2 == 1) ? x : -1;
            int rv2 = (b2 == 1) ? y : -1;
            for (int flip = 0; flip < 2; ++flip) {
                int a1u = u;
                int a1v = flip == 0 ? x : y;
                int a2u = v;
                int a2v = flip == 0 ? y : x;
                int o1 = bonds[a1u * n + a1v];
                int o2 = bonds[a2u * n + a2v];
                if (o1 >= 3 || o2 >= 3) continue;
                if (!connected_after_2rem_2add(
                        b1, b2, bridge_out[e1], bridge_out[e2],
                        xor1[e1], xor2[e1], xor1[e2], xor2[e2],
                        sides[e1], sides[e2],
                        a1u, a1v, a2u, a2v
                    )) {
                    continue;
                }
                if (!check_geom_add(
                        n, atoms, bonds, adj, oxy_mask, a1u, a1v, o1, o1 + 1,
                        ru1, rv1, ru2, rv2, u, v, x, y, a2u, a2v
                    )) {
                    continue;
                }
                if (!check_geom_add(
                        n, atoms, bonds, adj, oxy_mask, a2u, a2v, o2, o2 + 1,
                        ru1, rv1, ru2, rv2, u, v, x, y, a1u, a1v
                    )) {
                    continue;
                }
                if (n_sw < max_switches) {
                    int16_t *dst = switch_out + n_sw * 6;
                    dst[0] = (int16_t)e1;
                    dst[1] = (int16_t)e2;
                    dst[2] = (int16_t)(a1u < a1v ? a1u : a1v);
                    dst[3] = (int16_t)(a1u < a1v ? a1v : a1u);
                    dst[4] = (int16_t)(a2u < a2v ? a2u : a2v);
                    dst[5] = (int16_t)(a2u < a2v ? a2v : a2u);
                }
                ++n_sw;
            }
        }
    }

    int n_hyp = 0;
    for (int p = 0; p < n; ++p) {
        if (atoms[p] != 4 && atoms[p] != 5 && atoms[p] != 8) continue;
        if (v_p1[p] == v_curr[p] + 2) {
            for (int y = 0; y < n; ++y) {
                if (y == p) continue;
                if (v_p1[y] != v_curr[y]) continue;
                int old_py = bonds[p * n + y];
                if (old_py >= 3) continue;
                if (!check_geom_add(
                        n, atoms, bonds, adj, oxy_mask, p, y, old_py, old_py + 1,
                        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
                    )) {
                    continue;
                }
                if (n_hyp < max_hyper) {
                    int16_t *dst = hyper_out + n_hyp * 4;
                    dst[0] = 0;
                    dst[1] = (int16_t)p;
                    dst[2] = (int16_t)y;
                    dst[3] = -1;
                }
                ++n_hyp;
            }
        }
        if (v_p2[p] == v_curr[p] + 2) {
            for (int e = 0; e < m; ++e) {
                int x = edge_u[e];
                int y = edge_v[e];
                if (x == p || y == p) continue;
                int opx = bonds[p * n + x];
                int opy = bonds[p * n + y];
                if (opx >= 3 || opy >= 3) continue;
                int rx = (edge_ord[e] == 1) ? x : -1;
                int ry = (edge_ord[e] == 1) ? y : -1;
                if (!check_geom_add(
                        n, atoms, bonds, adj, oxy_mask, p, x, opx, opx + 1,
                        rx, ry, -1, -1, x, y, -1, -1, p, y
                    )) {
                    continue;
                }
                if (!check_geom_add(
                        n, atoms, bonds, adj, oxy_mask, p, y, opy, opy + 1,
                        rx, ry, -1, -1, x, y, -1, -1, p, x
                    )) {
                    continue;
                }
                if (n_hyp < max_hyper) {
                    int16_t *dst = hyper_out + n_hyp * 4;
                    dst[0] = 2;
                    dst[1] = (int16_t)p;
                    dst[2] = (int16_t)x;
                    dst[3] = (int16_t)y;
                }
                ++n_hyp;
            }
        }
        if (v_m2[p] == v_curr[p] - 2) {
            int p_nbrs[MAX_N];
            int np = 0;
            for (int j = 0; j < n; ++j) {
                if (bonds[p * n + j] > 0) p_nbrs[np++] = j;
            }
            for (int i = 0; i < np; ++i) {
                int x = p_nbrs[i];
                int e1 = edge_idx[p][x];
                int b1 = edge_ord[e1];
                int ru1 = (b1 == 1) ? p : -1;
                int rv1 = (b1 == 1) ? x : -1;
                for (int j = i + 1; j < np; ++j) {
                    int y = p_nbrs[j];
                    int e2 = edge_idx[p][y];
                    int b2 = edge_ord[e2];
                    int oxy = bonds[x * n + y];
                    if (oxy >= 3) continue;
                    if (!connected_after_2rem_1add(
                            b1, b2, bridge_out[e1], bridge_out[e2],
                            xor1[e1], xor2[e1], xor1[e2], xor2[e2],
                            sides[e1], sides[e2], x, y
                        )) {
                        continue;
                    }
                    int ru2 = (b2 == 1) ? p : -1;
                    int rv2 = (b2 == 1) ? y : -1;
                    if (!check_geom_add(
                            n, atoms, bonds, adj, oxy_mask, x, y, oxy, oxy + 1,
                            ru1, rv1, ru2, rv2, p, x, p, y, -1, -1
                        )) {
                        continue;
                    }
                    if (n_hyp < max_hyper) {
                        int16_t *dst = hyper_out + n_hyp * 4;
                        dst[0] = 3;
                        dst[1] = (int16_t)p;
                        dst[2] = (int16_t)(x < y ? x : y);
                        dst[3] = (int16_t)(x < y ? y : x);
                    }
                    ++n_hyp;
                }
            }
        }
    }
    for (int e = 0; e < m; ++e) {
        if (edge_ord[e] == 1 && bridge_out[e]) continue;
        int u = edge_u[e];
        int v = edge_v[e];
        int u_down = (v_m1[u] == v_curr[u] - 2);
        int v_down = (v_m1[v] == v_curr[v] - 2);
        int u_same = (v_m1[u] == v_curr[u]);
        int v_same = (v_m1[v] == v_curr[v]);
        if ((u_down && v_same) || (v_down && u_same)) {
            int p_at = u_down ? u : v;
            int y_at = u_down ? v : u;
            if (n_hyp < max_hyper) {
                int16_t *dst = hyper_out + n_hyp * 4;
                dst[0] = 1;
                dst[1] = (int16_t)p_at;
                dst[2] = (int16_t)y_at;
                dst[3] = (int16_t)e;
            }
            ++n_hyp;
        }
    }

    int n_unit = 0;
    for (int u = 0; u < n; ++u) {
        int au = atoms[u];
        if (au != 0 && au != 1 && au != 2 && au != 5) continue;
        if (v_curr[u] != min_v0(au)) continue;
        int term_o = -1;
        int n_term_o = 0;
        int skel[4];
        int n_skel = 0;
        bs128 nb = adj[u];
        while (bs_any(nb)) {
            int j = bs_ctz(nb);
            nb = bs_andnot(nb, bs_bit(j));
            if (au == 0 && atoms[j] == 2 && deg[j] == 1 && bonds[u * n + j] == 2) {
                term_o = j;
                ++n_term_o;
            } else {
                if (n_skel < 4) skel[n_skel] = j;
                ++n_skel;
            }
        }
        if (n_term_o > 1) continue;
        if (n_skel == 2) {
            int a = skel[0] < skel[1] ? skel[0] : skel[1];
            int b = skel[0] < skel[1] ? skel[1] : skel[0];
            if (bonds[a * n + u] != 1 || bonds[b * n + u] != 1 || bonds[a * n + b] != 0) {
                continue;
            }
            for (int e = 0; e < m; ++e) {
                if (edge_ord[e] != 1) continue;
                int c = edge_u[e];
                int d = edge_v[e];
                if (c == u || d == u || c == term_o || d == term_o) continue;
                if (c == a || c == b || d == a || d == b) continue;
                if (!check_geom_add_contract(n, atoms, bonds, adj, a, b, u, c, d)) continue;
                if (n_unit < max_units) {
                    int16_t *dst = unit_out + n_unit * 6;
                    dst[0] = 0;
                    dst[1] = (int16_t)u;
                    dst[2] = (int16_t)a;
                    dst[3] = (int16_t)b;
                    dst[4] = (int16_t)c;
                    dst[5] = (int16_t)d;
                }
                ++n_unit;
            }
            if (v_m1[u] == v_curr[u] && check_geom_add_contract(n, atoms, bonds, adj, a, b, u, -1, -1)) {
                for (int c = 0; c < n; ++c) {
                    if (c == u || c == term_o || c == a || c == b) continue;
                    if (v_p1[c] != v_curr[c]) continue;
                    if (n_unit < max_units) {
                        int16_t *dst = unit_out + n_unit * 6;
                        dst[0] = 2;
                        dst[1] = (int16_t)u;
                        dst[2] = (int16_t)a;
                        dst[3] = (int16_t)b;
                        dst[4] = (int16_t)c;
                        dst[5] = -1;
                    }
                    ++n_unit;
                }
            }
        } else if (n_skel == 1) {
            int anc = skel[0];
            if (bonds[anc * n + u] != 1) continue;
            if (v_m1[anc] != v_curr[anc] || v_p1[u] != v_curr[u]) continue;
            for (int e = 0; e < m; ++e) {
                if (edge_ord[e] != 1) continue;
                int c = edge_u[e];
                int d = edge_v[e];
                if (c == u || d == u || c == term_o || d == term_o) continue;
                if (c == anc || d == anc) continue;
                if (n_unit < max_units) {
                    int16_t *dst = unit_out + n_unit * 6;
                    dst[0] = 1;
                    dst[1] = (int16_t)u;
                    dst[2] = (int16_t)anc;
                    dst[3] = -1;
                    dst[4] = (int16_t)c;
                    dst[5] = (int16_t)d;
                }
                ++n_unit;
            }
        }
    }

    int n_ws = 0;
    uint8_t oxy_ok[MAX_N];
    for (int i = 0; i < n; ++i) {
        oxy_ok[i] = (uint8_t)atom_ok_as_oxygen(n, bonds, adj, i);
    }
    for (int u = 0; u < n; ++u) {
        for (int v = u + 1; v < n; ++v) {
            if (atoms[u] == atoms[v]) continue;
            if (bsum[u] == 1 && bsum[v] == 1) continue;
            if (bonds[u * n + v] == 1) {
                if ((deg[u] == 1 && bsum[u] == 1 && deg[v] == 2 && bsum[v] == 2) ||
                    (deg[v] == 1 && bsum[v] == 1 && deg[u] == 2 && bsum[u] == 2)) {
                    continue;
                }
            }
            if (deg[u] == 2 && bsum[u] == 2 && deg[v] == 2 && bsum[v] == 2 &&
                dists_out && dists_out[u * n + v] <= 2) {
                continue;
            }
            int vu_new = smallest_fit_v(atoms[v], bsum[u]);
            int vv_new = smallest_fit_v(atoms[u], bsum[v]);
            if (vu_new < 0 || vv_new < 0) continue;
            if (vu_new + vv_new != v_curr[u] + v_curr[v]) continue;
            if (atoms[v] == 2 && !oxy_ok[u]) continue;
            if (atoms[u] == 2 && !oxy_ok[v]) continue;
            if (n_ws < max_ws) {
                int16_t *dst = ws_out + n_ws * 12;
                dst[0] = 0;
                dst[1] = (int16_t)u;
                dst[2] = (int16_t)v;
                for (int k = 3; k < 12; ++k) dst[k] = -1;
            }
            ++n_ws;
        }
    }

    for (int x = 0; x < n; ++x) {
        if (deg[x] != 1) continue;
        int a = bs_ctz(adj[x]);
        if (bonds[a * n + x] != 2) continue;
        if (v_m2[a] != v_curr[a]) continue;
        for (int c = 0; c < n; ++c) {
            if (c == x || c == a) continue;
            if (v_p2[c] != v_curr[c]) continue;
            if (n_ws < max_ws) {
                int16_t *dst = ws_out + n_ws * 12;
                dst[0] = 2;
                dst[1] = (int16_t)x;
                dst[2] = (int16_t)a;
                dst[3] = (int16_t)c;
                for (int k = 4; k < 12; ++k) dst[k] = -1;
            }
            ++n_ws;
        }
    }

    conj_ctx cctx;
    cctx.n = n;
    cctx.atoms = atoms;
    cctx.bonds = bonds;
    cctx.adj = adj;
    cctx.oxy_mask = oxy_mask;
    cctx.v_curr = v_curr;
    cctx.v_p1 = v_p1;
    cctx.ws_out = ws_out;
    cctx.max_ws = max_ws;
    cctx.n_ws = &n_ws;
    for (int p0 = 0; p0 < n; ++p0) {
        if (v_m1[p0] != v_curr[p0]) continue;
        int has_dbl = 0;
        const uint8_t *row = bonds + p0 * n;
        bs128 nb = adj[p0];
        while (bs_any(nb)) {
            int j = bs_ctz(nb);
            nb = bs_andnot(nb, bs_bit(j));
            if (row[j] >= 2) {
                has_dbl = 1;
                break;
            }
        }
        if (!has_dbl) continue;
        cctx.path[0] = p0;
        conj_dfs(&cctx, 0, bs_bit(p0));
    }

    int n_xf = 0;
    if (has_xform > 0) {
        int gated = (has_xform == 1);
        if (n_motifs > 0 && motif_n && motif_ihd && motif_root_elem && motif_f_heavy && motif_hashes) {
            for (int e = 0; e < m; ++e) {
                if (!bridge_out[e] || edge_ord[e] != 1) continue;
                int eu = edge_u[e];
                int ev = edge_v[e];
                bs128 s_a = sides[e];
                bs128 s_b = bs_andnot(all_mask, s_a);
                bs128 side_arr[2] = {s_a, s_b};
                int eu_in_a = bs_get(s_a, eu);
                int root_arr[2] = {eu_in_a ? eu : ev, eu_in_a ? ev : eu};
                int anc_arr[2] = {eu_in_a ? ev : eu, eu_in_a ? eu : ev};
                for (int s_i = 0; s_i < 2; ++s_i) {
                    bs128 smask = side_arr[s_i];
                    int sz = bs_popcnt(smask);
                    if (sz < 2 || sz > MAX_MOTIF_K || n - sz < MIN_ATOMS_C) continue;
                    int root = root_arr[s_i];
                    int anc = anc_arr[s_i];
                    if (atoms[root] == 2 && atoms[anc] == 2) continue;
                    if (v_m1[anc] != v_curr[anc]) continue;
                    int idx_list[MAX_MOTIF_K];
                    uint8_t sub_a[MAX_MOTIF_K];
                    int8_t sub_h[MAX_MOTIF_K];
                    uint8_t sub_b[MAX_MOTIF_K * MAX_MOTIF_K];
                    int16_t sub_f[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
                    int sub_root = -1;
                    int pos = 0;
                    bs128 cur_m = smask;
                    while (bs_any(cur_m)) {
                        int vi = bs_ctz(cur_m);
                        cur_m = bs_andnot(cur_m, bs_bit(vi));
                        if (vi == root) sub_root = pos;
                        idx_list[pos] = vi;
                        sub_a[pos] = atoms[vi];
                        sub_h[pos] = hydrogens[vi];
                        ++sub_f[atoms[vi]];
                        ++pos;
                    }
                    if (sub_root < 0) continue;
                    for (int i = 0; i < sz; ++i) {
                        const uint8_t *brow = bonds + idx_list[i] * n;
                        for (int j = 0; j < sz; ++j) {
                            sub_b[i * sz + j] = brow[idx_list[j]];
                        }
                    }
                    uint64_t rhash = rooted_wl_hash_c(sz, sub_a, sub_b, sub_h, sub_root);
                    for (int mid = 0; mid < n_motifs; ++mid) {
                        if (sz != motif_n[mid]) continue;
                        if (atoms[root] != motif_root_elem[mid]) continue;
                        if (rhash != motif_hashes[mid]) continue;
                        const int16_t *mf = motif_f_heavy + mid * 9;
                        int f_eq = 1;
                        for (int el = 0; el < 9; ++el) {
                            if (sub_f[el] != mf[el]) {
                                f_eq = 0;
                                break;
                            }
                        }
                        if (!f_eq) continue;
                        if (gated) {
                            if (!ihd_ok(-motif_ihd[mid], target_dihd, 1)) break;
                            int g_ok = 1;
                            for (int el = 0; el < 9; ++el) {
                                if (target_df_heavy[el] > -mf[el]) {
                                    g_ok = 0;
                                    break;
                                }
                            }
                            if (!g_ok) break;
                        }
                        if (n_xf < max_xf) {
                            int16_t *dst = xf_out + n_xf * 5;
                            dst[0] = 8;
                            dst[1] = (int16_t)root;
                            dst[2] = (int16_t)anc;
                            dst[3] = (int16_t)mid;
                            dst[4] = (int16_t)e;
                        }
                        ++n_xf;
                        break;
                    }
                }
            }

            for (int mid = 0; mid < n_motifs; ++mid) {
                int mk = motif_n[mid];
                if (n + mk > MAX_N) continue;
                if (gated) {
                    int ok = ihd_ok(motif_ihd[mid], target_dihd, 1);
                    if (ok) {
                        const int16_t *mf = motif_f_heavy + mid * 9;
                        for (int el = 0; el < 9; ++el) {
                            if (target_df_heavy[el] < mf[el]) {
                                ok = 0;
                                break;
                            }
                        }
                    }
                    if (!ok) continue;
                }
                int root_is_o = (motif_root_elem[mid] == 2);
                for (int u = 0; u < n; ++u) {
                    if (root_is_o && atoms[u] == 2) continue;
                    if (v_p1[u] != v_curr[u]) continue;
                    if (n_xf < max_xf) {
                        int16_t *dst = xf_out + n_xf * 5;
                        dst[0] = 7;
                        dst[1] = (int16_t)u;
                        dst[2] = (int16_t)mid;
                        dst[3] = -1;
                        dst[4] = -1;
                    }
                    ++n_xf;
                }
            }
        }

        if (n + 1 <= MAX_N) {
            for (int el = 0; el < 9; ++el) {
                if (gated && target_df_heavy[el] < 1) continue;
                int v0e = min_v0(el);
                int max_bo = (el == 0 || el == 1) ? 3 : (v0e >= 2 ? 2 : 1);
                for (int bo = 1; bo <= max_bo; ++bo) {
                    if (smallest_fit_v(el, bo) != v0e) continue;
                    for (int u = 0; u < n; ++u) {
                        int vnu = smallest_fit_v(atoms[u], bsum[u] + bo);
                        if (vnu < 0) continue;
                        if (bo != 2 && vnu != v_curr[u]) continue;
                        int de_hyp = vnu - v_curr[u];
                        int d_ihd = bo - 1 - (de_hyp / 2);
                        if (gated && !ihd_ok(d_ihd, target_dihd, 0)) continue;
                        if (n_xf < max_xf) {
                            int16_t *dst = xf_out + n_xf * 5;
                            dst[0] = 0;
                            dst[1] = (int16_t)u;
                            dst[2] = (int16_t)el;
                            dst[3] = (int16_t)bo;
                            dst[4] = -1;
                        }
                        ++n_xf;
                    }
                }
                if (v0e >= 2 && (!gated || target_df_heavy[el] >= 1)) {
                    for (int e = 0; e < m; ++e) {
                        if (edge_ord[e] != 1) continue;
                        if (n_xf < max_xf) {
                            int16_t *dst = xf_out + n_xf * 5;
                            dst[0] = 1;
                            dst[1] = edge_u[e];
                            dst[2] = edge_v[e];
                            dst[3] = (int16_t)el;
                            dst[4] = (int16_t)e;
                        }
                        ++n_xf;
                    }
                }
            }
        }

        if (n - 1 >= MIN_ATOMS_C) {
            for (int v = 0; v < n; ++v) {
                if (deg[v] != 1) continue;
                int el = atoms[v];
                if (gated && target_df_heavy[el] > -1) continue;
                if (v_curr[v] != min_v0(el)) continue;
                int u = bs_ctz(adj[v]);
                int bo = bonds[u * n + v];
                if (bo == 3 && el != 0 && el != 1) continue;
                int vnu = smallest_fit_v(atoms[u], bsum[u] - bo);
                if (vnu < 0) continue;
                if (bo != 2 && vnu != v_curr[u]) continue;
                int de_hyp = vnu - v_curr[u];
                int d_ihd = (1 - bo) - (de_hyp / 2);
                if (gated && !ihd_ok(d_ihd, target_dihd, 0)) continue;
                if (n_xf < max_xf) {
                    int16_t *dst = xf_out + n_xf * 5;
                    dst[0] = 2;
                    dst[1] = (int16_t)v;
                    dst[2] = (int16_t)u;
                    dst[3] = (int16_t)el;
                    dst[4] = (int16_t)bo;
                }
                ++n_xf;
            }
            for (int w = 0; w < n; ++w) {
                if (deg[w] != 2) continue;
                int el = atoms[w];
                if (gated && target_df_heavy[el] > -1) continue;
                if (v_curr[w] != min_v0(el)) continue;
                bs128 nb = adj[w];
                int a = bs_ctz(nb);
                nb = bs_andnot(nb, bs_bit(a));
                int b = bs_ctz(nb);
                if (bonds[a * n + w] != 1 || bonds[b * n + w] != 1 || bonds[a * n + b] != 0) {
                    continue;
                }
                if (!check_geom_add_contract(n, atoms, bonds, adj, a, b, w, -1, -1)) {
                    continue;
                }
                if (n_xf < max_xf) {
                    int16_t *dst = xf_out + n_xf * 5;
                    dst[0] = 3;
                    dst[1] = (int16_t)w;
                    dst[2] = (int16_t)(a < b ? a : b);
                    dst[3] = (int16_t)(a < b ? b : a);
                    dst[4] = (int16_t)el;
                }
                ++n_xf;
            }
        }

        for (int u = 0; u < n; ++u) {
            int e_old = atoms[u];
            if (gated && target_df_heavy[e_old] > -1) continue;
            int eh_old = v_curr[u] - min_v0(e_old);
            for (int e_new = 0; e_new < 9; ++e_new) {
                if (e_new == e_old) continue;
                if (gated && target_df_heavy[e_new] < 1) continue;
                int v_new = smallest_fit_v(e_new, bsum[u]);
                if (v_new < 0) continue;
                if (e_new == 2 && !oxy_ok[u]) continue;
                int eh_new = v_new - min_v0(e_new);
                int d_ihd = -((eh_new - eh_old) / 2);
                if (gated && !ihd_ok(d_ihd, target_dihd, 0)) continue;
                if (n_xf < max_xf) {
                    int16_t *dst = xf_out + n_xf * 5;
                    dst[0] = 4;
                    dst[1] = (int16_t)u;
                    dst[2] = (int16_t)e_new;
                    dst[3] = (int16_t)e_old;
                    dst[4] = -1;
                }
                ++n_xf;
            }
        }

        if (!gated || target_dihd >= 1) {
            for (int p = 0; p < n_pairs; ++p) {
                int x = pair_x[p];
                int y = pair_y[p];
                int old_xy = bonds[x * n + y];
                if (old_xy >= 3) continue;
                if (v_p1[x] != v_curr[x] || v_p1[y] != v_curr[y]) continue;
                if (!check_geom_add(
                        n, atoms, bonds, adj, oxy_mask, x, y, old_xy, old_xy + 1,
                        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
                    )) {
                    continue;
                }
                if (n_xf < max_xf) {
                    int16_t *dst = xf_out + n_xf * 5;
                    dst[0] = 5;
                    dst[1] = (int16_t)x;
                    dst[2] = (int16_t)y;
                    dst[3] = -1;
                    dst[4] = -1;
                }
                ++n_xf;
            }
        }

        if (!gated || target_dihd <= -1) {
            for (int e = 0; e < m; ++e) {
                if (edge_ord[e] == 1 && bridge_out[e]) continue;
                int u = edge_u[e];
                int v = edge_v[e];
                if (v_m1[u] != v_curr[u] || v_m1[v] != v_curr[v]) continue;
                if (n_xf < max_xf) {
                    int16_t *dst = xf_out + n_xf * 5;
                    dst[0] = 6;
                    dst[1] = (int16_t)u;
                    dst[2] = (int16_t)v;
                    dst[3] = (int16_t)e;
                    dst[4] = -1;
                }
                ++n_xf;
            }
        }
    }

    counts_out[0] = m;
    counts_out[1] = n_transfers;
    counts_out[2] = n_sw;
    counts_out[3] = n_hyp;
    counts_out[4] = n_unit;
    counts_out[5] = n_ws;
    counts_out[6] = n_xf;
    return total_h;
}

typedef struct {
    double mass;
    int32_t frag;
    int8_t shift;
    int32_t orig;
} ion_item;

static int cmp_ion_item(const void *pa, const void *pb) {
    const ion_item *a = (const ion_item *)pa;
    const ion_item *b = (const ion_item *)pb;
    if (a->mass < b->mass) return -1;
    if (a->mass > b->mass) return 1;
    return (a->orig < b->orig) ? -1 : (a->orig > b->orig ? 1 : 0);
}

typedef struct {
    uint64_t label;
    int edge;
} ring_item;

static int cmp_ring_item(const void *pa, const void *pb) {
    const ring_item *a = (const ring_item *)pa;
    const ring_item *b = (const ring_item *)pb;
    if (a->label < b->label) return -1;
    if (a->label > b->label) return 1;
    return (a->edge < b->edge) ? -1 : (a->edge > b->edge ? 1 : 0);
}

static inline uint32_t ht_hash(bs128 k) {
    return (uint32_t)(splitmix64(k.lo ^ splitmix64(k.hi)) & HT_MASK);
}

static inline int ht_insert(
    uint64_t *ht_lo,
    uint64_t *ht_hi,
    uint8_t *ht_used,
    bs128 k
) {
    uint32_t h = ht_hash(k);
    while (ht_used[h]) {
        if (ht_lo[h] == k.lo && ht_hi[h] == k.hi) return 0;
        h = (h + 1) & HT_MASK;
    }
    ht_used[h] = 1;
    ht_lo[h] = k.lo;
    ht_hi[h] = k.hi;
    return 1;
}

int cleave_c(
    int n,
    const uint8_t *atoms,
    const int8_t *hydrogens,
    int m,
    const int16_t *edge_u,
    const int16_t *edge_v,
    const uint8_t *edge_ord,
    const double *heavy_masses,
    double hydrogen_mass,
    int max_frags,
    uint8_t *ring_out,
    uint8_t *members_out,
    double *masses_out,
    int8_t *kinds_out,
    int16_t *cuts_out,
    int16_t *bcost_out,
    double *ions_out,
    int32_t *ion_frags_out,
    int8_t *ion_shifts_out,
    int64_t *frag_ends_128_out,
    float *frag_scalars_128_out
) {
    if (n <= 0 || n > MAX_N || m < 0 || m > MAX_E) return -1;
    int adj_to[MAX_N][MAX_N];
    int adj_eid[MAX_N][MAX_N];
    int adj_deg[MAX_N];
    memset(adj_deg, 0, (size_t)n * sizeof(int));
    for (int e = 0; e < m; ++e) {
        int u = edge_u[e];
        int v = edge_v[e];
        int du = adj_deg[u]++;
        adj_to[u][du] = v;
        adj_eid[u][du] = e;
        int dv = adj_deg[v]++;
        adj_to[v][dv] = u;
        adj_eid[v][dv] = e;
    }

    int order[MAX_N];
    int parent[MAX_N];
    int via[MAX_N];
    uint8_t seen[MAX_N];
    memset(seen, 0, (size_t)n);
    for (int i = 0; i < n; ++i) {
        parent[i] = -1;
        via[i] = -1;
    }
    int head = 0, tail = 0;
    order[tail++] = 0;
    seen[0] = 1;
    while (head < tail) {
        int u = order[head++];
        int d = adj_deg[u];
        for (int k = 0; k < d; ++k) {
            int v = adj_to[u][k];
            if (!seen[v]) {
                seen[v] = 1;
                parent[v] = u;
                via[v] = adj_eid[u][k];
                order[tail++] = v;
            }
        }
    }

    bs128 subtree[MAX_N];
    for (int i = 0; i < n; ++i) subtree[i] = bs_bit(i);
    for (int idx = tail - 1; idx >= 1; --idx) {
        int a = order[idx];
        int p = parent[a];
        subtree[p] = bs_or(subtree[p], subtree[a]);
    }

    uint8_t is_tree[MAX_E];
    int child[MAX_E];
    bs128 sides[MAX_E];
    uint64_t labels[MAX_E];
    memset(is_tree, 0, (size_t)m);
    for (int e = 0; e < m; ++e) {
        child[e] = -1;
        sides[e] = bs_zero();
        labels[e] = 0ULL;
    }
    for (int idx = 1; idx < tail; ++idx) {
        int a = order[idx];
        int e = via[a];
        is_tree[e] = 1;
        child[e] = a;
        sides[e] = subtree[a];
    }

    uint64_t lseq = 1ULL;
    for (int e = 0; e < m; ++e) {
        if (!is_tree[e]) {
            uint64_t z = lseq * 0x9E3779B97F4A7C15ULL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            uint64_t lbl = (z ^ (z >> 31)) | 1ULL;
            ++lseq;
            labels[e] = lbl;
            int u = edge_u[e];
            int v = edge_v[e];
            for (int te = 0; te < m; ++te) {
                if (is_tree[te]) {
                    if (bs_get(sides[te], u) ^ bs_get(sides[te], v)) {
                        labels[te] ^= lbl;
                    }
                }
            }
        }
    }

    uint8_t bridge[MAX_E];
    int bridges[MAX_E];
    int n_bridges = 0;
    ring_item rings[MAX_E];
    int n_rings = 0;
    for (int e = 0; e < m; ++e) {
        bridge[e] = (uint8_t)(is_tree[e] && labels[e] == 0ULL);
        ring_out[e] = (uint8_t)(!bridge[e]);
        if (bridge[e]) {
            bridges[n_bridges++] = e;
        } else {
            rings[n_rings].label = labels[e];
            rings[n_rings].edge = e;
            ++n_rings;
        }
    }
    qsort(rings, (size_t)n_rings, sizeof(ring_item), cmp_ring_item);

    bs128 all_mask = bs_zero();
    for (int i = 0; i < n; ++i) all_mask = bs_or(all_mask, bs_bit(i));

    int r1_arr[MAX_FRAGS];
    int r2_arr[MAX_FRAGS];
    int n_rpairs = 0;
    int rs = 0;
    while (rs < n_rings) {
        int re = rs + 1;
        while (re < n_rings && rings[re].label == rings[rs].label) ++re;
        if (re - rs > 1) {
            for (int i = rs; i < re; ++i) {
                for (int j = i + 1; j < re; ++j) {
                    if (n_rpairs < MAX_FRAGS) {
                        r1_arr[n_rpairs] = rings[i].edge;
                        r2_arr[n_rpairs] = rings[j].edge;
                        ++n_rpairs;
                    }
                }
            }
        }
        rs = re;
    }

    uint64_t ht_lo[HT_SIZE];
    uint64_t ht_hi[HT_SIZE];
    uint8_t ht_used[HT_SIZE];
    memset(ht_used, 0, sizeof(ht_used));

    bs128 frag_bs[MAX_FRAGS];
    int8_t frag_kind[MAX_FRAGS];
    int16_t frag_c0[MAX_FRAGS];
    int16_t frag_c1[MAX_FRAGS];
    int nf = 0;

    #define TRY_ADD_FRAG(BS_VAL, KIND_VAL, C0_VAL, C1_VAL) do { \
        bs128 _m = (BS_VAL); \
        int _sz = bs_popcnt(_m); \
        if (_sz > 0 && _sz < n) { \
            if (ht_insert(ht_lo, ht_hi, ht_used, _m)) { \
                if (nf < MAX_FRAGS) { \
                    frag_bs[nf] = _m; \
                    frag_kind[nf] = (int8_t)(KIND_VAL); \
                    frag_c0[nf] = (int16_t)(C0_VAL); \
                    frag_c1[nf] = (int16_t)(C1_VAL); \
                    ++nf; \
                } \
            } \
        } \
    } while (0)

    for (int i = 0; i < n_bridges; ++i) {
        int b = bridges[i];
        TRY_ADD_FRAG(sides[b], 0, b, -1);
    }
    for (int i = 0; i < n_bridges; ++i) {
        int b = bridges[i];
        TRY_ADD_FRAG(bs_andnot(all_mask, sides[b]), 0, b, -1);
    }
    for (int i = 0; i < n_rpairs; ++i) {
        int e1 = r1_arr[i], e2 = r2_arr[i];
        TRY_ADD_FRAG(bs_xor(sides[e1], sides[e2]), 1, e1, e2);
    }
    for (int i = 0; i < n_rpairs; ++i) {
        int e1 = r1_arr[i], e2 = r2_arr[i];
        TRY_ADD_FRAG(bs_andnot(all_mask, bs_xor(sides[e1], sides[e2])), 1, e1, e2);
    }
    for (int i = 0; i < n_bridges; ++i) {
        int b1 = bridges[i];
        bs128 outer = sides[b1];
        for (int j = i + 1; j < n_bridges; ++j) {
            int b2 = bridges[j];
            bs128 inner = sides[b2];
            bs128 mid;
            if (bs_get(outer, child[b2])) {
                mid = bs_andnot(outer, inner);
            } else if (bs_get(inner, child[b1])) {
                mid = bs_andnot(inner, outer);
            } else {
                mid = bs_andnot(all_mask, bs_or(outer, inner));
            }
            TRY_ADD_FRAG(mid, 2, b1, b2);
        }
    }
    #undef TRY_ADD_FRAG

    if (nf > max_frags) return -2;

    int rank[MAX_E];
    int16_t per_bond_cost[MAX_E];
    for (int e = 0; e < m; ++e) {
        rank[e] = (int)edge_ord[e] * 2 + (bridge[e] ? 0 : 1);
        int both_c = (atoms[edge_u[e]] == 0 && atoms[edge_v[e]] == 0) ? 1 : 0;
        per_bond_cost[e] = (int16_t)(2 * (edge_ord[e] != 1 ? 1 : 0) + both_c);
    }

    double atom_masses[MAX_N];
    for (int i = 0; i < n; ++i) {
        atom_masses[i] = heavy_masses[atoms[i]] + (double)hydrogens[i] * hydrogen_mass;
    }

    ion_item *ions_buf = nf > 0 ? (ion_item *)malloc((size_t)nf * 5 * sizeof(ion_item)) : NULL;
    if (nf > 0 && !ions_buf) return -3;
    for (int f = 0; f < nf; ++f) {
        int c0 = frag_c0[f];
        int c1 = frag_c1[f];
        if (c1 >= 0 && rank[c1] > rank[c0]) {
            int tmp = c0;
            c0 = c1;
            c1 = tmp;
        }
        cuts_out[f * 2] = (int16_t)c0;
        cuts_out[f * 2 + 1] = (int16_t)c1;
        kinds_out[f] = frag_kind[f];
        bcost_out[f] = (int16_t)((c0 >= 0 ? per_bond_cost[c0] : 0) + (c1 >= 0 ? per_bond_cost[c1] : 0));

        bs128 mb = frag_bs[f];
        uint8_t *mrow = members_out + (size_t)f * (size_t)n;
        double mass = 0.0;
        int sz = 0;
        for (int i = 0; i < n; ++i) {
            int bit = bs_get(mb, i);
            mrow[i] = (uint8_t)bit;
            if (bit) {
                mass += atom_masses[i];
                ++sz;
            }
        }
        masses_out[f] = mass;

        for (int s = 0; s < 5; ++s) {
            int sh = s - 2;
            int idx = f * 5 + s;
            ions_buf[idx].mass = mass + (double)sh * hydrogen_mass;
            ions_buf[idx].frag = (int32_t)f;
            ions_buf[idx].shift = (int8_t)sh;
            ions_buf[idx].orig = idx;
        }

        if (f < 128) {
            int64_t *erow = frag_ends_128_out + f * 4;
            if (c0 >= 0) {
                int u0 = edge_u[c0], v0 = edge_v[c0];
                if (bs_get(mb, u0)) {
                    erow[0] = u0;
                    erow[1] = v0;
                } else {
                    erow[0] = v0;
                    erow[1] = u0;
                }
            } else {
                erow[0] = -1;
                erow[1] = -1;
            }
            if (c1 >= 0) {
                int u1 = edge_u[c1], v1 = edge_v[c1];
                if (bs_get(mb, u1)) {
                    erow[2] = u1;
                    erow[3] = v1;
                } else {
                    erow[2] = v1;
                    erow[3] = u1;
                }
            } else {
                erow[2] = -1;
                erow[3] = -1;
            }

            float *srow = frag_scalars_128_out + f * 9;
            memset(srow, 0, 9 * sizeof(float));
            srow[frag_kind[f]] = 1.0f;
            srow[3] = (float)sz / (float)n;
            srow[4] = c0 >= 0 ? (float)edge_ord[c0] / 3.0f : 0.0f;
            srow[5] = c1 >= 0 ? (float)edge_ord[c1] / 3.0f : 0.0f;
            srow[6] = c0 >= 0 ? (float)ring_out[c0] : 0.0f;
            srow[7] = c1 >= 0 ? (float)ring_out[c1] : 0.0f;
            srow[8] = (float)(mass / 500.0);
        }
    }

    int n_ions = nf * 5;
    if (n_ions > 0) {
        qsort(ions_buf, (size_t)n_ions, sizeof(ion_item), cmp_ion_item);
        for (int i = 0; i < n_ions; ++i) {
            ions_out[i] = ions_buf[i].mass;
            ion_frags_out[i] = ions_buf[i].frag;
            ion_shifts_out[i] = ions_buf[i].shift;
        }
    }
    free(ions_buf);
    return nf;
}

static inline float clip_f(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

void fp_aggregate_c(
    int n,
    int m,
    const int16_t *edge_u,
    const int16_t *edge_v,
    int n_env,
    const int32_t *env_center,
    const int32_t *env_rad,
    const float *env_pb,
    const float *env_lo,
    float *atom_fp_out,
    float *edge_fp_out
) {
    if (n <= 0 || n > MAX_N || m < 0 || m > MAX_E) return;
    bs128 r1_a[MAX_N];
    uint64_t r1_e[MAX_N][4];
    bs128 r2_a[MAX_N];
    uint64_t r2_e[MAX_N][4];
    for (int i = 0; i < n; ++i) {
        r1_a[i] = bs_bit(i);
        r1_e[i][0] = r1_e[i][1] = r1_e[i][2] = r1_e[i][3] = 0ULL;
    }
    for (int e = 0; e < m; ++e) {
        int u = edge_u[e];
        int v = edge_v[e];
        r1_a[u] = bs_or(r1_a[u], bs_bit(v));
        r1_a[v] = bs_or(r1_a[v], bs_bit(u));
        int w = e >> 6;
        uint64_t bit = 1ULL << (e & 63);
        r1_e[u][w] |= bit;
        r1_e[v][w] |= bit;
    }
    for (int i = 0; i < n; ++i) {
        bs128 a2 = r1_a[i];
        uint64_t e2_0 = r1_e[i][0], e2_1 = r1_e[i][1], e2_2 = r1_e[i][2], e2_3 = r1_e[i][3];
        bs128 nb = bs_andnot(r1_a[i], bs_bit(i));
        while (bs_any(nb)) {
            int j = bs_ctz(nb);
            nb = bs_andnot(nb, bs_bit(j));
            a2 = bs_or(a2, r1_a[j]);
            e2_0 |= r1_e[j][0];
            e2_1 |= r1_e[j][1];
            e2_2 |= r1_e[j][2];
            e2_3 |= r1_e[j][3];
        }
        r2_a[i] = a2;
        r2_e[i][0] = e2_0;
        r2_e[i][1] = e2_1;
        r2_e[i][2] = e2_2;
        r2_e[i][3] = e2_3;
    }

    float r0_lo[MAX_N], r0_cnt[MAX_N], r0_min[MAX_N];
    float r1_lo[MAX_N], r1_cnt[MAX_N];
    float r12_lo[MAX_N], r12_cnt[MAX_N], r12_min[MAX_N];
    float a_all_cnt[MAX_N], a_fp[MAX_N], a_ok[MAX_N];
    for (int i = 0; i < n; ++i) {
        r0_lo[i] = 0.0f; r0_cnt[i] = 0.0f; r0_min[i] = 1.0f;
        r1_lo[i] = 0.0f; r1_cnt[i] = 0.0f;
        r12_lo[i] = 0.0f; r12_cnt[i] = 0.0f; r12_min[i] = 1.0f;
        a_all_cnt[i] = 0.0f; a_fp[i] = 0.0f; a_ok[i] = 0.0f;
    }
    float e_lo[MAX_E], e_cnt[MAX_E], e_min[MAX_E], e_fp[MAX_E];
    for (int e = 0; e < m; ++e) {
        e_lo[e] = 0.0f; e_cnt[e] = 0.0f; e_min[e] = 1.0f; e_fp[e] = 0.0f;
    }

    for (int k = 0; k < n_env; ++k) {
        int c = env_center[k];
        if (c < 0 || c >= n) continue;
        int rad = env_rad[k];
        float pb = env_pb[k];
        float lo = env_lo[k];
        float is_fp = (pb < 0.2f) ? 1.0f : 0.0f;
        float is_ok = (pb > 0.7f) ? 1.0f : 0.0f;
        if (rad == 0) {
            r0_lo[c] += lo;
            r0_cnt[c] += 1.0f;
            if (pb < r0_min[c]) r0_min[c] = pb;
            a_all_cnt[c] += 1.0f;
            a_fp[c] += is_fp;
            a_ok[c] += is_ok;
            continue;
        }
        bs128 ta = (rad == 1) ? r1_a[c] : r2_a[c];
        const uint64_t *te = (rad == 1) ? r1_e[c] : r2_e[c];
        int is_r1 = (rad == 1);
        while (bs_any(ta)) {
            int a = bs_ctz(ta);
            ta = bs_andnot(ta, bs_bit(a));
            r12_lo[a] += lo;
            r12_cnt[a] += 1.0f;
            if (pb < r12_min[a]) r12_min[a] = pb;
            if (is_r1) {
                r1_lo[a] += lo;
                r1_cnt[a] += 1.0f;
            }
            a_all_cnt[a] += 1.0f;
            a_fp[a] += is_fp;
            a_ok[a] += is_ok;
        }
        for (int w = 0; w < 4; ++w) {
            uint64_t mask = te[w];
            int base = w << 6;
            while (mask) {
                int ei = base + __builtin_ctzll(mask);
                mask &= mask - 1;
                e_lo[ei] += lo;
                e_cnt[ei] += 1.0f;
                if (pb < e_min[ei]) e_min[ei] = pb;
                e_fp[ei] += is_fp;
            }
        }
    }

    for (int a = 0; a < n; ++a) {
        float *dst = atom_fp_out + a * 7;
        dst[0] = (r0_cnt[a] > 0.0f) ? clip_f((r0_lo[a] / r0_cnt[a]) / 5.0f, -2.0f, 2.0f) : 0.0f;
        dst[1] = (r0_cnt[a] > 0.0f) ? r0_min[a] : 0.5f;
        dst[2] = (r1_cnt[a] > 0.0f) ? clip_f((r1_lo[a] / r1_cnt[a]) / 5.0f, -2.0f, 2.0f) : 0.0f;
        dst[3] = (r12_cnt[a] > 0.0f) ? clip_f((r12_lo[a] / r12_cnt[a]) / 5.0f, -2.0f, 2.0f) : 0.0f;
        dst[4] = (r12_cnt[a] > 0.0f) ? r12_min[a] : 0.5f;
        dst[5] = (a_all_cnt[a] > 0.0f) ? (a_fp[a] / a_all_cnt[a]) : 0.0f;
        dst[6] = (a_all_cnt[a] > 0.0f) ? (a_ok[a] / a_all_cnt[a]) : 0.0f;
    }
    for (int e = 0; e < m; ++e) {
        float *dst = edge_fp_out + e * 3;
        dst[0] = (e_cnt[e] > 0.0f) ? clip_f((e_lo[e] / e_cnt[e]) / 5.0f, -2.0f, 2.0f) : 0.0f;
        dst[1] = (e_cnt[e] > 0.0f) ? e_min[e] : 0.5f;
        dst[2] = (e_cnt[e] > 0.0f) ? (e_fp[e] / e_cnt[e]) : 0.0f;
    }
}
