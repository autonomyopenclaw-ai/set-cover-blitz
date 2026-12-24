"""Exact Minimum Set Cover solver for Set Cover Blitz."""

import gc
import os
import sys

BIT = tuple(1 << i for i in range(65))
MSB_32 = int("80" * 32, 16)
MSB_64 = int("80" * 64, 16)

_ONES_32 = int("01" * 32, 16)
_ONES_64 = int("01" * 64, 16)
ADD_GE_32 = tuple((0x80 - t) * _ONES_32 if 1 <= t <= 41 else 0 for t in range(43))
ADD_GE_64 = tuple((0x80 - t) * _ONES_64 if 1 <= t <= 41 else 0 for t in range(43))
EXPAND_BYTE = tuple(
    sum(1 << (8 * i) for i in range(8) if (b >> i) & 1) for b in range(256)
)


def kernelize(rem_u: int, subs: list[int]) -> tuple[int, list[int], int]:
    """Fixpoint reduction: subset dominance, unit elements, element dominance."""
    forced = 0
    arr_len = rem_u.bit_length()
    contain = [0] * arr_len
    while rem_u:
        # Deduplicate and mask to active universe
        uniq = {s & rem_u for s in subs}
        uniq.discard(0)
        if rem_u in uniq:
            return 0, [], forced + 1
        ordered = sorted(uniq, reverse=True)
        ordered.sort(key=int.bit_count, reverse=True)

        # Single-pass bitwise subset dominance
        kept: list[int] = []
        x = rem_u
        while x:
            b = x & -x
            contain[b.bit_length() - 1] = 0
            x ^= b

        for s in ordered:
            y = s
            b0 = y & -y
            dom = contain[b0.bit_length() - 1]
            y ^= b0
            while dom and y:
                b = y & -y
                dom &= contain[b.bit_length() - 1]
                y ^= b
            if not dom:
                s_bit = 1 << len(kept)
                kept.append(s)
                y = s
                while y:
                    b = y & -y
                    contain[b.bit_length() - 1] |= s_bit
                    y ^= b

        # Forced singletons (elements covered by exactly one remaining subset)
        forced_mask = 0
        x = rem_u
        while x:
            b = x & -x
            c = contain[b.bit_length() - 1]
            if (c & (c - 1)) == 0:
                forced_mask |= c
            x ^= b

        if forced_mask:
            forced += forced_mask.bit_count()
            fm = forced_mask
            while fm:
                jb = fm & -fm
                rem_u &= ~kept[jb.bit_length() - 1]
                fm ^= jb
            if not rem_u:
                return 0, [], forced
            subs = kept
            continue

        # Bitwise element dominance (if contain[b1] subset of contain[b2], drop b2)
        seen_c: set[int] = set()
        distinct_cb: list[tuple[int, int, int]] = []
        drop_u = 0
        x = rem_u
        while x:
            b = x & -x
            c = contain[b.bit_length() - 1]
            if c in seen_c:
                drop_u |= b
            else:
                seen_c.add(c)
                distinct_cb.append((c.bit_count(), c, b))
            x ^= b

        distinct_cb.sort()
        kept_c: list[int] = []
        for _, c, b in distinct_cb:
            dominated = False
            for c1 in kept_c:
                if (c1 & c) == c1:
                    dominated = True
                    break
            if dominated:
                drop_u |= b
            else:
                kept_c.append(c)

        if drop_u:
            rem_u &= ~drop_u
            if not rem_u:
                return 0, [], forced
            subs = kept
            continue

        return rem_u, kept, forced

    return 0, [], forced


def solve_component(comp_u: int, comp_subs: list[int]) -> int:
    """Solve a single connected component of the universe."""
    rem_u, subs, forced = kernelize(comp_u, comp_subs)
    if not rem_u:
        return forced

    # Extract active bits and compute ascending (degree, conflict_size) order in O(total_pins)
    max_b = rem_u.bit_length()
    deg_arr = [0] * max_b
    nbr_arr = [0] * max_b
    for s in subs:
        y = s
        while y:
            b = y & -y
            bi = b.bit_length() - 1
            deg_arr[bi] += 1
            nbr_arr[bi] |= s
            y ^= b

    elem_info: list[tuple[int, int, int]] = []
    x = rem_u
    while x:
        b = x & -x
        bi = b.bit_length() - 1
        elem_info.append((deg_arr[bi], nbr_arr[bi].bit_count(), bi))
        x ^= b
    elem_info.sort()
    n = len(elem_info)

    # Reindex elements to 0 .. n-1 using flat bit-index table
    old_to_new = [0] * max_b
    for new_i, (_, _, bi) in enumerate(elem_info):
        old_to_new[bi] = 1 << new_i

    full = (1 << n) - 1
    rsubs: list[int] = []
    for s in subs:
        ns = 0
        y = s
        while y:
            b = y & -y
            ns |= old_to_new[b.bit_length() - 1]
            y ^= b
        rsubs.append(ns)
    rsubs.sort(reverse=True)
    rsubs.sort(key=int.bit_count, reverse=True)
    m = len(rsubs)
    sizes = [s.bit_count() for s in rsubs]

    # Per-element subset masks for fast 2-cover and branching
    elem_mask = [0] * n
    conflict = [0] * n
    for j, s in enumerate(rsubs):
        s_bit = 1 << j
        y = s
        while y:
            b = y & -y
            ei = b.bit_length() - 1
            elem_mask[ei] |= s_bit
            conflict[ei] |= s
            y ^= b

    # Exact 2-cover fast path using minimum-degree element 0
    max_sz = sizes[0]
    if m >= 2 and max_sz + sizes[1] >= n:
        em0 = elem_mask[0]
        while em0:
            jb = em0 & -em0
            s1 = rsubs[jb.bit_length() - 1]
            need = full ^ s1
            if need.bit_count() <= max_sz:
                nb0 = need & -need
                cand = elem_mask[nb0.bit_length() - 1]
                need ^= nb0
                while cand and need:
                    nb = need & -need
                    cand &= elem_mask[nb.bit_length() - 1]
                    need ^= nb
                if cand:
                    return forced + 2
            em0 ^= jb

    # Greedy upper bound (with sorted-size early exit) + backward redundancy pruning
    uncov = full
    chosen: list[int] = []
    while uncov:
        best_s = 0
        best_g = 0
        for j, s in enumerate(rsubs):
            if sizes[j] <= best_g:
                break
            g = (s & uncov).bit_count()
            if g > best_g:
                best_g = g
                best_s = s
        chosen.append(best_s)
        uncov &= ~best_s

    for i in range(len(chosen) - 1, -1, -1):
        other_or = 0
        for j, s in enumerate(chosen):
            if j != i:
                other_or |= s
        if other_or == full:
            chosen.pop(i)
    ub = len(chosen)
    if ub <= 3:
        return forced + ub

    # Lower bounds: 3 (since 1-cover and 2-cover ruled out), cardinality, independent set
    acc = 0
    lb_card = 3
    for i, sz in enumerate(sizes, 1):
        acc += sz
        if acc >= n:
            lb_card = max(3, i)
            break

    rem = full
    lb_ind = 0
    while rem:
        b = rem & -rem
        lb_ind += 1
        rem &= ~conflict[b.bit_length() - 1]

    lb = max(lb_card, lb_ind)
    if lb >= ub:
        return forced + ub

    # Lazily build per-element subset lists only when lb < ub
    elem_subs: list[tuple[int, ...]] = []
    elem_deg: list[int] = []
    for ei in range(n):
        em = elem_mask[ei]
        lst: list[int] = []
        while em:
            jb = em & -em
            lst.append(rsubs[jb.bit_length() - 1])
            em ^= jb
        elem_subs.append(tuple(lst))
        elem_deg.append(len(lst))

    # Rare-element beam search UB tightening when ub - lb >= 2
    if ub - lb >= 2:
        beam = [full]
        beam_width = 48
        for depth in range(1, ub):
            nxt_set: set[int] = set()
            found_cover = False
            for st in beam:
                ei = (st & -st).bit_length() - 1
                for s in elem_subs[ei]:
                    ns = st & ~s
                    if not ns:
                        ub = depth
                        found_cover = True
                        break
                    nxt_set.add(ns)
                if found_cover:
                    break
            if found_cover or depth + 1 >= ub:
                break
            if len(nxt_set) > beam_width:
                nxt_list = sorted(nxt_set)
                nxt_list.sort(key=int.bit_count)
                beam = nxt_list[:beam_width]
            else:
                beam = sorted(nxt_set)
        if lb >= ub:
            return forced + ub

    # Lazily build 64-lane 8-bit SWAR structures (with 32-bit fast path)
    if m <= 32:
        add_ge = ADD_GE_32
        msb_mask = ((1 << (8 * m)) - 1) & MSB_32
        elem_lanes = [
            EXPAND_BYTE[em & 0xFF]
            | (EXPAND_BYTE[(em >> 8) & 0xFF] << 64)
            | (EXPAND_BYTE[(em >> 16) & 0xFF] << 128)
            | (EXPAND_BYTE[(em >> 24) & 0xFF] << 192)
            for em in elem_mask
        ]
    else:
        add_ge = ADD_GE_64
        msb_mask = ((1 << (8 * m)) - 1) & MSB_64
        elem_lanes = [
            EXPAND_BYTE[em & 0xFF]
            | (EXPAND_BYTE[(em >> 8) & 0xFF] << 64)
            | (EXPAND_BYTE[(em >> 16) & 0xFF] << 128)
            | (EXPAND_BYTE[(em >> 24) & 0xFF] << 192)
            | (EXPAND_BYTE[(em >> 32) & 0xFF] << 256)
            | (EXPAND_BYTE[(em >> 40) & 0xFF] << 320)
            | (EXPAND_BYTE[(em >> 48) & 0xFF] << 384)
            | (EXPAND_BYTE[(em >> 56) & 0xFF] << 448)
            for em in elem_mask
        ]

    root_vec = 0
    for j, sz in enumerate(sizes):
        root_vec |= sz << (8 * j)

    # 8-element byte-chunk SWAR lookup tables for O(1) loop-free state -> vec evaluation
    def _build_chunk(base: int) -> tuple[int, ...]:
        cnt = min(8, max(0, n - base))
        tbl = [0] * (1 << cnt)
        for i in range(cnt):
            lv = elem_lanes[base + i]
            step = 1 << i
            for mask in range(step, step << 1):
                tbl[mask] = tbl[mask - step] + lv
        return tuple(tbl)

    vt0 = _build_chunk(0)
    vt1 = _build_chunk(8)
    vt2 = _build_chunk(16)
    vt3 = _build_chunk(24)
    if n <= 32:
        def vec_of(st: int) -> int:
            return (
                vt0[st & 0xFF]
                + vt1[(st >> 8) & 0xFF]
                + vt2[(st >> 16) & 0xFF]
                + vt3[st >> 24]
            )
    else:
        vt4 = _build_chunk(32)
        def vec_of(st: int) -> int:
            return (
                vt0[st & 0xFF]
                + vt1[(st >> 8) & 0xFF]
                + vt2[(st >> 16) & 0xFF]
                + vt3[(st >> 24) & 0xFF]
                + vt4[st >> 32]
            )

    bit = BIT

    dead: dict[int, int] = {}
    dead_get = dead.get

    def dfs(state: int, k: int, vec: int) -> bool:
        orig_state = state
        orig_k = k

        while True:
            u_cnt = state.bit_count()
            if u_cnt <= k:
                return True
            if dead_get(state, 0) >= k:
                if state != orig_state:
                    dead[orig_state] = orig_k
                return False
            if k == 1:
                if (vec + add_ge[u_cnt]) & msb_mask:
                    return True
                dead[state] = 1
                if state != orig_state:
                    dead[orig_state] = orig_k
                return False

            # Recursion-free O(min(|H_t|, deg(eb))) exact k == 2 terminal check
            if k == 2:
                t2 = (u_cnt + 1) >> 1
                hi_t2 = (vec + add_ge[t2]) & msb_mask
                if not hi_t2:
                    dead[state] = 2
                    if state != orig_state:
                        dead[orig_state] = orig_k
                    return False
                c_t2 = hi_t2.bit_count()
                e0 = (state & -state).bit_length() - 1
                if c_t2 <= elem_deg[e0]:
                    hm2 = hi_t2
                    while hm2:
                        lb2 = hm2 & -hm2
                        hm2 ^= lb2
                        need = state & ~rsubs[(lb2.bit_length() >> 3) - 1]
                        if not need:
                            return True
                        nb0 = need & -need
                        c2 = elem_mask[nb0.bit_length() - 1]
                        need ^= nb0
                        while c2 and need:
                            nb = need & -need
                            c2 &= elem_mask[nb.bit_length() - 1]
                            need ^= nb
                        if c2:
                            return True
                else:
                    for s1 in elem_subs[e0]:
                        need = state & ~s1
                        if not need:
                            return True
                        nb0 = need & -need
                        c2 = elem_mask[nb0.bit_length() - 1]
                        need ^= nb0
                        while c2 and need:
                            nb = need & -need
                            c2 &= elem_mask[nb.bit_length() - 1]
                            need ^= nb
                        if c2:
                            return True
                dead[state] = 2
                if state != orig_state:
                    dead[orig_state] = orig_k
                return False

            # O(1) SWAR gain threshold (k >= 3)
            t = (u_cnt + k - 1) // k
            hi_t = (vec + add_ge[t]) & msb_mask
            if not hi_t:
                dead[state] = k
                if state != orig_state:
                    dead[orig_state] = orig_k
                return False

            # Fast dynamic independent-element lower bound before heavier checks
            r = state
            ind = 0
            while r:
                b = r & -r
                ind += 1
                if ind > k:
                    dead[state] = k
                    if state != orig_state:
                        dead[orig_state] = orig_k
                    return False
                r &= ~conflict[b.bit_length() - 1]

            c_t = hi_t.bit_count()
            c_tm1 = ((vec + add_ge[t - 1]) & msb_mask).bit_count()
            n_tm1 = c_tm1 - c_t
            j_max = k if c_t >= k else c_t

            hi_tp1 = (vec + add_ge[t + 1]) & msb_mask if t < max_sz else 0
            if not hi_tp1:
                j1 = u_cnt - k * (t - 1)
                j2 = (u_cnt - k * (t - 2) - n_tm1 + 1) >> 1
                j_min = j1 if j1 >= j2 else j2
                if j_min > j_max:
                    dead[state] = k
                    if state != orig_state:
                        dead[orig_state] = orig_k
                    return False
            else:
                extra: list[int] = [hi_tp1.bit_count()]
                v = t + 2
                while v <= max_sz:
                    hi_v = (vec + add_ge[v]) & msb_mask
                    if not hi_v:
                        break
                    extra.append(hi_v.bit_count())
                    v += 1

                rem_out = k - j_max
                sf = rem_out - n_tm1 if rem_out > n_tm1 else 0
                max_cov = k * (t - 1) - sf + j_max
                for cv in extra:
                    max_cov += j_max if cv >= j_max else cv
                if max_cov < u_cnt:
                    dead[state] = k
                    if state != orig_state:
                        dead[orig_state] = orig_k
                    return False

                j_min = j_max
                for j in range(1, j_max):
                    ro = k - j
                    sf_j = ro - n_tm1 if ro > n_tm1 else 0
                    cov_j = k * (t - 1) - sf_j + j
                    for cv in extra:
                        cov_j += j if cv >= j else cv
                    if cov_j >= u_cnt:
                        j_min = j
                        break

            # High-gain union residual bound + single-loop h_mask extraction
            u_h = 0
            h_mask = 0
            hm = hi_t
            while hm:
                lb_h = hm & -hm
                hm ^= lb_h
                idx = (lb_h.bit_length() >> 3) - 1
                u_h |= rsubs[idx]
                h_mask |= bit[idx]

            w_mask = state & ~u_h
            w_cnt = w_mask.bit_count()
            if w_cnt > (k - j_min) * (t - 1):
                dead[state] = k
                if state != orig_state:
                    dead[orig_state] = orig_k
                return False

            # Mandatory simultaneous forcing when all subsets in H_t must be taken
            if c_t == j_min:
                if not w_mask:
                    return True
                vec = vec_of(w_mask)
                state = w_mask
                k -= c_t
                continue

            # Dynamic degree probing + unit propagation
            best_d = 65
            best_cm = 0
            best_ei = 0
            pair_s1 = 0
            pair_s2 = 0

            if k == j_min:
                forced_h = 0
                xs = state
                while xs:
                    eb_s = xs & -xs
                    xs ^= eb_s
                    cm = elem_mask[eb_s.bit_length() - 1] & h_mask
                    if (cm & (cm - 1)) == 0:
                        forced_h |= cm
                    elif not forced_h:
                        d = cm.bit_count()
                        if d < best_d:
                            best_d = d
                            best_cm = cm
                if forced_h:
                    f_cnt = forced_h.bit_count()
                    if f_cnt > k:
                        dead[state] = k
                        if state != orig_state:
                            dead[orig_state] = orig_k
                        return False
                    f_union = 0
                    fh = forced_h
                    while fh:
                        jb = fh & -fh
                        fh ^= jb
                        f_union |= rsubs[jb.bit_length() - 1]
                    nxt_st = state & ~f_union
                    if not nxt_st:
                        return True
                    if f_cnt == k:
                        dead[state] = k
                        if state != orig_state:
                            dead[orig_state] = orig_k
                        return False
                    vec = vec_of(nxt_st)
                    state = nxt_st
                    k -= f_cnt
                    continue
                if best_d == 2:
                    b1 = best_cm & -best_cm
                    b2 = best_cm ^ b1
                    pair_s1 = rsubs[b1.bit_length() - 1]
                    pair_s2 = rsubs[b2.bit_length() - 1]
            else:
                # 4-element minimum dynamic degree probing + gain-2 unit propagation
                probe = state
                unit_sub = 0
                isolated_eb = 0
                for _ in range(4):
                    if not probe:
                        break
                    eb_p = probe & -probe
                    probe ^= eb_p
                    ei_p = eb_p.bit_length() - 1
                    d = 0
                    s_a = 0
                    s_b = 0
                    for s_cand in elem_subs[ei_p]:
                        inter = s_cand & state
                        if inter & (inter - 1):
                            d += 1
                            if d == 1:
                                s_a = s_cand
                            elif d == 2:
                                s_b = s_cand
                    if d == 0:
                        isolated_eb = eb_p
                        best_ei = ei_p
                        break
                    if d == 1:
                        unit_sub = s_a
                        break
                    if d < best_d:
                        best_d = d
                        best_ei = ei_p
                        if d == 2:
                            pair_s1 = s_a
                            pair_s2 = s_b

                if isolated_eb:
                    vec -= elem_lanes[best_ei]
                    state ^= isolated_eb
                    k -= 1
                    continue

                if unit_sub:
                    nxt_st = state & ~unit_sub
                    if not nxt_st:
                        return True
                    vec = vec_of(nxt_st)
                    state = nxt_st
                    k -= 1
                    continue

            break

        # Primal-vs-dual minimum branching (p_width vs best_d)
        p_width = c_t - j_min + 1

        # Tuple-free deg_e == 2 branching fast path
        if best_d == 2 and p_width >= 2:
            n1 = state & ~pair_s1
            if not n1:
                return True
            n2 = state & ~pair_s2
            if not n2:
                return True
            if n1 == n2:
                if dfs(n1, k - 1, vec_of(n1)):
                    return True
            else:
                if n2.bit_count() < n1.bit_count():
                    n1, n2 = n2, n1
                if dfs(n1, k - 1, vec_of(n1)):
                    return True
                if (n1 & n2) != n1:
                    if dfs(n2, k - 1, vec_of(n2)):
                        return True
            dead[state] = k
            if state != orig_state:
                dead[orig_state] = orig_k
            return False

        if p_width < best_d:
            # Primal branching on top p_width high-gain subsets of H_t
            h_cands: list[int] = []
            hm = hi_t
            while hm:
                lb_h = hm & -hm
                hm ^= lb_h
                nxt = state & ~rsubs[(lb_h.bit_length() >> 3) - 1]
                if not nxt:
                    return True
                h_cands.append(nxt)
            h_cands.sort(key=int.bit_count)
            for nxt in h_cands[:p_width]:
                if dfs(nxt, k - 1, vec_of(nxt)):
                    return True
        elif k == j_min:
            d_cands: list[int] = []
            seen_nxt: set[int] = set()
            cm = best_cm
            while cm:
                jb = cm & -cm
                cm ^= jb
                nxt = state & ~rsubs[jb.bit_length() - 1]
                if not nxt:
                    return True
                if nxt not in seen_nxt:
                    seen_nxt.add(nxt)
                    d_cands.append(nxt)
            d_cands.sort(key=int.bit_count)
            for nxt in d_cands:
                if dfs(nxt, k - 1, vec_of(nxt)):
                    return True
        else:
            # Dual branching on minimum dynamic degree element (gain >= 2 subsets only)
            d_cands = []
            seen_nxt = set()
            for s_cand in elem_subs[best_ei]:
                inter = s_cand & state
                if inter & (inter - 1):
                    nxt = state ^ inter
                    if not nxt:
                        return True
                    if nxt not in seen_nxt:
                        seen_nxt.add(nxt)
                        d_cands.append(nxt)
            d_cands.sort(key=int.bit_count)
            for nxt in d_cands:
                if dfs(nxt, k - 1, vec_of(nxt)):
                    return True

        dead[state] = k
        if state != orig_state:
            dead[orig_state] = orig_k
        return False

    for limit in range(lb, ub):
        if dfs(full, limit, root_vec):
            return forced + limit
    return forced + ub


def solve_instance(u: int, raw_subs: list[int]) -> int:
    """Solve one Set Cover instance of universe 0..u-1."""
    full = (1 << u) - 1
    union_all = 0
    has_full = False
    uniq: set[int] = set()
    for s in raw_subs:
        if s == full:
            has_full = True
        if s:
            union_all |= s
            uniq.add(s)
    if union_all != full:
        return -1
    if has_full:
        return 1

    subs = list(uniq)
    # Connected-component splitting
    rem_u = full
    seed = rem_u & -rem_u
    comp = seed
    while True:
        nxt = comp
        for s in subs:
            if s & comp:
                nxt |= s
        if nxt == comp:
            break
        comp = nxt

    if comp == full:
        return solve_component(full, subs)

    total = 0
    while True:
        c_subs = [s for s in subs if s & comp]
        total += solve_component(comp, c_subs)
        rem_u ^= comp
        if not rem_u:
            break
        subs = [s for s in subs if not (s & comp)]
        comp = rem_u & -rem_u
        while True:
            nxt = comp
            for s in subs:
                if s & comp:
                    nxt |= s
            if nxt == comp:
                break
            comp = nxt
    return total


def solve_bytes(data: bytes) -> bytes:
    """Parse batch bytes and return newline-terminated answer bytes."""
    gc_was = gc.isenabled()
    if gc_was:
        gc.disable()
    try:
        tokens = list(map(int, data.split()))
        if not tokens:
            return b""
        bit = BIT
        it = iter(tokens)
        t_cases = next(it)
        out: list[str] = []
        for _ in range(t_cases):
            u = next(it)
            m = next(it)
            subs: list[int] = []
            for _ in range(m):
                k = next(it)
                mask = 0
                for _ in range(k):
                    mask |= bit[next(it)]
                subs.append(mask)
            out.append(str(solve_instance(u, subs)))
        return ("\n".join(out) + "\n").encode("utf-8")
    finally:
        if gc_was:
            gc.enable()


def main() -> None:
    gc.disable()
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR")
    if in_dir is None and os.path.isdir("/input"):
        in_dir = "/input"

    if in_dir and os.path.isdir(in_dir):
        entries = sorted(os.listdir(in_dir))
        in_files = [f for f in entries if f.endswith(".in")] or entries
        if in_files:
            fname = in_files[0]
            with open(os.path.join(in_dir, fname), "rb") as rf:
                raw = rf.read()
            ans = solve_bytes(raw)
            out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
            os.makedirs(out_dir, exist_ok=True)
            stem = fname[:-3] if fname.endswith(".in") else fname
            with open(os.path.join(out_dir, f"{stem}.out"), "wb") as wf:
                wf.write(ans)
            return

    raw = sys.stdin.buffer.read()
    if raw:
        sys.stdout.buffer.write(solve_bytes(raw))


if __name__ == "__main__":
    main()
