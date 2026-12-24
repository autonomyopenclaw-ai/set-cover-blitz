"""Test suite and CPU benchmark for Set Cover Blitz solver."""

from collections import deque
import os
import random
import subprocess
import sys
import tempfile
import time

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN_PY = os.path.join(REPO_DIR, "main.py")
KIT_EXAMPLES_DIR = os.path.abspath(
    os.path.join(
        REPO_DIR,
        "..",
        "u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499-kit",
        "examples",
    )
)

sys.path.insert(0, REPO_DIR)
import main as solver  # noqa: E402


def bfs_exact_oracle(u: int, subsets: list[list[int]]) -> int:
    """Independent exact BFS oracle over bitmask states for small U."""
    full = (1 << u) - 1
    masks = []
    union_all = 0
    for sub in subsets:
        m = 0
        for e in sub:
            m |= 1 << e
        if m == full:
            return 1
        if m:
            masks.append(m)
            union_all |= m
    if union_all != full:
        return -1
    masks = list(set(masks))
    dist = [-1] * (1 << u)
    dist[0] = 0
    q = deque([0])
    while q:
        cur = q.popleft()
        nxt_d = dist[cur] + 1
        for m in masks:
            nxt = cur | m
            if nxt == full:
                return nxt_d
            if dist[nxt] == -1:
                dist[nxt] = nxt_d
                q.append(nxt)
    return -1


def format_batch(instances: list[tuple[int, list[list[int]]]]) -> bytes:
    lines = [str(len(instances))]
    for u, subs in instances:
        lines.append(f"{u} {len(subs)}")
        for sub in subs:
            if sub:
                lines.append(f"{len(sub)} " + " ".join(map(str, sub)))
            else:
                lines.append("0")
    return ("\n".join(lines) + "\n").encode("ascii")


def build_oracle_cases() -> list[tuple[int, list[list[int]]]]:
    cases: list[tuple[int, list[list[int]]]] = []

    # Hand-crafted edge cases
    cases.append((1, [[]]))
    cases.append((1, [[], [0], []]))
    cases.append((1, [[0]]))
    cases.append((4, [[0, 1], [1, 2], [0]]))
    cases.append((5, [[0, 1, 2], [2, 3], [3, 4], [0, 2, 4]]))
    # Greedy trap: 14 elements in two halves + 8-element overlap
    cases.append(
        (
            14,
            [
                list(range(0, 7)),
                list(range(7, 14)),
                [0, 1, 2, 3, 7, 8, 9, 10],
                [4, 5, 11, 12],
                [6, 13],
            ],
        )
    )
    # Fano plane (U=7, M=7, min cover = 3)
    cases.append(
        (
            7,
            [
                [0, 1, 3],
                [1, 2, 4],
                [2, 3, 5],
                [3, 4, 6],
                [4, 5, 0],
                [5, 6, 1],
                [6, 0, 2],
            ],
        )
    )
    # Disconnected components (3 components requiring 2 + 2 + 1 = 5)
    cases.append(
        (
            9,
            [
                [0, 1],
                [1, 2],
                [0, 2],
                [3, 4],
                [4, 5],
                [6, 7, 8],
                [6, 7],
            ],
        )
    )
    # Chain of 13 elements
    cases.append((13, [[i, i + 1] for i in range(12)] + [[0, 1], [5, 6]]))
    # Star graph
    cases.append((10, [[0, i] for i in range(1, 10)]))
    # All empty subsets
    cases.append((8, [[] for _ in range(12)]))
    # Duplicate and dominated subsets + forced singletons
    cases.append((8, [[0], [0], [1, 2, 3], [1, 2], [3, 4, 5], [5, 6], [6, 7]]))

    rng = random.Random(20261224)
    for idx in range(168):
        u = rng.randint(1, 13)
        m = rng.randint(1, 28)
        mode = idx % 4
        subs: list[list[int]] = []
        if mode == 0:
            p = rng.uniform(0.12, 0.42)
            for _ in range(m):
                sub = [e for e in range(u) if rng.random() < p]
                rng.shuffle(sub)
                subs.append(sub)
        elif mode == 1:
            lo = rng.randint(1, max(1, min(4, u)))
            hi = rng.randint(lo, max(lo, min(6, u)))
            for _ in range(m):
                k = rng.randint(0, hi) if rng.random() < 0.08 else rng.randint(lo, hi)
                subs.append(rng.sample(range(u), min(k, u)))
        elif mode == 2:
            # Sparse neighborhoods / overlapping pairs-triples
            for _ in range(m):
                k = rng.randint(1, max(1, min(4, u)))
                subs.append(rng.sample(range(u), k))
        else:
            # Planted partition + distractors, occasionally broken element
            parts = max(2, min(u, rng.randint(2, 5)))
            elems = list(range(u))
            rng.shuffle(elems)
            for p_idx in range(parts):
                chunk = elems[p_idx::parts]
                if chunk:
                    subs.append(chunk)
            while len(subs) < m:
                k = rng.randint(1, max(1, min(5, u)))
                subs.append(rng.sample(range(u), k))
            if rng.random() < 0.2:
                drop_e = rng.randrange(u)
                subs = [[x for x in s if x != drop_e] for s in subs]
        cases.append((u, subs))

    return cases


def test_oracle_suite() -> None:
    cases = build_oracle_cases()
    assert len(cases) >= 175
    expected = [str(bfs_exact_oracle(u, subs)) for u, subs in cases]

    # Solve as multi-batch chunks (max 64 per batch per spec) and single batch
    for start in range(0, len(cases), 50):
        chunk = cases[start : start + 50]
        exp_chunk = expected[start : start + 50]
        raw = format_batch(chunk)
        got = solver.solve_bytes(raw).decode("utf-8").splitlines()
        assert got == exp_chunk, f"Oracle mismatch in chunk starting at {start}"

    print(f"[PASS] Exact BFS oracle verified across {len(cases)} instances.")


def test_kit_packs() -> None:
    pack_ids = ["ex1-brief", "ex2-edges", "p1-practice", "p2-large"]
    in_root = os.path.join(KIT_EXAMPLES_DIR, "input")
    ref_root = os.path.join(KIT_EXAMPLES_DIR, "reference")
    assert os.path.isdir(in_root), f"Missing kit examples dir: {in_root}"

    total_cpu_us = 0
    for pid in pack_ids:
        in_path = os.path.join(in_root, f"{pid}.in")
        ref_path = os.path.join(ref_root, f"{pid}.out")
        with open(in_path, "rb") as f:
            raw_in = f.read()
        with open(ref_path, "r", encoding="utf-8") as f:
            expected_lines = [ln.rstrip() for ln in f.read().splitlines() if ln.strip()]

        # Warm and deterministic in-process solve check + CPU timing
        t0 = time.process_time_ns()
        out1 = solver.solve_bytes(raw_in)
        t1 = time.process_time_ns()
        out2 = solver.solve_bytes(raw_in)
        assert out1 == out2, f"Non-deterministic output on {pid}"
        got_lines = [ln.rstrip() for ln in out1.decode("utf-8").splitlines() if ln.strip()]
        assert got_lines == expected_lines, f"Pack {pid} mismatch: got {got_lines[:5]} vs {expected_lines[:5]}"

        cpu_us = (t1 - t0) // 1000
        total_cpu_us += cpu_us
        print(f"[PASS] {pid:12s}: {len(expected_lines):2d} instances, in-proc CPU = {cpu_us:7d} us")

        # Subprocess test 1: MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR with empty stdin
        with tempfile.TemporaryDirectory() as tmpdir:
            sub_in = os.path.join(tmpdir, "in")
            sub_out = os.path.join(tmpdir, "out")
            os.makedirs(sub_in)
            os.makedirs(sub_out)
            with open(os.path.join(sub_in, f"{pid}.in"), "wb") as wf:
                wf.write(raw_in)
            env = os.environ.copy()
            env["MAKEFUN_INPUT_DIR"] = sub_in
            env["MAKEFUN_OUTPUT_DIR"] = sub_out
            res = subprocess.run(
                [sys.executable, "-P", "-s", MAIN_PY],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                check=True,
            )
            assert res.stdout == b"", "Expected empty stdout in file mode"
            out_file = os.path.join(sub_out, f"{pid}.out")
            assert os.path.isfile(out_file), f"Missing {out_file}"
            with open(out_file, "rb") as rf:
                file_bytes = rf.read()
            assert file_bytes == out1

        # Subprocess test 2: stdin / stdout fallback mode
        env_stdio = os.environ.copy()
        env_stdio.pop("MAKEFUN_INPUT_DIR", None)
        env_stdio.pop("MAKEFUN_OUTPUT_DIR", None)
        res_stdio = subprocess.run(
            [sys.executable, "-P", "-s", MAIN_PY],
            input=raw_in,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env_stdio,
            check=True,
        )
        assert res_stdio.stdout == out1, f"stdin/stdout mismatch on {pid}"

    print(f"[SUMMARY] Total in-proc dev solve CPU across 4 packs: {total_cpu_us} us")


if __name__ == "__main__":
    test_oracle_suite()
    test_kit_packs()
