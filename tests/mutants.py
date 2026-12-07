"""Mutation test: plant known bugs in the core and check the fuzzer catches each one.

Run from the repository root: python tests/mutants.py
"""
import subprocess, shutil, sys
orig = open("rtl/ferrite_core.v").read()
muts = {
 "exit clears only the top entry": ("stk_mask[sel*DEPTH + e] <= stk_mask[sel*DEPTH + e] & ~mask;", "if (e == top) stk_mask[sel*DEPTH + e] <= stk_mask[sel*DEPTH + e] & ~mask;"),
 "coalescer merges 8-word spans": ("lsu_addr[i][31:2] == lsu_addr[first][31:2]", "lsu_addr[i][31:3] == lsu_addr[first][31:3]"),
 "bank conflicts ignored": ("smem_served[i] = smem_go[i] &&", "smem_served[i] = smem_go[i] || 1'b0 &&"),
 "reconvergence entry reused wrongly": ("if (tos_rpc[sel] == rpc) begin", "if (tos_rpc[sel] == rpc || 1'b1) begin"),
 "not-taken half dropped on divergence": ("stk_mask[sel*DEPTH + top + 1] <= not_taken;", "stk_mask[sel*DEPTH + top + 1] <= 0;"),
 "in-flight queue overflows after wrap": ("wire              q_full  = q_used[IB];", "wire              q_full  = (q_tail - q_head) == INFLIGHT;"),
 "barrier ignores the last warp": ("if (active[i] && !at_bar[i]) all_at_bar = 1'b0;", "if (active[i] && !at_bar[i] && i != WARPS-1) all_at_bar = 1'b0;"),
}
for name, (a, b) in muts.items():
    assert orig.count(a) >= 1, name
    open("rtl/ferrite_core.v", "w").write(orig.replace(a, b, 1))
    r = subprocess.run([sys.executable, "tests/test_fuzz.py", "100", "1000"], capture_output=True, text=True, timeout=900)
    print(f"{name:40s} -> {'CAUGHT' if r.returncode else 'missed'}  {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip().splitlines()[-1][:120]}")
open("rtl/ferrite_core.v", "w").write(orig)
