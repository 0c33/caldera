#!/usr/bin/env python3
"""Writes nvfp4_v20_asm.inc: the inner loop of the NVFP4 x int8 product for gfx906 (Vega 20) as inline assembly with fixed registers.

One wave computes LV activation rows x 64 weight rows (lane = weight row) over a range of K, in units of 128 values.
  codes   [unit][4][64 lanes][4 words]  a word holds the E2M1 codes of 8 values, value i in nibble i
  scales  [unit][64 lanes][2 words]     UE4M3, a byte per 16 values
  act     [unit][16][8 rows][2 words]   int8, the even values of 8 in word 0, the odd ones in word 1; read through scalar registers
  steps   [unit][2][8 rows]             fp32, the size of an activation step per 64 values, over 64
A code becomes the int8 of twice its value by two byte lookups (v_perm_b32: selectors 0..7 pick a table byte, 8..11 the sign of
bytes 1, 3, 5, 7, 12 gives 00 and 13..15 give FF; the tables undo what the other lookup gives for the wrong sign). v_dot4_i32_i8
sums 16 values, v_mad_i32_i24 multiplies them by the group's scale as an integer (value * 32, exact over ten octaves) and adds four
groups, which fit in 31 bits; only then the sum becomes fp32. Global loads return in order, so the vmcnt waits are exact.

The int8 loop (I8Loop) is the same without the lookups, for small BF16 matrices rounded to int8 per 64 values:
  codes   [unit][8][64 lanes][4 words]  int8, of 16 values: the even and the odd ones of the first 8, then of the other 8
  scales  [unit][64 lanes][2 words]     fp32, the step per 64 values

The prompt loop (PromptLoop) is one wave of a block of 16 that share a tile of 64 weight rows, MR activation rows a wave. The block goes
through K in steps of 256 values. While it computes with one step's weights, read from shared memory, each wave decodes a group of 16
values of the next step for all 64 rows into the other half of that memory: code * 2 as above, times its scale over the largest scale of
the row's 256 values, rounded to int8. So a step costs one barrier, and with MR 16, 1024 of a wave's about 1150 vector instructions are dot
products. A chunk of fewer than 256 rows takes the least MR whose 16 waves hold it: one wave can start a vector instruction every fourth
cycle at best, so few rows run fastest spread over all of them.
  weights in shared memory  [2][32][64 lanes][2 words]   int8, of 8 values: the even ones in word 0, the odd ones in word 1
  top     [step][64 lanes]                               UE4M3, the largest scale
SPS is the number of activation steps in 256 values: 1 (the four in memory are equal) or 4."""
import sys

def body(LV, R, W8=False):
    assert R % 4 == 0
    VL = 2 if W8 else 4; LU = 16 // VL                      # steps (8 values) a load of 16 bytes holds, loads a unit
    UB = max(1, R // LU)                                            # units an iteration
    BK = max(4, next(x for x in (2, 4, 8, 16) if x >= 2 * LV)); SPU = 32 // BK   # scalar registers a step of 8 values takes, steps a bank
    Y = 0; ACC = LV; TOT = 2 * LV; W = 3 * LV; S = W + 4 * R; SSL = UB + 1
    # the scales ring: UB + 1 slots would need a longer loop; two slots a unit pair instead: slot = unit % 2 when UB == 1 needs two units a loop
    IT = UB if UB % 2 == 0 else 2 * UB                     # units an iteration, even, so that two scale slots alternate
    T = S + 4; A0, A1, B0, B1 = T, T + 1, T + 2, T + 3; EL, EH, P, Q, D0, D1, SF = (T + 4 + i for i in range(7)); O16 = T + 11; O8 = T + 12; NV = T + 13
    o = []; e = o.append; q = []
    s = lambda i, n=1: f"s{i}" if n == 1 else f"s[{i}:{i+n-1}]"
    v = lambda i, n=1: f"v{i}" if n == 1 else f"v[{i}:{i+n-1}]"
    def adv(p, k): e(f"s_add_u32 s{p}, s{p}, {k}"); e(f"s_addc_u32 s{p+1}, s{p+1}, 0")
    def loadw(slot): e(f"global_load_dwordx4 {v(W + 4*slot, 4)}, v{O16}, s[8:9]"); q.append(("w", slot)); adv(8, 1024)
    def loads(slot): e(f"global_load_dwordx2 {v(S + 2*slot, 2)}, v{O8}, s[10:11]"); q.append(("s", slot)); adv(10, 512)
    def wait(x):
        if x not in q: return
        i = q.index(x); e(f"s_waitcnt vmcnt({len(q)-1-i})"); del q[: i + 1]
    def bank(use):      # the scalar registers for the SPU steps of one use, from the start of the iteration's activations
        r0 = 32 + (use % 2) * 32
        for j in range(SPU):
            n = next(x for x in (2, 4, 8, 16) if x >= 2 * LV)
            e(f"s_load_dwordx{n} {s(r0 + j * BK, n)}, s[12:13], {(use * SPU + j) * 64}")
    def iteration(tail):
        NS = 16 * IT
        for t in range(NS):                                # a step: one word a lane, 8 values
            u, st = divmod(t, 16); blk, sb = divmod(st, 8); g, w = divmod(sb, 2)
            if t % SPU == 0:
                b = t // SPU; e("s_waitcnt lgkmcnt(0)")
                if not (tail and (b + 1) * SPU >= NS): bank(b + 1)
            if sb == 0: e(f"s_load_dwordx{next(x for x in (1, 2, 4, 8) if x >= LV)} {s(16, next(x for x in (1, 2, 4, 8) if x >= LV))}, s[14:15], {(2*u + blk) * 32}".replace("dwordx1 ", "dword "))
            ld = LU * u + st // VL; slot = ld % R; wd = W + 4 * slot + (st % VL) * (4 // VL); sr = 32 + ((t // SPU) % 2) * 32 + (t % SPU) * BK
            if st % VL == 0: wait(("w", slot))
            d0, d1 = (wd, wd + 1) if W8 else (D0, D1)
            if not W8:
                e(f"v_and_b32_e32 v{EL}, s5, v{wd}"); e(f"v_lshrrev_b32_e32 v{EH}, 4, v{wd}"); e(f"v_and_b32_e32 v{EH}, s5, v{EH}")
                for E_, D in ((EL, D0), (EH, D1)):
                    e(f"v_xor_b32_e32 v{Q}, s6, v{E_}"); e(f"v_perm_b32 v{P}, v{A1}, v{A0}, v{E_}"); e(f"v_perm_b32 v{Q}, v{B1}, v{B0}, v{Q}"); e(f"v_xor_b32_e32 v{D}, v{P}, v{Q}")
            again = st % VL == VL - 1 and not (tail and ld + R >= LU * IT)
            if again and not W8: loadw(slot)
            for m in range(LV): e(f"v_dot4_i32_i8 v{ACC+m}, v{d0}, s{sr+2*m}, {'0' if (sb if W8 else w) == 0 else f'v{ACC+m}'}")
            for m in range(LV): e(f"v_dot4_i32_i8 v{ACC+m}, v{d1}, s{sr+2*m+1}, v{ACC+m}")
            if again and W8: loadw(slot)
            if W8:
                if sb == 7:
                    if blk == 0: wait(("s", u % 2))
                    if SPU >= 8: e("s_waitcnt lgkmcnt(0)")
                    for m in range(LV): e(f"v_cvt_f32_i32_e32 v{ACC+m}, v{ACC+m}")
                    for m in range(LV): e(f"v_mul_f32_e32 v{ACC+m}, v{S + 2 * (u % 2) + blk}, v{ACC+m}")
                    for m in range(LV): e(f"v_mac_f32_e32 v{Y+m}, s{16+m}, v{ACC+m}")
                    if blk == 1 and not (tail and u + 2 >= IT): loads(u % 2)
                continue
            if w == 1:                                     # a group of 16 values ends
                sw = S + 2 * (u % 2) + blk
                if g == 0 and blk == 0: wait(("s", u % 2))
                e(f"v_lshrrev_b32_e32 v{SF}, 24, v{sw}" if g == 3 else f"v_bfe_u32 v{SF}, v{sw}, {8*g}, 8"); e(f"v_lshl_add_u32 v{SF}, v{SF}, 20, s4"); e(f"v_cvt_rpi_i32_f32_e32 v{SF}, v{SF}")
                for m in range(LV): e(f"v_mad_i32_i24 v{TOT+m}, v{ACC+m}, v{SF}, {'0' if g == 0 else f'v{TOT+m}'}")
                if g == 3:                                 # 64 values: to fp32 (the steps were loaded at the block's start, at least one bank ago)
                    e("s_waitcnt lgkmcnt(0)") if SPU >= 8 else None
                    for m in range(LV): e(f"v_cvt_f32_i32_e32 v{TOT+m}, v{TOT+m}")
                    for m in range(LV): e(f"v_mac_f32_e32 v{Y+m}, s{16+m}, v{TOT+m}")
                    if blk == 1 and not (tail and u + 2 >= IT): loads(u % 2)
    for m in range(LV): e(f"v_mov_b32_e32 v{Y+m}, 0")
    for r, c in ((A0, 0x030201ff), (A1, 0xf3f7f904), (B0, 0x0201ff00), (B1, 0x0b0705fc)): e(f"v_mov_b32_e32 v{r}, 0x{c:08x}")
    e(f"s_mov_b32 s4, 0x{125 << 23:08x}"); e("s_mov_b32 s5, 0x0f0f0f0f"); e("s_mov_b32 s6, 0x08080808")
    # the first loads, in the order the loop leaves them in flight
    order = []
    class Dry(list): pass
    keep, o2 = q, o
    for i in range(R):
        loadw(i)
        if i == min(R - 1, 3): loads(0)
    loads(1); bank(0)
    # let the queue settle to the order a full iteration leaves; the loop is entered with every load of the ring outstanding, so waits on
    # entries that are in a different order are only longer, never shorter: compute them from the worst of both orders
    q0 = list(q)
    e("L_top_%=:"); e(f"s_cmp_eq_u32 s7, 1"); e("s_cbranch_scc1 L_tail_%=")
    mark = len(o); iteration(False); q1 = list(q)
    if q1 != q0:                                           # start in the loop's own order instead
        return None, q1
    e(f"s_add_u32 s12, s12, {IT*1024}"); e("s_addc_u32 s13, s13, 0"); e(f"s_add_u32 s14, s14, {IT*64}"); e("s_addc_u32 s15, s15, 0")
    e("s_sub_u32 s7, s7, 1"); e("s_branch L_top_%="); e("L_tail_%=:"); q[:] = q0; iteration(True)
    return o, dict(NV=NV, O16=O16, O8=O8, IT=IT)

def emit(LV, R, W8=False):
    o, r = body(LV, R, W8)
    if o is None:                                          # rebuild with the prologue in the order the loop keeps
        o, r = body_ordered(LV, R, W8, r)
    return o, r

def body_ordered(LV, R, W8, want):
    src = body.__code__  # the prologue order is the only thing that changes: patch by rebuilding the function with that order
    import inspect, re
    t = inspect.getsource(body)
    a = t.index("    for i in range(R):\n        loadw(i)"); b = t.index("    loads(1); bank(0)")
    t = t[:a] + "    for k_, i_ in WANT: (loadw if k_ == 'w' else loads)(i_)\n    bank(0)\n" + t[b + len("    loads(1); bank(0)\n"):]
    ns = {"WANT": want}; exec(t, ns)
    o, r = ns["body"](LV, R, W8)
    assert o is not None, (LV, R, want, r)
    return o, r

def prompt_loop(SPS, live, MR=16):
    """One wave's part of the prompt kernel: the lines, and the vector registers it writes beside its inputs and outputs."""
    O16, O8, O1, RD, WR = range(47, 52)                    # inputs
    G = 16 // MR                                           # steps of 8 values a bank of scalar registers holds: MR rows' words each
    WB = 2 * MR                                            # their weights
    free = [i for i in range(2 * MR + (2 * G if MR < 16 else 0), 64) if not 47 <= i < 52]
    Y, ACC, W, T, C = 0, MR, free[0], free[4], free[7]; SC, TP, WS, WN, A0, B0 = free[9:15]
    if MR == 16: WB = W                                    # two steps' weights at a time, read apart from the scalar registers' banks
    assert free[8] - free[0] == 8
    A1, B1, SEL, HALF, LEFT, TOG, ST, SS = 4, 5, 6, 7, 100, 101, 98, 99      # scalars; ST, SS: bytes to the second 8 rows' words and steps (MR 16)
    STEPS, ACTS = 16, 32
    ALL = SPS * MR <= 16                                   # the scalar registers hold the sizes of all of a step's activation steps
    o = []; e = o.append; n = [0]
    def label(): n[0] += 1; return f"L_p{n[0]}_%="
    def adv(p, k): e(f"s_add_u32 s{p}, s{p}, {k}"); e(f"s_addc_u32 s{p+1}, s{p+1}, 0")
    def load():                                            # a step's codes, scale and largest scale
        e(f"global_load_dwordx2 v[{C}:{C+1}], v{O16}, s[8:9]"); e(f"global_load_ubyte v{SC}, v{O8}, s[10:11]"); e(f"global_load_ubyte v{TP}, v{O1}, s[96:97]")
        adv(8, 8192); adv(10, 1024); adv(96, 64)
    def decode(at, ws):                                    # what load() brought, to the shared memory at `at`; ws: what an int8 step is worth
        e("s_waitcnt vmcnt(0)")
        f32 = lambda r: (e(f"v_lshlrev_b32_e32 v{r}, 20, v{r}"), e(f"v_mul_f32_e32 v{r}, 0x7b800000, v{r}"))   # UE4M3 to fp32: 2^120 undoes the bias
        f32(TP); f32(SC)
        e(f"v_rcp_f32_e32 v{T}, v{TP}"); e(f"v_mul_f32_e32 v{ws}, {fbits(6 * 64 / 127)}, v{TP}")
        e(f"v_mul_f32_e32 v{SC}, v{T}, v{SC}"); e(f"v_mul_f32_e32 v{SC}, {fbits(127 / 12 * 256)}, v{SC}"); e(f"v_cvt_rpi_i32_f32_e32 v{SC}, v{SC}")
        for i in range(2):
            c = C + i
            e(f"v_and_b32_e32 v{T}, 0x0f0f0f0f, v{c}"); e(f"v_lshrrev_b32_e32 v{T+1}, 4, v{c}"); e(f"v_and_b32_e32 v{T+1}, 0x0f0f0f0f, v{T+1}")
            for E_, D, Q in ((T, W + 2 * i, T + 2), (T + 1, W + 2 * i + 1, T + 2)):
                e(f"v_xor_b32_e32 v{Q}, 0x08080808, v{E_}"); e(f"v_perm_b32 v{D}, s{A1}, v{A0}, v{E_}"); e(f"v_perm_b32 v{Q}, s{B1}, v{B0}, v{Q}"); e(f"v_xor_b32_e32 v{D}, v{D}, v{Q}")
                e(f"v_pk_ashrrev_i16 v{Q}, 8, v{D} op_sel_hi:[0,1]"); e(f"v_pk_lshlrev_b16 v{E_}, 8, v{D} op_sel_hi:[0,1]"); e(f"v_pk_ashrrev_i16 v{E_}, 8, v{E_} op_sel_hi:[0,1]")
                e(f"v_pk_mad_i16 v{Q}, v{Q}, v{SC}, s{HALF} op_sel_hi:[1,0,1]"); e(f"v_pk_mad_i16 v{E_}, v{E_}, v{SC}, s{HALF} op_sel_hi:[1,0,1]"); e(f"v_perm_b32 v{D}, v{Q}, v{E_}, s{SEL}")
        e(f"ds_write2st64_b64 v{at}, v[{W}:{W+1}], v[{W+2}:{W+3}] offset0:0 offset1:1")
    def acts(b):                                           # a bank: 8 values of the rows, G times
        s0 = ACTS + (b % 2) * 32
        if MR == 16:
            e(f"s_load_dwordx16 s[{s0}:{s0+15}], s[12:13], {b * 64}"); e(f"s_load_dwordx16 s[{s0+16}:{s0+31}], s[12:13], s{ST} offset:{b * 64}")
        else:
            for g in range(G): e(f"s_load_dwordx{2*MR} s[{s0+2*MR*g}:{s0+2*MR*g+2*MR-1}], s[12:13], {(b * G + g) * 64}")
    def size(i, at):                                       # the sizes of activation step i, from register `at` on
        if MR == 16: e(f"s_load_dwordx8 s[{at}:{at+7}], s[14:15], {i * 32}"); e(f"s_load_dwordx8 s[{at+8}:{at+15}], s[14:15], s{SS} offset:{i * 32}")
        elif MR == 1: e(f"s_load_dword s{at}, s[14:15], {i * 32}")
        else: e(f"s_load_dwordx{MR} s[{at}:{at+MR-1}], s[14:15], {i * 32}")
    def sizes(i0):                                         # of a step of 256 values that starts at activation step i0
        for i in range(SPS if ALL else 1): size(i0 + i, STEPS + i * MR)
    def unless(cond, f):                                   # f's lines, jumped over when LEFT is below cond
        l = label(); e(f"s_cmp_lt_u32 s{LEFT}, {cond}"); e(f"s_cbranch_scc1 {l}"); f(); e(f"{l}:")
    for r, c in ((A0, 0x030201ff), (B0, 0x0201ff00)): e(f"v_mov_b32_e32 v{r}, 0x{c:08x}")
    for r, c in ((A1, 0xf3f7f904), (B1, 0x0b0705fc), (SEL, 0x07030501), (HALF, 0x00800080), (TOG, 32 * 512)): e(f"s_mov_b32 s{r}, 0x{c:08x}")
    load()
    if live:
        acts(0); sizes(0)
        for m in range(MR): e(f"v_mov_b32_e32 v{Y+m}, 0")
    decode(WR, WS)
    e(f"v_add_u32_e32 v{WR}, s{TOG}, v{WR}")               # the next step's half
    unless(2, load)
    e("s_waitcnt lgkmcnt(0)"); e("s_barrier"); e("L_top_%=:")
    def ahead(): decode(WR, WN); unless(3, load)
    if not live: unless(2, ahead)
    for j in range(32 if live else 0):
        b, g = divmod(j, G)
        if g == 0:                                         # a bank's words are here, the next bank's on their way
            for i in range(j, j + G, 2) if MR < 16 else range(j, j + 1 - j % 2): e(f"ds_read2st64_b64 v[{WB+2*(i-j)}:{WB+2*(i-j)+3}], v{RD} offset0:{i} offset1:{i+1}")
            e("s_waitcnt lgkmcnt(0)")
            if j + G < 32: acts(b + 1)
            else: unless(2, lambda: acts(b + 1))
        w = WB + 2 * (g if MR < 16 else j % 2); s0 = ACTS + (b % 2) * 32 + 2 * MR * g; first = j % (32 // SPS) == 0
        for h in range(2):
            for m in range(MR): e(f"v_dot4_i32_i8 v{ACC+m}, v{w+h}, s{s0+2*m+h}, " + ("0" if first and h == 0 else f"v{ACC+m}"))
        if j % (32 // SPS) == 32 // SPS - 1:               # the activations' step ends: to fp32
            for m in range(MR): e(f"v_cvt_f32_i32_e32 v{ACC+m}, v{ACC+m}")
            for m in range(MR): e(f"v_mul_f32_e32 v{ACC+m}, v{WS}, v{ACC+m}")
            i = j // (32 // SPS) + 1
            for m in range(MR): e(f"v_mac_f32_e32 v{Y+m}, s{STEPS+m+(i-1)*MR*ALL}, v{ACC+m}")
            if i == SPS: unless(2, lambda: sizes(4))
            elif not ALL: size(i, STEPS)
        if j == 9: unless(2, ahead)
    e(f"s_sub_u32 s{LEFT}, s{LEFT}, 1"); e(f"s_cmp_eq_u32 s{LEFT}, 0"); e("s_cbranch_scc1 L_end_%=")
    if live:
        adv(12, 2048); adv(14, 128); e(f"v_mov_b32_e32 v{WS}, v{WN}")
        e(f"v_add_u32_e32 v{RD}, s{TOG}, v{RD}")
    e(f"s_sub_u32 s{TOG}, 0, s{TOG}"); e(f"v_add_u32_e32 v{WR}, s{TOG}, v{WR}")
    e("s_waitcnt lgkmcnt(0)") if not live else None
    e("s_barrier"); e("s_branch L_top_%="); e("L_end_%=:")
    return o, sorted(set(range(MR if live else free[0], free[14] + 1)) - set(range(47, 52)))

def fbits(x):
    import struct
    return "0x%08x" % struct.unpack("<I", struct.pack("<f", x))[0]

RS = (4,)
out = ["// Generated by gen_nvfp4_v20.py, do not edit.", "#pragma once", "template <int LV, int R> struct NvLoop;", "template <int LV, int R> struct I8Loop;"]
info = {}
for W8, NAME, R in [(False, "NvLoop", R) for R in RS] + [(True, "I8Loop", 8)]:
    for LV in range(1, 9):
        o, r = emit(LV, R, W8); info[NAME, LV, R] = r["NV"]
        n = next(x for x in (1, 2, 3, 4, 5, 6, 7, 8) if x >= LV)
        clob = [f"v{i}" for i in range(n, r["NV"]) if i not in (r["O16"], r["O8"])] + [f"s{i}" for i in (4, 5, 6)] + [f"s{i}" for i in range(16, 96)] + ["scc"]
        out.append(f"template <> struct {NAME}<{LV}, {R}> {{  // {r['NV']} vector registers\n    static constexpr int kUnits = {r['IT']};   // units of 128 values an iteration"
                   + ("\n    struct Y { float x; __device__ __forceinline__ float operator[](int) const { return x; } };" if n == 1 else f"\n    typedef float Y __attribute__((ext_vector_type({n})));"))
        out.append("    __device__ __forceinline__ static Y run(const void* w, const void* sc, const void* aq, const void* as, int iters, unsigned lane) {\n        Y y;\n        asm volatile(")
        # s_nop: the compiler may fill s[8:11] with v_readlane right before the block; a global load must come 5 cycles later at the earliest
        out += [f'            "{x}\\n"' for x in ["s_nop 4"] + o]
        out.append((f'            : "={{v[0:{n-1}]}}"(y),' if n > 1 else '            : "={v0}"(y.x),') + ' "+{s[8:9]}"(w), "+{s[10:11]}"(sc), "+{s[12:13]}"(aq), "+{s[14:15]}"(as), "+{s7}"(iters)\n'
                   f'            : "{{v{r["O16"]}}}"(lane * 16u), "{{v{r["O8"]}}}"(lane * 8u)\n            : ' + ", ".join(f'"{c}"' for c in clob) + ");\n        return y;\n    }\n};")
out.append("template <int SPS, int MR> struct PromptLoop;")
for SPS, MR in [(s, m) for s in (1, 4) for m in (1, 2, 4, 8, 16)]:
    out.append(f"template <> struct PromptLoop<{SPS}, {MR}> {{" + ("\n    struct Y { float x; __device__ __forceinline__ float operator[](int) const { return x; } };" if MR == 1 else f"\n    typedef float Y __attribute__((ext_vector_type({MR})));"))
    for live in (True, False):
        o, regs = prompt_loop(SPS, live, MR)
        used = {int(x) for l in o for x in __import__("re").findall(r"\bs(\d+)\b", l)} | set(range(16, 96)) if live else {4, 5, 6, 7, 101}
        clob = [f"v{i}" for i in regs] + [f"s{i}" for i in sorted(used - {98, 99, 100} - set(range(8, 16)) - {96, 97})] + ["scc", "memory"]
        ty, name, out_ = ("Y", "run", '"={v0}"(y.x), ' if MR == 1 else f'"={{v[0:{MR-1}]}}"(y), ') if live else ("void", "idle", "")
        out.append(f"    // w, sc, top: a tile's codes, scales and largest scales, from the wave's group on; aq, as: the rows' words and steps, `st`, `ss` bytes on\n"
                   f"    // those of the second 8 (MR 16); steps: K / 256; rd, wr: a lane's place in shared memory, and that of the wave's group\n"
                   f"    __device__ __forceinline__ static {ty} {name}(const void* w, const void* sc, const void* top, " + ("const void* aq, const void* as, unsigned st, unsigned ss, " if live else "")
                   + "unsigned steps, unsigned lane, unsigned rd, unsigned wr) {" + ("\n        Y y;" if live else "") + "\n        asm volatile(")
        out += [f'            "{x}\\n"' for x in ["s_nop 4"] + o]
        ins = '"+{s[8:9]}"(w), "+{s[10:11]}"(sc), "+{s[96:97]}"(top), ' + ('"+{s[12:13]}"(aq), "+{s[14:15]}"(as), ' if live else "") + '"+{s100}"(steps), ' + ('"+{v50}"(rd), ' if live else "") + '"+{v51}"(wr)'
        out.append(f"            : {out_}{ins}\n            : " + ('"{s98}"(st), "{s99}"(ss), ' if live else "") + '"{v47}"(lane * 16u), "{v48}"(lane * 8u), "{v49}"(lane)\n'
                   "            : " + ", ".join(f'"{c}"' for c in clob) + ");" + ("\n        return y;" if live else "") + "\n    }")
    out.append("};")
open(sys.argv[1] if len(sys.argv) > 1 else "nvfp4_v20_asm.inc", "w").write("\n".join(out) + "\n")
print("vector registers:", info)
