#!/usr/bin/env python3
"""Fails when AVX-512 code can run on a host that has no AVX-512.

Two things run without a CPU check: any object that is not a dedicated AVX-512 kernel file, and the
static initializers of every object (they run before main). So the check fails on an AVX-512
instruction (EVEX prefix) in either of those. A function that tests MSVC's `__isa_available` before
its vector loop is already guarded by the compiler and passes.

The Skylake-SP rung's objects (iq_avx512_base.o, ggml_dots_avx512_base.o) get one rule more: EVEX is
allowed there, but the VNNI/VBMI instructions the base rung must not use would mean the compiler
picked them anyway - the base flags never ask for them (05-solution-design.md §3.3).

Usage: check_isa_isolation.py BUILD_DIR [--list] | --selftest
The --selftest mode runs the disassembly rules against synthetic objdump lines; no build needed.
"""
import concurrent.futures
import os
import pathlib
import re
import shutil
import subprocess
import sys

# Objects built with AVX-512 flags on purpose; their kernels are reached through a run-time CPU check.
AVX512_OBJECTS = ("iq_avx512", "nvfp4_avx512", "mxfp4_avx512", "exl3_avx512", "stq_pair_avx512", "ggml_dots_avx512", "gemm_cpu_avx512", "src/kernels/cpu/expert.cpp")
# The Skylake-SP rung's objects: EVEX is fine there, but the VNNI/VBMI instructions below must not appear in them
# - the base flags never ask for those, so one would mean the compiler picked them anyway (05-solution-design.md §3.3).
AVX512_BASE_OBJECTS = ("iq_avx512_base", "ggml_dots_avx512_base")
# Multi-config MSVC generators place src/kernels/cpu/expert.cpp at kernels_cpu.dir/<Config>/expert.obj.
MSVC_EXPERT_OBJ = re.compile(r"(?:^|/)kernels_cpu\.dir/(?:[^/]+/)?expert\.obj$")
# EVEX-encoded instructions start with byte 0x62 in 64-bit mode, whatever registers they name.
# A long instruction wraps onto continuation lines that carry no mnemonic, so the mnemonic is required.
EVEX = re.compile(r"^\s*[0-9a-f]+:[\t ]+62 [0-9a-f ]*\t\s*[a-z]")
STATIC_INIT = re.compile(r"^\?\?__E|^_GLOBAL__sub_I_|^__cxx_global_var_init|^_GLOBAL__I_")
# Mnemonics only the VNNI/VBMI/VBMI2 rungs encode, whatever the register operands are.
FORBIDDEN_VNNI_VBMI = re.compile(r"\b(vpdpwssd|vpdpwssds|vpdpbusd|vpdpbusds|vpermb|vpermi2b|vpermt2b|vpmultishiftqb)\b")


def is_dedicated_avx512(obj):
    posix = obj.as_posix()
    return any(k in posix for k in AVX512_OBJECTS) or bool(MSVC_EXPERT_OBJ.search(posix))


def is_avx512_base(obj):
    posix = obj.as_posix()
    return any(k in posix for k in AVX512_BASE_OBJECTS)


def selftest():
    """The disassembly rules against synthetic objdump lines - no build directory, no objdump needed."""
    fails = 0

    def check(cond, what):
        nonlocal fails
        if not cond:
            print(f"SELFTEST FAIL: {what}")
            fails += 1

    p = pathlib.PurePosixPath
    # EVEX prefix detection: EVEX lines match, VEX and legacy lines do not
    check(EVEX.match("  401050:\t62 f2 7d 48 4c 8b c1  \tvpermb %zmm0,%zmm1") is not None, "EVEX line matched")
    check(EVEX.match("  401054:\tc5 fe 7f 08           \tvaddps %zmm0,%zmm1,%zmm2") is None, "VEX line not matched")
    check(EVEX.match("  401058:\t66 0f 38 f7 c8        \tpmovswx %xmm0,%zmm1") is None, "legacy line not matched")
    # dedicated vs base classification
    check(is_dedicated_avx512(p("build/kernels_cpu.dir/iq_avx512_base.o")), "iq_avx512_base is a dedicated object")
    check(not is_dedicated_avx512(p("build/kernels_cpu.dir/native_expert.o")), "native_expert is not dedicated")
    check(is_avx512_base(p("build/kernels_cpu.dir/iq_avx512_base.o")), "iq_avx512_base is a base object")
    check(is_avx512_base(p("build/kernels_cpu.dir/ggml_dots_avx512_base.o")), "ggml_dots_avx512_base is a base object")
    check(not is_avx512_base(p("build/kernels_cpu.dir/iq_avx512.o")), "the VNNI rung's object is not a base object")
    check(not is_avx512_base(p("build/kernels_cpu.dir/native_expert.o")), "dispatch code is not a base object")
    # the forbidden mnemonics
    for mn in ("vpdpwssd", "vpdpwssds", "vpdpbusd", "vpdpbusds", "vpermb", "vpermi2b", "vpermt2b", "vpmultishiftqb"):
        check(FORBIDDEN_VNNI_VBMI.search(f"  401050:\t62 f2 7d 48 4c 8b c1  \t{mn} %zmm0,%zmm1") is not None,
              f"{mn} flagged")
    for mn in ("vpaddb", "vpsubd", "vmovdqa64", "vpmaddwd", "vpdpwssdd"):
        check(FORBIDDEN_VNNI_VBMI.search(f"  401050:\t62 f2 7d 48 4c 8b c1  \t{mn} %zmm0,%zmm1") is None,
              f"{mn} not flagged")
    # the base-rung decision end to end (what main() does with a scan result)
    vpermb_line = "  401050:\t62 f2 7d 48 4c 8b c1  \tvpermb %zmm0,%zmm1"
    vpaddb_line = "  401050:\t62 f2 7d 08 44 c2     \tvpaddb %zmm0,%zmm1,%zmm2"
    check(is_avx512_base(p("iq_avx512_base.o")) and FORBIDDEN_VNNI_VBMI.search(vpermb_line) is not None,
          "vpermb in a base object is a violation")
    check(FORBIDDEN_VNNI_VBMI.search(vpaddb_line) is None, "vpaddb in a base object is fine")
    check(not is_avx512_base(p("iq_avx512.o")), "the same vpermb in the VNNI rung's object is not a base violation")
    if fails:
        print(f"{fails} selftest check(s) failed")
        return 1
    print("selftest: all disassembly rules behave as specified")
    return 0


def disassembler():
    for name in ("llvm-objdump", "objdump"):
        path = shutil.which(name)
        if path:
            return path
    win = pathlib.Path("C:/Program Files/LLVM/bin/llvm-objdump.exe")
    return str(win) if win.exists() else sys.exit("no objdump found")


def scan(tool, obj):
    res = subprocess.run([tool, "-d", "-r", str(obj)], capture_output=True, encoding="utf-8", errors="replace", check=False)
    if res.returncode != 0:
        msg = res.stderr.strip() or f"exit status {res.returncode}"
        raise RuntimeError(f"{tool} failed on {obj}: {msg}")
    out = res.stdout
    sym = None
    found = {}
    guarded = set()
    forbidden = {}
    for line in out.splitlines():
        m = re.match(r"[0-9a-f]+ <(.+)>:", line)
        if m:
            sym = m.group(1)
        elif sym and "__isa_available" in line:
            guarded.add(sym)
        elif sym and EVEX.match(line):
            found.setdefault(sym, [0, line.strip()])[0] += 1
            if FORBIDDEN_VNNI_VBMI.search(line):
                forbidden.setdefault(sym, line.strip())
    keep = lambda d: {k: v for k, v in d.items() if k not in guarded}
    return keep(found), keep(forbidden)


def main(argv=None):
    argv = sys.argv if argv is None else argv
    if len(argv) >= 2 and argv[1] == "--selftest":
        return selftest()
    if len(argv) < 2:
        print("usage: check_isa_isolation.py BUILD_DIR [--list] | --selftest", file=sys.stderr)
        return 2
    build = pathlib.Path(argv[1])
    listing = "--list" in argv[2:]
    if not build.is_dir():
        print(f"build directory not found: {build}", file=sys.stderr)
        return 1
    objs = sorted(list(build.rglob("*.o")) + list(build.rglob("*.obj")))
    if not objs:
        print(f"no object files found under {build}", file=sys.stderr)
        return 1
    tool = disassembler()
    bad = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        try:
            results = list(pool.map(lambda o: (o, scan(tool, o)), objs))
        except RuntimeError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    for obj, (hits, forbidden) in results:
        dedicated = is_dedicated_avx512(obj)
        base = is_avx512_base(obj)
        for sym, (n, first) in hits.items():
            wrong = not dedicated or bool(STATIC_INIT.match(sym))
            if wrong or listing:
                print(f"{'WRONG' if wrong else 'kernel'} {obj.name} {sym} ({n}) e.g. {first}")
            bad += wrong
        # the base rung's objects may carry EVEX, but never a VNNI/VBMI instruction: the base flags do not ask for
        # one, so it would mean the compiler picked it anyway (05-solution-design.md §3.3)
        for sym, line in forbidden.items():
            if base:
                print(f"WRONG {obj.name} {sym}: VNNI/VBMI instruction in the base rung's object: {line}")
                bad += 1
    print(f"{bad} function(s) outside the dispatched kernels use AVX-512")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
