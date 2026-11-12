#!/usr/bin/env bash
# CanopyML-GPU entry point.  usage: run.sh <msa.fasta> <out.nwk> <threads>
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
MSA="$1"; OUT="$2"; THREADS="${3:-8}"
export OMP_NUM_THREADS="$THREADS"
if [ ! -x "$DIR/bin/treebuild" ]; then (cd "$DIR" && ./build.sh >&2); fi
if [ -s "$DIR/bin/cuda_libdir.txt" ]; then
  export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$(cat "$DIR/bin/cuda_libdir.txt")"
fi
complete_tree() { [ -s "$OUT" ] && tail -c 4 "$OUT" | grep -q ';'; }
rm -f "$OUT" "$OUT.tmp"
"$DIR/bin/treebuild" "$MSA" "$OUT" "$THREADS"
rc=$?
rm -f "$OUT.tmp"
[ $rc -eq 0 ] && exit 0
if complete_tree; then
  # the search aborted, but the engine saves a complete tree after every improving round
  echo "warning: engine exited with status $rc; keeping the last complete tree it wrote" >&2
  exit 0
fi
echo "warning: engine failed (status $rc) before writing a tree; retrying with the CPU kernels" >&2
CPUBIN="$DIR/bin/treebuild_cpu"; [ -x "$CPUBIN" ] || CPUBIN="$DIR/bin/treebuild"
TB_NOGPU=1 TB_TIME_LIMIT="${TB_TIME_LIMIT:-1800}" "$CPUBIN" "$MSA" "$OUT" "$THREADS"
rc=$?
rm -f "$OUT.tmp"
if [ $rc -ne 0 ] && complete_tree; then exit 0; fi
exit $rc
