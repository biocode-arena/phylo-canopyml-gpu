#!/usr/bin/env bash
# Builds CanopyML-GPU into ./bin:
#   bin/treebuild      GPU build (nvcc + g++), used by run.sh
#   bin/treebuild_cpu  same kernels compiled for the CPU (OpenMP); only used if the GPU binary cannot run
set -u
cd "$(dirname "$0")"
mkdir -p bin
rm -f bin/treebuild bin/treebuild_cpu bin/*.o bin/cuda_libdir.txt
CXX=${CXX:-g++}
ok=0
if command -v nvcc >/dev/null 2>&1; then
  NVCC_DIR=$(dirname "$(command -v nvcc)")
  RP=""; LIBDIRS=""
  for dcand in "$NVCC_DIR/../lib" "$NVCC_DIR/../lib64" "$NVCC_DIR/../targets/x86_64-linux/lib"; do
    if ls "$dcand"/libcudart.so* >/dev/null 2>&1; then
      full=$(cd "$dcand" && pwd)
      RP="$RP -Xlinker -rpath -Xlinker $full"; LIBDIRS="$LIBDIRS${LIBDIRS:+:}$full"
    fi
  done
  if $CXX -O3 -std=c++17 -fopenmp -c src/host.cpp -o bin/host.o \
     && nvcc -O3 -std=c++17 -x cu -Xcompiler -fopenmp -c src/main.cpp -o bin/main.o \
     && nvcc -O3 -std=c++17 -Xcompiler -fopenmp bin/main.o bin/host.o -o bin/treebuild -lgomp $RP; then
    ok=1
    echo "$LIBDIRS" > bin/cuda_libdir.txt
  else
    echo "nvcc build failed; only the CPU build will be available" >&2
    rm -f bin/treebuild
  fi
fi
# CPU-only fallback binary (no CUDA runtime dependency)
if $CXX -O3 -std=c++17 -fopenmp -DNO_CUDA src/main.cpp src/host.cpp -o bin/treebuild_cpu; then
  [ "$ok" = 1 ] || cp bin/treebuild_cpu bin/treebuild
else
  echo "CPU fallback build failed" >&2
  [ "$ok" = 1 ] || exit 1
fi
rm -f bin/*.o
echo "build ok"
