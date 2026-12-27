#!/bin/bash
# Builds Lux into engine/build/. Needs Linux, an NVIDIA RTX card, the CUDA toolkit, the OptiX 9 headers and Open Image Denoise 2.
#   CUDA_HOME      the CUDA toolkit                          (default /usr/local/cuda)
#   ARCH           which cards to compile for                (default native: the one in this machine; sm_89 also runs on everything newer)
#   OPTIX_INCLUDE  the folder that holds optix.h             (default ../deps/optix-dev/include)
#   OIDN_INCLUDE   the folder that holds OpenImageDenoise/   (default ../deps/oidn/include)
#   OIDN_LIB       the folder with libOpenImageDenoise.so.2  (default ../deps/oidn/lib; the lib folder of a Blender installation works too)
set -e
cd "$(dirname "$0")"; C=${CUDA_HOME:-/usr/local/cuda}; O=${OPTIX_INCLUDE:-../deps/optix-dev/include}; D=${OIDN_INCLUDE:-../deps/oidn/include}; B=${OIDN_LIB:-../deps/oidn/lib}
for f in "$C/bin/nvcc" "$O/optix.h" "$D/OpenImageDenoise/oidn.h" "$B/libOpenImageDenoise.so.2"; do [ -e "$f" ] || { echo "missing: $f (see the top of engine/build.sh)"; exit 1; }; done
B=$(cd "$B" && pwd); OUT=build; mkdir -p $OUT; F="-O3 -std=c++17 -DINST -I$O -I."
$C/bin/nvcc -optix-ir --use_fast_math $F device.cu -o $OUT/device.optixir & JOBS=($!)
grep -oh "__raygen__[a-z0-9_]*" device.cu *.cuh | sort -u > $OUT/raygens.txt      # the ray programs the host has to look up
for k in kernels*.cu; do $C/bin/nvcc -c --use_fast_math -arch=${ARCH:-native} $F $k -o $OUT/${k%.cu}.o & JOBS+=($!); done
g++ -c -march=native -fopenmp $F -I$C/include -I$D host.cpp -o $OUT/host.o & JOBS+=($!)
for p in "${JOBS[@]}"; do wait $p; done
g++ -fopenmp $OUT/*.o -o $OUT/lux -L$C/lib64 -L$B -l:libOpenImageDenoise.so.2 -Wl,-rpath,$B -lcudart -lcuda -ldl -lpthread
echo "built engine/build/lux"
