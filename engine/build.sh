#!/bin/bash
# Builds Lux into engine/build/: lux (engine/lamps: scenes made of copies, with any number of lamps) and lux_sun (engine/sun: sunlight, and the patterns it makes behind glass and water). Needs Linux, an NVIDIA RTX card, the CUDA toolkit, the OptiX 9 headers and Open Image Denoise 2.
#   CUDA_HOME      the CUDA toolkit                          (default /usr/local/cuda)
#   ARCH           which cards to compile for                (default native: the one in this machine; sm_89 also runs on everything newer)
#   OPTIX_INCLUDE  the folder that holds optix.h             (default ../deps/optix-dev/include)
#   OIDN_INCLUDE   the folder that holds OpenImageDenoise/   (default ../deps/oidn/include)
#   OIDN_LIB       the folder with libOpenImageDenoise.so.2  (default ../deps/oidn/lib; the lib folder of a Blender installation works too)
set -e
cd "$(dirname "$0")"; C=${CUDA_HOME:-/usr/local/cuda}; O=${OPTIX_INCLUDE:-../deps/optix-dev/include}; D=${OIDN_INCLUDE:-../deps/oidn/include}; B=${OIDN_LIB:-../deps/oidn/lib}
for f in "$C/bin/nvcc" "$O/optix.h" "$D/OpenImageDenoise/oidn.h" "$B/libOpenImageDenoise.so.2"; do [ -e "$f" ] || { echo "missing: $f (see the top of engine/build.sh)"; exit 1; }; done
B=$(cd "$B" && pwd); OUT=build; mkdir -p $OUT; F="-O3 -w -std=c++17 -I$O"
JOBS=()
for p in lamps sun; do
  D_=$OUT/$p; mkdir -p $D_
  $C/bin/nvcc -optix-ir --use_fast_math $F $p/device.cu -o $D_/device.optixir & JOBS+=($!)
  for k in $p/kernels*.cu; do $C/bin/nvcc -c --use_fast_math -arch=${ARCH:-native} $F $k -o $D_/$(basename $k .cu).o & JOBS+=($!); done
  g++ -c -march=native -fopenmp $F -I$C/include -I$D $p/host.cpp -o $D_/host.o & JOBS+=($!)
  grep -oh "__raygen__[a-z0-9_]*" $p/device.cu $p/*.cuh | sort -u > $D_/raygens.txt      # the ray programs the host has to look up
done
for j in "${JOBS[@]}"; do wait $j; done
for n in "lux lamps" "lux_sun sun"; do set -- $n; g++ -fopenmp $OUT/$2/*.o -o $OUT/$2/$1 -L$C/lib64 -L$B -l:libOpenImageDenoise.so.2 -Wl,-rpath,$B -lcudart -lcuda -ldl -lpthread; ln -sf $2/$1 $OUT/$1; done
echo "built engine/build/lux and engine/build/lux_sun"
