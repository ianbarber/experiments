#!/bin/bash
# Use a local git checkout of upstream llama.cpp. All changes stay under assets/.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
tree=${LLAMA_SOURCE:?Set LLAMA_SOURCE to a llama.cpp git checkout}
revision=7b923e60af99239b876f33c192b736623ab573cf
test "$(git -C "$tree" rev-parse "$revision^{commit}")" = "$revision"
mkdir -p assets/{source,kimi} state runs
if [[ ! -f assets/model.gguf ]]; then
    curl -fLsS --retry 2 -o assets/model.part https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/LFM3-1.7B-Q8_0.gguf
    mv assets/model.part assets/model.gguf
fi
echo '8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6  assets/model.gguf' | sha256sum -c -
git -C "$tree" archive "$revision" | tar -x -C assets/source
cli=$(command -v kimi)
cp -L "$cli" assets/kimi/kimi
cp -L "$(dirname "$cli")/fd" assets/kimi/fd
assets/kimi/kimi --version
base=(-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF)
amd=(-DCMAKE_PREFIX_PATH=/opt/rocm -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON -DGGML_HIP_RCCL=OFF)
build_engine() {
    local engine=$1
    shift
    local build="assets/build-$engine"
    cmake -S assets/source -B "$build" -G Ninja "${base[@]}" "$@"
    cmake --build "$build" --target llama-server --parallel "${JOBS:-16}"
    mkdir -p "assets/$engine"
    cp -a "$build"/bin/{llama-server,lib*.so*} "assets/$engine/"
}
build_engine rocm "${amd[@]}" -DGGML_CUDA_FA=OFF
build_engine vulkan -DGGML_VULKAN=ON
printf '\n' >> assets/source/ggml/src/ggml-hip/CMakeLists.txt
cat hip-options.cmake >> assets/source/ggml/src/ggml-hip/CMakeLists.txt
build_engine hip "${amd[@]}" -DGGML_CUDA_FA=ON
