#!/usr/bin/env bash
# Run on the RunPod after stock and patched source trees have been unpacked.
set -euo pipefail
WORK=${C1_WORK:-/workspace}
R="$WORK/receipts"
C1="$WORK/llama-c1"
STOCK="$WORK/llama-stock"
JOBS=${C1_BUILD_JOBS:-8}
THREADS=4
mkdir -p "$R"
RUNLOG="$R/run.log"
: > "$RUNLOG"
trap 'rc=$?; echo "C1_REMOTE_ABORT: exit=$rc line=$LINENO" | tee -a "$RUNLOG" >&2' ERR
log() { echo "$1" | tee -a "$RUNLOG"; }
configure_and_build() {
    local src=$1 name=$2
    cmake -S "$src" -B "$src/build-c1" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG -mno-avx512f" \
        -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -mno-avx512f" \
        -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON \
        -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF \
        -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=OFF \
        > "$R/$name-configure.log" 2>&1
    cmake --build "$src/build-c1" --parallel "$JOBS" \
        --target llama-bench llama-quantize llama-perplexity \
        > "$R/$name-build.log" 2>&1
    log "C1_BUILD: PASS tree=$name"
}
configure_and_build "$STOCK" stock
configure_and_build "$C1" c1
cmake --build "$C1/build-c1" --parallel "$JOBS" --target test-c1-moe \
    >> "$R/c1-build.log" 2>&1
"$C1/build-c1/bin/test-c1-moe" > "$R/c1-test.log" 2>&1
log "C1_GRAPH_TEST: PASS"
OBJ="$C1/build-c1/ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/c1-moe.c.o"
zmm_count=$(objdump -d "$OBJ" | grep -Ec '\bzmm[0-9]+' || true)
echo "C1_OBJECT_ZMM_COUNT=$zmm_count" > "$R/object-zmm.txt"
objdump -d "$OBJ" > "$R/c1-moe.objdump"
if [ "$zmm_count" -ne 0 ]; then
    echo "unexpected AVX-512 in c1 object" >&2
    exit 1
fi
python3 "$C1/scripts/c1-moe/synthetic_qwen3moe.py" generate "$R/synthetic-f32.gguf" \
    > "$R/fixture-generate.log" 2>&1
qopts=()
for layer_type in '0 Q4_K' '1 Q5_K' '2 Q6_K'; do
    set -- $layer_type
    for part in gate down up; do
        qopts+=(--tensor-type "blk.$1.ffn_${part}_exps=$2")
    done
done
"$C1/build-c1/bin/llama-quantize" --pure "${qopts[@]}" \
    "$R/synthetic-f32.gguf" "$R/synthetic-mixed-k.gguf" Q4_K 4 \
    > "$R/fixture-quantize.log" 2>&1
python3 "$C1/scripts/c1-moe/synthetic_qwen3moe.py" inspect "$R/synthetic-mixed-k.gguf" \
    > "$R/fixture-types.txt" 2>&1
log "C1_FIXTURE: PASS"
for i in $(seq 1 48); do
    echo 'The quick brown fox jumps over the lazy dog near the river.'
done > "$R/kld-corpus.txt"
common=(-m "$R/synthetic-mixed-k.gguf" -ngl 0 -t "$THREADS" -r 1 --no-warmup)
GGML_C1_MOE=0 "$STOCK/build-c1/bin/llama-bench" "${common[@]}" \
    -p 8 -n 4 -pg 4,4 -b 8 -ub 8 -o jsonl \
    > "$R/stock-bench.stdout" 2> "$R/stock-bench.stderr"
GGML_C1_MOE=1 "$C1/build-c1/bin/llama-bench" "${common[@]}" \
    -p 8 -n 4 -pg 4,4 -b 8 -ub 8 -o jsonl \
    > "$R/c1-bench.stdout" 2> "$R/c1-bench.stderr"
log "C1_LLAMA_BENCH: PASS"
kld_common=(-m "$R/synthetic-mixed-k.gguf" -f "$R/kld-corpus.txt" -c 16 --chunks 16 \
    -b 8 -ub 8 -ngl 0 -t "$THREADS" -tb "$THREADS" -s 1234 --no-warmup)
GGML_C1_MOE=0 "$STOCK/build-c1/bin/llama-perplexity" "${kld_common[@]}" \
    --kl-divergence-base "$R/base-logits.kld" > "$R/stock-kld.log" 2>&1
GGML_C1_MOE=1 "$C1/build-c1/bin/llama-perplexity" "${kld_common[@]}" \
    --kl-divergence --kl-divergence-base "$R/base-logits.kld" > "$R/c1-kld.log" 2>&1
log "C1_LOGIT_RUN: PASS"
python3 "$C1/scripts/c1-moe/validate_synthetic_run.py" "$R" | tee -a "$RUNLOG"
mkdir -p "$WORK/prebuilt/c1/bin" "$WORK/prebuilt/stock/bin"
for binary in llama-bench llama-perplexity; do
    cp "$C1/build-c1/bin/$binary" "$WORK/prebuilt/c1/bin/$binary"
    cp "$STOCK/build-c1/bin/$binary" "$WORK/prebuilt/stock/bin/$binary"
done
file "$WORK/prebuilt/c1/bin/"* "$WORK/prebuilt/stock/bin/"* > "$R/prebuilt-file.txt"
ldd "$WORK/prebuilt/c1/bin/llama-bench" > "$R/prebuilt-ldd.txt" 2>&1 || true
tar -C "$WORK" -czf "$WORK/c1-prebuilt-ubuntu22-avx2.tar.gz" prebuilt
sha256sum "$WORK/c1-prebuilt-ubuntu22-avx2.tar.gz" > "$R/prebuilt-sha256.txt"
log "C1_PREBUILT: PASS"
log "C1_REMOTE_RUN: PASS"
