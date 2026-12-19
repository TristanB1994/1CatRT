// E5b micro-bench: V100S paged decode attention KV streaming rate.
// Single GPU, int8 KV, 2 KV heads, 12 query heads, query tokens 3 (k=2) and 5 (k=4),
// block 16, kv_len ladder 8192/32768/131072/262144, block tables contiguous + shuffled.
// CUDA-event timing; KV bytes per call = kv_len * 1024 (2 heads x 256 x K+V, int8... but
// head_dim here mirrors the lane's attention: head_dim=128, 2 KV heads → K+V per token =
// 2 heads x 128 x 2 (K+V) x 1B = 512 B/token. The lane's GQA decode reads all KV heads.
// Build: nvcc -O3 -arch=sm_70 -I<csrc include> bench_paged_decode_rt4.cu -l1cat_sm70
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <chrono>
#include <random>
#include <vector>
#include <algorithm>
#include <cuda_fp16.h>

#include "onecat/runtime.h"
#include "onecat/ops_attention.h"
#include "onecat/types.h"

#define CHECK(expr)                                                          \
  do {                                                                       \
    cudaError_t e_ = (expr);                                                 \
    if (e_ != cudaSuccess) {                                                 \
      std::fprintf(stderr, "CUDA error %s at %d: %s\n", #expr, __LINE__,     \
                   cudaGetErrorString(e_));                                  \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

static void require(OnecatStatus st, const char* what) {
  if (st != ONECAT_OK) {
    std::fprintf(stderr, "FAILED %s: %s\n", what, onecat_last_error());
    std::exit(1);
  }
}

int main(int argc, char** argv) {
  // Shape bisect: bench_paged_decode_rt4 <q_tokens> <q_heads> <kv_heads> <block> <kv_len> <causal 0/1> [iters]
  const int32_t num_tokens = argc > 1 ? std::atoi(argv[1]) : 3;
  const int32_t num_q_heads = argc > 2 ? std::atoi(argv[2]) : 12;
  const int32_t num_kv_heads = argc > 3 ? std::atoi(argv[3]) : 2;
  const int32_t block_size = argc > 4 ? std::atoi(argv[4]) : 16;
  const int32_t kv_len = argc > 5 ? std::atoi(argv[5]) : 8192;
  const int causal = argc > 6 ? std::atoi(argv[6]) : 1;
  const int iters = argc > 7 ? std::atoi(argv[7]) : 100;
  const int32_t head_dim = 256;

  std::fprintf(stderr, "shape: q=%d H=%d KVH=%d blk=%d kv=%d causal=%d\n",
               num_tokens, num_q_heads, num_kv_heads, block_size, kv_len, causal);

  int32_t dev_count = 0;
  require(onecat_device_count(&dev_count), "device_count");
  std::fprintf(stderr, "devices: %d\n", dev_count);
  OnecatSession sess = nullptr;
  require(onecat_session_create(0, &sess), "session");
  OnecatStream stream = onecat_session_compute_stream(sess);

  void* workspace = nullptr;
  CHECK(cudaMalloc(&workspace, 64ull << 20));

  const int32_t max_blocks = (kv_len + block_size - 1) / block_size + 1;
  const size_t kv_elems = static_cast<size_t>(max_blocks) * block_size * num_kv_heads * head_dim;
  const size_t scale_elems = static_cast<size_t>(max_blocks) * block_size * num_kv_heads;

  __half *d_q = nullptr, *d_out = nullptr;
  uint8_t *d_k = nullptr, *d_v = nullptr;
  float *d_ks = nullptr, *d_vs = nullptr;
  int32_t *d_bt = nullptr, *d_sl = nullptr, *d_qsl = nullptr;
  CHECK(cudaMalloc(&d_q, num_tokens * num_q_heads * head_dim * sizeof(__half)));
  CHECK(cudaMalloc(&d_out, num_tokens * num_q_heads * head_dim * sizeof(__half)));
  CHECK(cudaMalloc(&d_k, kv_elems));
  CHECK(cudaMalloc(&d_v, kv_elems));
  CHECK(cudaMalloc(&d_ks, scale_elems * sizeof(float)));
  CHECK(cudaMalloc(&d_vs, scale_elems * sizeof(float)));
  CHECK(cudaMalloc(&d_bt, max_blocks * sizeof(int32_t)));
  CHECK(cudaMalloc(&d_sl, sizeof(int32_t)));
  CHECK(cudaMalloc(&d_qsl, 2 * sizeof(int32_t)));

  std::vector<__half> h_q(num_tokens * num_q_heads * head_dim, __float2half(0.01f));
  CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__half), cudaMemcpyHostToDevice));
  CHECK(cudaMemset(d_k, 40, kv_elems));
  CHECK(cudaMemset(d_v, 40, kv_elems));
  // real nonzero scales like the engine
  std::vector<float> h_s(scale_elems, 0.01f);
  CHECK(cudaMemcpy(d_ks, h_s.data(), scale_elems * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_vs, h_s.data(), scale_elems * sizeof(float), cudaMemcpyHostToDevice));
  std::vector<int32_t> bt(max_blocks);
  for (int32_t b = 0; b < (kv_len + block_size - 1) / block_size; ++b) bt[b] = b;
  CHECK(cudaMemcpy(d_bt, bt.data(), max_blocks * sizeof(int32_t), cudaMemcpyHostToDevice));
  const int32_t h_sl = kv_len;
  const int32_t h_qsl[2] = {0, num_tokens};
  CHECK(cudaMemcpy(d_sl, &h_sl, sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_qsl, h_qsl, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));

  OnecatPagedAttnDesc desc{};
  desc.q = d_q; desc.k_cache = d_k; desc.v_cache = d_v;
  desc.k_scales = d_ks; desc.v_scales = d_vs;
  desc.block_table = d_bt; desc.seq_lens = d_sl; desc.query_start_loc = d_qsl;
  desc.output = d_out; desc.workspace = workspace; desc.workspace_bytes = 64ull << 20;
  desc.num_seqs = 1; desc.num_tokens = num_tokens; desc.max_q_len = num_tokens;
  desc.max_kv_len = kv_len; desc.max_blocks_per_seq = max_blocks;
  desc.num_q_heads = num_q_heads; desc.num_kv_heads = num_kv_heads;
  desc.head_dim = head_dim; desc.block_size = block_size;
  desc.sliding_window = 0; desc.softmax_scale = 0.0625f;
  desc.kv_codec = ONECAT_KV_INT8_PER_TOKEN_HEAD; desc.is_causal = causal != 0;

  std::fprintf(stderr, "launching\n");
  require(onecat_paged_attention(sess, &desc, stream), "paged_attention");
  require(onecat_session_sync(sess), "session_sync");
  std::fprintf(stderr, "first call OK\n");

  require(onecat_session_sync(sess), "session_sync");
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) {
    require(onecat_paged_attention(sess, &desc, stream), "paged_attention");
  }
  require(onecat_session_sync(sess), "session_sync");
  auto t1 = std::chrono::steady_clock::now();
  double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
  const double kv_bytes = static_cast<double>(kv_len) * num_kv_heads * head_dim * 2;
  std::printf("q=%d H=%d KVH=%d blk=%d kv=%-7d causal=%d : %8.3f ms  KV %6.3f GB -> %7.1f GB/s\n",
              num_tokens, num_q_heads, num_kv_heads, block_size, kv_len, causal, ms,
              kv_bytes / 1e9, kv_bytes / (ms * 1e-3) / 1e9);
  return 0;
}
