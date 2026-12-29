// CUDA kernel for the fused offset + INT8 gather + per-row dequantize.
//
// One thread block per (request, feature) pair; its threads stride across the row. When the
// row length is a multiple of 4 (the 128-wide rows in the design are), each thread reads 4
// INT8 values as one 32-bit load and writes 4 floats as one 128-bit store, so memory traffic
// uses wide transactions. Otherwise it falls back to one element per thread step.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

__global__ void gather_dequant_kernel(const int8_t* __restrict__ q, const float* __restrict__ scale,
                                      const int64_t* __restrict__ offsets, const int64_t* __restrict__ ids,
                                      float* __restrict__ out, int64_t features, int64_t dim, bool vec4) {
  const int64_t pair = blockIdx.x;
  const int64_t row = ids[pair] + offsets[pair % features];
  const float s = scale[row];
  const int8_t* src = q + row * dim;
  float* dst = out + pair * dim;
  if (vec4) {
    const char4* src4 = reinterpret_cast<const char4*>(src);
    float4* dst4 = reinterpret_cast<float4*>(dst);
    for (int64_t i = threadIdx.x; i < dim / 4; i += blockDim.x) {
      const char4 v = src4[i];
      dst4[i] = make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
    }
  } else {
    for (int64_t i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = static_cast<float>(src[i]) * s;
  }
}

torch::Tensor gather_dequant_cuda(torch::Tensor q, torch::Tensor scale, torch::Tensor offsets, torch::Tensor ids) {
  const c10::cuda::CUDAGuard guard(q.device());
  ids = ids.contiguous();
  offsets = offsets.contiguous();
  const int64_t batch = ids.size(0), features = ids.size(1), dim = q.size(1);
  auto out = torch::empty({batch, features, dim}, q.options().dtype(torch::kFloat32));
  if (batch * features == 0) return out;
  // 32-bit loads need 4-byte-aligned rows: dim % 4 == 0 and an aligned base pointer.
  const bool vec4 = dim % 4 == 0 && reinterpret_cast<uintptr_t>(q.data_ptr<int8_t>()) % 4 == 0;
  const int threads = static_cast<int>(std::min<int64_t>(256, std::max<int64_t>(32, vec4 ? dim / 4 : dim)));
  gather_dequant_kernel<<<batch * features, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      q.data_ptr<int8_t>(), scale.data_ptr<float>(), offsets.data_ptr<int64_t>(), ids.data_ptr<int64_t>(),
      out.data_ptr<float>(), features, dim, vec4);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
