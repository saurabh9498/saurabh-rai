// Fused offset + INT8 gather + per-row dequantize, as a PyTorch C++/CUDA extension.
// Same operation as kernels/embedding_gather.py (Triton language): ids [B, F] -> out [B, F, D].
//
// The CPU version below is the reference the tests compile and check here; the CUDA kernel
// (gather_dequant_cuda.cu) is compiled only where a CUDA compiler exists, and is picked
// automatically for CUDA tensors.
#include <torch/extension.h>

#ifdef WITH_CUDA
torch::Tensor gather_dequant_cuda(torch::Tensor q, torch::Tensor scale, torch::Tensor offsets,
                                  torch::Tensor ids);
#endif

static void check_inputs(const torch::Tensor& q, const torch::Tensor& scale,
                         const torch::Tensor& offsets, const torch::Tensor& ids) {
  TORCH_CHECK(q.dtype() == torch::kInt8 && q.dim() == 2 && q.is_contiguous(), "q: contiguous int8 [rows, dim]");
  TORCH_CHECK(scale.dtype() == torch::kFloat32 && scale.dim() == 1 && scale.size(0) == q.size(0), "scale: float32 [rows]");
  TORCH_CHECK(offsets.dtype() == torch::kInt64 && offsets.dim() == 1, "offsets: int64 [features]");
  TORCH_CHECK(ids.dtype() == torch::kInt64 && ids.dim() == 2 && ids.size(1) == offsets.size(0), "ids: int64 [batch, features]");
  TORCH_CHECK(q.device() == scale.device() && q.device() == offsets.device() && q.device() == ids.device(),
              "all tensors on one device");
}

static torch::Tensor gather_dequant_cpu(torch::Tensor q, torch::Tensor scale, torch::Tensor offsets,
                                        torch::Tensor ids) {
  ids = ids.contiguous();
  offsets = offsets.contiguous();
  const int64_t batch = ids.size(0), features = ids.size(1), dim = q.size(1), rows = q.size(0);
  auto out = torch::empty({batch, features, dim}, q.options().dtype(torch::kFloat32));
  const int8_t* qp = q.data_ptr<int8_t>();
  const float* sp = scale.data_ptr<float>();
  const int64_t* op = offsets.data_ptr<int64_t>();
  const int64_t* ip = ids.data_ptr<int64_t>();
  float* outp = out.data_ptr<float>();
  for (int64_t pair = 0; pair < batch * features; ++pair) {
    const int64_t row = ip[pair] + op[pair % features];
    TORCH_CHECK(row >= 0 && row < rows, "row out of range");
    const float s = sp[row];
    for (int64_t d = 0; d < dim; ++d)
      outp[pair * dim + d] = static_cast<float>(qp[row * dim + d]) * s;
  }
  return out;
}

torch::Tensor gather_dequant(torch::Tensor q, torch::Tensor scale, torch::Tensor offsets, torch::Tensor ids) {
  check_inputs(q, scale, offsets, ids);
  if (q.is_cuda()) {
#ifdef WITH_CUDA
    return gather_dequant_cuda(q, scale, offsets, ids);
#else
    TORCH_CHECK(false, "built without CUDA");
#endif
  }
  return gather_dequant_cpu(q, scale, offsets, ids);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gather_dequant", &gather_dequant, "Fused offset + INT8 gather + dequantize: ids [B,F] -> float32 [B,F,D]");
}
