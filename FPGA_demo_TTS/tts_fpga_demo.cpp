/*
 * tts_fpga_demo.cpp
 *
 * Single-operator functional test harness for the FastSpeech2 + HiFi-GAN
 * TTS FPGA deployment flow (Appendix A Stage 2).
 *
 * This skeleton:
 *   1. Loads one operator's weights, bias, scale, and golden I/O from
 *      FPGA_demo_TTS/test_data/<model>/<component>/<layer>/.
 *   2. Optionally runs a CPU reference for the operator.
 *   3. Has a placeholder for the FPGA kernel execution.
 *   4. Compares the FPGA result against the PyTorch golden output.
 *
 * Build:
 *   make tts_fpga_demo
 *
 * Run example (FastSpeech2 encoder Linear):
 *   ./tts_fpga_demo \
 *       --model FastSpeech2 \
 *       --component encoder \
 *       --layer encoder_layers__0__ffn__0 \
 *       --test-data FPGA_demo_TTS/test_data \
 *       --mode cpu
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Simple tensor container
// ---------------------------------------------------------------------------
struct Tensor {
  std::vector<float> data;
  std::vector<size_t> shape;

  size_t numel() const {
    size_t n = 1;
    for (auto s : shape) n *= s;
    return n;
  }

  float* ptr() { return data.data(); }
  const float* ptr() const { return data.data(); }
};

// ---------------------------------------------------------------------------
// File I/O helpers
// ---------------------------------------------------------------------------
static std::vector<uint8_t> read_bytes(const fs::path& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    std::cerr << "Failed to open " << path << std::endl;
    std::exit(1);
  }
  auto size = f.tellg();
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> buf(static_cast<size_t>(size));
  f.read(reinterpret_cast<char*>(buf.data()), size);
  return buf;
}

static Tensor load_float_bin(const fs::path& path,
                             const std::vector<size_t>& shape) {
  auto bytes = read_bytes(path);
  Tensor t;
  t.shape = shape;
  t.data.resize(bytes.size() / sizeof(float));
  std::memcpy(t.data.data(), bytes.data(), bytes.size());
  return t;
}

static std::vector<float> load_npy_float(const fs::path& path) {
  // Minimal .npy loader: assumes little-endian float32, no Fortran order.
  auto bytes = read_bytes(path);
  if (bytes.size() < 128 || bytes[0] != 0x93 || bytes[1] != 'N' ||
      bytes[2] != 'U' || bytes[3] != 'M' || bytes[4] != 'P' ||
      bytes[5] != 'Y') {
    std::cerr << "Invalid .npy header: " << path << std::endl;
    std::exit(1);
  }
  uint8_t major = bytes[6];
  uint16_t header_len = *reinterpret_cast<const uint16_t*>(bytes.data() + 8);
  size_t header_size = (major == 1) ? header_len : *reinterpret_cast<const uint32_t*>(bytes.data() + 8);
  size_t data_offset = (major == 1) ? 10 + header_size : 10 + header_size;
  std::vector<float> out((bytes.size() - data_offset) / sizeof(float));
  std::memcpy(out.data(), bytes.data() + data_offset, out.size() * sizeof(float));
  return out;
}

// ---------------------------------------------------------------------------
// JSON metadata loader (very small subset: reads shape arrays)
// ---------------------------------------------------------------------------
static int parse_int(const std::string& json_text, const std::string& key,
                     int default_val) {
  size_t pos = json_text.find("\"" + key + "\"");
  if (pos == std::string::npos) return default_val;
  pos = json_text.find(":", pos);
  while (pos < json_text.size() && (json_text[pos] == ':' || std::isspace(json_text[pos])))
    ++pos;
  size_t end = pos;
  while (end < json_text.size() && (std::isdigit(json_text[end]) || json_text[end] == '-'))
    ++end;
  try {
    return std::stoi(json_text.substr(pos, end - pos));
  } catch (...) {
    return default_val;
  }
}

static std::vector<size_t> parse_shape(const std::string& json_text,
                                       const std::string& key) {
  size_t pos = json_text.find("\"" + key + "\"");
  std::vector<size_t> shape;
  if (pos == std::string::npos) return shape;
  pos = json_text.find("[", pos);
  size_t end = json_text.find("]", pos);
  std::string inner = json_text.substr(pos + 1, end - pos - 1);
  size_t p = 0;
  while (p < inner.size()) {
    size_t comma = inner.find(",", p);
    std::string num = inner.substr(p, comma - p);
    shape.push_back(std::stoul(num));
    if (comma == std::string::npos) break;
    p = comma + 1;
  }
  return shape;
}

// ---------------------------------------------------------------------------
// Operator reference implementations (CPU)
// ---------------------------------------------------------------------------
static Tensor linear_cpu(const Tensor& input, const Tensor& weight,
                         const Tensor* bias, const Tensor* scale) {
  // input:  [B, T, in_features]
  // weight: [out_features, in_features]
  // scale:  [out_features, 1] or [out_features] (ternary beta); nullptr for FP32
  // output: [B, T, out_features]
  size_t B = input.shape[0];
  size_t T = input.shape[1];
  size_t in_features = input.shape[2];
  size_t out_features = weight.shape[0];

  Tensor out;
  out.shape = {B, T, out_features};
  out.data.resize(B * T * out_features, 0.0f);

  for (size_t b = 0; b < B; ++b) {
    for (size_t t = 0; t < T; ++t) {
      for (size_t o = 0; o < out_features; ++o) {
        float beta = scale ? scale->data[o] : 1.0f;
        float sum = 0.0f;
        for (size_t i = 0; i < in_features; ++i) {
          sum += input.data[(b * T + t) * in_features + i] *
                 (weight.data[o * in_features + i] * beta);
        }
        if (bias) sum += bias->data[o];
        out.data[(b * T + t) * out_features + o] = sum;
      }
    }
  }
  return out;
}

static Tensor conv1d_cpu(const Tensor& input, const Tensor& weight,
                         const Tensor* bias, const Tensor* scale, int stride,
                         int padding, int dilation, int groups) {
  // input:  [N, C_in,  L]
  // weight: [C_out, C_in/groups, K]
  // output: [N, C_out, L_out]
  size_t N = input.shape[0];
  size_t C_in = input.shape[1];
  size_t L = input.shape[2];
  size_t C_out = weight.shape[0];
  size_t K = weight.shape[2];
  size_t C_group = C_in / groups;

  size_t L_out = (L + 2 * padding - dilation * (K - 1) - 1) / stride + 1;

  Tensor padded;
  padded.shape = {N, C_in, L + 2 * static_cast<size_t>(padding)};
  padded.data.resize(padded.numel(), 0.0f);
  for (size_t n = 0; n < N; ++n) {
    for (size_t c = 0; c < C_in; ++c) {
      for (size_t l = 0; l < L; ++l) {
        padded.data[(n * C_in + c) * (L + 2 * padding) + l + padding] =
            input.data[(n * C_in + c) * L + l];
      }
    }
  }

  Tensor out;
  out.shape = {N, C_out, L_out};
  out.data.resize(out.numel(), 0.0f);

  for (size_t n = 0; n < N; ++n) {
    for (size_t g = 0; g < static_cast<size_t>(groups); ++g) {
      for (size_t co = g * (C_out / groups); co < (g + 1) * (C_out / groups); ++co) {
        for (size_t l = 0; l < L_out; ++l) {
          float sum = 0.0f;
          for (size_t ci = 0; ci < C_group; ++ci) {
            size_t c_in = g * C_group + ci;
            for (size_t k = 0; k < K; ++k) {
              size_t in_idx = l * stride + k * dilation;
              float beta = scale ? scale->data[co] : 1.0f;
              sum += padded.data[(n * C_in + c_in) * (L + 2 * padding) + in_idx] *
                     (weight.data[(co * C_group + ci) * K + k] * beta);
            }
          }
          if (bias) sum += bias->data[co];
          out.data[(n * C_out + co) * L_out + l] = sum;
        }
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// FPGA placeholder
// ---------------------------------------------------------------------------
static Tensor run_fpga_kernel(const std::string& layer_name,
                              const Tensor& input, const Tensor& weight,
                              const Tensor* bias, const Tensor* scale,
                              int stride, int padding, int dilation,
                              int groups) {
  // TODO: replace with actual FPGA kernel invocation over PCIe/DMA.
  // For now this is a CPU reference so the skeleton can compile and run.
  std::cout << "[FPGA placeholder] Running CPU reference for " << layer_name
            << std::endl;

  if (weight.shape.size() == 2) {
    return linear_cpu(input, weight, bias, scale);
  }
  if (weight.shape.size() == 3) {
    return conv1d_cpu(input, weight, bias, scale, stride, padding, dilation,
                      groups);
  }
  std::cerr << "Unsupported weight rank: " << weight.shape.size() << std::endl;
  std::exit(1);
}

// ---------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------
static void compare_tensors(const Tensor& a, const Tensor& b,
                            const std::string& label) {
  if (a.shape != b.shape) {
    std::cerr << "Shape mismatch for " << label << std::endl;
    std::exit(1);
  }
  if (a.numel() != b.numel()) {
    std::cerr << "Size mismatch for " << label << std::endl;
    std::exit(1);
  }

  double mse = 0.0;
  double mae = 0.0;
  double max_err = 0.0;
  for (size_t i = 0; i < a.numel(); ++i) {
    double diff = std::abs(static_cast<double>(a.data[i]) - b.data[i]);
    mse += diff * diff;
    mae += diff;
    max_err = std::max(max_err, diff);
  }
  mse /= a.numel();
  mae /= a.numel();

  std::cout << "[" << label << "] MSE=" << mse << " MAE=" << mae
            << " MaxErr=" << max_err << std::endl;
}

// ---------------------------------------------------------------------------
// Argument parsing
// ---------------------------------------------------------------------------
struct Args {
  std::string model;
  std::string component;
  std::string layer;
  fs::path test_data_root = "FPGA_demo_TTS/test_data";
  std::string mode = "cpu";  // "cpu" reference, "fpga" placeholder
};

static Args parse_args(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) args.model = argv[++i];
    if (arg == "--component" && i + 1 < argc) args.component = argv[++i];
    if (arg == "--layer" && i + 1 < argc) args.layer = argv[++i];
    if (arg == "--test-data" && i + 1 < argc)
      args.test_data_root = argv[++i];
    if (arg == "--mode" && i + 1 < argc) args.mode = argv[++i];
  }
  if (args.model.empty() || args.component.empty() || args.layer.empty()) {
    std::cerr << "Usage: " << argv[0]
              << " --model FastSpeech2|HiFi-GAN --component <component> "
                 "--layer <layer> [--test-data <dir>] [--mode cpu|fpga]"
              << std::endl;
    std::exit(1);
  }
  return args;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
  Args args = parse_args(argc, argv);

  fs::path layer_dir =
      args.test_data_root / args.model / args.component / args.layer;
  if (!fs::exists(layer_dir)) {
    std::cerr << "Layer test-data directory not found: " << layer_dir
              << std::endl;
    return 1;
  }

  // Load metadata
  std::ifstream meta_f(layer_dir / "meta.json");
  std::string meta_json((std::istreambuf_iterator<char>(meta_f)),
                        std::istreambuf_iterator<char>());
  auto input_shape = parse_shape(meta_json, "input_shape");
  auto output_shape = parse_shape(meta_json, "output_shape");
  auto weight_shape = parse_shape(meta_json, "weight_shape");

  if (input_shape.empty() || output_shape.empty() || weight_shape.empty()) {
    std::cerr
        << "Missing input/output/weight shapes in metadata. If this is an "
           "attention out_proj layer, golden I/O may need manual capture."
        << std::endl;
    return 1;
  }

  // Load tensors
  Tensor input = load_float_bin(layer_dir / "input.bin", input_shape);
  Tensor golden = load_float_bin(layer_dir / "output.bin", output_shape);
  Tensor weight = load_float_bin(layer_dir / "weight.bin", weight_shape);

  Tensor* bias_ptr = nullptr;
  Tensor bias;
  if (fs::exists(layer_dir / "bias.bin")) {
    std::vector<size_t> bias_shape = {weight_shape[0]};
    bias = load_float_bin(layer_dir / "bias.bin", bias_shape);
    bias_ptr = &bias;
  }

  Tensor* scale_ptr = nullptr;
  Tensor scale;
  if (fs::exists(layer_dir / "scale.npy")) {
    scale.data = load_npy_float(layer_dir / "scale.npy");
    scale_ptr = &scale;
    std::cout << "[INFO] Scale loaded, " << scale.numel() << " elements"
              << std::endl;
  }

  // Read conv parameters (only relevant for Conv1d/ConvTranspose1d)
  int stride = parse_int(meta_json, "stride", 1);
  int padding = parse_int(meta_json, "padding", 0);
  int dilation = parse_int(meta_json, "dilation", 1);
  int groups = parse_int(meta_json, "groups", 1);
  if (stride == 0) stride = 1;
  if (dilation == 0) dilation = 1;
  if (groups == 0) groups = 1;
  // For FP32 protected layers padding is stored in meta.json.
  // For ternary resblocks the exported meta.json currently only contains
  // shape info; the C++ demo falls back to kernel_size//2 padding.
  if (weight.shape.size() == 3 && padding == 0) {
    padding = static_cast<int>(weight.shape[2]) / 2;
  }

  // Run selected backend
  Tensor result;
  if (args.mode == "cpu") {
    if (weight.shape.size() == 2) {
      result = linear_cpu(input, weight, bias_ptr, scale_ptr);
    } else if (weight.shape.size() == 3) {
      result = conv1d_cpu(input, weight, bias_ptr, scale_ptr, stride, padding,
                          dilation, groups);
    } else {
      std::cerr << "Unsupported weight rank for CPU mode" << std::endl;
      return 1;
    }
  } else {
    result = run_fpga_kernel(args.layer, input, weight, bias_ptr, scale_ptr,
                             stride, padding, dilation, groups);
  }

  // Compare
  compare_tensors(result, golden, args.layer);
  std::cout << "Single-operator test completed for " << args.layer << std::endl;
  return 0;
}
