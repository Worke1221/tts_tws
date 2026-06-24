/*
 * tts_throughput.cpp
 *
 * Latency / throughput / RTF measurement skeleton for the FastSpeech2 +
 * HiFi-GAN TTS FPGA deployment flow (Appendix A Stage 4).
 *
 * This skeleton:
 *   1. Iterates over the exported operator test vectors in
 *      FPGA_demo_TTS/test_data/.
 *   2. Runs each operator many times (CPU reference by default; FPGA kernel
 *      calls are placeholders).
 *   3. Reports per-operator latency, component-level latency, and a rough
 *      end-to-end latency estimate.
 *
 * When the real FPGA kernel calls are wired in, the timing loop remains the
 * same; only run_fpga_kernel() needs to be replaced.
 *
 * Build:
 *   make tts_throughput
 *
 * Run:
 *   ./tts_throughput --test-data FPGA_demo_TTS/test_data --iterations 100
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::high_resolution_clock;

// ---------------------------------------------------------------------------
// Minimal tensor + I/O helpers (duplicated from tts_fpga_demo.cpp for clarity)
// ---------------------------------------------------------------------------
struct Tensor {
  std::vector<float> data;
  std::vector<size_t> shape;
  size_t numel() const {
    size_t n = 1;
    for (auto s : shape) n *= s;
    return n;
  }
};

static std::vector<uint8_t> read_bytes(const fs::path& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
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
// CPU reference operators (same semantics as tts_fpga_demo.cpp)
// ---------------------------------------------------------------------------
static Tensor linear_cpu(const Tensor& input, const Tensor& weight,
                         const Tensor* bias) {
  size_t B = input.shape[0];
  size_t T = input.shape[1];
  size_t in_features = input.shape[2];
  size_t out_features = weight.shape[0];
  Tensor out;
  out.shape = {B, T, out_features};
  out.data.resize(B * T * out_features, 0.0f);
  for (size_t b = 0; b < B; ++b)
    for (size_t t = 0; t < T; ++t)
      for (size_t o = 0; o < out_features; ++o) {
        float sum = 0.0f;
        for (size_t i = 0; i < in_features; ++i)
          sum += input.data[(b * T + t) * in_features + i] *
                 weight.data[o * in_features + i];
        if (bias) sum += bias->data[o];
        out.data[(b * T + t) * out_features + o] = sum;
      }
  return out;
}

static Tensor conv1d_cpu(const Tensor& input, const Tensor& weight,
                         const Tensor* bias) {
  size_t N = input.shape[0];
  size_t C_in = input.shape[1];
  size_t L = input.shape[2];
  size_t C_out = weight.shape[0];
  size_t K = weight.shape[2];
  size_t L_out = L;  // assumes stride=1, padding=(K-1)/2
  size_t padding = (K - 1) / 2;

  Tensor padded;
  padded.shape = {N, C_in, L + 2 * padding};
  padded.data.resize(padded.numel(), 0.0f);
  for (size_t n = 0; n < N; ++n)
    for (size_t c = 0; c < C_in; ++c)
      for (size_t l = 0; l < L; ++l)
        padded.data[(n * C_in + c) * (L + 2 * padding) + l + padding] =
            input.data[(n * C_in + c) * L + l];

  Tensor out;
  out.shape = {N, C_out, L_out};
  out.data.resize(out.numel(), 0.0f);
  for (size_t n = 0; n < N; ++n)
    for (size_t co = 0; co < C_out; ++co)
      for (size_t l = 0; l < L_out; ++l) {
        float sum = 0.0f;
        for (size_t ci = 0; ci < C_in; ++ci)
          for (size_t k = 0; k < K; ++k)
            sum += padded.data[(n * C_in + ci) * (L + 2 * padding) + l + k] *
                   weight.data[(co * C_in + ci) * K + k];
        if (bias) sum += bias->data[co];
        out.data[(n * C_out + co) * L_out + l] = sum;
      }
  return out;
}

// ---------------------------------------------------------------------------
// FPGA placeholder
// ---------------------------------------------------------------------------
static Tensor run_fpga_kernel(const Tensor& input, const Tensor& weight,
                              const Tensor* bias) {
  // TODO: replace with actual FPGA kernel invocation.
  if (weight.shape.size() == 2) return linear_cpu(input, weight, bias);
  if (weight.shape.size() == 3) return conv1d_cpu(input, weight, bias);
  throw std::runtime_error("Unsupported weight rank: " +
                           std::to_string(weight.shape.size()));
}

// ---------------------------------------------------------------------------
// Benchmark one layer
// ---------------------------------------------------------------------------
struct LayerResult {
  std::string model;
  std::string component;
  std::string layer;
  double avg_us = 0.0;
  double total_us = 0.0;
  size_t iters = 0;
};

static LayerResult benchmark_layer(const fs::path& layer_dir,
                                   const std::string& model,
                                   const std::string& component,
                                   const std::string& layer,
                                   size_t iterations) {
  try {
    std::ifstream meta_f(layer_dir / "meta.json");
    std::string meta_json((std::istreambuf_iterator<char>(meta_f)),
                          std::istreambuf_iterator<char>());
    auto input_shape = parse_shape(meta_json, "input_shape");
    auto weight_shape = parse_shape(meta_json, "weight_shape");

    // Skip layers whose CPU reference is not implemented yet (ConvTranspose1d).
    if (meta_json.find("ConvTranspose1d") != std::string::npos) {
      return {model, component, layer, 0.0, 0.0, 0};
    }

    if (input_shape.empty() || weight_shape.empty()) {
      return {model, component, layer, 0.0, 0.0, 0};
    }

  Tensor input = load_float_bin(layer_dir / "input.bin", input_shape);
  Tensor weight = load_float_bin(layer_dir / "weight.bin", weight_shape);
  Tensor bias;
  Tensor* bias_ptr = nullptr;
  if (fs::exists(layer_dir / "bias.bin")) {
    bias = load_float_bin(layer_dir / "bias.bin", {weight_shape[0]});
    bias_ptr = &bias;
  }

  // Warm-up
  run_fpga_kernel(input, weight, bias_ptr);

  auto t0 = Clock::now();
  for (size_t i = 0; i < iterations; ++i) {
    run_fpga_kernel(input, weight, bias_ptr);
  }
  auto t1 = Clock::now();

  double total_us =
      std::chrono::duration<double, std::micro>(t1 - t0).count();
  LayerResult r;
  r.model = model;
  r.component = component;
  r.layer = layer;
  r.avg_us = total_us / iterations;
  r.total_us = total_us;
  r.iters = iterations;
  return r;
  } catch (const std::exception& e) {
    std::cerr << "[SKIP " << model << "/" << component << "/" << layer
              << "] " << e.what() << std::endl;
    return {model, component, layer, 0.0, 0.0, 0};
  }
}

// ---------------------------------------------------------------------------
// Args / main
// ---------------------------------------------------------------------------
struct Args {
  fs::path test_data_root = "FPGA_demo_TTS/test_data";
  size_t iterations = 100;
};

static Args parse_args(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--test-data" && i + 1 < argc) args.test_data_root = argv[++i];
    if (arg == "--iterations" && i + 1 < argc)
      args.iterations = std::stoul(argv[++i]);
  }
  return args;
}

int main(int argc, char** argv) {
  Args args = parse_args(argc, argv);

  std::vector<LayerResult> results;
  for (const auto& model_entry : fs::directory_iterator(args.test_data_root)) {
    if (!model_entry.is_directory()) continue;
    std::string model = model_entry.path().filename().string();
    for (const auto& comp_entry :
         fs::directory_iterator(model_entry.path())) {
      if (!comp_entry.is_directory()) continue;
      std::string component = comp_entry.path().filename().string();
      for (const auto& layer_entry :
           fs::directory_iterator(comp_entry.path())) {
        if (!layer_entry.is_directory()) continue;
        std::string layer = layer_entry.path().filename().string();
        auto r = benchmark_layer(layer_entry.path(), model, component, layer,
                                 args.iterations);
        if (r.iters > 0) results.push_back(r);
      }
    }
  }

  // Summary
  std::cout << "\n=== Operator-level latency (" << args.iterations
            << " iterations each) ===" << std::endl;
  double fs2_total = 0.0, hifigan_total = 0.0;
  for (const auto& r : results) {
    std::cout << r.model << "/" << r.component << "/" << r.layer
              << "  avg=" << r.avg_us << " us  total=" << r.total_us << " us"
              << std::endl;
    if (r.model == "FastSpeech2")
      fs2_total += r.avg_us;
    else
      hifigan_total += r.avg_us;
  }

  std::cout << "\n=== Component totals ===" << std::endl;
  std::map<std::string, std::map<std::string, double>> component_totals;
  for (const auto& r : results) {
    component_totals[r.model][r.component] += r.avg_us;
  }
  for (const auto& [model, comps] : component_totals) {
    std::cout << "[" << model << "]" << std::endl;
    for (const auto& [component, us] : comps) {
      std::cout << "  " << component << ": " << us << " us" << std::endl;
    }
  }

  std::cout << "\n=== System-level estimate (CPU reference) ===" << std::endl;
  std::cout << "FastSpeech2 sum of operator avg latencies: " << fs2_total
            << " us" << std::endl;
  std::cout << "HiFi-GAN sum of operator avg latencies:    " << hifigan_total
            << " us" << std::endl;
  std::cout << "Total TTS estimate:                        "
            << fs2_total + hifigan_total << " us" << std::endl;
  std::cout << "\nNOTE: These are CPU reference timings. Replace run_fpga_kernel() "
               "with the actual FPGA kernel call for real latency/RTF numbers."
            << std::endl;

  return 0;
}
