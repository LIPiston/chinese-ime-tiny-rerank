#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <time.h>
#include <vector>

#include "onnxruntime_cxx_api.h"

static long read_vm_rss_kb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            long kb = 0;
            sscanf(line.c_str(), "VmRSS: %ld kB", &kb);
            return kb;
        }
    }
    return -1;
}

static double now_ms() {
    auto t = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration<double, std::milli>(t).count();
}

static double proc_cpu_ms() {
    struct timespec ts {};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static double pct(std::vector<double> v, double p) {
    if (v.empty()) return -1.0;
    std::sort(v.begin(), v.end());
    size_t idx = static_cast<size_t>(std::floor(p * (v.size() - 1)));
    return v[idx];
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.onnx> [threads=2] [batch=5] [seq=10] [iters=200] [warmup=20]\n", argv[0]);
        return 1;
    }
    const char* model_path = argv[1];
    int threads = (argc > 2) ? atoi(argv[2]) : 2;
    int batch = (argc > 3) ? atoi(argv[3]) : 5;
    int seq = (argc > 4) ? atoi(argv[4]) : 10;
    int iters = (argc > 5) ? atoi(argv[5]) : 200;
    int warmup = (argc > 6) ? atoi(argv[6]) : 20;

    long rss_before = read_vm_rss_kb();
    double t0 = now_ms();
    Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "lince_bench");
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(threads);
    opts.SetInterOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    Ort::Session session(env, model_path, opts);
    double load_ms = now_ms() - t0;
    long rss_after_load = read_vm_rss_kb();

    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<int64_t> shape = {batch, seq};
    std::vector<int64_t> inp_data(batch * seq, 100);
    std::vector<int64_t> msk_data(batch * seq, 1);
    std::vector<int64_t> tt_data(batch * seq, 0);
    for (int r = 0; r < batch; ++r) {
        inp_data[r * seq] = 101;
        inp_data[r * seq + seq - 1] = 102;
        for (int c = seq / 2; c < seq; ++c) tt_data[r * seq + c] = 1;
    }

    Ort::Value inp_t = Ort::Value::CreateTensor<int64_t>(mem_info, inp_data.data(), inp_data.size(), shape.data(), shape.size());
    Ort::Value msk_t = Ort::Value::CreateTensor<int64_t>(mem_info, msk_data.data(), msk_data.size(), shape.data(), shape.size());
    Ort::Value tt_t = Ort::Value::CreateTensor<int64_t>(mem_info, tt_data.data(), tt_data.size(), shape.data(), shape.size());

    const char* in_names[] = {"input_ids", "attention_mask", "token_type_ids"};
    const char* out_names[] = {"score"};
    std::vector<Ort::Value> inputs;
    inputs.push_back(std::move(inp_t));
    inputs.push_back(std::move(msk_t));
    inputs.push_back(std::move(tt_t));

    for (int i = 0; i < warmup; ++i) {
        auto out = session.Run(Ort::RunOptions{nullptr}, in_names, inputs.data(), 3, out_names, 1);
        (void)out;
    }
    long rss_after_warmup = read_vm_rss_kb();

    std::vector<double> wall_ms;
    wall_ms.reserve(iters);
    double cpu0 = proc_cpu_ms();
    double wall_total0 = now_ms();
    float last_score = 0.0f;
    for (int i = 0; i < iters; ++i) {
        double s0 = now_ms();
        auto out = session.Run(Ort::RunOptions{nullptr}, in_names, inputs.data(), 3, out_names, 1);
        wall_ms.push_back(now_ms() - s0);
        last_score = out[0].GetTensorData<float>()[0];
    }
    double wall_total = now_ms() - wall_total0;
    double cpu_total = proc_cpu_ms() - cpu0;
    long rss_end = read_vm_rss_kb();

    printf("{\"model\":\"%s\",\"threads\":%d,\"batch\":%d,\"seq\":%d,\"iters\":%d,"
           "\"loadMs\":%.2f,\"p50Ms\":%.3f,\"p95Ms\":%.3f,\"p99Ms\":%.3f,"
           "\"meanWallMs\":%.3f,\"meanCpuMs\":%.3f,"
           "\"rssBeforeKb\":%ld,\"rssAfterLoadKb\":%ld,\"rssAfterWarmupKb\":%ld,\"rssEndKb\":%ld,"
           "\"rssDeltaMb\":%.2f,\"sampleScore\":%.5f}\n",
           model_path, threads, batch, seq, iters,
           load_ms, pct(wall_ms, 0.50), pct(wall_ms, 0.95), pct(wall_ms, 0.99),
           wall_total / iters, cpu_total / iters,
           rss_before, rss_after_load, rss_after_warmup, rss_end,
           (rss_end - rss_before) / 1024.0, last_score);
    return 0;
}
