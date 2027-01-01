// Native helper for the CPU backend: the model's big float32 products (out = x @ w.T) run on two OpenMP teams at once, the
// columns split between the calling thread's team and a helper thread's team, one thread per hardware thread (the two
// threads of a core, each team pinned to one of them). MKL's bits do not depend on column cuts, so the result is the whole
// product's, bit for bit, on twice the hardware threads. Both teams keep their size (a team that grows and shrinks around
// every product costs milliseconds), the helper waits by spinning (a futex wake-up costs 50-100 us under WSL2).
#include <ATen/Parallel.h>
#include <torch/extension.h>

#include <sched.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include <immintrin.h>

namespace {

// the calling thread may run on these hardware threads only
void pin_self(const std::vector<int>& cpus) {
  cpu_set_t set;
  CPU_ZERO(&set);
  for (int cpu : cpus) CPU_SET(cpu, &set);
  sched_setaffinity(0, sizeof(set), &set);
}

thread_local cpu_set_t saved_mask;
thread_local bool saved = false;

class Helper {
 public:
  Helper(int nthreads, std::vector<std::vector<int>> cpus) : nthreads_(nthreads), cpus_(std::move(cpus)) {
    th_ = std::thread([this] { loop(); });
    while (!ready_.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ~Helper() {
    stop_.store(true);
    { std::lock_guard<std::mutex> g(m_); }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
  }
  void submit(const at::Tensor& x, const at::Tensor& w, const at::Tensor& out) {
    x_ = x;
    w_ = w;
    out_ = out;
    done_.store(false, std::memory_order_relaxed);
    pending_.store(true, std::memory_order_release);
    if (sleeping_.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> g(m_);
      cv_.notify_one();
    }
  }
  void wait() {
    while (!done_.load(std::memory_order_acquire)) _mm_pause();
    x_ = at::Tensor();
    w_ = at::Tensor();
    out_ = at::Tensor();
  }

 private:
  void loop() {
    at::set_num_threads(nthreads_);
    c10::InferenceMode guard;
    if (!cpus_.empty()) {
      at::parallel_for(0, nthreads_, 1, [&](int64_t, int64_t) { pin_self(cpus_[at::get_thread_num()]); });
    }
    // one product so that MKL's team exists (and sits on the pinned threads) before the first request
    {
      at::Tensor a = at::ones({64, 64}), b = at::ones({64, 64}), c = at::empty({64, 64});
      at::mm_out(c, a, b);
    }
    ready_.store(true, std::memory_order_release);
    auto last = std::chrono::steady_clock::now();
    for (;;) {
      while (!pending_.load(std::memory_order_acquire)) {
        if (stop_.load()) return;
        _mm_pause();
        if (std::chrono::steady_clock::now() - last > std::chrono::milliseconds(3)) {
          std::unique_lock<std::mutex> lk(m_);
          sleeping_.store(true, std::memory_order_release);
          cv_.wait(lk, [this] { return pending_.load(std::memory_order_acquire) || stop_.load(); });
          sleeping_.store(false, std::memory_order_release);
          last = std::chrono::steady_clock::now();
        }
      }
      pending_.store(false, std::memory_order_relaxed);
      at::mm_out(out_, x_, w_.t());
      done_.store(true, std::memory_order_release);
      last = std::chrono::steady_clock::now();
    }
  }
  int nthreads_;
  std::vector<std::vector<int>> cpus_;
  std::thread th_;
  std::atomic<bool> pending_{false}, done_{true}, stop_{false}, sleeping_{false}, ready_{false};
  std::mutex m_;
  std::condition_variable cv_;
  at::Tensor x_, w_, out_;
};

Helper* helper = nullptr;

}  // namespace

// main_cpus / helper_cpus: the hardware threads every team member may run on (empty: no pinning); returns the team size
int64_t start(int64_t nthreads, std::vector<std::vector<int>> main_cpus, std::vector<std::vector<int>> helper_cpus) {
  if (helper) return nthreads;
  at::set_num_threads(static_cast<int>(nthreads));
  if (!main_cpus.empty()) {  // the main team's workers (the calling thread itself is pinned by enter())
    at::parallel_for(0, nthreads, 1, [&](int64_t, int64_t) {
      int t = at::get_thread_num();
      if (t != 0) pin_self(main_cpus[t]);
    });
  }
  helper = new Helper(static_cast<int>(nthreads), helper_cpus);
  return nthreads;
}

void stop() {
  delete helper;
  helper = nullptr;
}

// pin the calling thread to one hardware thread until leave()
void enter(std::vector<int> cpus) {
  if (!saved) {
    sched_getaffinity(0, sizeof(saved_mask), &saved_mask);
    saved = true;
  }
  pin_self(cpus);
}

void leave() {
  if (saved) {
    sched_setaffinity(0, sizeof(saved_mask), &saved_mask);
    saved = false;
  }
}

// out[:, :c] = x @ w[:c].T on the caller's team, out[:, c:] = x @ w[c:].T on the helper's; x (M, K), w (N, K), out (M, N)
void split_linear(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, int64_t c) {
  c10::InferenceMode guard;
  const int64_t n = w.size(0);
  if (!helper || c <= 0 || c >= n) {
    at::mm_out(out, x, w.t());
    return;
  }
  helper->submit(x, w.narrow(0, c, n - c), out.narrow(1, c, n - c));
  at::Tensor left = out.narrow(1, 0, c);
  at::mm_out(left, x, w.narrow(0, 0, c).t());
  helper->wait();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("start", &start, "start the helper thread and team");
  m.def("stop", &stop, "stop the helper thread");
  m.def("enter", &enter, "pin the calling thread");
  m.def("leave", &leave, "undo enter");
  m.def("split_linear", &split_linear, "x @ w.T over two teams", pybind11::call_guard<pybind11::gil_scoped_release>());
}
