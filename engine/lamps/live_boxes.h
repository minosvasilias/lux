// A plain search tree over boxes on the CPU (binned surface area heuristic, many threads): it groups things that stand close together, for the ray trees in live_accel.h, and counts what a ray runs into, for the benchmark.
#pragma once
struct Box3 { float3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f}; void add(const Box3& b) { lo = {std::min(lo.x, b.lo.x), std::min(lo.y, b.lo.y), std::min(lo.z, b.lo.z)}; hi = {std::max(hi.x, b.hi.x), std::max(hi.y, b.hi.y), std::max(hi.z, b.hi.z)}; } void add(float3 p) { add(Box3{p, p}); } float area() const { const float3 e = hi - lo; return e.x < 0 ? 0.f : 2 * (e.x * e.y + e.y * e.z + e.z * e.x); } };
struct BoxTree { struct Node { Box3 b; uint32_t a, n; int child; };      // child < 0: a leaf over ord[a … a + n)
  std::vector<Node> nodes; std::vector<uint32_t> ord; const std::vector<Box3>* box; const std::vector<float>* w; std::function<bool(const Box3&, double, size_t)> stop; std::mutex m;
  // w: how much each thing counts; stop(box, sum of w, number): true if a group may stay as it is
  void build(const std::vector<Box3>& B, const std::vector<float>& W, std::function<bool(const Box3&, double, size_t)> s) { box = &B; w = &W; stop = s; ord.resize(B.size()); for (size_t i = 0; i < ord.size(); i++) ord[i] = i; nodes.clear(); nodes.reserve(2 * B.size() + 2); if (B.empty()) return; nodes.push_back({});
    #pragma omp parallel
    #pragma omp single
    go(0, 0, B.size()); }
  static float at(const Box3& b, int d) { return d == 0 ? b.lo.x + b.hi.x : d == 1 ? b.lo.y + b.hi.y : b.lo.z + b.hi.z; }
  void go(uint32_t node, uint32_t a, uint32_t n) { const auto& B = *box; const auto& W = *w; const int NB = 16; struct Bin { Box3 b; double w = 0; size_t n = 0; }; struct Acc { Box3 b, c; double w = 0; }; const int K = n > 100000 ? 16 : 1; std::vector<Acc> q(K);
    #pragma omp taskloop shared(q, B, W) if (K > 1)
    for (int t = 0; t < K; t++) for (size_t i = a + (size_t)n * t / K; i < a + (size_t)n * (t + 1) / K; i++) { const Box3& b = B[ord[i]]; q[t].b.add(b); q[t].c.add(make_float3(at(b, 0), at(b, 1), at(b, 2))); q[t].w += W[ord[i]]; }
    for (int t = 1; t < K; t++) q[0].b.add(q[t].b), q[0].c.add(q[t].c), q[0].w += q[t].w; const Acc& A = q[0]; nodes[node].b = A.b; nodes[node].a = a; nodes[node].n = n; nodes[node].child = -1; if (n == 1 || stop(A.b, A.w, n)) return;
    const float lo[3] = {A.c.lo.x, A.c.lo.y, A.c.lo.z}, el[3] = {A.c.hi.x - lo[0], A.c.hi.y - lo[1], A.c.hi.z - lo[2]}; std::vector<Bin> bins((size_t)K * 3 * NB); auto bin = [&](uint32_t i, int d) { return std::min((int)((at(B[i], d) - lo[d]) / el[d] * NB), NB - 1); };
    #pragma omp taskloop shared(bins, B, W) if (K > 1)
    for (int t = 0; t < K; t++) for (size_t i = a + (size_t)n * t / K; i < a + (size_t)n * (t + 1) / K; i++) for (int d = 0; d < 3; d++) if (el[d] > 0) { Bin& z = bins[(t * 3 + d) * NB + bin(ord[i], d)]; z.b.add(B[ord[i]]); z.w += W[ord[i]]; z.n++; }
    double best = 1e300; int bd = -1, bs = 0; for (int d = 0; d < 3; d++) if (el[d] > 0) { for (int t = 1; t < K; t++) for (int j = 0; j < NB; j++) { Bin &x = bins[d * NB + j], &y = bins[(t * 3 + d) * NB + j]; x.b.add(y.b); x.w += y.w; x.n += y.n; } double L[NB]; Box3 s; double sw = 0; for (int j = 0; j < NB - 1; j++) { s.add(bins[d * NB + j].b); sw += bins[d * NB + j].w; L[j] = s.area() * sw; } s = Box3(); sw = 0; for (int j = NB - 1; j > 0; j--) { s.add(bins[d * NB + j].b); sw += bins[d * NB + j].w; const double c = L[j - 1] + s.area() * sw; if (c < best) best = c, bd = d, bs = j; } }
    uint32_t m = a; if (bd >= 0) m = std::partition(ord.begin() + a, ord.begin() + a + n, [&](uint32_t i) { return bin(i, bd) < bs; }) - ord.begin(); if (m == a || m == a + n) { m = a + n / 2; const int d = el[0] >= el[1] && el[0] >= el[2] ? 0 : el[1] >= el[2] ? 1 : 2; std::nth_element(ord.begin() + a, ord.begin() + m, ord.begin() + a + n, [&](uint32_t x, uint32_t y) { return at(B[x], d) < at(B[y], d); }); }
    uint32_t c; { std::lock_guard<std::mutex> g(this->m); c = nodes.size(); nodes.push_back({}); nodes.push_back({}); } nodes[node].child = c;
    #pragma omp task if (n > 4096)
    go(c, a, m - a);
    go(c + 1, m, a + n - m);
    #pragma omp taskwait
  }
  template <class F> void leaves(F f) const { for (const Node& q : nodes) if (q.child < 0 && q.n) f(q); }
};
