// Host side of the camera of single pictures (live_cam.cuh, kernels_live_cam.cu)
uint32_t lampList(const Params&, uint32_t*, uint32_t*); uint32_t camPlan(int, int, const float4*, const float4*, float*, double*, double, float, float, int, float, float, float, float, const float*, int, uint32_t, uint32_t*, uint32_t, uint32_t*, uint32_t*); void addLamps(int, const float4*, float4*, int); void camChroma(int, int, float4*, const float4*, const float4*, float4*, int, float);
struct StillCam {
  Lux& L; Args& a; Params& P; int W, H; uint32_t *cnt; double looks = 0, paths = 0;
  StillCam(Lux& l, Args& a, int w, int h) : L(l), a(a), P(l.P), W(w), H(h) {
    P.lcopt = a.n("lcopt", 0); P.lcr = a.n("lcr", P.rspec); P.lcf = a.n("lcf", P.rspecF); P.lcq = a.n("lcq", 2); P.lcq0 = a.n("lcq0", 1e6); P.lcrr = a.n("lcrr", 1); P.lcgo = a.n("lcgo", 2); P.lchz = a.n("lchz", 4); P.lcx = a.n("lcx", 50); P.lcthr = a.n("lcthr", 2); P.lcrays = a.n("lcrays", 4);
    const float3 r = P.cam.r, u = P.cam.u, z = norm(cross(u, r)); const float k2 = dot(r, r); P.lcz = z; P.lcax = r * (W * .5f / k2); P.lcay = u * (W * .5f / k2); P.lcox = W * .5f - dot(P.cam.f, P.lcax); P.lcoy = H * .5f - dot(P.cam.f, P.lcay); P.lcpf = W * .5f / sqrtf(k2);
    P.lqcap = (uint32_t)(a.n("lqcap", 16) * (1 << 20)); P.lq = gpu<LQ>(P.lqcap); P.lqn = gpu<uint32_t>(1024); P.lqp = a.n("lqparts", 64); P.lqw = 0; cnt = gpu<uint32_t>(4); P.white = gpu<float4>((size_t)W * H); zero(P.white, (size_t)W * H); P.lcp = gpu<float>((size_t)W * H); zero(P.lcp, (size_t)W * H); P.lcd = nullptr; if (a.n("dump", 0)) { P.lcd = gpu<float4>((size_t)W * H); zero(P.lcd, (size_t)W * H); }
  }
  // Looks through every pixel (list = null), or m portions of a list. No launch may start more paths than the list of paths can hold, and every look starts at most one.
  void go(int spp, uint32_t* list, uint32_t m, bool reg = false) {
    const uint32_t n = list ? m : W * H; if (list) { const uint32_t most = P.lqcap / spp; for (uint32_t i = 0; i < n; i += most) one(spp, list + i, std::min(most, n - i), reg); return; } const int most = std::max(1, (int)(P.lqcap / n)), b0 = P.sppBase; for (int i = 0; i < spp; i += most) { P.sppBase = b0 + i; one(std::min(most, spp - i), nullptr, 0, reg); } P.sppBase = b0;
  }
  void one(int spp, uint32_t* list, uint32_t m, bool reg) {
    P.spp = spp; P.plist = list; zero(P.lqn, 1024); if (list) L.launch(reg ? "cfirstr" : "cfirst", m, 1); else L.launch(reg ? "cfirstr" : "cfirst", W, H); uint32_t q = 0, top = 0, c[1024]; CU(cudaMemcpy(c, P.lqn, 4096, cudaMemcpyDeviceToHost)); for (uint32_t p = 0; p < P.lqp; p++) { const uint32_t m = std::min(c[p * 16], P.lqcap / P.lqp); q += m; top = std::max(top, m); } looks += (double)spp * (list ? m : W * H); paths += q; if (q) { P.lqw = P.lqp > 1 ? top : 0; L.launch(reg ? "cnextr" : "cnext", P.lqw ? P.lqw * P.lqp : q, 1); } P.plist = nullptr;
  }
  // dump=1: everything the picture was made of, for studies on the processor: raw sums, albedo, normals and squares, the study buffer, lamps, the denoised picture
  void dump(const std::string& f, const float4* den) { FILE* o = fopen(f.c_str(), "wb"); std::vector<float4> h((size_t)W * H); for (const float4* p : {(const float4*)P.accum, (const float4*)P.albedo, (const float4*)P.normal, (const float4*)P.lcd, (const float4*)P.lamps, den}) { if (p) CU(cudaMemcpy(h.data(), p, h.size() * 16, cudaMemcpyDeviceToHost)); else std::fill(h.begin(), h.end(), float4{}); fwrite(h.data(), 16, h.size(), o); } fclose(o); }
  void find(int looks) { P.sppBase = 0; go(looks, nullptr, 0, true); }      // which light patches will the picture ask for?
  void lamps() { P.lamps = nullptr; if (!(P.lcthr > 0) || !P.nflames) { P.lcthr = 0; return; } P.lamps = gpu<float4>((size_t)W * H); zero(P.lamps, (size_t)W * H); uint32_t* l = gpu<uint32_t>(P.nflames); const uint32_t n = lampList(P, l, cnt); P.plist = l; if (n) L.launch("clamp", n, 1); P.plist = nullptr; if (a.n("stats", 0) || a.n("say", 0)) printf("  %u of %d lamps drawn from the list\n", n, P.nflames); }
  // spp: looks per pixel on average. The first ones go everywhere, the rest where the picture is still restless.
  void shoot(double spp) {
    P.lcn = gpu<uint32_t>((size_t)W * H); const size_t N = (size_t)W * H; const int first = std::min(spp, a.n("pilot", 16)), unit = a.n("unit", 8), R = a.n("rounds2", 2); P.sppBase = 0; go(first, nullptr, 0); double left = (spp - first) * N; if (left <= 0) return;
    const uint32_t cap = (uint32_t)(left / unit * 1.3) + (uint32_t)N; uint32_t* list = gpu<uint32_t>(cap); float* e = gpu<float>(N); double* sum = gpu<double>(32); P.sppBase = 0;
    for (int i = 0; i < R; i++) { const double now = i == R - 1 ? left : left * a.n("part", .3); const uint32_t m = camPlan(W, H, P.accum, P.normal, e, sum, now, a.n("nmin", 0), a.n("nmax", 4000), a.n("nrad", 3), a.n("nown", 0), a.n("nlift", .002), a.n("npow", .7), a.n("ncost", 3), P.lcp, unit, 31 * i + 977 * P.pseed, list, cap, cnt, P.lcn); if (m) go(unit, list, m); left -= (double)m * unit; }
  }
};
