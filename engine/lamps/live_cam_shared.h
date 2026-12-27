// A path that waits for its next ray (live_cam.cuh). u: the number its choices come out of; lam: its wavelength once glass has split its colours; xw: two half floats, brightness of what its look has found so far, and how much of the pixel it stands for
struct LQ { float3 o, d, T; float path, cone, u, lam; uint32_t r, fl, px, xw; };
