// What the learned reconstruction (net.h) is told about a picture: its light kept apart by the way it came, and what the first two surfaces are like. Sums over a pixel's looks, NLAY float4 a pixel in P.lay:
//  0 A: matte surfaces seen straight (also through panes and water), light of the lamp aimed at; w: sum of its squared brightness      13 G: the same, what the surroundings send (one gathering ray a look); w: squares
//  1 the colour that A and G were multiplied by, so that A / this is the light that falls there; w: how many looks met something matte
//  2 B: large lamps, sky and haze seen straight; w: squares
//  Light by way of a reflection or through glass is kept white where glass splits it into colours (layer 16), and in three parts:
//  14 D: from the matte surface seen there; w: squares      9 the colour D was multiplied by; w: log2 of the length of the way there      10 the normal of that surface; w: how often there was one
//  (single bright looks of D and H are shared out over 4 and 5 like those of C)
//  15 H: lamps aimed at from a coat or rough metal seen straight; w: squares
//  3-5 C: the rest: lamps, sky and haze. Single bright looks are shared out by their brightness (after Zirr, Hanika, Dachsbacher 2018): about 1, 16, 256 and more; w: squares of the first, counts of the others
//  6 share of the light that the first shiny surface should give back, on average; w: how many looks ended on a lamp      7 the share as this pixel's looks happened to choose it: so H / 7 * 6 has less noise than H
//  8 normal of the first surface that is not a pane; w: log2 of its distance      11 roughness of the first surface; is it glass, metal, water      12.w looks
//  16 colours that glass made of white light, times brightness; w: brightness      17 (only for files) C + D + H in their colours
FN void layAdd(const uint px, int l, float3 a, float w) { float* o = (float*)(P.lay + (size_t)l * P.w * P.h + px); if (a.x != 0) atomicAdd(o, a.x); if (a.y != 0) atomicAdd(o + 1, a.y); if (a.z != 0) atomicAdd(o + 2, a.z); if (w != 0) atomicAdd(o + 3, w); }      // several threads may work on one pixel
template <class F> FN void layShare(float3 C, float l0, F put) {      // bright looks apart
  float w0 = 1, w1 = 0, w2 = 0; if (l0 > 256) { w0 = 0; w2 = 1; } else if (l0 > 16) { w0 = 0; w1 = (16 / l0 - 1 / 16.f) * (16 / 15.f); w2 = 1 - w1; } else if (l0 > 1) { w0 = (1 / l0 - 1 / 16.f) * (16 / 15.f); w1 = 1 - w0; }
  if (w0 > 0) put(3, C * w0, l0 * l0 * w0 * w0); if (w1 > 0) put(4, C * w1, w1); if (w2 > 0) put(5, C * w2, w2);
}
FN void layBent(const uint px, float3 L, float3 M, float3 S, int one = 14) {      // light that came by way of a reflection or glass, still white. M: the part from a matte surface (one = 14) or of an aimed lamp (15); S: the colour glass gives it
  if (!finite3(L) || !finite3(M)) return; const float3 C = clampf(L - M, 1e5f); M = clampf(M, 1e5f); { const float3 x = L - (C + M); if (x.x + x.y + x.z > 1) { float* o = (float*)(P.wd.over + px); atomicAdd(o, S.x * x.x); atomicAdd(o + 1, S.y * x.y); atomicAdd(o + 2, S.z * x.z); } }      /* what lies above goes to over: it is so rare that only wildKin can give it back, to all blocks of a kind */ const float c = lum(C), m = lum(M), l = c + m; if (!(l > 0)) return;
  if (c > 0) layShare(C, c, [&](int i, float3 a, float w) { layAdd(px, i, a, w); }); if (m > 0) { layShare(M, m, [&](int i, float3 a, float w) { layAdd(px, i == 3 ? one : i, a, w); }); } const float w = fminf(l, 16.f); layAdd(px, 16, S * w, w); if (P.nlay > 17) layAdd(px, 17, S * (C + M), 0);
}
