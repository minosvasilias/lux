// Wide light tree: the tree over all lamps (LNode) with four children side by side, packed into one line of the card's memory. See live_ltree.h.
#pragma once
#ifndef LWK
#define LWK 4
#endif
struct LKid { uint16_t c[3], r; uint32_t ax; float phi; uint32_t id, n; };      // middle and radius in steps of the node, main direction (12 + 12 bits) and spread (8 bits), power; id: which node, or 1 << 31 | which lamp; ~0: none
struct alignas(16) LWide { float3 o; float step; LKid k[LWK]; uint32_t up, pad[3]; };      // up: parent * 8 + which of its children this is; ~0 at the top
// The same tree in half the bytes: walking it is held up by how much memory has to be read, not by arithmetic. Places in 1/255 of the node, power as a share of the strongest child, children side by side so that one number finds them all.
struct alignas(16) LPack { float3 o; float step; uint8_t c[4][4]; int8_t ax[4][4]; uint16_t phi[4]; uint32_t base, lbase; };      // c: middle and radius; ax: main direction and cosine of the spread (-128: all ways); base: 4 bits, which children are nodes, 28 bits, where they begin; lbase: where the others begin in lpm (lamp numbers)
