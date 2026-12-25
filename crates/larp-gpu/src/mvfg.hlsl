// mvfg.hlsl - larp's own frame generation from the title's motion vectors and depth (crate::mvfg). Ported from the
// PS5 frame generator of the same title (ps5-mvfg fork, native/m3b3/mvfg.comp); the rules and their numbers were tuned
// there against real frames. One source, compiled once per pass with PASS defined.
//
// Convention: motion vectors in render pixels after the title's scale, pointing from frame B (the newer, t = 1) to
// frame A (the older, t = 0): A(p + m(p)) = B(p). Depth is kept as rz, 1 at the near plane and 0 at the far one
// (the title's own depth where it is inverted, else 1 - depth), so "farther" is "smaller" in every comparison.
//
// passes: 1 prep (B's motion dilated by nearest depth), 0 clear (keys and level 0, before each generated frame),
// 2 scatter keys (B's texels to time t, 2x2 footprint, the nearest wins), 3 scatter motion (the winners),
// 4 pyramid down (farthest valid child), 5 pyramid up (holes take the parent), 6 resolve at the picture's size;
// 7 the title's interface put back over a frame generated from pictures without it (crate::mvfg::interface).

cbuffer Constants : register(b0)
{
    uint2 rsz;      // the size of B's motion and depth in use (render pixels)
    uint2 rszA;     // A's
    uint2 osz;      // the picture's size
    float2 vscale;  // B's motion vectors to render pixels
    float2 vscaleA; // A's
    float t;        // this generated frame's time, 0 (A) to 1 (B)
    uint level;     // passes 4 and 5: the finer level of the two
    uint flags;
    float nearp;    // the near and far plane distances
    float farp;
    uint pad0;
};

// HDR, defined with PASS: true where the picture is linear scRGB (half float), not display-encoded.
// flags
#define F_DEPTH_INVERTED 1u
#define F_SHOW_B 4u    // no history (first frame, reset): the generated frame is B
#define F_NOGAP 8u
#define F_NOEDGE 16u
#define F_NOSHADE 32u
#define F_NOCORE 64u
#define F_MVFLIP 256u  // the title's vectors point the other way
#define F_NOFINISH 512u
#define F_NOSTILL 1024u
#define F_NOFRINGE 0x80000000u

Texture2D<float4> frameA : register(t0);
Texture2D<float4> frameB : register(t1);
Texture2D<float4> depthB : register(t2);
Texture2D<float4> mvB : register(t3);
Texture2D<float4> depthA : register(t4);
Texture2D<float4> mvA : register(t5);
Texture2D<float4> softA_ : register(t6); // the two pictures softened, half their size (4x4 of their texels), encoded
Texture2D<float4> softB_ : register(t7);
Texture2D<float4> wideA_ : register(t8); // more so, an eighth
Texture2D<float4> wideB_ : register(t9);
RWTexture2D<float4> dil : register(u0);
RWBuffer<uint> keys : register(u1);
RWTexture2D<float4> lvl[7] : register(u2);
RWTexture2D<float4> outImg : register(u9);
RWTexture2D<float4> rough : register(u10); // the generated frame before pass 10; alpha: at an edge of the motion
RWTexture2D<float4> softOut : register(u11);
RWTexture2D<float4> wideOut : register(u12);
RWTexture2D<float4> dilA : register(u13); // the frame before's dil
SamplerState linearClamp : register(s0);

float rz_of(float d) { return (flags & F_DEPTH_INVERTED) != 0u ? d : 1.0 - d; }
float meters(float rz)
{
    const float n = min(nearp, farp), f = max(nearp, farp);
    const float far_inf = n / max(rz, 1e-9);
    const float finite = n * f / (n + max(rz, 0.0) * (f - n));
    return rz <= 0.0 ? 1e5 : ((f > 1e6 || f <= n) ? far_inf : finite);
}
float2 mv_of(Texture2D<float4> tex, int2 q, float2 s)
{
    const float2 m = tex.Load(int3(q, 0)).xy * s;
    return (flags & F_MVFLIP) != 0u ? -m : m;
}
float rzB(int2 q) { return rz_of(depthB.Load(int3(clamp(q, int2(0, 0), int2(rsz) - 1), 0)).x); }
float rzA(int2 q) { return rz_of(depthA.Load(int3(clamp(q, int2(0, 0), int2(rszA) - 1), 0)).x); }
float2 mB(int2 q) { return mv_of(mvB, clamp(q, int2(0, 0), int2(rsz) - 1), vscale); }
float2 mA(int2 q) { return mv_of(mvA, clamp(q, int2(0, 0), int2(rszA) - 1), vscaleA); }

#if PASS == 1 // ---------------- prep: dilate B's motion by nearest depth ----------------
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    const int2 o = int2(id.xy);
    if (o.x >= int(rsz.x) || o.y >= int(rsz.y))
        return;
    float bd = -1.0;
    float2 bm = float2(0.0, 0.0);
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
        {
            const int2 q = o + int2(dx, dy);
            const float d = rzB(q);
            if (d > bd)
            {
                bd = d;
                bm = mB(q);
            }
        }
    // An object's edge texels carry a mix of its motion and the background's; they scattered half-way into the gap
    // beside it as a streak in the object's color. Where something clearly farther is within 2 texels, take, of the
    // texels about as near as the nearest, the one whose motion differs most from that farther thing's.
    if (bd > 0.0 && (flags & F_NOEDGE) == 0u)
    {
        const int2 DIRS[8] = { int2(1, 0), int2(1, 1), int2(0, 1), int2(-1, 1), int2(-1, 0), int2(-1, -1), int2(0, -1), int2(1, -1) };
        float2 ms[17];
        float ds[17];
        float fd = 1e30;
        float2 fm = float2(0.0, 0.0);
        for (int i = 0; i < 17; ++i)
        {
            const int2 q = o + (i == 0 ? int2(0, 0) : DIRS[(i - 1) & 7] * (1 + ((i - 1) >> 3)));
            ms[i] = mB(q);
            ds[i] = rzB(q);
            if (i > 0 && max(ds[i], 0.0) < fd)
            {
                fd = max(ds[i], 0.0);
                fm = ms[i];
            }
        }
        const float zn = meters(bd), zf = meters(fd);
        if (zf > zn * 1.2 + 0.1)
        {
            float best = -1.0;
            for (int j = 0; j < 17; ++j)
                if (ds[j] > bd * 0.9)
                {
                    const float e = length(ms[j] - fm);
                    if (e > best)
                    {
                        best = e;
                        bm = ms[j];
                    }
                }
        }
    }
    dil[o] = float4(bm, max(bd, 0.0), 1.0);
}
#elif PASS == 0 // ---------------- clear: keys and level 0 ----------------
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    const int2 o = int2(id.xy);
    if (o.x >= int(rsz.x) || o.y >= int(rsz.y))
        return;
    keys[uint(o.y) * rsz.x + uint(o.x)] = 0u;
    lvl[0][o] = float4(0.0, 0.0, 0.0, 0.0);
}
#elif PASS == 2 || PASS == 3 // ---------------- scatter: B's texels to their place at time t ----------------
void splat(float2 pos, uint key, float4 v)
{
    const int2 f = int2(floor(pos));
    for (int j = 0; j < 4; ++j)
    {
        const int2 q = f + int2(j & 1, j >> 1);
        if (q.x < 0 || q.y < 0 || q.x >= int(rsz.x) || q.y >= int(rsz.y))
            continue;
        const uint i = uint(q.y) * rsz.x + uint(q.x);
#if PASS == 2
        uint was;
        InterlockedMax(keys[i], key, was);
#else
        if (keys[i] == key)
            lvl[0][q] = v;
#endif
    }
}
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    const int2 o = int2(id.xy);
    if (o.x >= int(rsz.x) || o.y >= int(rsz.y))
        return;
    const float4 v = dil[o];
    if (v.w < 0.5)
        return;
    // The nearest texel wins a place, at the depth it had at the time being generated (the road just behind a car has
    // come nearer since): depths within 5 % tie (log steps), and of those the slower texel wins - what stands still on
    // screen is what was in front.
    uint key = 1u; // the sky (depth 0) still counts
    if (v.z > 0.0)
    {
        float d = v.z;
        // its depth at the time being generated, between B's and A's where it lands there; where A shows something
        // nearer that moves otherwise, it was behind that
        const float2 sA = float2(rszA) / float2(rsz);
        const float2 at = (float2(o) + 0.5 + v.xy) * sA;
        if (all(at >= float2(0.0, 0.0)) && all(at < float2(rszA)))
        {
            const float4 a = dilA[int2(at)];
            if (length(a.xy - v.xy) < max(2.0, 0.25 * length(v.xy)))
                d = abs(a.z - d) < 0.3 * max(a.z, d) ? lerp(a.z, d, t) : d;
            else if (a.z > 1.1 * d)
                d = min(d, 0.95 * a.z);
        }
        const int q = max(int(floor((log2(d) + 40.0) * 14.2067)), 0); // 1 / log2(1.05)
        key = ((uint(q) << 8) | uint(255 - min(int(length(v.xy)), 255))) + 1u;
    }
    splat(float2(o) + (1.0 - t) * v.xy, key, float4(v.xy, v.z, 1.0));
}
#elif PASS == 4 // ---------------- pyramid down: each cell = its farthest valid child ----------------
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    uint sw, sh, dw, dh;
    lvl[level].GetDimensions(sw, sh);
    lvl[level + 1].GetDimensions(dw, dh);
    const int2 o = int2(id.xy);
    if (o.x >= int(dw) || o.y >= int(dh))
        return;
    float4 best = float4(0.0, 0.0, 0.0, 0.0);
    float bd = 1e30;
    for (int j = 0; j < 4; ++j)
    {
        const int2 q = o * 2 + int2(j & 1, j >> 1);
        if (q.x >= int(sw) || q.y >= int(sh))
            continue;
        const float4 v = lvl[level][q];
        if (v.w > 0.5 && v.z < bd)
        {
            bd = v.z;
            best = v;
        }
    }
    lvl[level + 1][o] = best;
}
#elif PASS == 5 // ---------------- pyramid up: a hole takes its parent ----------------
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    uint fw, fh, pw, ph;
    lvl[level].GetDimensions(fw, fh);
    lvl[level + 1].GetDimensions(pw, ph);
    const int2 o = int2(id.xy);
    if (o.x >= int(fw) || o.y >= int(fh))
        return;
    if (lvl[level][o].w > 0.5)
        return;
    const float4 p = lvl[level + 1][min(o / 2, int2(pw, ph) - 1)];
    if (p.w > 0.5)
        lvl[level][o] = float4(p.xyz, 1.0);
}
#elif PASS == 11 // ---------------- mark: what each cell of level 0 is, in its w ----------------
// 1: B's own; 0.75: the same at an edge of the motion (a gap or another depth next to it); 0.5: a gap, filled; 0.25: a
// gap no level filled. (Written over what the neighbors read: only w changes, and they do not read that.)
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    const int2 o = int2(id.xy);
    if (o.x >= int(rsz.x) || o.y >= int(rsz.y))
        return;
    const float4 v = lvl[0][o];
    if (keys[uint(o.y) * rsz.x + uint(o.x)] == 0u)
    {
        lvl[0][o] = float4(v.xyz, v.w < 0.2 ? 0.25 : 0.5);
        return;
    }
    bool edge = false;
    for (int k = 0; k < 4; ++k)
    {
        const int2 n = clamp(o + (k == 0 ? int2(1, 0) : k == 1 ? int2(-1, 0) : k == 2 ? int2(0, 1) : int2(0, -1)), int2(0, 0), int2(rsz) - 1);
        const float nz = lvl[0][n].z;
        edge = edge || keys[uint(n.y) * rsz.x + uint(n.x)] == 0u || abs(nz - v.z) > 0.15 * max(nz, v.z);
    }
    if (edge)
        lvl[0][o] = float4(v.xyz, 0.75);
}
#elif PASS == 6 || PASS == 8 || PASS == 9 || PASS == 10 // ---------------- resolve: the generated frame at time t ----------------
// Colors are worked on in "8-bit units", 0..255 of a display encoding (as stored for the title's 8-bit pictures, PQ
// for a linear HDR one), so every threshold means what it meant on the PS5.
float3 pq_encode(float3 lin)
{
    const float3 y = pow(max(lin * (80.0 / 10000.0), 0.0), 0.1593017578);
    return pow((0.8359375 + 18.8515625 * y) / (1.0 + 18.6875 * y), 78.84375);
}
float3 pq_decode(float3 e)
{
    const float3 p = pow(max(e, 0.0), 1.0 / 78.84375);
    return pow(max(p - 0.8359375, 0.0) / (18.8515625 - 18.6875 * p), 1.0 / 0.1593017578) * (10000.0 / 80.0);
}
float4 enc(float4 c) { return HDR ? float4(pq_encode(c.rgb) * 255.0, c.a) : c * 255.0; }
float4 fetch(Texture2D<float4> s, int2 q) { return enc(s.Load(int3(clamp(q, int2(0, 0), int2(osz) - 1), 0))); }
float4 bilinear(Texture2D<float4> s, float2 q) { return enc(s.SampleLevel(linearClamp, q / float2(osz), 0.0)); }
float3 lp5(Texture2D<float4> s, float2 q)
{
    const int2 c = int2(q);
    float3 a = float3(0.0, 0.0, 0.0);
    for (int k = 0; k < 5; ++k)
    {
        const int2 off = k == 0 ? int2(0, 0) : int2((k & 1) != 0 ? 8 : -8, k > 2 ? 8 : -8);
        a += fetch(s, c + off).rgb;
    }
    return a / 5.0;
}
float4 cubic(Texture2D<float4> s, float2 q)
{
    const float2 c = floor(q - 0.5) + 0.5, f = q - c;
    const float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f)), w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    const float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f);
    const float2 w12 = w1 + w2, q12 = c + w2 / w12, q0 = c - 1.0, q3 = c + 2.0;
    const float a = w12.x * w0.y, b = w0.x * w12.y, m = w12.x * w12.y, d = w3.x * w12.y, e = w12.x * w3.y;
    const float4 r = (bilinear(s, float2(q12.x, q0.y)) * a + bilinear(s, float2(q0.x, q12.y)) * b + bilinear(s, q12) * m
                    + bilinear(s, float2(q3.x, q12.y)) * d + bilinear(s, float2(q12.x, q3.y)) * e) / (a + b + m + d + e);
    const int2 i = int2(c);
    const float4 t0 = fetch(s, i), t1 = fetch(s, i + int2(1, 0)), t2 = fetch(s, i + int2(0, 1)), t3 = fetch(s, i + int2(1, 1));
    const float4 lo = min(min(t0, t1), min(t2, t3)), hi = max(max(t0, t1), max(t2, t3));
    const float4 room = 0.25 * (hi - lo);
    return clamp(r, lo - room, hi + room);
}
float most(float3 v) { return max(v.r, max(v.g, v.b)); }
float3 soft(Texture2D<float4> s, float2 q) { return s.SampleLevel(linearClamp, q / float2(osz), 0.0).rgb * 255.0; }
float4 out_of(float3 c, float a)
{
    if (HDR)
        return float4(pq_decode(c / 255.0), a);
    return float4(saturate(c / 255.0), a / 255.0);
}
#if PASS == 8 // the picture softened: each texel of half its size the mean of 4x4
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    const float2 q = 2.0 * float2(id.xy) + 1.0;
    const float3 a = bilinear(frameB, q + float2(-1.0, -1.0)).rgb + bilinear(frameB, q + float2(1.0, -1.0)).rgb
                   + bilinear(frameB, q + float2(-1.0, 1.0)).rgb + bilinear(frameB, q + float2(1.0, 1.0)).rgb;
    softOut[id.xy] = float4(a / (4.0 * 255.0), 1.0);
}
#elif PASS == 9 // and that one softened: each texel of an eighth the mean of 8x8 of the picture's
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    const float2 q = 8.0 * float2(id.xy) + 4.0;
    const float3 a = soft(softB_, q + float2(-2.0, -2.0)) + soft(softB_, q + float2(2.0, -2.0))
                   + soft(softB_, q + float2(-2.0, 2.0)) + soft(softB_, q + float2(2.0, 2.0));
    wideOut[id.xy] = float4(a / (4.0 * 255.0), 1.0);
}
#elif PASS == 10 // the last pass: at the motion's edges a texel unlike all around it is held within them
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    const int2 p = int2(id.xy);
    if (p.x >= int(osz.x) || p.y >= int(osz.y))
        return;
    float4 o = rough[p];
    [branch] if (o.a > 0.75 && (flags & F_NOFINISH) == 0u)
    {
        const float2 sc = float2(osz) / float2(rsz);
        const float z = lvl[0][clamp(int2(float2(p) / sc), int2(0, 0), int2(rsz) - 1)].z;
        float4 sum = float4(0.0, 0.0, 0.0, 0.0);
        for (int ring = 1; ring <= 3; ++ring)
            for (int k = 0; k < 8; ++k)
            {
                const int2 dir = int2(k < 3 ? -1 : k > 4 ? 1 : 0, k < 3 ? k - 1 : k == 3 ? -1 : k == 4 ? 1 : k - 6);
                const int2 n = p + dir * (2 * ring);
                if (any(n < int2(0, 0)) || any(n >= int2(osz)))
                    continue;
                const float4 c = rough[n];
                const float nz = lvl[0][clamp(int2(float2(n) / sc), int2(0, 0), int2(rsz) - 1)].z;
                if (c.a > 0.75 || nz > z * 1.25 + 1e-7)
                    continue;
                sum += float4(c.rgb, 1.0) / float(ring);
            }
        if (sum.a > 0.0)
            o.rgb = sum.rgb / sum.a;
    }
    else [branch] if (o.a > 0.25 && (flags & F_NOFINISH) == 0u)
    {
        float3 lo = 1e9, lo2 = 1e9, hi = -1e9, hi2 = -1e9;
        for (int k = 0; k < 9; ++k)
        {
            if (k == 4)
                continue;
            const float3 n = rough[clamp(p + int2(k % 3 - 1, k / 3 - 1), int2(0, 0), int2(osz) - 1)].rgb;
            lo2 = min(lo2, max(lo, n));
            lo = min(lo, n);
            hi2 = max(hi2, min(hi, n));
            hi = max(hi, n);
        }
        o.rgb = clamp(o.rgb, lo2, hi2);
    }
    outImg[p] = float4(o.rgb, frameB.Load(int3(p, 0)).a);
}
#else
// is a texel next to this one clearly nearer than zP? (a background sample taken right beside something nearer
// carries its color: soft edges)
bool near_edge(bool inA_, int2 q, float zP)
{
    // (dil's depth: the nearest of the 3x3 texels around)
    const float rz = inA_ ? dilA[clamp(q, int2(0, 0), int2(rszA) - 1)].z : dil[clamp(q, int2(0, 0), int2(rsz) - 1)].z;
    return meters(rz) < zP * 0.8 - 0.1;
}
// the same in A, two texels around
bool near_edge2(int2 q, float zP)
{
    return near_edge(true, q + int2(1, 1), zP) || near_edge(true, q + int2(-1, 1), zP) || near_edge(true, q + int2(1, -1), zP)
        || near_edge(true, q + int2(-1, -1), zP);
}
// is something within two texels of this one clearly nearer than zP, or than what is at the texel itself? (a background
// sample taken right beside something nearer carries its color: soft edges, that reach two texels)
bool beside_nearer(bool inA_, int2 q, float zP)
{
    const float zl = meters(inA_ ? rzA(q) : rzB(q));
    const float lim_z = max(zP * 0.8 - 0.1, min(zl, zP) * 0.92 - 0.05);
    [unroll] for (int k = 0; k < 4; ++k)
    {
        // (dil's depth: the nearest of the 3x3 texels around)
        const int2 n = q + int2((k & 1) != 0 ? 1 : -1, (k & 2) != 0 ? 1 : -1);
        const float rz = inA_ ? dilA[clamp(n, int2(0, 0), int2(rszA) - 1)].z : dil[clamp(n, int2(0, 0), int2(rsz) - 1)].z;
        if (meters(rz) < lim_z)
            return true;
    }
    return false;
}
// How much the two frames differ around a place, softened: x at the place itself on the screen (c), y where the motion
// takes it (qA in A, qB in B). What is fixed to the ground is alike in the second, what is fixed to the screen in the
// first. Four samples 10 px away on the diagonals and four of the wider means 20 px away beside, above and below,
// summed. (Eight of each told no more, for 0.14 ms more a frame.)
float2 around(float2 c, float2 qA, float2 qB)
{
    float2 d = float2(0.0, 0.0);
    [unroll] for (int k = 0; k < 4; ++k)
    {
        const float2 n = 7.0 * float2((k & 1) != 0 ? 1.0 : -1.0, (k & 2) != 0 ? 1.0 : -1.0);
        const float2 f = 20.0 * float2(k < 2 ? 2.0 * k - 1.0 : 0.0, k < 2 ? 0.0 : 2.0 * k - 5.0);
        d.x += most(abs(soft(softA_, c + n) - soft(softB_, c + n))) + most(abs(soft(wideA_, c + f) - soft(wideB_, c + f)));
        d.y += most(abs(soft(softA_, qA + n) - soft(softB_, qB + n))) + most(abs(soft(wideA_, qA + f) - soft(wideB_, qB + f)));
    }
    return 2.0 * d;
}
// Is a place lit and another in the shadow, in both frames? (SA, SB: the first in A and in B; TA, TB: the second)
float other_light(float3 SA, float3 SB, float3 TA, float3 TB)
{
    const float a = most(SA), b = most(SB), c = most(TA), d = most(TB);
    const float lit = min(a, b), dark = max(c, d), lit2 = min(c, d), dark2 = max(a, b);
    return max(saturate((lit - 1.4 * dark - 8.0) / (0.3 * dark + 4.0)), saturate((lit2 - 1.4 * dark2 - 8.0) / (0.3 * dark2 + 4.0)));
}
// Does the light between two places of the screen stay there from A to B (the car's shadow), rather than move with the
// ground (a palm's)? Points between them and beside each, lit or not in one frame as in the other. 1: yes.
float stays_on_screen(float2 c, float2 q)
{
    const float a = min(most(soft(softA_, c)), most(soft(softB_, c))), b = min(most(soft(softA_, q)), most(soft(softB_, q)));
    const float dark = min(a, b), room = max(abs(a - b), 1.0);
    const float2 d = q - c, side = 24.0 * normalize(float2(-d.y, d.x) + 1e-3);
    float moved = 0.0;
    [unroll] for (int k = 0; k < 9; ++k)
    {
        const float2 n = k < 5 ? c + d * (float(k + 1) / 6.0) : (k < 7 ? c : q) + ((k & 1) != 0 ? side : -side);
        const float xA = saturate((most(soft(softA_, n)) - dark) / room), xB = saturate((most(soft(softB_, n)) - dark) / room);
        moved += saturate(3.0 * abs(xA - xB) - 1.6);
    }
    return saturate(1.5 - moved);
}
// Is a place (q) on the edge of a shadow that stays on the screen, seen from another (c)? What is toward it is brighter,
// or what is past it darker, in both frames.
float on_an_edge(float2 c, float2 q)
{
    const float2 d = 12.0 * normalize(q - c + 1e-3);
    const float at = min(most(soft(softA_, q)), most(soft(softB_, q)));
    const float a = min(most(soft(softA_, q - d)), most(soft(softB_, q - d))), b = min(most(soft(softA_, q + d)), most(soft(softB_, q + d)));
    const float lo = min(a, b), hi = max(a, b);
    return saturate(max((hi - 1.25 * at - 4.0) / (0.2 * at + 2.0), (0.8 * at - 4.0 - lo) / (0.2 * at + 2.0)));
}
// do both frames show the ground at that place of the screen? (z: how far it is here)
float at_same_depth(float2 q, float z)
{
    const int2 iA = clamp(int2(q * float2(rszA) / float2(osz)), int2(0, 0), int2(rszA) - 1);
    const int2 iB = clamp(int2(q * float2(rsz) / float2(osz)), int2(0, 0), int2(rsz) - 1);
    const float a = meters(rzA(iA)), b = meters(rzB(iB));
    return saturate(2.0 - abs(a - b) / (0.05 * a + 0.1)) * saturate(2.0 - abs(a - z) / (0.3 * z + 0.5));
}
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    const int2 p = int2(id.xy);
    if (p.x >= int(osz.x) || p.y >= int(osz.y))
        return;
    if ((flags & F_SHOW_B) != 0u)
    {
        rough[p] = float4(frameB.Load(int3(p, 0)).rgb, 0.0);
        return;
    }
    const float2 sc = float2(osz) / float2(rsz);
    const float2 scA = float2(osz) / float2(rszA);
    const int2 r = clamp(int2(float2(p) / sc), int2(0, 0), int2(rsz) - 1);
    float4 v = lvl[0][r];
    // no motion found at any pyramid level (a band wider than the coarsest cell where the scene enters the frame while
    // turning): B's own motion here
    const bool hole = v.w < 0.6, beside = v.w < 0.9;
    if (v.w < 0.4)
        v = float4(mB(r), rzB(r), 0.5);
    // A gap because B's part has left the frame, not because something covers it (at speed: a line and a box along the
    // bottom and right): B's own motion continued past the frame edge, followed back to the last place inside the frame.
    bool offB = false;
    [branch] if (hole && (flags & F_NOCORE) == 0u)
    {
        float2 M = v.xy;
        const float2 pr = (float2(p) + 0.5) / sc, rlim = float2(rsz);
        [loop] for (int it = 0; it < 4 && !offB; ++it)
        {
            const float2 d = (1.0 - t) * M;
            float2 q = pr - d;
            const bool out_ = !(all(q >= float2(0.0, 0.0)) && all(q < rlim));
            if (out_)
            {
                float s = 1.0;
                if (q.x < 0.5)
                    s = min(s, (pr.x - 0.5) / max(d.x, 1e-3));
                if (q.x > rlim.x - 0.5)
                    s = min(s, (pr.x - (rlim.x - 0.5)) / min(d.x, -1e-3));
                if (q.y < 0.5)
                    s = min(s, (pr.y - 0.5) / max(d.y, 1e-3));
                if (q.y > rlim.y - 0.5)
                    s = min(s, (pr.y - (rlim.y - 0.5)) / min(d.y, -1e-3));
                q = pr - max(s, 0.0) * d;
            }
            const int2 iq = clamp(int2(q), int2(0, 0), int2(rsz) - 1);
            const float2 n = mB(iq);
            if (out_ && length(n - M) < 0.25 * length(M) + 2.0)
            {
                offB = true;
                v.xyz = float3(n, rzB(iq));
            }
            M = n;
        }
    }
    // A gap (nothing of B lands here: it was hidden in B, so it is background). The pyramid's fill often hands it the
    // motion of the object that left, a block-shaped ghost beside the character on camera turns. Candidates: that fill,
    // then A's own motion followed to this place; a candidate is valid when A, where it lands, moves the way it
    // assumes; of the valid ones the farthest wins.
    bool lost = false; // no motion of the gap's checks out in A
    [branch] if (hole && !offB && (flags & F_NOGAP) == 0u)
    {
        float3 best = v.xyz, near_ = v.xyz;
        float best_z = -1.0, best_e = 1e30, near_r = 1e30;
        float2 cm = v.xy;
        // The places around it first (what the gap's surroundings do, the same for all of the gap: a choice texel by
        // texel jumped between motions, dots in the sky beside a palm), then A's own motion followed from the fill.
        [loop] for (int it = 0; it < 21; ++it)
        {
            if (it < 16)
            {
                const int k = it & 7, far_ = it < 8 ? 4 : 11;
                const int2 dir = int2(k < 3 ? -1 : k > 4 ? 1 : 0, k < 3 ? k - 1 : k == 3 ? -1 : k == 4 ? 1 : k - 6);
                const int2 n = r + dir * far_;
                if (any(n < int2(0, 0)) || any(n >= int2(rsz)))
                    continue;
                cm = lvl[0][n].xy;
            }
            else if (it == 16)
                cm = v.xy;
            const float2 q = ((float2(p) + 0.5) / sc + t * cm) * (sc / scA);
            const bool in_ = all(q >= float2(0.0, 0.0)) && all(q < float2(rszA));
            const int2 iq = clamp(int2(q), int2(0, 0), int2(rszA) - 1);
            const float2 am = mA(iq);
            const float ad = rzA(iq);
            const float rr = length(am - cm);
            if (in_ && rr < near_r)
            {
                near_r = rr;
                near_ = float3(cm, ad);
            }
            const float z = meters(ad);
            // the farthest; of those about as far, the motion that fits A best
            if (in_ && rr < max(2.0, 0.25 * length(cm)) && (z > best_z * 1.1 || (z > best_z * 0.9 && rr < best_e)))
            {
                best_z = z;
                best_e = rr;
                best = float3(cm, ad);
            }
            if (it >= 16)
                cm = am;
        }
        lost = best_z < 0.0;
        v.xyz = lost ? near_ : best;
    }
    const float2 m = v.xy * sc;
    const float2 c = float2(p) + 0.5;
    const float2 qA = c + t * m;
    const float2 qB = c - (1.0 - t) * m;
    const float4 cA = cubic(frameA, qA);
    const float4 cB = cubic(frameB, qB);
    const float2 lim = float2(osz);
    const bool inA = all(qA >= float2(0.0, 0.0)) && all(qA < lim);
    const bool inB = all(qB >= float2(0.0, 0.0)) && all(qB < lim);
    bool visA = inA;
    float softA = 1.0; // A's share, lowered step by step as A's own motion disagrees (a hard switch showed as outlines)
    float2 mA_land = float2(1e4, 1e4); // A's own motion where the A sample lands (unknown: huge)
    const bool visB0 = !hole && inB;
    if (visA)
    {
        // is the point hidden in A by something nearer, or did A show something much farther there?
        const int2 ra = clamp(int2(qA / scA), int2(0, 0), int2(rszA) - 1);
        mA_land = mA(ra);
        const float zA = meters(rzA(ra)), zP = meters(v.z);
        // the far limit grows with the motion: a road rushing at the camera is 2-3 m farther in A than in B
        const float far_k = (flags & F_NOCORE) == 0u ? length(m) / 150.0 : 0.0;
        visA = zA > zP * 0.97 - 0.05 && zA < zP * (1.3 + far_k) + 1.0;
        // a car's bumper and the road under it are almost equally far: compare A's own motion there too
        if (visA && visB0)
        {
            const float lim_m = max(4.0, 0.6 * length(v.xy));
            softA = 1.0 - saturate((length(mA_land - v.xy) - lim_m) / (0.5 * lim_m));
        }
    }
    const float dA0 = rzA(int2(float2(p) / scA));
    bool visB = visB0;
    // the character's outline as a hairline in the sky on both sides on camera turns: one sample lands right beside
    // the character in its frame and carries the soft edge; the other frame has a clean sample: use that one alone
    if (visA && visB && (flags & F_NOFRINGE) == 0u)
    {
        const float zE = meters(v.z);
        // (the finer test only where the two samples show two things)
        const bool two = most(abs(cA.rgb - cB.rgb)) > 24.0;
        bool eA = near_edge(true, int2(qA / scA), zE);
        bool eB = near_edge(false, int2(qB / sc), zE);
        [branch] if (two)
        {
            eA = eA || beside_nearer(true, int2(qA / scA), zE);
            eB = eB || beside_nearer(false, int2(qB / sc), zE);
        }
        if (eA && !eB)
            visA = false;
        else if (eB && !eA)
            visB = false;
    }
    // near the edge of the frame a sample fades out, so the line where one frame stops having the scene does not show
    const float few = (flags & F_NOCORE) == 0u ? 200.0 : 48.0;
    const float fA = saturate(min(min(qA.x, lim.x - qA.x), min(qA.y, lim.y - qA.y)) / few);
    const float fB = saturate(min(min(qB.x, lim.x - qB.x), min(qB.y, lim.y - qB.y)) / few);
    const float nearer = (1.0 - t) * (1.0 - t) / ((1.0 - t) * (1.0 - t) + t * t);
    const float shA = visA ? nearer * softA * max(fA, 0.02) : 0.0;
    const float shB = visB ? (1.0 - nearer) * max(fB, 0.02) : 0.0;
    // neither usable: if only one of the two samples is inside the frame, take that one
    const float wNone = inA != inB ? (inA ? 1.0 : 0.0) : 1.0 - t;
    const float wA = (shA + shB) > 0.0 ? shA / (shA + shB) : wNone;
    float4 o = cA * wA + cB * (1.0 - wA);
    const float4 a0 = fetch(frameA, p), b0 = fetch(frameB, p);
    const float3 dd = abs(a0.rgb - b0.rgb);
    const float du = max(dd.r, max(dd.g, dd.b));
    // Two things the vectors do not tell, from the two pictures softened (the road's grain is no change of light), at
    // this place on the screen (SA, SB; wider VA, VB) and where the motion takes it (LA, LB; WA, WB).
    bool kept = false; // the place itself taken for the second
    [branch] if (inA || inB)
    {
        const float zP = meters(v.z), zA0 = meters(dA0), zB0 = meters(rzB(r));
        const float same = (flags & F_NOSHADE) != 0u ? 0.0 : saturate(2.0 - max(abs(zA0 - zP), abs(zB0 - zP)) / (0.1 * zP + 0.15));
        const bool goes = (flags & F_NOSTILL) == 0u && dot(m, m) > 4.0;
        [branch] if (same > 0.0 || goes)
        {
            const float3 SA = soft(softA_, c), SB = soft(softB_, c), LA = soft(softA_, qA), LB = soft(softB_, qB);
            const float3 VA = soft(wideA_, c), VB = soft(wideB_, c), WA = soft(wideA_, qA), WB = soft(wideB_, qB);
            const float3 L = lerp(SA, SB, t), WL = lerp(VA, VB, t);
            // how far each moved sample's light is from this place's (the wider means too: a sample just inside the
            // shadow's edge has the edge's own dark rim), and the two from each other
            const float eA = max(most(abs(LA - L)), 0.6 * most(abs(WA - WL))), eB = max(most(abs(LB - L)), 0.6 * most(abs(WB - WL)));
            const float eAB = max(most(abs(LA - LB)), 0.6 * most(abs(WA - WB)));
            const float place = most(abs(SA - SB));
            // what counts as another light, in proportion to the brightness (the road's grain is too)
            const float least = 1.5 + 0.075 * max(most(L), max(visA ? most(LA) : 0.0, visB ? most(LB) : 0.0));
            // 1. Light that stays in place on screen while the ground under it moves (the car's shadow): the title's
            // motion is the ground's, so of a piece of road one frame shows it lit and the other in the shadow. Where
            // they differ and this place is of the same ground and as bright in both frames, the light is this place's:
            // the sample already in that light is taken, and what is left is scaled.
            // (two samples alike: the ground is lit as it moves, whatever is at this place: a painted line)
            const float e = visA && visB ? eAB : max(visA ? eA : 0.0, visB ? eB : 0.0);
            const float d1 = visA && visB ? most(abs(VA - VB)) : max(most(abs(VA - VB)), place);
            float k = same * saturate((e - least) / least) * saturate(2.0 - 3.0 * d1 / max(e, 1.0));
            // 0. The same light seen from where the sample was taken: a place that both frames show dark (in the car's
            // shadow, that stays on the screen) for a place that both show lit, or the other way, whatever is painted on
            // the ground: that sample is in the wrong light. The other one alone if it is in the right one; with a single
            // sample (the ground entering at the bottom of the screen), it is brought to this place's light.
            float wrong = 0.0;
            [branch] if (same > 0.0 && goes && max(visA ? eA : 0.0, visB ? eB : 0.0) > least)
            {
                const float3 XA = soft(softB_, qA), XB = soft(softA_, qB);
                const float bA = visA ? same * other_light(SA, SB, LA, XA) * at_same_depth(qA, zP) : 0.0;
                const float bB = visB ? same * other_light(SA, SB, LB, XB) * at_same_depth(qB, zP) : 0.0;
                const float3 here = min(SA, SB) + 3.0;
                if (visA && visB)
                {
                    // (both in another light than this place: the ground's own, a palm's shadow)
                    // (what 1 and 2 below know better they do over it)
                    o.rgb = lerp(o.rgb, bA > bB ? cB.rgb : cA.rgb, abs(bA - bB));
                }
                else if (visA || visB)
                {
                    // (the wider means tell the shadow's soft edge, too little darker by itself)
                    const float2 q = visA ? qA : qB;
                    const float3 WX = visA ? soft(wideB_, q) : soft(wideA_, q);
                    wrong = max(max(bA, bB), same * other_light(VA, VB, visA ? WA : WB, WX) * at_same_depth(q, zP));
                    [branch] if (wrong > 0.0)
                        wrong *= stays_on_screen(c, q);
                    float3 lit = visA ? cA.rgb * here / (min(LA, XA) + 3.0) : cB.rgb * here / (min(LB, XB) + 3.0);
                    // what gets brighter than white is white, not the sun's color
                    lit = min(lerp(lit, most(lit), saturate(most(lit) / 120.0 - 2.0)), 244.0);
                    // plain ground: this place's own grain rather than that of a sample brightened three times
                    const float3 as_lit = (visA ? LA : LB) * here / (min(visA ? LA : LB, visA ? XA : XB) + 3.0);
                    const float plain = saturate(2.0 - most(abs(as_lit - L)) / least) * saturate(2.0 - place / least);
                    // (nor one taken on the shadow's own edge: too bright already for that, dots along a line)
                    // (nor what is almost black: at night there is no color left in it to brighten)
                    const float black = saturate(2.0 - most(min(visA ? LA : LB, visA ? XA : XB)) / 10.0);
                    lit = lerp(lit, t < 0.5 ? a0.rgb : b0.rgb, max(max(plain, black), on_an_edge(c, q)));
                    o.rgb = lerp(o.rgb, lit, wrong);
                }
                k *= 1.0 - wrong;
            }
            // 2. What stays in place on the screen while its vectors go elsewhere: the outline of that shadow, and of
            // the car's wheels (their vectors are the tread's, rolling). Both frames show the same thing at this place
            // and around it, the two moved samples and what is around them do not agree with each other, and neither
            // is what the place shows: the place itself. (Something that passed between the frames - a line of the
            // road, a pole - is alike in the two moved samples; where the generated picture has something nearer, it
            // stays.)
            const float off = min(visA ? eA : 255.0, visB ? eB : 255.0);
            const float zn = min(zA0, zB0);
            const float need = goes && wrong < 0.5 && zP > zn * 0.9 - 0.1
                ? saturate(2.0 * off / least - 1.0) * saturate(2.0 - abs(zA0 - zB0) / (0.03 * zn + 0.05)) * saturate(2.0 - 2.0 * place / least)
                : 0.0;
            [branch] if (k > 0.0 || need > 0.0)
            {
                const float2 d = (flags & F_NOSTILL) == 0u ? around(c, qA, qB) : float2(0.0, 1e3);
                // (a shadow that lies still on the ground - a palm's - is alike where the motion takes it, all around)
                k *= saturate((d.y - d.x) / (2.0 * least));
                [branch] if (k > 0.0)
                {
                    const float pA = visA ? eB * eB + 1.0 : 0.0, pB = visB ? eA * eA + 1.0 : 0.0;
                    const float w = pA + pB > 0.0 ? pA / (pA + pB) : wA;
                    const float3 have = LA * w + LB * (1.0 - w);
                    // neither in that light: a lit sample darkens well, a dark one has too little to brighten: the place itself
                    const float g = saturate((most(abs(have - L)) - least) / least);
                    const float3 gain = min((L + 3.0) / (have + 3.0), 1.0);
                    const float up = saturate((most(L - have) - least) / least);
                    float3 lit = (cA.rgb * w + cB.rgb * (1.0 - w)) * lerp(float3(1.0, 1.0, 1.0), gain, g);
                    lit = lerp(lit, t < 0.5 ? a0.rgb : b0.rgb, up);
                    // at the shadow's edge the softened pictures mix both lights: never darker than the place itself was
                    lit = max(lit, 0.85 * min(a0.rgb, b0.rgb));
                    o.rgb = lerp(o.rgb, lit, k);
                }
                const float in_place = need * saturate((d.y - 2.0 * d.x) / (4.0 * least));
                o.rgb = lerp(o.rgb, t < 0.5 ? a0.rgb : b0.rgb, in_place);
                kept = in_place > 0.5;
            }
        }
    }
    // B's part is past the frame edge and A, where the sample lands, shows something that stands still on screen (the
    // car): neither frame has this place, so the same place in both
    if (offB && inA && length(mA_land) * sc.x < 24.0 && length(mA_land - v.xy) > 0.6 * length(v.xy))
        o = a0 * (1.0 - t) + b0 * t;
    // a thin near thing (a pole, a wire) passing between its places in A and B: both frames show the far background
    const float z0 = min(meters(dA0), meters(rzB(r)));
    const bool thin = visA && visB && z0 > 15.0 && meters(v.z) < z0 * 0.9;
    // text that is not in the title's interface plane (subtitles): the place and at least three of its four neighbors
    // 2 px away unchanged between A and B
    bool text_here = false;
    [branch] if (du < 2.5 && length(m) > 2.0 && !thin && (!visA || !visB || most(abs(cA.rgb - cB.rgb)) > 8.0))
    {
        int ns = 0;
        for (int k = 0; k < 4; ++k)
        {
            const int2 n = p + (k == 0 ? int2(2, 0) : k == 1 ? int2(-2, 0) : k == 2 ? int2(0, 2) : int2(0, -2));
            const float3 dn = abs(fetch(frameA, n).rgb - fetch(frameB, n).rgb);
            ns += max(dn.r, max(dn.g, dn.b)) < 2.5 ? 1 : 0;
        }
        text_here = ns >= 3;
    }
    bool still = text_here || kept; // the same place taken for what the vectors do not describe
    if (text_here)
        o = (a0 + b0) * 0.5;
    // overlays the vectors do not describe: both warped samples valid but clearly disagreeing while the same place
    // barely changed -> the same place
    else if (visA && visB && !thin)
    {
        const float3 dwv = abs(cA.rgb - cB.rgb);
        const float dw = max(dwv.r, max(dwv.g, dwv.b));
        if (du < 0.25 * dw && du < 24.0 && dw > 48.0)
        {
            o = a0 * (1.0 - t) + b0 * t;
            still = true;
        }
    }
    // an edge of the motion here: one frame alone shows the place, or something at another depth is next to it
    const bool edge = still || beside || !visA || !visB || softA < 1.0;
    // A gap whose one sample lies right beside something nearer (its soft edge: dots of a palm's color in the sky), or
    // no sample at all: the last pass takes what is around it at its depth.
    const bool doubtful = !still && (lost || (!visA && !visB && !offB) || (hole && !offB && near_edge2(int2(qA / scA), meters(v.z))));
    rough[p] = float4(out_of(o.rgb, 0.0).rgb, doubtful ? 1.0 : edge ? 0.5 : 0.0);
}
#endif
#elif PASS == 7 // ---------------- interface: the title's interface over a generated frame ----------------
// (crate::mvfg::interface) frameA the title's picture, frameB the same without its interface (crate::hudless): the
// generated frame was made from pictures without it, so where the two differ the interface is put back from the
// picture, unmoved, in proportion to the difference (its edges and translucent parts partly).
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    const int2 p = int2(id.xy);
    if (p.x >= int(osz.x) || p.y >= int(osz.y))
        return;
    const float4 shown = frameA.Load(int3(p, 0));
    const float3 bare = frameB.Load(int3(p, 0)).rgb;
    const float3 d = abs(shown.rgb - bare);
    float w = max(d.r, max(d.g, d.b));
    if (HDR)
        w /= max(1.0, max(max(shown.r, max(shown.g, shown.b)), max(bare.r, max(bare.g, bare.b))));
    w = saturate(w * 64.0);
    if (w > 0.0)
        outImg[p] = lerp(outImg[p], shown, w);
}
#endif
