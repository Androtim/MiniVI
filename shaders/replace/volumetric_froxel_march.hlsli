// Shared volumetric froxel light-march compute implementation:
// - e71c92f2a86c8760 (VOL_TILE_STRIDE = 24u)
// - 6697dff15287e544 (VOL_TILE_STRIDE = 16u)

#ifndef VOL_TILE_STRIDE
#define VOL_TILE_STRIDE 24u
#endif

#include "view_heap_layout.hlsli"

#define P precise

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2];
};

SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);
SamplerState s2 : register(s2, space0);
SamplerState s3 : register(s3, space0);
SamplerState s4 : register(s4, space0);
SamplerComparisonState s5 : register(s5, space0);

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint kCode[72] = {
    0u, 2u, 1u, 3u,
    0u, 0u, 0u,
    0x3f000000u, 0u, 0u,
    0u, 0x3f000000u, 0u,
    0x3f000000u, 0x3f000000u, 0u,
    0u, 0u, 0x3f000000u,
    0x3f000000u, 0u, 0x3f000000u,
    0u, 0x3f000000u, 0x3f000000u,
    0x3f000000u, 0x3f000000u, 0x3f000000u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u
};

static const float kTapFracs[9] = {
    asfloat(0x3de38e39u),
    asfloat(0x3e638e39u),
    asfloat(0x3eaaaaabu),
    asfloat(0x3ee38e39u),
    asfloat(0x3f0e38e4u),
    asfloat(0x3f2aaaabu),
    asfloat(0x3f471c72u),
    asfloat(0x3f638e39u),
    1.0f
};

uint raw_addr(uint base, uint off)
{
    return min(base + off, 2147483584u);
}

uint raw_addr_g(uint base, uint off)
{
    return min(max(off, base + off), 2147483584u);
}

ByteAddressBuffer open_raw(int slot, out uint raw_off)
{
    uint idx = (slot < 0) ? HEAP_VIEW_SLOT : (uint)slot;
    raw_off = (slot < 0) ? (uint)(slot << 4)
                         : view_shifts.Load(min((uint)slot, 2097151u) << 2u);
    return ResourceDescriptorHeap[min(idx, NULL_SLOT)];
}

ByteAddressBuffer open_cbv(int slot, out uint base)
{
    uint idx = (slot < 0) ? HEAP_VIEW_SLOT : (uint)slot;
    base = (slot < 0) ? (uint)(slot << 4) : 0u;
    return ResourceDescriptorHeap[min(idx, NULL_SLOT)];
}

float mul_legacy(float a, float b)
{
    P float p = a * b;
    return (a == 0.0f || b == 0.0f) ? 0.0f : p;
}

float rcp_pos_inf(float x)
{
    float r = rcp(x);
    return isinf(r) ? abs(r) : r;
}

float acos_neg_approx(float x)
{
    bool lt0 = (x < 0.0f);
    float a = abs(x);
    float sq = sqrt(1.0f - a);
    float p = mad(asfloat(0xbb8edf71u), a, asfloat(0x3c9f7a3du));
    p = mad(p, a, asfloat(0xbd38da84u));
    p = mad(p, a, asfloat(0x3db42b3cu));
    p = mad(p, a, asfloat(0xbe5bae85u));
    p = mad(p, a, asfloat(0x3fc90fdbu));
    return lt0 ? mul_legacy(p, sq) : mad(-p, sq, asfloat(0x40490fdbu));
}

float3 eval_quad_norm(float3 a, float3 b)
{
    float3 c = cross(a, b);
    float inv_l = rsqrt(dot(c, c));
    return float3(mul_legacy(inv_l, c.x), mul_legacy(inv_l, c.y), mul_legacy(inv_l, c.z));
}

void cube_proj_2darray(float3 d, out float u, out float v, out uint face)
{
    float ax = abs(d.x);
    float ay = abs(d.y);
    float az = abs(d.z);
    bool dom_z = (az >= ax) && (az >= ay);
    bool dom_y = (ay >= ax);
    float major = dom_z ? d.z : (dom_y ? d.y : d.x);
    float inv = rcp(abs(2.0f * major));

    bool nz = (d.z < 0.0f);
    bool ny = (d.y < 0.0f);
    bool nx = (d.x < 0.0f);

    float sc_z = nz ? -d.x : d.x;
    float sc_x = nx ? d.z : -d.z;
    float sc = dom_z ? sc_z : (dom_y ? d.x : sc_x);

    float tc_y = ny ? -d.z : d.z;
    float tc = dom_z ? -d.y : (dom_y ? tc_y : -d.y);

    face = (uint)(dom_z ? (nz ? 5.0f : 4.0f) : (dom_y ? (ny ? 3.0f : 2.0f) : (nx ? 1.0f : 0.0f)));
    u = mad(inv, sc, 0.5f);
    v = mad(inv, tc, 0.5f);
}

struct LightHeader
{
    float3 pos_yxz; // .x = %599(pos_y), .y = %605(pos_x), .z = %611(pos_z)
    uint w16;
    uint w20;
    uint w24;
    uint w28;
    uint4 w32_44;
    uint4 w48_60;
    uint4 w64_76;
    uint4 w80_92;
    uint2 w96_100;
    uint4 w112_124;
    uint w132;
    float4 color_w;
};

struct GlobalFrameData
{
    ByteAddressBuffer lights_a;
    uint lights_a_off;
    ByteAddressBuffer shadow_buf;
    uint shadow_buf_off;
    ByteAddressBuffer ies_tab;
    uint ies_tab_off;
    ByteAddressBuffer cb125;
    uint cb125_off;
    ByteAddressBuffer cb126;
    uint cb126_off;
    ByteAddressBuffer cb128;
    uint cb128_off;
    ByteAddressBuffer cb150;
    uint cb150_off;
    ByteAddressBuffer media_cb;
    uint media_cb_off;

    Texture3D<float4> t1_tex3d_12;
    Texture2D<float4> t0_tex2d_132;
    Texture3D<float4> t0_tex3d_96;
    Texture2D<float4> t0_tex2d_96;
    Texture3D<uint4> t0_tex3d_u232;
    Buffer<float4> t0_buf_20;
    Texture3D<float4> t0_tex3d_172;
    RWTexture3D<float4> rw3d;

    uint2 out3_coord;
    uint2 depth_uv_i;
    bool is_mod3;
    bool depth_valid;
    float depth_t;
    float2 screen_uv;
    float3 ray_dir; // normalized view ray (%412, %422, %418)
    float3 unnorm_ray; // unnormalized view-Z=1 ray (%377=rx, %396=ry, %397=rz)
    float neg_ray_x;
    float neg_ray_y;
    float fog_neg_exp;
    float fog_min_inv_d;
    float fog_min_val;
    float fog_d_s;
    float fog_h_thresh;
    float step_jitter_t;
    float inv_depth_span;
    float depth_t_min;
    float2 out_off_f;

    float3 cam_fwd;
    float3 neg_cam_pos;
    float4 vp_c0;
    float4 vp_c1;
    float4 vp_c2;
    float4 vp_c3;

    float3 cb126_220;
    float2 cb126_600;
    float4 cb126_592;
    float cb126_576_rcp;

    float3 cb128_224;
    float4 cb128_180;
    float cb128_196;

    float cb330_1756;

    float2 cb150_456;
    float2 cb150_488;
    float4 cb150_496;
    float4 cb150_512;
    float2 cb150_528;
    float2 cb150_544;
    float2 cb150_720;
    float3 cb150_816;
    float3 cb150_912;
    float2 cb150_1152;
    float cb150_1980;
    float3 cb150_2032;
    float cb150_2328;
    uint cb150_2360_u8;
    float2 cb150_2624;
    float cb150_2648;
    float cb150_2684;
};

struct MarchState
{
    uint min_slice;
    float3 out1_rgb;
    float4 col_a;
    float3 col_b_rgb;
    uint max_slice;
    float last_z;
    float last_r;
    float tail_acc[8];
};

void intersect_shape1(
    in GlobalFrameData g,
    in LightHeader lh,
    float3 ldir_w, // (%730=ax_y, %729=ax_x, %731=ax_z) -> matched to %762, %764, %766
    float r_max,
    float w124_lo,
    out float out_t0_a, out float out_t1_a,
    out float out_t0_b, out float out_t1_b)
{
    out_t0_a = asfloat(0x7f7fffffu);
    out_t1_a = asfloat(0xff7fffffu);
    out_t0_b = asfloat(0x7f7fffffu);
    out_t1_b = asfloat(0xff7fffffu);

    float px = lh.pos_yxz.y;
    float py = lh.pos_yxz.x;
    float pz = lh.pos_yxz.z;
    float dx = g.ray_dir.x;
    float dy = g.ray_dir.y;
    float dz = g.ray_dir.z;

    float c40_lo = f16tof32(lh.w32_44.z & 65535u);
    float c40_hi = f16tof32(lh.w32_44.z >> 16u);
    float inv_c40 = rcp(c40_lo);
    float p_l2 = mad(pz, pz, mad(px, px, py * py));
    float tan_h = c40_hi * inv_c40;
    float cot_h = rcp(tan_h);

    float c68_lo = f16tof32(lh.w64_76.y & 65535u);
    float inv_68 = rcp(c68_lo);
    float c132_hi = f16tof32(lh.w132 >> 16u);
    float r_c = min(r_max, max(c132_hi, mul_legacy(inv_68, cot_h)));

    float3 v_base = float3(ldir_w.x * r_c, ldir_w.y * r_c, mul_legacy(ldir_w.z, r_c));
    float r_tan = mul_legacy(r_c, tan_h);
    float r_c2 = r_c * r_c;
    float d_v_p = mad(-pz, v_base.z, mad(-py, v_base.y, -(px * v_base.x)));
    float d_v_r = mad(v_base.z, dz, mad(v_base.y, dy, v_base.x * dx));
    float denom = mad(r_tan, r_tan, r_c2);
    float inv_den = rcp(denom);

    float k_cos = mul_legacy(r_c2, inv_den);
    float n_pos = mad(-pz, dz, mad(-py, dy, -(px * dx)));
    float n_vr = mul_legacy(d_v_r, r_c2);
    float inv_vr = rcp(d_v_r);
    float s_a = mul_legacy(r_c2, rcp(d_v_p * d_v_p));
    float s_b = mul_legacy(d_v_p, inv_vr);

    // Exact %788..%841 discriminant for truncated cone
    float f802 = mul_legacy(d_v_r, s_a);
    float f805 = mul_legacy(r_c2, s_a);
    float f809 = mul_legacy(d_v_p, s_a);
    float f814 = mul_legacy(f802, d_v_r);
    float f819 = mul_legacy(f805, p_l2);
    float f823 = mul_legacy(f809, d_v_r);
    float f827 = mul_legacy(f805, n_pos);
    float f829 = mad(k_cos, f805, -f814);
    float f830 = mad(f819, k_cos, -1.0f);
    float f832 = mad(f827, k_cos, -f823);
    float f839 = mad(f832, f832, -mul_legacy(f830, f829));
    if (!(0.1f + f839 > 0.0f))
        return;

    float3 rel_a = float3(-v_base.x - px, -v_base.y - py, -v_base.z - pz);
    float3 q_perp = float3(mad(d_v_r, rel_a.x, -d_v_p * dx),
                           mad(d_v_r, rel_a.y, -d_v_p * dy),
                           mad(d_v_r, rel_a.z, -d_v_p * dz));
    float c132_lo = f16tof32(lh.w132 & 65535u);
    float inv_132 = rcp(c132_lo);
    bool hit_apex = (dot(q_perp, q_perp) < (r_tan * d_v_r) * (r_tan * d_v_r));
    float t_ap = mul_legacy(-d_v_p, hit_apex ? inv_vr : asfloat(0x7f7fffffu));
    float ta_lo = hit_apex ? min(asfloat(0x7f7fffffu), t_ap) : asfloat(0x7f7fffffu);
    float ta_hi = hit_apex ? max(asfloat(0xff7fffffu), t_ap) : asfloat(0xff7fffffu);

    float sq_c = sqrt(max(0.0f, f839));
    float inv_829 = rcp(f829);
    float c0 = mul_legacy(-f832 - sq_c, inv_829);
    float c1 = mul_legacy(sq_c - f832, inv_829);
    float z0 = mad(c0, d_v_r, d_v_p);
    float z1 = mad(c1, d_v_r, d_v_p);
    if ((0.1f + z0 >= 0.0f) && (z0 <= r_c2)) { ta_lo = min(ta_lo, c0); ta_hi = max(ta_hi, c0); }
    if ((0.1f + z1 >= 0.0f) && (z1 <= r_c2)) { ta_lo = min(ta_lo, c1); ta_hi = max(ta_hi, c1); }

    float sp_disc = mad(r_max, r_max, mad(n_pos, n_pos, -p_l2));
    float sp0 = (0.0f < sp_disc) ? (-n_pos - sqrt(sp_disc)) : asfloat(0x7f7fffffu);
    float sp1 = (0.0f < sp_disc) ? (sqrt(sp_disc) - n_pos) : asfloat(0xff7fffffu);

    float b0_lo = asfloat(0x7f7fffffu);
    float b0_hi = asfloat(0xff7fffffu);
    float b1_lo = asfloat(0x7f7fffffu);
    float b1_hi = asfloat(0xff7fffffu);

    if (inv_68 < tan_h * w124_lo)
    {
        float r_b = max(r_c, inv_132 + c132_hi);
        float dr_b = r_b - r_c;
        float3 pb = float3(mad(-r_b, ldir_w.x, -px), mad(-r_b, ldir_w.y, -py), mad(-r_b, ldir_w.z, -pz));
        float3 vb = float3(ldir_w.x * dr_b, ldir_w.y * dr_b, mul_legacy(ldir_w.z, dr_b));
        float vb2 = dot(vb, vb);
        float d_vb_p = mad(-pb.z, vb.z, mad(-pb.y, vb.y, -(pb.x * vb.x)));
        float d_vb_r = mad(vb.z, dz, mad(vb.y, dy, vb.x * dx));

        float3 r_b2_perp = float3(mad(d_vb_r, pb.x, -d_vb_p * dx),
                                  mad(d_vb_r, pb.y, -d_vb_p * dy),
                                  mad(d_vb_r, pb.z, -d_vb_p * dz));
        bool hit_b0 = (dot(r_b2_perp, r_b2_perp) < (r_tan * d_vb_r) * (r_tan * d_vb_r));
        float tb0 = mul_legacy(-d_vb_p, hit_b0 ? rcp(d_vb_r) : asfloat(0x7f7fffffu));
        float tblo = hit_b0 ? min(asfloat(0x7f7fffffu), tb0) : asfloat(0x7f7fffffu);
        float tbhi = hit_b0 ? max(asfloat(0xff7fffffu), tb0) : asfloat(0xff7fffffu);

        float3 pb_far = float3(mad(-(w124_lo - r_b), ldir_w.x, pb.x),
                               mad(-(w124_lo - r_b), ldir_w.y, pb.y),
                               mad(-(w124_lo - r_b), ldir_w.z, pb.z));
        float d_vb_pf = mad(vb.z, pb_far.z, mad(vb.y, pb_far.y, vb.x * pb_far.x));
        float3 r_far_perp = float3(mad(d_vb_r, pb_far.x, -d_vb_pf * dx),
                                   mad(d_vb_r, pb_far.y, -d_vb_pf * dy),
                                   mad(d_vb_r, pb_far.z, -d_vb_pf * dz));
        float tf_mul = rcp(d_vb_r);
        if (dot(r_far_perp, r_far_perp) < (inv_68 * d_vb_r) * (inv_68 * d_vb_r))
        {
            float tf = mul_legacy(-d_vb_pf, tf_mul);
            tblo = min(tblo, tf);
            tbhi = max(tbhi, tf);
        }

        float dr_t = r_tan - inv_68;
        float dr_sq = mad(dr_t, dr_t, vb2);
        float q_a = mad(vb2, vb2, -mul_legacy(d_vb_r * d_vb_r, dr_sq));
        float n_pb = dot(pb, g.ray_dir);
        float q_b = mad(mul_legacy(mul_legacy(dr_t, r_tan), vb2), d_vb_r,
                        mad(vb2 * vb2, n_pb, -mul_legacy(mul_legacy(dr_sq, d_vb_p), d_vb_r)));
        float q_c = mad(mad(dot(pb, pb), vb2, mul_legacy(r_tan, mad(2.0f * dr_t, d_vb_p, -mul_legacy(vb2, r_tan)))),
                        vb2, -mul_legacy(d_vb_p * d_vb_p, dr_sq));
        float q_disc = mad(q_b, q_b, -mul_legacy(q_c, q_a));
        if (0.0f < q_disc)
        {
            float sq = sqrt(q_disc);
            float iq = rcp(q_a);
            float s0 = mul_legacy(-q_b - sq, iq);
            float s1 = mul_legacy(sq - q_b, iq);
            float z0b = mad(s0, d_vb_r, d_vb_p);
            float z1b = mad(s1, d_vb_r, d_vb_p);
            if ((0.0f < z0b) && (z0b < vb2)) { tblo = min(tblo, s0); tbhi = max(tbhi, s0); }
            if ((0.0f < z1b) && (z1b < vb2)) { tblo = min(tblo, s1); tbhi = max(tbhi, s1); }
        }
        b0_lo = tblo;
        b0_hi = tbhi;

        // Outer flare cylinder/sphere cap (%1101..%1208)
        float rad_f = w124_lo + (-r_b);
        float3 vf = float3(ldir_w.x * rad_f, ldir_w.y * rad_f, mul_legacy(ldir_w.z, rad_f));
        float vf2 = dot(vf, vf);
        float d_vf_p = mad(vf.z, pb.z, mad(vf.y, pb.y, vf.x * pb.x));
        float d_vf_r = mad(vf.z, dz, mad(vf.y, dy, vf.x * dx));
        float fc_a = mad(d_vf_r, -d_vf_r, vf2);
        float fc_b = mad(n_pb, vf2, -mul_legacy(d_vf_p, d_vf_r));
        float fc_c = mad(dot(pb, pb), vf2, mad(-mul_legacy(inv_68 * inv_68, vf2), 1.0f, -(d_vf_p * d_vf_p)));
        float fc_disc = mad(fc_b, fc_b, -mul_legacy(fc_c, fc_a));
        if (0.0f < fc_disc)
        {
            float sqf = sqrt(fc_disc);
            float iqf = rcp(fc_a);
            float fr0 = mul_legacy(-fc_b - sqf, iqf);
            float fr1 = mul_legacy(sqf - fc_b, iqf);
            float fz0 = mad(fr0, d_vf_r, d_vf_p);
            float fz1 = mad(fr1, d_vf_r, d_vf_p);
            float ivf2 = rcp(vf2);
            float blo = ((0.0f < fz0) && (fz0 < vf2)) ? min(asfloat(0x7f7fffffu), fr0) : asfloat(0x7f7fffffu);
            float bhi = ((0.0f < fz0) && (fz0 < vf2)) ? max(asfloat(0xff7fffffu), fr0) : asfloat(0xff7fffffu);
            if ((0.0f < fz1) && (fz1 < vf2)) { blo = min(blo, fr1); bhi = max(bhi, fr1); }
            float cap0 = mul_legacy(((0.0f <= fz0) ? vf2 : 0.0f) - d_vf_p, ivf2);
            float cap1 = mul_legacy(((0.0f <= fz1) ? vf2 : 0.0f) - d_vf_p, ivf2);
            if (abs(mad(cap0, fc_a, fc_b)) < sqf) { blo = min(blo, cap0); bhi = max(bhi, cap0); }
            if (abs(mad(cap1, fc_a, fc_b)) < sqf) { blo = min(blo, cap1); bhi = max(bhi, cap1); }
            b1_lo = blo;
            b1_hi = bhi;
        }
    }

    // %1212 interval merge into [t0_a, t1_a] and [t0_b, t1_b]
    bool merge_0 = (0.001f > abs(max(ta_lo, b0_lo) - min(ta_hi, b0_hi)));
    float m0_lo = merge_0 ? min(ta_lo, b0_lo) : ta_lo;
    float m0_hi = merge_0 ? max(ta_hi, b0_hi) : ta_hi;
    float k0_lo = merge_0 ? asfloat(0x7f7fffffu) : b0_lo;
    float k0_hi = merge_0 ? asfloat(0xff7fffffu) : b0_hi;

    bool merge_1 = (0.001f > abs(max(m0_lo, b1_lo) - min(m0_hi, b1_hi)));
    float m1_lo = merge_1 ? min(m0_lo, b1_lo) : m0_lo;
    float m1_hi = merge_1 ? max(m0_hi, b1_hi) : m0_hi;
    float k1_lo = merge_1 ? k0_lo : min(k0_lo, b1_lo);
    float k1_hi = merge_1 ? k0_hi : max(k0_hi, b1_hi);

    out_t0_a = max(m1_lo, sp0);
    out_t1_a = min(m1_hi, sp1);
    out_t0_b = max(k1_lo, sp0);
    out_t1_b = min(k1_hi, sp1);
}

void intersect_shape2(
    in GlobalFrameData g,
    in LightHeader lh,
    float3 ldir_w, // (%730, %729, %731)
    float cap_len,
    float r_max,
    out float out_t0,
    out float out_t1)
{
    out_t0 = asfloat(0x7f7fffffu);
    out_t1 = asfloat(0xff7fffffu);

    float px = lh.pos_yxz.y;
    float py = lh.pos_yxz.x;
    float pz = lh.pos_yxz.z;
    float dx = g.ray_dir.x;
    float dy = g.ray_dir.y;
    float dz = g.ray_dir.z;

    float hc = mul_legacy(cap_len, 0.5f);
    float3 cv = float3(ldir_w.x * r_max, ldir_w.y * r_max, ldir_w.z * r_max);
    float3 pa = float3(mad(ldir_w.x, hc, -px), mad(ldir_w.y, hc, -py), mad(ldir_w.z, hc, -pz));
    float c1 = f16tof32(lh.w112_124.w & 65535u);
    float r2 = r_max * r_max;
    float c1_2 = c1 * c1;
    float dd = mad(cv.z, dz, mad(cv.y, dy, cv.x * dx));
    float od = mad(cv.z, pa.z, mad(cv.y, pa.y, cv.x * pa.x));
    float qa = mad(r_max, r_max, -(dd * dd));
    float qb = mad(mad(dx, pa.x, mad(dy, pa.y, dz * pa.z)), r2, -mul_legacy(od, dd));
    float qc = mad(dot(pa, pa), r2, mad(-od, od, -(c1_2 * r2)));
    float disc = mad(-mul_legacy(qc, qa), 1.0f, qb * qb);
    if (0.0f <= disc)
    {
        float sq = sqrt(disc);
        float iq = rcp(qa);
        float t0 = mul_legacy(-qb - sq, iq);
        float t1 = mul_legacy(sq - qb, iq);
        float3 pb = float3(-px - ldir_w.x * hc, -py - ldir_w.y * hc, -pz - mul_legacy(ldir_w.z, hc));
        float inv_r2 = rcp(r2);
        float z0 = mad(mul_legacy((sq - (-qb)) == 0 ? 0.0f : t0, 1.0f), dd, od);
        // Use exact %1355, %1356:
        float u0 = mad(mul_legacy(-qb - sq, iq), dd, od);
        float u1 = mad(mul_legacy(sq - qb, iq), dd, od);
        float3 d0 = (0.0f >= u0) ? pa : pb;
        float3 d1 = (0.0f >= u1) ? pa : pb;
        float r0 = dot(d0, d0);
        float r1 = dot(d1, d1);
        float d_r0 = mad(dz, d0.z, mad(dy, d0.y, dx * d0.x));
        float d_r1 = mad(dz, d1.z, mad(dy, d1.y, dx * d1.x));
        float sd0 = mad(d_r0, d_r0, -(r0 - c1_2));
        float sd1 = mad(d_r1, d_r1, -(r1 - c1_2));

        bool ok0 = (0.0f < u0) && (u0 < r2);
        bool ok1 = (0.0f < u1) && (u1 < r2);
        float lo = ok0 ? t0 : asfloat(0x7f7fffffu);
        float hi = ok0 ? t0 : asfloat(0xff7fffffu);
        if (ok1) { lo = min(lo, t1); hi = max(hi, t1); }
        if (0.0f < sd0) { float r = -d_r0 - sqrt(sd0); lo = min(lo, r); hi = max(hi, r); }
        if (0.0f < sd1) { float r = sqrt(sd1) - d_r1; lo = min(lo, r); hi = max(hi, r); }
        if (!(!ok0 && !ok1 && !(0.0f < sd0) && !(0.0f < sd1)))
        {
            out_t0 = lo;
            out_t1 = hi;
        }
    }
}

void intersect_shape3(
    in GlobalFrameData g,
    in LightHeader lh,
    float3 ldir_w,
    float r_max,
    float c132_lo,
    inout float out_last_z,
    out float out_t0,
    out float out_t1)
{
    out_t0 = asfloat(0x7f7fffffu);
    out_t1 = asfloat(0xff7fffffu);

    float px = lh.pos_yxz.y;
    float py = lh.pos_yxz.x;
    float pz = lh.pos_yxz.z;
    float dx = g.ray_dir.x;
    float dy = g.ray_dir.y;
    float dz = g.ray_dir.z;

    float o_dot_d = mad(pz, dz, mad(py, dy, px * dx));
    float o_l2 = mad(pz, pz, mad(py, py, px * px));
    float disc = mad(r_max, r_max, mad(o_dot_d, o_dot_d, -o_l2));
    if (!(0.0f <= disc))
        return;

    float sq = sqrt(disc);
    float sp0 = o_dot_d - sq;
    float sp1 = o_dot_d + sq;
    float3 p0 = float3(mad(sp0, dx, -px), mad(sp0, dy, -py), mad(sp0, dz, -pz));
    float3 p1 = float3(mad(sp1, dx, -px), mad(sp1, dy, -py), mad(sp1, dz, -pz));
    float z0 = mad(ldir_w.z, p0.z, mad(ldir_w.y, p0.y, ldir_w.x * p0.x));
    float z1 = mad(ldir_w.z, p1.z, mad(ldir_w.y, p1.y, ldir_w.x * p1.x));
    if (!(0.0f < z0) && !(0.0f < z1))
        return;

    float d_lr = mad(ldir_w.z, dz, mad(ldir_w.y, dy, ldir_w.x * dx));
    float d_lp = mad(ldir_w.z, pz, mad(ldir_w.y, py, ldir_w.x * px));
    float inv_lr = rcp(d_lr);
    float tp = mul_legacy(d_lp, inv_lr);
    float tr0 = (0.0f > z0) ? max(sp0, tp) : sp0;
    float tr1 = (0.0f > z1) ? min(sp1, tp) : sp1;

    uint w68 = lh.w64_76.y;
    float ang0 = f16tof32(w68 & 65535u);
    float ang1 = f16tof32(w68 >> 16u);
    if (ang0 >= asfloat(0x40490fdbu) && ang1 >= asfloat(0x40490fdbu))
    {
        out_t0 = tr0;
        out_t1 = tr1;
        return;
    }

    // 3 rotated frustum wedge planes (%1496..%1802)
    float3 up_r = float3(f16tof32(lh.w32_44.x >> 16u),
                         f16tof32(lh.w32_44.x & 65535u),
                         f16tof32(lh.w32_44.y & 65535u));
    float inv_u = rsqrt(dot(up_r, up_r));
    float3 u_v = float3(mul_legacy(inv_u, up_r.x), mul_legacy(inv_u, up_r.y), mul_legacy(inv_u, up_r.z));
    // Exact Rodrigues rotations around s_axis and u_v (%1502..%1694):
    float r_p0 = mad(ang0, asfloat(0x3e22f983u), -trunc(mul_legacy(asfloat(0x3e22f983u), ang0)));
    float r_n0 = mad(asfloat(0xbe22f983u), ang0, -trunc(mul_legacy(ang0, asfloat(0xbe22f983u))));
    float r_p1 = mad(ang1, asfloat(0x3e22f983u), -trunc(mul_legacy(asfloat(0x3e22f983u), ang1)));
    float r_n1 = mad(asfloat(0xbe22f983u), ang1, -trunc(mul_legacy(ang1, asfloat(0xbe22f983u))));
    float t0 = (r_p0 - round(r_p0)) * asfloat(0x40c90fdbu);
    float t1 = (r_n0 - round(r_n0)) * asfloat(0x40c90fdbu);
    float t2 = (r_p1 - round(r_p1)) * asfloat(0x40c90fdbu);
    float t3 = (r_n1 - round(r_n1)) * asfloat(0x40c90fdbu);

    float cs0 = cos(t0), sn0 = sin(t0);
    float cs1 = cos(t1), sn1 = sin(t1);
    float cs2 = cos(t2), sn2 = sin(t2);
    float cs3 = cos(t3), sn3 = sin(t3);

    float3 s_axis = cross(u_v, ldir_w);
    float3 s_cross_l = cross(s_axis, ldir_w);
    float dot_s_nl = dot(s_axis, -ldir_w);
    float dot_u_nl = dot(u_v, -ldir_w);
    float3 n_up_0 = mad(s_cross_l, sn0, mad((1.0f - cs0) * dot_s_nl, s_axis, cs0 * (-ldir_w)));
    float3 n_dn_0 = mad(s_cross_l, sn1, mad((1.0f - cs1) * dot_s_nl, s_axis, cs1 * (-ldir_w)));
    float3 n_lf   = mad(s_axis,    sn2, mad((1.0f - cs2) * dot_u_nl, u_v,    cs2 * (-ldir_w)));
    float3 n_rg   = mad(s_axis,    sn3, mad((1.0f - cs3) * dot_u_nl, u_v,    cs3 * (-ldir_w)));

    float w44_lo = f16tof32(lh.w32_44.w & 65535u);
    float w44_hi = asfloat(WaveReadLaneFirst(asuint(f16tof32(lh.w32_44.w >> 16u))));
    float3 p_n0 = mad(u_v,     w44_lo, lh.pos_yxz.yxz);
    float3 p_n1 = mad(u_v,    -w44_lo, lh.pos_yxz.yxz);
    float3 p_l0 = mad(s_axis, -w44_hi, lh.pos_yxz.yxz);
    float3 p_l1 = mad(s_axis,  w44_hi, lh.pos_yxz.yxz);

    float d0 = dot(n_up_0, g.ray_dir);
    float d1 = dot(n_dn_0, g.ray_dir);
    float d2 = dot(n_lf,   g.ray_dir);
    float d3 = dot(n_rg,   g.ray_dir);

    float tp0 = mul_legacy(dot(n_up_0, p_n0), rcp(d0));
    float tp1 = mul_legacy(dot(n_dn_0, p_n1), rcp(d1));
    float tp2 = mul_legacy(dot(n_lf,   p_l0), rcp(d2));
    float tp3 = mul_legacy(dot(n_rg,   p_l1), rcp(d3));

    float mn0 = (d0 != 0.0f) ? ((d0 >= 0.0f) ? tp0 : -10000.0f) : asfloat(0x7f7fffffu);
    float mx0 = (d0 != 0.0f) ? ((d0 >= 0.0f) ? 10000.0f : tp0) : asfloat(0xff7fffffu);
    float mn1 = (d1 != 0.0f) ? ((d1 >= 0.0f) ? tp1 : -10000.0f) : asfloat(0x7f7fffffu);
    float mx1 = (d1 != 0.0f) ? ((d1 >= 0.0f) ? 10000.0f : tp1) : asfloat(0xff7fffffu);
    float mn2 = (d2 != 0.0f) ? ((d2 >= 0.0f) ? tp2 : -10000.0f) : asfloat(0x7f7fffffu);
    float mx2 = (d2 != 0.0f) ? ((d2 >= 0.0f) ? 10000.0f : tp2) : asfloat(0xff7fffffu);
    float mn3 = (d3 != 0.0f) ? ((d3 >= 0.0f) ? tp3 : -10000.0f) : asfloat(0x7f7fffffu);
    float mx3 = (d3 != 0.0f) ? ((d3 >= 0.0f) ? 10000.0f : tp3) : asfloat(0xff7fffffu);

    out_t0 = max(max(max(max(tr0, mn0), mn1), mn2), mn3);
    out_t1 = min(min(min(min(tr1, mx0), mx1), mx2), mx3);
    out_last_z = rcp(d0);
}

void march_segment(
    float seg_t0,
    float seg_t1,
    uint light_idx,
    uint light_base,
    uint chunk_idx,
    in GlobalFrameData g,
    in LightHeader lh,
    float3 ldir_w,
    float l_inv_r2,
    float r_max,
    float cap_len,
    float w80_lo_sq,
    float w40_hi,
    uint shape,
    bool is_type_1,
    bool has_shape,
    inout MarchState st,
    float global_dens)
{
    float t0_c = max(0.0f, seg_t0);
    if (!(seg_t1 > t0_c))
        return;

    float dt = seg_t1 - t0_c;
    float p1_x = seg_t1 * g.ray_dir.x;
    float p1_y = seg_t1 * g.ray_dir.y;
    float p0_x = t0_c * g.ray_dir.x;
    float p0_y = t0_c * g.ray_dir.y;
    float p0_z = mul_legacy(t0_c, g.ray_dir.z);
    float p1_z = mul_legacy(seg_t1, g.ray_dir.z);

    float neg_dot_fwd = mad(-g.cam_fwd.z, g.ray_dir.z, mad(-g.cam_fwd.x, g.ray_dir.y, -(g.cam_fwd.y * g.ray_dir.x)));
    float proj_t0 = mul_legacy(neg_dot_fwd, t0_c);
    float proj_t1 = min(mul_legacy(neg_dot_fwd, seg_t1), g.depth_t);
    float proj_dt = mul_legacy(neg_dot_fwd, dt);

    float fog_z = mul_legacy(proj_t0, g.cb126_576_rcp);
    float fog_slice = mul_legacy(g.cb126_592.x, log2(mad(saturate(fog_z), g.cb126_592.y, 1.0f)));
    float3 fog_0 = g.t1_tex3d_12.SampleLevel(s0, float3(g.screen_uv.x, g.screen_uv.y, fog_slice), 0.0f).xyz;

    float pre_wt = 0.0f;
    float pre_last_z = st.last_z;
    float pre_last_r = st.last_r;
    float steps = 0.0f;

    if (g.cb150_2360_u8 != 0u)
    {
        steps = (float)g.cb150_2360_u8;
    }
    else
    {
        float s0_len = mad(sqrt(saturate(mul_legacy(asfloat(0x3e4ccccdu), proj_t0))), -20.0f, 32.0f);
        float s1_len = ceil(mul_legacy(100.0f, proj_dt));
        float target_steps = max(4.0f, min(s1_len, s0_len));

        float luma = mad(asfloat(0x3d93a92au), lh.color_w.z,
                         mad(asfloat(0x3e59999au), lh.color_w.x, asfloat(0x3f372474u) * lh.color_w.y));
        float lum_val = mul_legacy(mul_legacy(mul_legacy(lh.color_w.w, g.fog_d_s), luma),
                                   f16tof32((lh.w16 >> 17u) & 32736u));

        uint w72 = lh.w64_76.z;
        float step_budget = (float)((w72 >> 10u) & 63u);
        float step_coeff = mul_legacy(mul_legacy(asfloat(0x3d020821u), target_steps), step_budget);

        float3 d0 = float3(p0_x - lh.pos_yxz.y, p0_y - lh.pos_yxz.x, p0_z - lh.pos_yxz.z);
        float inv_r2_16 = f16tof32(lh.w112_124.w >> 16u);
        float w_base = mul_legacy(asfloat(0x3c23d70bu), asfloat(lh.w80_92.z));
        float integral_w = 0.0f;

        if (is_type_1)
        {
            float d2_0 = mad(d0.z, d0.z, mad(d0.y, d0.y, d0.x * d0.x));
            float att0 = d2_0 * inv_r2_16;
            float fall0 = saturate(mad(-att0, att0, 1.0f));
            float sum_inv = mul_legacy(w80_lo_sq, rcp(w80_lo_sq + d2_0));
            float sum_fall = (fall0 * fall0) * saturate(10000.0f * d2_0);

            float3 p_raw0 = float3(seg_t0 * g.ray_dir.x - lh.pos_yxz.y,
                                   seg_t0 * g.ray_dir.y - lh.pos_yxz.x,
                                   mul_legacy(seg_t0, g.ray_dir.z) - lh.pos_yxz.z);
            float3 p_raw1 = float3(p1_x - lh.pos_yxz.y, p1_y - lh.pos_yxz.x, p1_z - lh.pos_yxz.z);
            float len0 = sqrt(dot(p_raw0, p_raw0));
            float len1 = sqrt(dot(p_raw1, p_raw1));
            float t_eq = mul_legacy(len0, rcp(len0 + len1));
            float seg_unclamped = seg_t1 - seg_t0;
            float3 p_eq = mad(mul_legacy(seg_unclamped, t_eq),
                              float3(g.ray_dir.x, g.ray_dir.y, g.ray_dir.z),
                              p_raw0);
            float inv_eq = rsqrt(dot(p_eq, p_eq));
            float dot_spot = mad(mul_legacy(p_eq.z, inv_eq), ldir_w.z,
                                 mad(mul_legacy(p_eq.y, inv_eq), ldir_w.y,
                                     mul_legacy(p_eq.x, inv_eq) * ldir_w.x));
            float s2 = saturate(mad(f16tof32(lh.w28 & 65535u), saturate(dot_spot), f16tof32(lh.w28 >> 16u)));
            float s2_sq = s2 * s2;
            float smooth_c = mad(s2_sq * s2_sq, mad(-2.0f, s2_sq, 3.0f), mad(s2, -s2, s2));
            float cw = mul_legacy(smooth_c, s2);
            float cl_cone = max(asfloat(0x3a83126fu), (cw * cw) * (cw * cw));

            [unroll]
            for (uint k = 0u; k < 9u; ++k)
            {
                float tk = mad(kTapFracs[k], dt, t0_c);
                float3 pk = float3(mad(tk, g.ray_dir.x, -lh.pos_yxz.y),
                                   mad(tk, g.ray_dir.y, -lh.pos_yxz.x),
                                   mad(tk, g.ray_dir.z, -lh.pos_yxz.z));
                float d2k = mad(pk.z, pk.z, mad(pk.y, pk.y, pk.x * pk.x));
                float attk = d2k * inv_r2_16;
                float fallk = saturate(mad(-attk, attk, 1.0f));
                float invk = rcp(w80_lo_sq + d2k);
                float clk = (k == 8u) ? saturate(mul_legacy(10000.0f, d2k)) : saturate(10000.0f * d2k);
                sum_inv = mad(w80_lo_sq, invk, sum_inv);
                sum_fall = mad(fallk * fallk, clk, sum_fall);
                if (k == 8u)
                {
                    pre_last_z = sum_fall;
                    pre_last_r = pk.x;
                }
            }

            float t1 = mul_legacy(w_base, lum_val);
            float t2 = mul_legacy(t1, sum_inv);
            float t3 = mul_legacy(t2, sum_fall);
            integral_w = mul_legacy(t3, cl_cone);
        }
        else if (!has_shape)
        {
            float d2_0 = mad(d0.z, d0.z, mad(d0.y, d0.y, d0.x * d0.x));
            float att0 = d2_0 * inv_r2_16;
            float fall0 = saturate(mad(-att0, att0, 1.0f));
            float sum_inv = mul_legacy(w80_lo_sq, rcp(d2_0));
            float sum_fall = (fall0 * fall0) * saturate(10000.0f * d2_0);
            float cl8 = 0.0f;

            [unroll]
            for (uint k = 0u; k < 9u; ++k)
            {
                float tk = mad(kTapFracs[k], dt, t0_c);
                float3 pk = float3(mad(tk, g.ray_dir.x, -lh.pos_yxz.y),
                                   mad(tk, g.ray_dir.y, -lh.pos_yxz.x),
                                   mad(tk, g.ray_dir.z, -lh.pos_yxz.z));
                float d2k = mad(pk.z, pk.z, mad(pk.y, pk.y, pk.x * pk.x));
                float attk = d2k * inv_r2_16;
                float fallk = saturate(mad(-attk, attk, 1.0f));
                float clk = saturate(10000.0f * d2k);
                sum_inv = mad(w80_lo_sq, rcp(d2k), sum_inv);
                sum_fall = mad(fallk * fallk, clk, sum_fall);
                if (k == 7u) { cl8 = clk; }
                if (k == 8u)
                {
                    pre_last_z = cl8;
                    pre_last_r = d2k * inv_r2_16;
                }
            }
            float t1 = mul_legacy(w_base, lum_val);
            float t2 = mul_legacy(t1, sum_inv);
            integral_w = mul_legacy(t2, sum_fall);
        }
        else if (shape == 2u)
        {
            float half_c = mul_legacy(cap_len, 0.5f);
            float3 cap_a = float3(mad(half_c, -ldir_w.x, lh.pos_yxz.y),
                                  mad(half_c, -ldir_w.y, lh.pos_yxz.x),
                                  mad(half_c, -ldir_w.z, lh.pos_yxz.z));
            float3 cap_ab = ldir_w * cap_len;
            float inv_ab2 = rcp(dot(cap_ab, cap_ab));
            float dt9 = mul_legacy(asfloat(0x3de38e39u), dt);
            float sum_inv = 0.0f;
            float sum_fall = 0.0f;
            for (uint k = 0u; k < 10u; ++k)
            {
                float tk = mad(dt9, (float)k, t0_c);
                float3 qk = float3(mad(tk, g.ray_dir.x, -cap_a.x),
                                   mad(tk, g.ray_dir.y, -cap_a.y),
                                   mad(tk, g.ray_dir.z, -cap_a.z));
                float uk = saturate(mul_legacy(dot(qk, cap_ab), inv_ab2));
                float3 cp = mad(uk, cap_ab, cap_a) - float3(lh.pos_yxz.y, lh.pos_yxz.x, lh.pos_yxz.z);
                float d2k = dot(cp, cp);
                float attk = d2k * inv_r2_16;
                float fallk = saturate(mad(-attk, attk, 1.0f));
                float clk = (k == 9u) ? saturate(mul_legacy(10000.0f, d2k)) : saturate(10000.0f * d2k);
                sum_inv = mad(w80_lo_sq, rcp(d2k), sum_inv);
                sum_fall = mad(fallk * fallk, clk, sum_fall);
            }
            pre_last_z = cap_a.z;
            pre_last_r = cap_ab.z;
            float t1 = mul_legacy(w_base, lum_val);
            float t2 = mul_legacy(t1, sum_inv);
            integral_w = mul_legacy(t2, sum_fall);
        }
        else
        {
            float3 seg_v = float3(dt * g.ray_dir.x, dt * g.ray_dir.y, mul_legacy(dt, g.ray_dir.z));
            float t_cl = saturate(mul_legacy(dot(-d0, seg_v), rcp(dot(seg_v, seg_v))));
            float3 cp = mad(t_cl, seg_v, float3(p0_x, p0_y, p0_z)) - float3(lh.pos_yxz.y, lh.pos_yxz.x, lh.pos_yxz.z);
            float d2 = dot(cp, cp);
            float att = d2 * inv_r2_16;
            float fall = saturate(mad(-att, att, 1.0f));
            float cl = saturate(mul_legacy(10000.0f, d2));
            pre_last_z = -d0.z;
            float t2 = mul_legacy(rcp(d2), lum_val);
            integral_w = mul_legacy(t2, (fall * fall) * cl);
        }

        float3 p0_vec = float3(p0_x, p0_y, p0_z);
        float3 p1_vec = float3(p1_x, p1_y, p1_z);
        float3 v_cam0 = float3(lh.pos_yxz.y - p0_vec.x, lh.pos_yxz.x - p0_vec.y, lh.pos_yxz.z - p0_vec.z);
        float3 v_cam1 = float3(lh.pos_yxz.y - p1_vec.x, lh.pos_yxz.x - p1_vec.y, lh.pos_yxz.z - p1_vec.z);
        float inv_v0 = rsqrt(dot(v_cam0, v_cam0));
        float inv_v1 = rsqrt(dot(v_cam1, v_cam1));
        float3 u_v0 = float3(mul_legacy(inv_v0, v_cam0.x), mul_legacy(inv_v0, v_cam0.y), mul_legacy(inv_v0, v_cam0.z));
        float3 u_v1 = float3(mul_legacy(inv_v1, v_cam1.x), mul_legacy(inv_v1, v_cam1.y), mul_legacy(inv_v1, v_cam1.z));
        float d_view = max(abs(dot(u_v0, g.ray_dir)), abs(dot(u_v1, g.ray_dir)));
        float phase_z = mul_legacy(1.5f, log2(mad(d_view, asfloat(0xbfcccccdu), asfloat(0x3fd1eb86u))));
        float phase_val = mul_legacy(asfloat(0x3ceaaef8u), rcp(exp2(phase_z)));
        float max_col_b = max(st.col_b_rgb.x, max(st.col_b_rgb.y, st.col_b_rgb.z));
        float occ = mul_legacy(1.0f - exp2(mul_legacy(g.fog_neg_exp, max(0.0f, proj_t1 - proj_t0))),
                               mul_legacy(mul_legacy(integral_w, f16tof32(lh.w132 >> 16u)), phase_val));
        float occ_s = mul_legacy(occ, rcp(g.fog_min_val));
        float max_ch = max(mul_legacy(occ_s, fog_0.x), max(mul_legacy(occ_s, fog_0.y), mul_legacy(occ_s, fog_0.z)));
        float rel_lum = saturate(mul_legacy(max_ch, rcp(max_col_b + g.fog_min_inv_d)));
        float smooth_l = mul_legacy(rel_lum * rel_lum, mad(-2.0f, rel_lum, 3.0f));
        steps = max(2.0f, round(mul_legacy(step_coeff, sqrt(sqrt(smooth_l)))));
    }

    if (is_type_1)
    {
        float3 v_s0 = float3(p0_x - lh.pos_yxz.y, p0_y - lh.pos_yxz.x, p0_z - lh.pos_yxz.z);
        float3 v_s1 = float3(p1_x - lh.pos_yxz.y, p1_y - lh.pos_yxz.x, p1_z - lh.pos_yxz.z);
        float inv_s0 = rsqrt(dot(v_s0, v_s0));
        float inv_s1 = rsqrt(dot(v_s1, v_s1));
        float3 u_s0 = float3(mul_legacy(inv_s0, v_s0.x), mul_legacy(inv_s0, v_s0.y), mul_legacy(inv_s0, v_s0.z));
        float3 u_s1 = float3(mul_legacy(inv_s1, v_s1.x), mul_legacy(inv_s1, v_s1.y), mul_legacy(inv_s1, v_s1.z));
        pre_wt = mad(dot(u_s0, u_s1), asfloat(0xbf4ccccdu), asfloat(0x3f4ccccdu));
    }

    if (!(steps > 0.0f) || !(proj_t0 < proj_t1))
    {
        return;
    }

    float inv_steps = rcp(steps);
    bool pre_wt_pos = (pre_wt > 0.0f);
    float sq_wt = sqrt(abs(pre_wt));
    float one_m_sq = 1.0f - sq_wt;
    float weight_warp = pre_wt_pos ? rcp(one_m_sq) : one_m_sq;

    float3 cb128_224 = g.cb128_224;
    float4 cb128_180 = g.cb128_180;
    float cb128_196 = g.cb128_196;
    float3 neg_cam = g.neg_cam_pos;
    float sub_180 = cb128_180.x - 1.0f;
    float one_m_piv = 1.0f - cb128_180.y;
    float sub_192 = cb128_196 - cb128_180.w;

    float3 up_raw = float3(f16tof32(lh.w32_44.x & 65535u), f16tof32(lh.w32_44.x >> 16u), f16tof32(lh.w32_44.y & 65535u));
    float inv_up = rsqrt(dot(up_raw, up_raw));
    float3 up_u = float3(inv_up * up_raw.x, inv_up * up_raw.y, inv_up * up_raw.z);
    float3 up_u_w = float3(asfloat(WaveReadLaneFirst(asuint(up_u.y))),
                           asfloat(WaveReadLaneFirst(asuint(up_u.x))),
                           asfloat(WaveReadLaneFirst(asuint(up_u.z))));
    float3 side_u = cross(up_u_w, ldir_w);
    bool is_type_0 = ((lh.w24 & 131072u) != 0u);
    bool b_att_1 = (((lh.w24 >> 20u) & 1u) == 1u);
    bool b_att_2 = (((lh.w24 >> 21u) & 1u) == 1u);
    bool has_sh_planes = ((lh.w24 & 16777216u) != 0u);
    bool sh_plane_inv = (((lh.w24 >> 27u) & 1u) == 1u);

    uint w16 = lh.w16;
    float sh_fade_val = f16tof32((w16 >> 17u) & 32736u);
    uint sh_idx = (w16 >> 9u) & 511u;
    bool has_shadow = (sh_idx != 511u);
    uint sh_entry_off = sh_idx * 136u;

    uint w48 = lh.w48_60.x;
    uint w52 = lh.w48_60.y;
    float w56 = asfloat(lh.w48_60.z);
    uint w60 = lh.w48_60.w;
    uint w64 = lh.w64_76.x;
    uint w76 = lh.w64_76.w;
    uint w80 = lh.w80_92.x;
    float w88 = asfloat(lh.w80_92.z);
    uint w92 = lh.w80_92.w;
    uint w96 = lh.w96_100.x;
    float w100 = asfloat(lh.w96_100.y);
    uint w112 = lh.w112_124.x;
    uint w116 = lh.w112_124.y;
    uint w120 = lh.w112_124.z;
    uint w124 = lh.w112_124.w;

    bool has_cookie0 = ((w48 & 16777215u) != 0u);
    bool has_cookie1 = ((w76 & 16777215u) != 0u);
    uint cookie0_idx = min(w48 & 16777215u, TITLE_LIMIT);
    uint cookie1_idx = min(w76 & 16777215u, TITLE_LIMIT);
    float cookie_mip_bias = asfloat(WaveReadLaneFirst(asuint((float)((w16 >> 18u) & 15u))));
    float w44_lo = asfloat(WaveReadLaneFirst(asuint(f16tof32(lh.w32_44.w & 65535u))));
    float w44_hi = cap_len;
    bool is_type_2 = (shape == 2u);

    float3 cap_half = float3(
        lh.pos_yxz.y - mul_legacy(0.5f, cap_len) * ldir_w.x,
        lh.pos_yxz.x - mul_legacy(0.5f, cap_len) * ldir_w.y,
        lh.pos_yxz.z - mul_legacy(0.5f, cap_len) * ldir_w.z);
    float3 cap_vec = ldir_w * cap_len;
    float cap_len2 = dot(cap_vec, cap_vec);

    float3 col_scaled = float3(mul_legacy(lh.color_w.x, lh.color_w.w),
                               mul_legacy(lh.color_w.y, lh.color_w.w),
                               mul_legacy(lh.color_w.z, lh.color_w.w));

    float4 l_tail_a = asfloat(g.lights_a.Load4(raw_addr_g(g.lights_a_off, light_base + 400u)));
    float4 l_tail_b = asfloat(g.lights_a.Load4(raw_addr_g(g.lights_a_off, light_base + 416u)));
    float4 l_tail_c = asfloat(g.lights_a.Load4(raw_addr_g(g.lights_a_off, light_base + 432u)));

    uint sh_flags = 0u;
    uint sh_tex_slot = 0u;
    float4 sh_off_48 = 0.0f;
    float4 sh_col0 = 0.0f;
    float4 sh_col1 = 0.0f;
    float3 sh_bias_vec = 0.0f;
    if (has_shadow && !is_type_0)
    {
        uint2 sh_hdr = g.shadow_buf.Load2(raw_addr(g.shadow_buf_off, sh_entry_off));
        sh_flags = sh_hdr.x;
        sh_tex_slot = sh_hdr.y;
        sh_col0 = asfloat(g.shadow_buf.Load4(raw_addr(g.shadow_buf_off, sh_entry_off + 16u)));
        sh_col1 = asfloat(g.shadow_buf.Load4(raw_addr(g.shadow_buf_off, sh_entry_off + 32u)));
        sh_off_48 = asfloat(g.shadow_buf.Load4(raw_addr(g.shadow_buf_off, sh_entry_off + 48u)));
        sh_bias_vec = asfloat(g.shadow_buf.Load3(raw_addr(g.shadow_buf_off, sh_entry_off + 92u)));
    }
    float sh_strength_b = (float)(w96 >> 24u);
    float c1_blend = (float)((w92 >> 9u) & 255u) * asfloat(0x3b808081u);
    float ies_val_const = asfloat(g.ies_tab.Load(raw_addr_g(g.ies_tab_off, light_idx << 3u)));
    float q_off_shift = asfloat(WaveReadLaneFirst(asuint(mul_legacy(asfloat(0x3b808081u), (float)(w64 >> 24u)))));
    float w112_half = asfloat(WaveReadLaneFirst(asuint(0.5f * f16tof32(w112 & 65535u))));

    float3 step_rgb = fog_0;
    float cur_t = proj_t0;
    float3 seg_acc = 0.0f;
    uint did_clamp = 0u;
    float cur_last_z = pre_last_z;
    float cur_last_r = pre_last_r;

    uint step_idx = 0u;
    for (;;)
    {
        float sf = (float)step_idx;
        float s0_n = saturate(mul_legacy(sf, inv_steps));
        float s1_n = saturate(mul_legacy(sf + 1.0f, inv_steps));
        float w0_n = (s0_n < 1.0f) ? saturate(mul_legacy(s0_n, rcp(mad(weight_warp, 1.0f - s0_n, s0_n)))) : 1.0f;
        float w1_n = (s1_n < 1.0f) ? saturate(mul_legacy(s1_n, rcp(mad(weight_warp, 1.0f - s1_n, s1_n)))) : 1.0f;
        float step_len = min(mul_legacy(w1_n - w0_n, proj_dt), g.depth_t - cur_t);
        float sample_t = mad(step_len, g.step_jitter_t, cur_t);
        float next_t = step_len + cur_t;

        float3 sample_w_pos = float3(mad(sample_t, g.unnorm_ray.x, neg_cam.y),
                                     mad(sample_t, g.unnorm_ray.y, neg_cam.x),
                                     mad(sample_t, g.unnorm_ray.z, neg_cam.z));
        float cur_z_r = mul_legacy(sample_t, g.unnorm_ray.x);
        float cur_y_r = mul_legacy(sample_t, g.unnorm_ray.y);
        float cur_x_r = mul_legacy(sample_t, g.unnorm_ray.z);
        float3 sample_cam_r = float3(cur_z_r, cur_y_r, cur_x_r);

        float3 d_cb = float3(sample_w_pos.x - g.cb126_600.y,
                             sample_w_pos.y - g.cb126_600.x,
                             sample_w_pos.z + g.cb150_2328);
        float dist_cam = sqrt(dot(d_cb, d_cb));
        float env_d = dist_cam - g.cb150_2328;

        float att_t = saturate(mul_legacy(cb128_224.x, cur_t));
        bool high_att = (cb128_180.y > att_t);
        float att_diff = mul_legacy(cb128_180.z, cb128_180.y - att_t);
        float denom_a = asfloat(0x3f800008u) - att_t - att_diff;
        float fog_h_k = saturate(high_att ? mul_legacy(mul_legacy(cb128_180.y, att_t), rcp(att_t + att_diff))
                                          : mad(mul_legacy(att_t - 1.0f, one_m_piv), rcp(denom_a), 1.0f));
        float fog_u = exp2(mul_legacy(log2(saturate(mul_legacy(asfloat(0x3983126fu), env_d))), 0.5f));
        float fog_v_hi = saturate(mad(dist_cam, cb128_224.y, cb128_224.z));
        float3 fog_s0 = g.t0_tex2d_132.SampleLevel(s3, float2(fog_u, 0.375f), 0.0f).xyz;
        float3 fog_s1 = g.t0_tex2d_132.SampleLevel(s3, float2(fog_u, 0.625f), 0.0f).xyz;
        float fog_m_val = mad(sub_180, fog_h_k, 1.0f);
        float fog_m_hi = mad(sub_192, fog_v_hi, cb128_180.w);
        float fog_dens = mul_legacy(fog_m_hi, fog_m_val);
        float3 fog_s0_rgb = float3(mul_legacy(fog_s0.x, fog_dens), mul_legacy(fog_s0.y, fog_dens), mul_legacy(fog_s0.z, fog_dens));
        float3 fog_s1_rgb = float3(mul_legacy(fog_s1.z, fog_dens), mul_legacy(fog_s1.y, fog_dens), mul_legacy(fog_s1.x, fog_dens));
        float fog_s0_max = max(fog_s0_rgb.x, max(fog_s0_rgb.y, fog_s0_rgb.z));
        float fog_sc = g.cb150_1152.x * fog_s0_max;

        float3 h_s0 = 0.0f;
        float h_m = 0.0f;
        float env_lo = 0.0f;
        float env_hi = 0.0f;
        float sc_norm_acc = 0.0f;
        float sc_phase_acc = fog_sc;
        float box_dens = fog_s0_max;
        if (g.cb330_1756 > sample_w_pos.z)
        {
            float h_att = saturate(mad(sample_t, g.cb150_2624.x, g.cb150_2624.y));
            float h_w = mul_legacy(g.cb150_1980, h_att);
            float2 h_dx = 0.0f;
            if (h_w > 0.0f)
            {
                float3 h_uv = mad(g.cb150_2648, float3(sample_w_pos.y, sample_w_pos.x, sample_w_pos.z), g.cb150_2032);
                float2 h_s = g.t0_tex3d_96.SampleLevel(s2, h_uv, 0.0f).xy;
                h_dx = float2(mul_legacy(h_s.x - 0.5f, h_w), mul_legacy(h_s.y - 0.5f, h_w));
            }
            float2 h_p = float2(sample_w_pos.x + h_dx.y, sample_w_pos.y + h_dx.x);
            float h_z = -sample_w_pos.z - h_dx.x;
            float2 h2_uv = float2(mad(g.cb150_528.x, h_p.y, g.cb150_544.x),
                                  mad(-g.cb150_528.y, h_p.x, 1.0f - g.cb150_544.y));
            float4 h2_s = g.t0_tex2d_96.SampleLevel(s3, h2_uv, 0.0f);
            float h2_w = mul_legacy(saturate(mul_legacy(h_z + h2_s.x, rcp(g.cb150_2684 + 1e-7f))), h2_s.z);
            if (h2_w > 0.0f)
            {
                float3 k816 = g.cb150_816;
                float3 k912 = g.cb150_912;
                h_s0 = float3(mul_legacy(k816.x, h2_w), mul_legacy(k816.y, h2_w), mul_legacy(k816.z, h2_w));
                fog_s1_rgb = mad(k912.zyx, h2_w, fog_s1_rgb);
                h_m = max(h_s0.x, max(h_s0.y, h_s0.z));
                env_lo = g.cb150_720.x * h_m;
                env_hi = mul_legacy(g.cb150_720.y, h_m);
                box_dens += h_m;
                sc_phase_acc = mad(g.cb150_1152.y, h_m, fog_sc);
            }
        }
        sc_norm_acc = mul_legacy(g.cb150_512.w, box_dens - fog_s0_max);

        float grid_w = saturate(mul_legacy(sample_t - g.depth_t_min, g.inv_depth_span));
        float3 box_base_s0 = fog_s0_rgb;
        float3 box_acc_s1 = fog_s1_rgb;
        float box_g = 0.0f;

        if (grid_w < asfloat(0x3f800001u))
        {
            uint z_idx = (uint)mul_legacy(32.0f, grid_w);
            uint z_base = z_idx * 6u;
            uint hdr_word = g.t0_tex3d_u232.Load(int4(g.depth_uv_i.x, g.depth_uv_i.y, (int)(z_base + 5u), 0)).x;
            uint wave_hdr = WaveActiveBitOr(hdr_word);
            if (wave_hdr != 0u)
            {
                uint lo_cz = firstbitlow(wave_hdr);
                uint hi_cz = firstbithigh(wave_hdr);
                for (uint cz = lo_cz; cz <= hi_cz; ++cz)
                {
                    uint cz_first = WaveReadLaneFirst(cz);
                    uint cell_word = ((hdr_word & (1u << (cz_first & 31u))) != 0u)
                        ? g.t0_tex3d_u232.Load(int4(g.depth_uv_i.x, g.depth_uv_i.y, (int)(z_base + cz_first), 0)).x
                        : 0u;
                    uint active_med = WaveActiveBitOr(cell_word);
                    if (active_med == 0u)
                        continue;

                    uint med_hi_base = cz_first << 5u;
                    uint m_guard = 0u;
                    for (;;)
                    {
                        uint first_m = WaveReadLaneFirst(active_med);
                        uint bit_m = firstbitlow(first_m);
                        uint med_id = med_hi_base + bit_m;
                        uint med_base = med_id * 9u;
                        uint med_bit = 1u << (bit_m & 31u);

                        if ((cell_word & med_bit) != 0u)
                        {
                        float4 m_col0 = g.t0_buf_20.Load(min(med_id * 2u, 134217727u));
                        float4 m_col1 = g.t0_buf_20.Load(min((med_id * 2u) | 1u, 134217727u));
                        float4 m_2 = asfloat(g.media_cb.Load4(raw_addr(g.media_cb_off, (med_base + 2u) * 16u)));
                        float4 m_4 = asfloat(g.media_cb.Load4(raw_addr(g.media_cb_off, (med_base + 4u) * 16u)));
                        uint3 m_3_tail = g.media_cb.Load3(raw_addr(g.media_cb_off, (med_base + 3u) * 16u + 4u));
                        float4 m_box0 = asfloat(g.media_cb.Load4(raw_addr(g.media_cb_off, (med_base + 7u) * 16u)));
                        float4 m_box1 = asfloat(g.media_cb.Load4(raw_addr(g.media_cb_off, (med_base + 7u) * 16u + 16u)));
                        float4 m_box2 = asfloat(g.media_cb.Load4(raw_addr(g.media_cb_off, (med_base + 7u) * 16u + 32u)));
                        float4 m_box3 = asfloat(g.media_cb.Load4(raw_addr(g.media_cb_off, (med_base + 7u) * 16u + 48u)));

                        float3 d_med = float3(cur_y_r - m_2.x, cur_z_r - m_2.y, cur_x_r - m_2.z);
                        float3 m_local;
                        m_local.x = mad(m_box2.z, d_med.z, mad(m_box1.z, d_med.y, m_box0.z * d_med.x));
                        m_local.y = mad(m_box2.y, d_med.z, mad(m_box1.y, d_med.y, m_box0.y * d_med.x));
                        m_local.z = mad(m_box2.x, d_med.z, mad(m_box1.x, d_med.y, m_box0.x * d_med.x));

                        float m_rad_s = (m_box3.z != 0.0f) ? m_box3.z : 1e-4f;
                        uint m_shape = (m_3_tail.z >> 2u) & 1u;
                        float disc_b = mad(-m_box3.z, m_local.y, mad(m_box3.y, m_local.x, 1.0f));
                        float disc = mad(mul_legacy(4.0f, m_local.y), m_rad_s, disc_b * disc_b);
                        float u_m = mul_legacy(sqrt(disc) - disc_b, rcp(2.0f * m_rad_s));
                        float v_m = mul_legacy(m_local.x, rcp(mad(u_m, m_box3.z, 1.0f)));
                        float w_m = mul_legacy(m_local.z, rcp(mad(m_box3.x, v_m, mad(u_m, m_box3.w, 1.0f))));

                        float3 m_fall = (m_shape == 1u)
                            ? float3(asfloat(asuint(v_m) & 0x7fffffffu), asfloat(asuint(u_m) & 0x7fffffffu), asfloat(asuint(w_m) & 0x7fffffffu))
                            : (float3)sqrt(w_m * w_m + u_m * u_m + v_m * v_m);
                        float3 m_edge = float3(
                            exp2(mul_legacy(log2(saturate(mad(m_box0.w, -m_fall.z, m_box0.w))), f16tof32(asuint(m_2.w) >> 16u))),
                            exp2(mul_legacy(log2(saturate(mad(m_box1.w, -m_fall.y, m_box1.w))), f16tof32(asuint(m_2.w) & 65535u))),
                            exp2(mul_legacy(log2(saturate(mad(m_box2.w, -m_fall.x, m_box2.w))), f16tof32(m_3_tail.z >> 16u))));
                        uint m_u_byte = g.media_cb.Load(raw_addr(g.media_cb_off, (med_base + 6u) * 16u + 12u)) & 255u;
                        float m_fade = mul_legacy(mul_legacy(mul_legacy(asfloat(0x3b808081u), m_edge.x), m_edge.y), m_edge.z) * (float)m_u_byte;
                        float m_ns0 = f16tof32(m_3_tail.x & 65535u);
                        float m_ns1 = f16tof32(m_3_tail.x >> 16u);
                        float m_w_fin = m_fade;
                        if (m_ns0 != 0.0f && m_ns1 < 10000.0f)
                        {
                            float3 ns_uv = float3(
                                mad(f16tof32(asuint(m_4.x) >> 16u), w_m, f16tof32(asuint(m_4.x) & 65535u)),
                                mad(f16tof32(asuint(m_4.w) >> 16u), u_m, f16tof32(asuint(m_4.y) >> 16u)),
                                mad(f16tof32(asuint(m_4.w) & 65535u), v_m, f16tof32(asuint(m_4.y) & 65535u)));
                            float ns_v = g.t0_tex3d_172.SampleLevel(s4, ns_uv, 0.0f).x;
                            float ns_t = saturate(mad(ns_v, m_ns1, m_ns0));
                            m_w_fin = saturate(mul_legacy(rcp_pos_inf(ns_t), (m_fade - 1.0f) + ns_t));
                        }
                        if (m_w_fin > 0.0f)
                        {
                            float3 mc0 = float3(mul_legacy(m_w_fin, m_col0.x), mul_legacy(m_w_fin, m_col0.y), mul_legacy(m_w_fin, m_col0.z));
                            float3 mc1 = float3(mul_legacy(m_w_fin, m_col1.x), mul_legacy(m_w_fin, m_col1.y), mul_legacy(m_w_fin, m_col1.z));
                            float m_mc = max(mc0.x, max(mc0.y, mc0.z));
                            uint2 m_5_2 = g.media_cb.Load2(raw_addr(g.media_cb_off, (med_base + 5u) * 16u + 8u));
                            uint m_4_8 = g.media_cb.Load(raw_addr(g.media_cb_off, (med_base + 4u) * 16u + 8u));
                            float mg0 = mul_legacy(asfloat(0x3d042108u), (float)((m_3_tail.z >> 3u) & 31u));
                            float mg1 = mul_legacy(asfloat(0x3d042108u), (float)((m_3_tail.z >> 8u) & 31u));
                            float4 m_e = float4(
                                mul_legacy(m_mc, f16tof32(m_3_tail.y >> 16u)),
                                mul_legacy(m_mc, f16tof32(m_5_2.y >> 16u)),
                                mul_legacy(m_mc, f16tof32(m_5_2.y & 65535u)),
                                mul_legacy(m_mc, f16tof32(m_4_8 & 65535u)));
                            if ((m_3_tail.z & 3u) != 0u)
                            {
                                float om = 1.0f - m_fade;
                                box_acc_s1 = float3(mad(mc1.z - box_acc_s1.x, m_fade, mul_legacy(om, box_acc_s1.x)),
                                                    mad(mc1.y - box_acc_s1.y, m_fade, mul_legacy(om, box_acc_s1.y)),
                                                    mad(mc1.x - box_acc_s1.z, m_fade, mul_legacy(om, box_acc_s1.z)));
                                box_base_s0 = float3(mad(mc0.x - box_base_s0.x, m_fade, mul_legacy(om, box_base_s0.x)),
                                                     mad(mc0.y - box_base_s0.y, m_fade, mul_legacy(om, box_base_s0.y)),
                                                     mad(mc0.z - box_base_s0.z, m_fade, mul_legacy(om, box_base_s0.z)));
                                h_s0 = float3(mad(mc0.x - h_s0.x, m_fade, mul_legacy(om, h_s0.x)),
                                              mad(mc0.y - h_s0.y, m_fade, mul_legacy(om, h_s0.y)),
                                              mad(mc0.z - h_s0.z, m_fade, mul_legacy(om, h_s0.z)));
                                sc_phase_acc = mad(m_e.x - sc_phase_acc, m_fade, sc_phase_acc);
                                env_lo = mad(m_e.y - env_lo, m_fade, env_lo);
                                env_hi = mad(m_e.z - env_hi, m_fade, env_hi);
                                sc_norm_acc = mad(m_e.w - sc_norm_acc, m_fade, sc_norm_acc);
                                box_dens = mad(m_mc - box_dens, m_fade, box_dens);
                            }
                            else
                            {
                                box_acc_s1 += mc1.zyx;
                                box_base_s0 += mc0;
                                h_s0 += mc0;
                                sc_phase_acc += m_e.x;
                                env_lo += m_e.y;
                                env_hi += m_e.z;
                                sc_norm_acc += m_e.w;
                                box_dens += m_mc;
                            }
                            box_g = mad(mad(mg1, box_g - mg0, mg0 - box_g), m_fade, box_g);
                        }
                        }
                        active_med ^= med_bit;
                        if (active_med == 0u || ++m_guard >= 4096u)
                            break;
                    }
                }
            }
        }

        float inv_box_dens = (box_dens > 0.0f) ? rcp(box_dens) : box_dens;
        float sc_phase = (box_dens > 0.0f) ? mul_legacy(inv_box_dens, sc_phase_acc) : sc_phase_acc;
        float sc_norm = (box_dens > 0.0f) ? mul_legacy(inv_box_dens, sc_norm_acc) : sc_norm_acc;
        float env_lo_n = (box_dens > 0.0f) ? mul_legacy(inv_box_dens, env_lo) : env_lo;
        float env_hi_n = (box_dens > 0.0f) ? mul_legacy(inv_box_dens, env_hi) : env_hi;

        float3 fin_s1 = box_acc_s1.zyx;
        float3 fin_h_s0 = h_s0;
        float ns_att = saturate(mad(sample_t, g.cb150_496.x, g.cb150_496.y));
        if (ns_att < 1.0f && (env_lo_n != 0.0f || env_hi_n != 0.0f))
        {
            float3 n_dir = g.cb150_512.xyz * sc_norm;
            float2 n_uv_s = g.cb150_488;
            float n_x = sample_w_pos.y * n_uv_s.x;
            float n_y = sample_w_pos.x * n_uv_s.x;
            float n_z = sample_w_pos.z * n_uv_s.y;
            uint base_c = asuint(g.cb150_496.z) * 3u;
            float3 ofs_a = float3(asfloat(kCode[min((((base_c + 0u) << 2u) + 16u) >> 2u, 71u)]),
                                  asfloat(kCode[min((((base_c + 1u) << 2u) + 16u) >> 2u, 71u)]),
                                  asfloat(kCode[min((((base_c + 2u) << 2u) + 16u) >> 2u, 71u)]));
            float3 ofs_b = float3(asfloat(kCode[min((((base_c + 3u) << 2u) + 16u) >> 2u, 71u)]),
                                  asfloat(kCode[min((((base_c + 4u) << 2u) + 16u) >> 2u, 71u)]),
                                  asfloat(kCode[min((((base_c + 5u) << 2u) + 16u) >> 2u, 71u)]));
            float3 u0 = float3(mad(n_x, 4.0f, -g.cb150_496.w * n_dir.x),
                               mad(n_y, 4.0f, -g.cb150_496.w * n_dir.y),
                               mad(n_z, 4.0f, -g.cb150_496.w * n_dir.z));
            float3 u1 = float3(mad(n_x, 4.0f, -(g.cb150_496.w - 1.0f) * n_dir.x),
                               mad(n_y, 4.0f, -(g.cb150_496.w - 1.0f) * n_dir.y),
                               mad(n_z, 4.0f, -(g.cb150_496.w - 1.0f) * n_dir.z));
            float ns_a = g.t0_tex3d_172.SampleLevel(s4, mad(ofs_a, sc_norm, u0), 0.0f).x;
            float ns_b = g.t0_tex3d_172.SampleLevel(s4, mad(ofs_b, sc_norm, u1), 0.0f).x;
            float ns_bl = mad(g.cb150_496.w, ns_b - ns_a, ns_a - env_lo_n);
            float ns_s = saturate(mul_legacy(ns_bl, rcp(env_hi_n)));
            float ns_f = mad(-(ns_s * ns_s), mad(-2.0f, ns_s, 3.0f), 1.0f);
            float ns_k = mad(ns_f, ns_att, (ns_s * ns_s) * mad(-2.0f, ns_s, 3.0f));
            fin_h_s0 = float3(mul_legacy(ns_k, h_s0.x), mul_legacy(ns_k, h_s0.y), mul_legacy(ns_k, h_s0.z));
            fin_s1 = float3(mul_legacy(ns_k, box_acc_s1.z), mul_legacy(ns_k, box_acc_s1.y), mul_legacy(ns_k, box_acc_s1.x));
        }
        float3 fin_s0 = box_base_s0 + fin_h_s0;

        float3 rel_l = float3(lh.pos_yxz.y - cur_z_r, lh.pos_yxz.x - cur_y_r, lh.pos_yxz.z - cur_x_r);
        float d2_l = dot(rel_l, rel_l);
        float inv_d_l = rsqrt(d2_l);
        float3 dir_n = float3(mul_legacy(inv_d_l, rel_l.x), mul_legacy(inv_d_l, rel_l.y), mul_legacy(inv_d_l, rel_l.z));

        float3 lit_rgb = 0.0f;
        float att_light = 0.0f;
        float3 avg_l_dir = 0.0f;
        float phase_param = 0.0f;

        if (!is_type_0)
        {
            float att = b_att_1 ? box_g : 1.0f;
            if (b_att_2)
                att = mul_legacy(att, 1.0f - box_g);
            if (has_sh_planes && w60 >= 16777216u)
            {
                float sh_plane_w = 1.0f;
                uint cnt_p = w60 >> 24u;
                for (uint pi = 0u; pi < cnt_p; ++pi)
                {
                    float4 pl = asfloat(g.lights_a.Load4(raw_addr_g(g.lights_a_off, light_base + (pi << 5u) + 160u)));
                    float pw = saturate(mad(-rel_l.z, pl.z, mad(-rel_l.x, pl.y, -rel_l.y * pl.x)) + pl.w);
                    sh_plane_w = mul_legacy(pw * pw, sh_plane_w);
                }
                if (sh_plane_inv)
                    sh_plane_w = 1.0f - sh_plane_w;
                att = mul_legacy(sh_plane_w, att);
            }
            att = sh_fade_val * att;

            if (att != 0.0f)
            {
                float sh_v = 1.0f;
                if (has_shadow)
                {
                    float3 sh_rel = sample_cam_r + sh_off_48.zyw + g.cb126_220.yxz;
                    float3 sh_p;
                    sh_p.x = mad(sh_col0.z, sh_rel.z, mad(sh_col0.x, sh_rel.y, sh_col0.y * sh_rel.x));
                    sh_p.y = mad(sh_col1.y, sh_rel.z, mad(sh_col0.w, sh_rel.y, sh_col1.x * sh_rel.x));
                    sh_p.z = mad(sh_off_48.x, sh_rel.z, mad(sh_col1.z, sh_rel.y, sh_col1.w * sh_rel.x));
                    uint sh_tex_id = min(sh_tex_slot & 134217727u, TITLE_LIMIT);
                    float raw_sh = 1.0f;
                    if ((sh_flags & 3u) == 3u)
                    {
                        float sh_cmp = mad(sh_bias_vec.x, sqrt(dot(sh_rel, sh_rel)), -sh_bias_vec.z);
                        Texture2D<float4> sh_t2d = ResourceDescriptorHeap[sh_tex_id];
                        float inv_z = rcp(sh_p.z);
                        float2 sh_uv = float2(mad(mul_legacy(sh_p.x, inv_z), -0.5f, 0.5f),
                                              mad(mul_legacy(sh_p.y, inv_z), 0.5f, 0.5f));
                        raw_sh = sh_t2d.SampleCmpLevelZero(s5, sh_uv, sh_cmp);
                    }
                    else
                    {
                        float sh_cmp = mad(sh_bias_vec.x, sqrt(dot(sh_p, sh_p)), -sh_bias_vec.z);
                        Texture2DArray<float4> sh_tarr = ResourceDescriptorHeap[sh_tex_id];
                        float inv_sh_l = rsqrt(dot(sh_p, sh_p));
                        float3 sh_d = float3(mul_legacy(-sh_p.x, inv_sh_l), mul_legacy(-sh_p.y, inv_sh_l), mul_legacy(-sh_p.z, inv_sh_l));
                        float su, sv;
                        uint sface;
                        cube_proj_2darray(sh_d, su, sv, sface);
                        float sslice = (float)(sface >> ((sh_flags >> 6u) & 1u));
                        raw_sh = sh_tarr.SampleCmpLevelZero(s5, float3(su, sv, sslice), sh_cmp);
                    }
                    sh_v = mad(mul_legacy(asfloat(0x3b808081u), raw_sh - 1.0f), sh_strength_b, 1.0f);
                }
                float att_sh = mul_legacy(mad(mul_legacy(asfloat(0x3b808081u), sh_v - 1.0f), sh_strength_b, 1.0f), att);
                if (att_sh != 0.0f)
                {
                    float dot_ld = mad(rel_l.z, ldir_w.z, mad(rel_l.y, ldir_w.y, rel_l.x * ldir_w.x));
                    float3 l_fin_dir = dir_n;
                    float3 c0_rgb = 1.0f;
                    float3 c1_rgb = 1.0f;
                    float final_att = 0.0f;
                    float cb_mix_d2 = d2_l;

                    if (is_type_1)
                    {
                        float dist_dot = -dot_ld;
                        float radial_d = max(0.0f, dist_dot - f16tof32(w92 >> 16u));
                        float rad_s = saturate(radial_d * f16tof32(w92 & 65535u));
                        float3 q_off_v = mad(ldir_w, q_off_shift, rel_l);
                        float q_l2 = dot(q_off_v, q_off_v);
                        float inv_ql = rsqrt(q_l2);
                        l_fin_dir = float3(mul_legacy(q_off_v.x, inv_ql), mul_legacy(q_off_v.y, inv_ql), mul_legacy(q_off_v.z, inv_ql));

                        float fall_d = saturate(mad(-d2_l * l_inv_r2, d2_l * l_inv_r2, 1.0f));
                        float d_s_w = saturate(mad(d2_l, w88, w56));
                        float att_0 = mul_legacy(mul_legacy(att_sh, d_s_w), (ies_val_const >= dist_dot) ? 1.0f : 0.0f);
                        att_0 = mul_legacy(att_0, fall_d * fall_d);

                        float cone_dot = dot(-ldir_w, dir_n);
                        float ang_s = saturate(mad(cone_dot, f16tof32(lh.w28 & 65535u), f16tof32(lh.w28 >> 16u)));
                        float cone_q = mad(ang_s * ang_s * ang_s * ang_s, mad(-2.0f, ang_s * ang_s, 3.0f), ang_s - ang_s * ang_s);
                        float inv_q = rcp(q_l2 + w80_lo_sq);
                        float q_edge = mad(rad_s * rad_s * (f16tof32(lh.w64_76.y & 65535u) - f16tof32(lh.w64_76.y >> 16u)),
                                           mad(-2.0f, rad_s, 3.0f),
                                           f16tof32(lh.w64_76.y >> 16u));
                        float q_es = saturate(mul_legacy(q_edge, length(mad(dot_ld, ldir_w, -rel_l))));
                        float q_sm = mad(-(q_es * q_es), mad(-2.0f, q_es, 3.0f), 1.0f);
                        float q_w = mul_legacy(mul_legacy(mul_legacy(att_0, ang_s), cone_q), q_sm);
                        final_att = mul_legacy(q_w, mul_legacy(w80_lo_sq, inv_q));

                        if (has_cookie0)
                        {
                            float2 qh = float2(0.5f * f16tof32(w112 & 65535u), 0.5f * f16tof32(w112 >> 16u));
                            float2 c0_s = float2(f16tof32(lh.w32_44.z & 65535u), f16tof32(lh.w32_44.z >> 16u));
                            float3 prev_p = cur_t * g.unnorm_ray;
                            float3 next_p = float3(next_t * g.unnorm_ray.x, next_t * g.unnorm_ray.y, mul_legacy(next_t, g.unnorm_ray.z));
                            float3 lp0 = lh.pos_yxz.yxz - prev_p;
                            float3 lp1 = lh.pos_yxz.yxz - next_p;
                            float3 lp_d = lp1 - lp0;
                            Texture2D<float4> c0 = ResourceDescriptorHeap[cookie0_idx];
                            float3 acc_c0 = 0.0f;
                            [unroll]
                            for (uint ti = 0u; ti < 4u; ++ti)
                            {
                                float jt = mul_legacy(0.25f, (float)ti + g.step_jitter_t);
                                float3 lp = mad(jt, lp_d, lp0);
                                float lz = mad(ldir_w.z, lp.z, mad(ldir_w.y, lp.y, ldir_w.x * lp.x));
                                float lx = mad(up_u_w.z, lp.z, mad(up_u_w.y, lp.y, up_u_w.x * lp.x));
                                float ly = mad(side_u.z, lp.z, mad(side_u.y, lp.y, side_u.x * lp.x));
                                float inv_z = rcp(lz * c0_s.y);
                                float2 uv0 = float2(mad(qh.x, mul_legacy(ly * c0_s.x, inv_z), 0.5f),
                                                    mad(qh.y, mul_legacy(-lx * c0_s.x, inv_z), 0.5f));
                                acc_c0 += c0.SampleLevel(s3, uv0, 0.0f).xyz;
                            }
                            c0_rgb = float3(mul_legacy(0.25f, acc_c0.x), mul_legacy(0.25f, acc_c0.y), mul_legacy(0.25f, acc_c0.z));
                        }
                        if (has_cookie1)
                        {
                            Texture2D<float4> c1 = ResourceDescriptorHeap[cookie1_idx];
                            float c1_d = mad(asfloat(0xbb808081u), (float)(w64 >> 24u), dist_dot);
                            float c1_lod = mul_legacy(cookie_mip_bias, saturate(c1_d * f16tof32(w80 & 65535u)));
                            float inv_z = rcp(1.0f + c1_d);
                            float px_u = mad(side_u.z, q_off_v.z, mad(side_u.y, q_off_v.y, side_u.x * q_off_v.x));
                            float py_u = mad(up_u_w.z, q_off_v.z, mad(up_u_w.y, q_off_v.y, up_u_w.x * q_off_v.x));
                            float2 uv1 = float2(mad(-px_u * f16tof32(w116 & 65535u), inv_z, f16tof32(w120 & 65535u)),
                                                mad(py_u * f16tof32(w116 >> 16u), inv_z, f16tof32(w120 >> 16u)));
                            c1_rgb = c1.SampleLevel(s0, uv1, c1_lod).xyz;
                        }
                    }
                    else if (!has_shape)
                    {
                        float fall_p = saturate(mad(-d2_l * l_inv_r2, d2_l * l_inv_r2, 1.0f));
                        float d_p_w = saturate(mad(d2_l, w88, w56));
                        final_att = mul_legacy(mul_legacy(mul_legacy(mul_legacy(att_sh, w80_lo_sq), fall_p * fall_p), d_p_w), rcp(d2_l));
                        float3 cube_d = float3(
                            mad(side_u.z, dir_n.z, mad(side_u.y, dir_n.y, side_u.x * dir_n.x)),
                            mad(-up_u_w.z, dir_n.z, mad(-up_u_w.y, dir_n.y, -up_u_w.x * dir_n.x)),
                            mad(ldir_w.z, dir_n.z, mad(ldir_w.y, dir_n.y, ldir_w.x * dir_n.x)));
                        if (has_cookie0)
                        {
                            TextureCube<float4> cb0 = ResourceDescriptorHeap[cookie0_idx];
                            c0_rgb = cb0.SampleLevel(s1, cube_d, 0.0f).xyz;
                        }
                        if (has_cookie1)
                        {
                            TextureCube<float4> cb1 = ResourceDescriptorHeap[cookie1_idx];
                            c1_rgb = cb1.SampleLevel(s4, cube_d, mul_legacy(40.0f, w44_lo)).xyz;
                        }
                    }
                    else if (is_type_2)
                    {
                        float3 d_cap0 = sample_cam_r - cap_half;
                        float tc = saturate(mul_legacy(dot(d_cap0, cap_vec), rcp(cap_len2)));
                        float3 cp = mad(tc, cap_vec, cap_half) - sample_cam_r;
                        float cp2 = dot(cp, cp);
                        cb_mix_d2 = cp2;
                        float inv_cp = rsqrt(cp2);
                        float fall_c = saturate(mad(-cp2 * l_inv_r2, cp2 * l_inv_r2, 1.0f));
                        float d_c_w = saturate(mad(cp2, w88, w56));
                        final_att = mul_legacy(mul_legacy(mul_legacy(mul_legacy(att_sh, fall_c * fall_c), d_c_w), w80_lo_sq), rcp(cp2));
                        l_fin_dir = float3(mul_legacy(cp.x, inv_cp), mul_legacy(cp.y, inv_cp), mul_legacy(cp.z, inv_cp));
                        float c_bias = mul_legacy(asfloat(0x3b808081u), (float)(w48 >> 24u));
                        float3 cb_v = mad(c_bias, (lh.pos_yxz.yxz - (sample_cam_r + cp)), cp);
                        float3 cube_d = float3(
                            mad(side_u.z, cb_v.z, mad(side_u.y, cb_v.y, side_u.x * cb_v.x)),
                            mad(-up_u_w.z, cb_v.z, mad(-up_u_w.y, cb_v.y, -up_u_w.x * cb_v.x)),
                            mad(ldir_w.z, cb_v.z, mad(ldir_w.y, cb_v.y, ldir_w.x * cb_v.x)));
                        if (has_cookie0)
                        {
                            TextureCube<float4> cb0 = ResourceDescriptorHeap[cookie0_idx];
                            c0_rgb = cb0.SampleLevel(s1, cube_d, 0.0f).xyz;
                        }
                        if (has_cookie1)
                        {
                            TextureCube<float4> cb1 = ResourceDescriptorHeap[cookie1_idx];
                            c1_rgb = cb1.SampleLevel(s4, cube_d, mul_legacy(40.0f, w44_lo)).xyz;
                        }
                    }
                    else
                    {
                        if (dot_ld < 0.0f)
                        {
                            float fall_s = saturate(mad(-d2_l * l_inv_r2, d2_l * l_inv_r2, 1.0f));
                            float d_s_w = saturate(mad(d2_l, w88, w56));
                            float q_hx = w44_lo;
                            float q_hy = w44_hi;
                            float d_s = dot(-rel_l, side_u);
                            float d_u = dot(-rel_l, up_u_w);
                            bool neg_u = (0.0f <= d_u);
                            bool neg_s = (0.0f <= d_s);
                            float3 b_u0 = -rel_l - d_s * side_u - (neg_u ? q_hx : -q_hx) * up_u_w;
                            float3 b_hy_v = -rel_l - d_u * up_u_w - (neg_s ? q_hy : -q_hy) * side_u;
                            float sh_dot_u = dot(up_u_w, normalize(b_u0));
                            float cy = saturate(mad(neg_u ? -sh_dot_u : sh_dot_u, f16tof32(lh.w28 & 65535u), f16tof32(lh.w28 >> 16u)));
                            float cy_w = mul_legacy(mul_legacy(att_sh, d_s_w), mad(-2.0f, cy, 3.0f));
                            float3 b_hv_n = normalize(b_hy_v);
                            float sh_dot_s = dot(side_u, b_hv_n);
                            float cx = saturate(mad(neg_s ? -sh_dot_s : sh_dot_s, f16tof32(lh.w32_44.z & 65535u), f16tof32(lh.w32_44.z >> 16u)));
                            float cx_w = mul_legacy(cy_w, mad(-2.0f, cx, 3.0f));
                            float cxy = (fall_s * cy) * cx;
                            float att_edge = mul_legacy(cx_w, cxy * cxy);

                            float3 n_up_0 = mad(-q_hy, side_u, rel_l - q_hx * up_u_w);
                            float3 n_dn_0 = mad(-q_hy, side_u, rel_l + q_hx * up_u_w);
                            float3 c_11 = mad(q_hy, side_u, rel_l + q_hx * up_u_w);
                            float3 c_01 = mad(q_hy, side_u, rel_l - q_hx * up_u_w);
                            float3 qn0 = eval_quad_norm(n_dn_0, n_up_0);
                            float3 qn1 = eval_quad_norm(c_11, n_dn_0);
                            float3 qn2 = eval_quad_norm(c_01, c_11);
                            float3 qn3 = eval_quad_norm(n_up_0, c_01);
                            float sa = max(0.0f, acos_neg_approx(dot(qn0, qn1)) + acos_neg_approx(dot(qn1, qn2))
                                               + acos_neg_approx(dot(qn2, qn3)) + acos_neg_approx(dot(qn3, qn0))
                                               - asfloat(0x40c90fdbu));
                            final_att = mul_legacy(att_edge, sa);
                            float w80_lo = f16tof32(w80 & 65535u);
                            float w80_hi = f16tof32(w80 >> 16u);
                            if (has_cookie0)
                            {
                                Texture2D<float4> c0 = ResourceDescriptorHeap[cookie0_idx];
                                float inv_z = mul_legacy(rcp(1.0f - dot_ld), 0.5f);
                                float2 uv0 = float2(mad(d_s * w80_hi * f16tof32(w112 & 65535u), inv_z, 0.5f),
                                                    mad(-d_u * w80_lo * f16tof32(w112 >> 16u), inv_z, 0.5f));
                                c0_rgb = c0.SampleLevel(s1, uv0, 0.0f).xyz;
                            }
                            if (has_cookie1)
                            {
                                Texture2D<float4> c1 = ResourceDescriptorHeap[cookie1_idx];
                                float inv_z = rcp(1.0f - dot_ld);
                                float c1_lod = mul_legacy(cookie_mip_bias, saturate(mul_legacy(-0.5f * dot_ld, w80_hi + w80_lo)));
                                float2 uv1 = float2(mad(d_s * f16tof32(w116 & 65535u), inv_z, f16tof32(w120 & 65535u)),
                                                    mad(-d_u * f16tof32(w116 >> 16u), inv_z, f16tof32(w120 >> 16u)));
                                c1_rgb = c1.SampleLevel(s0, uv1, c1_lod).xyz;
                            }
                        }
                    }

                    float3 c1_tinted = 1.0f + c1_blend * (c1_rgb - 1.0f);
                    float3 c_comb = col_scaled;
                    if (has_cookie0)
                    {
                        float3 cb = c0_rgb;
                        uint tint_u = w64 & 16777215u;
                        if (tint_u != 0u)
                        {
                            float3 tint = float3((float)(tint_u & 255u),
                                                 (float)((tint_u >> 8u) & 255u),
                                                 (float)(tint_u >> 16u));
                            float3 tc = saturate(mad(asfloat(0x3b808081u), tint, 1.0f - c0_rgb.y));
                            cb = float3(mul_legacy(tc.x, c0_rgb.x), mul_legacy(tc.y, c0_rgb.x), mul_legacy(tc.z, c0_rgb.x));
                        }
                        float cb_mix = saturate(mad(f16tof32(w52 & 65535u), cb_mix_d2, w100));
                        c_comb = float3(mul_legacy(mad(cb_mix, 1.0f - cb.x, cb.x), col_scaled.x),
                                        mul_legacy(mad(cb_mix, 1.0f - cb.y, cb.y), col_scaled.y),
                                        mul_legacy(mad(cb_mix, 1.0f - cb.z, cb.z), col_scaled.z));
                    }
                    lit_rgb = has_cookie1 ? float3(mul_legacy(c_comb.x, c1_tinted.x),
                                                   mul_legacy(c_comb.y, c1_tinted.y),
                                                   mul_legacy(c_comb.z, c1_tinted.z))
                                          : c_comb;
                    att_light = final_att;
                    phase_param = mul_legacy(asfloat(0x3c010204u), (float)(w52 >> 25u));
                    avg_l_dir = l_fin_dir;
                }
            }
        }

        float3 sc_col = 0.0f;
        if (att_light > 0.0f)
        {
            float g_eff = mad(-phase_param, sc_phase, sc_phase);
            float cos_theta = dot(avg_l_dir, g.ray_dir);
            float hg_denom = mad(mul_legacy(-2.0f, cos_theta), g_eff, mad(g_eff, g_eff, 1.0f));
            float hg = mul_legacy(mad(-g_eff, g_eff, 1.0f), rcp(exp2(mul_legacy(1.5f, log2(hg_denom)))));
            float pf = mul_legacy(asfloat(0x3da2f983u), hg);
            float3 a_l = float3(mul_legacy(lit_rgb.x, att_light),
                                mul_legacy(lit_rgb.y, att_light),
                                mul_legacy(lit_rgb.z, att_light));
            sc_col = float3(mul_legacy(a_l.x, pf), mul_legacy(a_l.y, pf), mul_legacy(a_l.z, pf));
        }

        float3 sc_ext = float3(mul_legacy(sc_col.x, fin_s0.x), mul_legacy(sc_col.y, fin_s0.y), mul_legacy(sc_col.z, fin_s0.z));
        float3 sigma_t = float3(max(1e-6f, fin_s1.x), max(1e-6f, fin_s1.y), max(1e-6f, fin_s1.z));
        float3 inv_sig = rcp(sigma_t);

        if (cur_t < g.depth_t && g.depth_t < next_t)
        {
            float dt_d = g.depth_t - cur_t;
            float3 tr_d = exp2(dt_d * asfloat(0xbfb8aa3bu) * fin_s1);
            float3 acc_d = float3(mul_legacy(1.0f - tr_d.x, sc_ext.x),
                                  mul_legacy(1.0f - tr_d.y, sc_ext.y),
                                  mul_legacy(1.0f - tr_d.z, sc_ext.z));
            st.out1_rgb = mad(float3(mul_legacy(acc_d.x, inv_sig.x),
                                     mul_legacy(acc_d.y, inv_sig.y),
                                     mul_legacy(acc_d.z, inv_sig.z)),
                              step_rgb,
                              st.out1_rgb + seg_acc);
            did_clamp = 1u;
        }

        float neg_k = mul_legacy(asfloat(0xbfb8aa3bu), step_len);
        float3 tr = float3(exp2(mul_legacy(neg_k, fin_s1.x)),
                           exp2(mul_legacy(neg_k, fin_s1.y)),
                           exp2(mul_legacy(neg_k, fin_s1.z)));
        float3 om_tr = 1.0f - tr;
        float3 step_int = float3(mul_legacy(mul_legacy(om_tr.x, sc_ext.x), inv_sig.x),
                                 mul_legacy(mul_legacy(om_tr.y, sc_ext.y), inv_sig.y),
                                 mul_legacy(mul_legacy(om_tr.z, sc_ext.z), inv_sig.z));
        float3 col_out = step_int * step_rgb;
        seg_acc += col_out;

        step_rgb = float3(mul_legacy(tr.x, step_rgb.x),
                          mul_legacy(tr.y, step_rgb.y),
                          mul_legacy(tr.z, step_rgb.z));
        cur_last_z = col_out.x;
        float w_max = max(step_int.x, max(step_int.y, step_int.z));

        float3 px_world;
        px_world.x = l_tail_a.w + mad(l_tail_c.x, cur_y_r, mad(l_tail_b.x, cur_x_r, l_tail_a.x * cur_z_r));
        px_world.y = l_tail_b.w + mad(l_tail_c.y, cur_y_r, mad(l_tail_b.y, cur_x_r, l_tail_a.y * cur_z_r));
        px_world.z = l_tail_c.w + mad(l_tail_c.z, cur_y_r, mad(l_tail_b.z, cur_x_r, l_tail_a.z * cur_z_r));

        st.tail_acc[0] += w_max;
        st.tail_acc[1] = mad(w_max, cur_z_r, st.tail_acc[1]);
        st.tail_acc[2] = mad(w_max, cur_y_r, st.tail_acc[2]);
        st.tail_acc[3] = mad(w_max, cur_x_r, st.tail_acc[3]);
        st.tail_acc[4] += 1.0f;
        st.tail_acc[5] = mad(w_max, px_world.z, st.tail_acc[5]);
        st.tail_acc[6] = mad(w_max, px_world.x, st.tail_acc[6]);
        st.tail_acc[7] = mad(w_max, px_world.y, st.tail_acc[7]);

        float next_last_r = mul_legacy(om_tr.y, sc_ext.y) * inv_sig.y;
        if (g.is_mod3)
        {
            float3 vis_w = col_out * global_dens;
            if (vis_w.x > 1e-4f || vis_w.y > 1e-4f || vis_w.z > 1e-4f)
            {
                float slice_f = mul_legacy(g.cb126_592.x, log2(mad(saturate(mul_legacy(cur_t, g.cb126_576_rcp)), g.cb126_592.y, 1.0f)));
                int sl_i = (int)slice_f;
                float4 prev_3d = g.rw3d.Load(int3(g.out3_coord.x, g.out3_coord.y, sl_i));
                st.min_slice = max(st.min_slice, (uint)sl_i);
                st.max_slice = min(st.max_slice, (uint)sl_i);
                float3 sum_3d = prev_3d.xyz + col_out;
                g.rw3d[uint3(g.out3_coord.x, g.out3_coord.y, (uint)sl_i)] = float4(sum_3d, prev_3d.w);
                next_last_r = sum_3d.z;
            }
        }
        cur_last_r = next_last_r;

        step_idx++;
        if (next_t >= g.depth_t || (float)step_idx >= steps)
            break;
        cur_t = next_t;
    }

    if (st.tail_acc[0] > 0.0f && st.tail_acc[4] > 0.0f)
    {
        float inv_wsum = rcp(st.tail_acc[0]);
        float3 avg_c = float3(mul_legacy(st.tail_acc[1], inv_wsum),
                              mul_legacy(st.tail_acc[2], inv_wsum),
                              mul_legacy(st.tail_acc[3], inv_wsum));
        float3 avg_p = float3(mul_legacy(st.tail_acc[6], inv_wsum),
                              mul_legacy(st.tail_acc[7], inv_wsum),
                              mul_legacy(st.tail_acc[5], inv_wsum));
        float d_f = mad(-g.cam_fwd.z, avg_c.z, mad(-g.cam_fwd.y, avg_c.x, -g.cam_fwd.x * avg_c.y));
        float4 clip_p = mad(g.vp_c0, avg_p.x, mad(g.vp_c1, avg_p.y, mad(g.vp_c2, avg_p.z, g.vp_c3)));
        float inv_cw = rcp(clip_p.w);
        float2 ndc_xy = float2(mul_legacy(clip_p.x, inv_cw), mul_legacy(clip_p.y, inv_cw));
        float dw = mul_legacy(st.tail_acc[0], rcp(st.tail_acc[4]));
        st.col_a.w = mad(st.tail_acc[0], rcp(st.tail_acc[4]), st.col_a.w);
        st.col_a.x = mad(mad(0.5f, ndc_xy.x, g.out_off_f.x), dw, st.col_a.x);
        st.col_a.y = mad(mad(-0.5f, ndc_xy.y, g.out_off_f.y), dw, st.col_a.y);
        st.col_a.z = mad(d_f, dw, st.col_a.z);
    }

    if (did_clamp == 0u && g.depth_valid && proj_t1 <= g.depth_t)
        st.out1_rgb += seg_acc;
    st.col_b_rgb += seg_acc;
    st.last_z = cur_last_z;
    st.last_r = cur_last_r;
}

[WaveSize(32)]
[numthreads(32, 1, 1)]
void main(uint3 gid3 : SV_GroupID, uint lane_id : SV_GroupIndex)
{
    uint t0_base = (ud[1].x >> 5u) << 2u;
    uint t1_base = (ud[1].y >> 5u) << 2u;

    uint lane_x = lane_id & 7u;
    uint lane_y = (lane_id >> 3u) & 3u;
    uint tile_idx_arg = gid3.x + ud[1].w;

    uint4 t0_40 = table_lists.Load4(t0_base + 40u);
    uint4 t0_400 = table_lists.Load4(t0_base + 400u);
    uint2 t0_0 = table_lists.Load2(t0_base + 0u);
    uint t0_0_z = table_lists.Load(t0_base + 8u);

    GlobalFrameData g;
    g.lights_a = open_raw((int)t0_40.x, g.lights_a_off);
    g.shadow_buf = open_raw((int)t0_0.x, g.shadow_buf_off);
    g.ies_tab = open_raw((int)t0_0_z, g.ies_tab_off);
    g.cb150 = open_cbv((int)t0_400.y, g.cb150_off);
    g.media_cb = open_cbv((int)t0_400.x, g.media_cb_off);

    uint3 t1_0 = table_lists.Load3(t1_base + 0u);
    Buffer<float4> tile_buf = ResourceDescriptorHeap[min(t1_0.x, NULL_SLOT)];
    uint cb125_r_off;
    ByteAddressBuffer cb125_r = open_raw((int)t1_0.z, cb125_r_off);
    g.cb125 = open_cbv((int)table_lists.Load(t1_base + 60u), g.cb125_off);

    float frame_f = asfloat(g.cb150.Load(g.cb150_off + 1200u));
    uint2 tile_dims = g.cb150.Load2(g.cb150_off + 2416u);
    float2 screen_scale = asfloat(g.cb150.Load2(g.cb150_off + 432u));
    float2 out3_scale = asfloat(g.cb150.Load2(g.cb150_off + 464u));

    uint tile_flat = tile_dims.x * tile_dims.y * VOL_TILE_STRIDE + tile_idx_arg;
    uint tile_packed = WaveReadLaneFirst(asuint(tile_buf.Load(min(tile_flat, 134217727u)).x));
    uint2 out_px;
    out_px.x = ((tile_packed << 3u) & 2040u) + lane_x;
    out_px.y = (((tile_packed >> 8u) & 255u) << 2u) + lane_y;

    uint4 t1_16 = table_lists.Load4(t1_base + 16u);
    Texture2D<float4> t1_tex16_0 = ResourceDescriptorHeap[min(t1_16.x, NULL_SLOT)];
    Texture2D<float4> t1_tex16_1 = ResourceDescriptorHeap[min(t1_16.y, NULL_SLOT)];
    Texture2D<float4> t1_tex16_2 = ResourceDescriptorHeap[min(t1_16.z, NULL_SLOT)];
    Texture2D<float4> t1_tex16_3 = ResourceDescriptorHeap[min(t1_16.w, NULL_SLOT)];

    uint jitter_mode = (uint)t1_tex16_0.Load(int3(out_px.x, out_px.y, 0)).x;
    uint px2_x = out_px.x << 1u;
    uint px2_y = out_px.y << 1u;
    uint jx = ((jitter_mode == 1u) || (jitter_mode == 2u)) ? (px2_x | 1u) : px2_x;
    uint jy = ((jitter_mode == 2u) || (jitter_mode == 3u)) ? (px2_y | 1u) : px2_y;
    if (jitter_mode == 3u) jx = px2_x;

    g.screen_uv = float2(mul_legacy(screen_scale.x, (float)jx + 0.5f),
                         mul_legacy(screen_scale.y, (float)jy + 0.5f));

    float4 media_head = asfloat(g.media_cb.Load4(g.media_cb_off + 8u));
    float2 out1_scale = media_head.xy;
    g.depth_t_min = media_head.z;
    float media_t_max = media_head.w;

    g.depth_uv_i = uint2((uint)mul_legacy(out1_scale.x, g.screen_uv.x),
                         (uint)mul_legacy(out1_scale.y, g.screen_uv.y));
    g.out3_coord = uint2((uint)(out3_scale.x * g.screen_uv.x),
                         (uint)(out3_scale.y * g.screen_uv.y));

    uint2 t0_216 = table_lists.Load2(t0_base + 216u);
    Texture2D<float4> t0_tex216_0 = ResourceDescriptorHeap[min(t0_216.x, NULL_SLOT)];
    Texture2D<float4> t0_tex216_1 = ResourceDescriptorHeap[min(t0_216.y, NULL_SLOT)];
    float depth_s = t0_tex216_0.Load(int3(g.depth_uv_i.x, g.depth_uv_i.y, 0)).y;
    float global_dens = t0_tex216_1.Load(int3(0, 0, 0)).x;

    Texture2DArray<float4> t0_arr300 = ResourceDescriptorHeap[min(table_lists.Load(t0_base + 300u), NULL_SLOT)];
    float dither_v = t0_arr300.Load(int4(jx & 63u, jy & 63u, 0, 0)).x;

    int depth_flag_i = asint(t1_tex16_3.Load(int3(out_px.x, out_px.y, 0)).x);
    float fog_w_s = t1_tex16_1.Load(int3(out_px.x, out_px.y, 0)).x;
    float fog_d_s = t1_tex16_2.Load(int3(out_px.x, out_px.y, 0)).x;

    float4 cb125_16 = asfloat(cb125_r.Load4(cb125_r_off + 16u));
    float4 cb125_32 = asfloat(cb125_r.Load4(cb125_r_off + 32u));
    float2 cb125_48 = asfloat(cb125_r.Load2(cb125_r_off + 48u));
    float4 cb125_160 = asfloat(g.cb125.Load4(g.cb125_off + 160u));
    float4 cb125_192 = asfloat(g.cb125.Load4(g.cb125_off + 192u));
    g.cam_fwd = cb125_160.xyz;
    g.neg_cam_pos = -cb125_192.xyz;
    g.vp_c0 = asfloat(g.cb125.Load4(g.cb125_off + 416u));
    g.vp_c1 = asfloat(g.cb125.Load4(g.cb125_off + 432u));
    g.vp_c2 = asfloat(g.cb125.Load4(g.cb125_off + 448u));
    g.vp_c3 = asfloat(g.cb125.Load4(g.cb125_off + 464u));

    float ndc_x = mad(g.screen_uv.x, 2.0f, -1.0f);
    float ndc_y = mad(g.screen_uv.y, -2.0f, 1.0f);
    float rx = mad(cb125_16.w, ndc_x, mad(ndc_y, cb125_32.x, cb125_32.y));
    float ry = mad(cb125_16.x, ndc_x, mad(ndc_y, cb125_16.y, cb125_16.z));
    float rz = mad(cb125_32.z, ndc_x, mad(cb125_32.w, ndc_y, cb125_48.x));
    float inv_rl = rsqrt(mad(rz, rz, mad(ry, ry, rx * rx)));
    g.unnorm_ray = float3(rx, ry, rz);
    g.ray_dir = float3(mul_legacy(inv_rl, rx), mul_legacy(inv_rl, ry), mul_legacy(inv_rl, rz));
    g.neg_ray_x = -g.ray_dir.x;
    g.neg_ray_y = -g.ray_dir.y;

    g.depth_t = max(min(depth_s, cb125_48.y), min(max(depth_s, cb125_48.y), media_t_max));
    g.inv_depth_span = rcp(g.depth_t - g.depth_t_min);
    g.depth_valid = (depth_flag_i != -1);

    uint cb330_off;
    ByteAddressBuffer cb330 = open_raw((int)table_lists.Load(t0_base + 36u), cb330_off);
    uint2 grid_dims = cb330.Load2(cb330_off + 1292u);
    g.cb330_1756 = asfloat(cb330.Load(cb330_off + 1756u));

    uint cb24_off;
    ByteAddressBuffer cb24 = open_raw((int)table_lists.Load(t0_base + 24u), cb24_off);
    float2 cb24_0 = asfloat(cb24.Load2(cb24_off + 0u));

    g.cb126 = open_raw((int)table_lists.Load(t0_base + 32u), g.cb126_off);
    g.cb126_220 = asfloat(g.cb126.Load3(g.cb126_off + 220u));
    g.cb126_600 = asfloat(g.cb126.Load2(g.cb126_off + 600u));
    g.cb126_576_rcp = rcp(asfloat(g.cb126.Load(g.cb126_off + 576u)));
    g.cb126_592 = asfloat(g.cb126.Load4(g.cb126_off + 592u));

    g.cb128 = open_cbv((int)table_lists.Load(t0_base + 396u), g.cb128_off);
    g.cb128_180 = asfloat(g.cb128.Load4(g.cb128_off + 180u));
    g.cb128_196 = asfloat(g.cb128.Load(g.cb128_off + 196u));
    g.cb128_224 = asfloat(g.cb128.Load3(g.cb128_off + 224u));

    uint2 t0_96 = table_lists.Load2(t0_base + 96u);
    g.t1_tex3d_12 = ResourceDescriptorHeap[min(table_lists.Load(t1_base + 12u), NULL_SLOT)];
    g.t0_tex2d_132 = ResourceDescriptorHeap[min(table_lists.Load(t0_base + 132u), NULL_SLOT)];
    g.t0_tex3d_96 = ResourceDescriptorHeap[min(t0_96.x, NULL_SLOT)];
    g.t0_tex2d_96 = ResourceDescriptorHeap[min(t0_96.y, NULL_SLOT)];
    g.t0_tex3d_u232 = ResourceDescriptorHeap[min(table_lists.Load(t0_base + 232u), NULL_SLOT)];
    g.t0_buf_20 = ResourceDescriptorHeap[min(table_lists.Load(t0_base + 20u), NULL_SLOT)];
    g.t0_tex3d_172 = ResourceDescriptorHeap[min(table_lists.Load(t0_base + 172u), NULL_SLOT)];
    g.rw3d = ResourceDescriptorHeap[min(table_lists.Load(t1_base + 36u), NULL_SLOT)];

    g.cb150_456 = asfloat(g.cb150.Load2(g.cb150_off + 456u));
    g.cb150_488 = asfloat(g.cb150.Load2(g.cb150_off + 488u));
    g.cb150_496 = asfloat(g.cb150.Load4(g.cb150_off + 496u));
    g.cb150_512 = asfloat(g.cb150.Load4(g.cb150_off + 512u));
    g.cb150_528 = asfloat(g.cb150.Load2(g.cb150_off + 528u));
    g.cb150_544 = asfloat(g.cb150.Load2(g.cb150_off + 544u));
    g.cb150_720 = asfloat(g.cb150.Load2(g.cb150_off + 720u));
    g.cb150_816 = asfloat(g.cb150.Load3(g.cb150_off + 816u));
    g.cb150_912 = asfloat(g.cb150.Load3(g.cb150_off + 912u));
    g.cb150_1152 = asfloat(g.cb150.Load2(g.cb150_off + 1152u));
    g.cb150_1980 = asfloat(g.cb150.Load(g.cb150_off + 1980u));
    g.cb150_2032 = asfloat(g.cb150.Load3(g.cb150_off + 2032u));
    g.cb150_2328 = asfloat(g.cb150.Load(g.cb150_off + 2328u));
    g.cb150_2360_u8 = g.cb150.Load(g.cb150_off + 2360u) & 255u;
    g.cb150_2624 = asfloat(g.cb150.Load2(g.cb150_off + 2624u));
    g.cb150_2648 = asfloat(g.cb150.Load(g.cb150_off + 2648u));
    g.cb150_2684 = asfloat(g.cb150.Load(g.cb150_off + 2684u));

    int frame_idx = (int)frame_f;
    float j_val = (float)(int)kCode[min((asuint(frame_idx) << 2u) >> 2u, 71u)];
    float jt = frac(mad(0.25f, j_val, dither_v));
    g.step_jitter_t = (jt >= 1.0f) ? asfloat(0x3f7fffffu) : jt;
    g.fog_h_thresh = rcp(max(1e-4f, mul_legacy(cb24_0.x, fog_w_s)));
    g.fog_neg_exp = mul_legacy(asfloat(0xbfb8aa3bu), fog_d_s);
    g.fog_min_val = max(1e-6f, fog_d_s);
    g.fog_min_inv_d = max(1e-4f, mul_legacy(cb24_0.x, fog_w_s));
    g.fog_d_s = fog_d_s;
    g.out_off_f = float2(0.5f - g.screen_uv.x, 0.5f - g.screen_uv.y);
    g.is_mod3 = (((g.out3_coord.x % 3u) | (g.out3_coord.y % 3u)) == 0u);

    uint cell_x = (uint)mul_legacy((float)grid_dims.x, g.screen_uv.x);
    uint cell_y = (uint)mul_legacy((float)grid_dims.y, g.screen_uv.y);
    uint tile_list_base = (cell_x * grid_dims.y + cell_y) * 13u;

    Buffer<float4> light_mask_buf = ResourceDescriptorHeap[min(table_lists.Load(t1_base + 4u), NULL_SLOT)];
    uint light_col_off;
    ByteAddressBuffer light_col_buf = open_raw((int)t0_40.z, light_col_off);

    MarchState st;
    st.min_slice = 0u;
    st.out1_rgb = 0.0f;
    st.col_a = float4(0.0f, 0.0f, 0.0f, asfloat(0x322bcc77u));
    st.col_b_rgb = 0.0f;
    st.max_slice = 68u;
    st.last_z = 0.0f;
    st.last_r = 0.0f;
    [unroll] for (uint ti = 0u; ti < 8u; ++ti) st.tail_acc[ti] = 0.0f;

    for (uint chunk_idx = 0u; chunk_idx < 12u; ++chunk_idx)
    {
        uint cmask = asuint(light_mask_buf.Load(min(tile_list_base + chunk_idx + 1u, 134217727u)).x);
        uint active_mask = WaveActiveBitOr(cmask);
        if (active_mask == 0u)
            continue;

        uint chunk_base = chunk_idx << 5u;
        uint guard = 0u;
        for (;;)
        {
            uint first_mask = WaveReadLaneFirst(active_mask);
            uint bit_idx = firstbitlow(first_mask);
            uint light_idx = chunk_base + bit_idx;
            uint light_bit = 1u << (bit_idx & 31u);
            uint light_base = light_idx << 9u;

            LightHeader lh;
            lh.pos_yxz = asfloat(g.lights_a.Load3(raw_addr_g(g.lights_a_off, light_base)));
            uint4 hdr16 = g.lights_a.Load4(raw_addr_g(g.lights_a_off, light_base + 16u));
            lh.w16 = hdr16.x; lh.w20 = hdr16.y; lh.w24 = hdr16.z; lh.w28 = hdr16.w;
            lh.w32_44 = g.lights_a.Load4(raw_addr_g(g.lights_a_off, light_base + 32u));
            lh.w48_60 = g.lights_a.Load4(raw_addr_g(g.lights_a_off, light_base + 48u));
            lh.w64_76 = g.lights_a.Load4(raw_addr_g(g.lights_a_off, light_base + 64u));
            lh.w80_92 = g.lights_a.Load4(raw_addr_g(g.lights_a_off, light_base + 80u));
            lh.w96_100 = g.lights_a.Load2(raw_addr_g(g.lights_a_off, light_base + 96u));
            lh.w112_124 = g.lights_a.Load4(raw_addr_g(g.lights_a_off, light_base + 112u));
            lh.w132 = g.lights_a.Load(raw_addr_g(g.lights_a_off, light_base + 132u));
            lh.color_w = asfloat(light_col_buf.Load4(((lh.w16 & 511u) << 4u) + light_col_off));

            float ax_x = f16tof32(lh.w20 & 65535u);
            float ax_y = f16tof32(lh.w20 >> 16u);
            float ax_z = f16tof32(lh.w24 & 65535u);
            float ax_inv = rsqrt(mad(ax_z, ax_z, mad(ax_x, ax_x, ax_y * ax_y)));
            float3 ldir_w = float3(
                asfloat(WaveReadLaneFirst(asuint(ax_inv * ax_y))),
                asfloat(WaveReadLaneFirst(asuint(ax_inv * ax_x))),
                asfloat(WaveReadLaneFirst(asuint(ax_inv * ax_z))));

            float w44_lo = f16tof32(lh.w32_44.w & 65535u);
            float w44_hi = asfloat(WaveReadLaneFirst(asuint(f16tof32(lh.w32_44.w >> 16u))));
            float w80_lo_sq = asfloat(WaveReadLaneFirst(asuint(w44_lo * w44_lo)));

            float r_max = f16tof32(lh.w112_124.w & 65535u);
            float l_inv_r2 = f16tof32(lh.w112_124.w >> 16u);
            uint shape = lh.w24 >> 30u;
            bool has_shape = (shape != 0u);
            bool is_type_1 = (shape == 1u);

            float t0_a = asfloat(0x7f7fffffu);
            float t1_a = asfloat(0xff7fffffu);
            float t0_b = asfloat(0x7f7fffffu);
            float t1_b = asfloat(0xff7fffffu);

            bool lane_has_light = (cmask & light_bit) != 0u;
            if (lane_has_light)
            {
            if (is_type_1)
            {
                intersect_shape1(g, lh, ldir_w, r_max, f16tof32(lh.w132 & 65535u), t0_a, t1_a, t0_b, t1_b);
            }
            else if (shape == 2u)
            {
                intersect_shape2(g, lh, ldir_w, w44_hi, r_max, t0_a, t1_a);
            }
            else if (shape == 3u)
            {
                intersect_shape3(g, lh, ldir_w, r_max, f16tof32(lh.w132 & 65535u), st.last_z, t0_a, t1_a);
            }
            else
            {
                float3 p_neg = float3(-lh.pos_yxz.y, -lh.pos_yxz.x, -lh.pos_yxz.z);
                float o_dot_d = dot(p_neg, g.ray_dir);
                float disc = mad(r_max, r_max, mad(o_dot_d, o_dot_d, -dot(p_neg, p_neg)));
                if (0.0f <= disc)
                {
                    float sq = sqrt(disc);
                    t0_a = o_dot_d - sq;
                    t1_a = o_dot_d + sq;
                }
            }

            if ((lh.w24 & 150994944u) == 16777216u)
            {
                uint c_hdr = lh.w48_60.w;
                if (c_hdr >= 16777216u)
                {
                    uint p_cnt = c_hdr >> 24u;
                    for (uint pi = 0u; pi < p_cnt; ++pi)
                    {
                        float4 pl = asfloat(g.lights_a.Load4(raw_addr_g(g.lights_a_off, light_base + 144u + (pi << 5u))));
                        float px = mad(pl.w, -pl.y, lh.pos_yxz.y);
                        float py = mad(pl.w, -pl.x, lh.pos_yxz.x);
                        float pz = mad(pl.w, -pl.z, lh.pos_yxz.z);
                        float d0 = mad(pz, pl.z, mad(py, pl.x, mul_legacy(pl.y, px)));
                        float denom = mad(pl.z, g.ray_dir.z, mad(pl.x, g.ray_dir.y, pl.y * g.ray_dir.x));
                        float t_p = mul_legacy(d0, rcp(denom));
                        float pt_min = (denom != 0.0f) ? ((denom >= 0.0f) ? t_p : -10000.0f) : asfloat(0x7f7fffffu);
                        float pt_max = (denom != 0.0f) ? ((denom >= 0.0f) ? 10000.0f : t_p) : asfloat(0xff7fffffu);
                        t0_a = max(t0_a, pt_min);
                        t1_a = min(t1_a, pt_max);
                        t0_b = max(t0_b, pt_min);
                        t1_b = min(t1_b, pt_max);
                    }
                }
            }

            [unroll] for (uint tk = 0u; tk < 8u; ++tk) st.tail_acc[tk] = 0.0f;

            [loop]
            for (uint seg = 0u; seg < 2u; ++seg)
            {
                float s_t0 = (seg == 0u) ? t0_a : t0_b;
                float s_t1 = (seg == 0u) ? t1_a : t1_b;
                march_segment(s_t0, s_t1, light_idx, light_base, chunk_idx,
                              g, lh, ldir_w, l_inv_r2, r_max, w44_hi, w80_lo_sq,
                              f16tof32(lh.w32_44.z >> 16u), shape, is_type_1, has_shape, st, global_dens);
            }
            }

            active_mask ^= light_bit;
            if (active_mask == 0u || ++guard >= 4096u)
                break;
        }
    }

    if (g.is_mod3)
    {
        RWTexture2D<float4> rw_min = ResourceDescriptorHeap[min(table_lists.Load(t1_base + 44u), NULL_SLOT)];
        rw_min[g.out3_coord] = asfloat((uint4)st.max_slice);
        RWTexture2D<float4> rw_max = ResourceDescriptorHeap[min(table_lists.Load(t1_base + 32u), NULL_SLOT)];
        rw_max[g.out3_coord] = asfloat((uint4)st.min_slice);
    }

    RWTexture2D<float4> rw_blend_b = ResourceDescriptorHeap[min(table_lists.Load(t1_base + 48u), NULL_SLOT)];
    float4 cur_b = rw_blend_b.Load(int2(out_px.x, out_px.y));
    rw_blend_b[out_px] = float4(mad(cb24_0.y, st.col_b_rgb, cur_b.xyz), cur_b.w);

    RWTexture2D<float4> rw_blend_a = ResourceDescriptorHeap[min(table_lists.Load(t1_base + 40u), NULL_SLOT)];
    float4 cur_a = rw_blend_a.Load(int2(out_px.x, out_px.y));
    rw_blend_a[out_px] = float4(mad(cb24_0.y, st.out1_rgb, cur_a.xyz), cur_a.w);

    RWTexture2D<float4> rw_col_a = ResourceDescriptorHeap[min(table_lists.Load(t1_base + 52u), NULL_SLOT)];
    rw_col_a[out_px] = st.col_a;
}
