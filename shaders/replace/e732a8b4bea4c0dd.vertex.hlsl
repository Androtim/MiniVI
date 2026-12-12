// e732a8b4bea4c0dd, vertex: VS_TileGridDefaultPass (8x8 pixel tile grid, DoF composite).
// Paired with pixel 456f02b52910aabc under console TOPO(19) (RECTANGLES).
//
// Zero-GS rectangle expansion:
// - The title draws 3 vertices per tile instance (unit quad [-0.5, +0.5]^2) with TOPO(19)
//   and relies on the console's hardware rectangle primitive to synthesize the 4th corner.
// - On PC, `pipeline/host.rs` omits `rect_list_gs` for this replacement and `draw.rs` /
//   `indirect.rs` expand each 3-vertex rectangle into 6 triangle-list vertices (2 CCW
//   triangles covering [tileX, tileX + 8] x [tileY, tileY + 8]).
// - Eliminates both vertex-buffer reads (InputLayout stripped) and the NVIDIA Ampere
//   Geometry Shader VPC/serializer bottleneck.
//
// Interface (subset of translation):
// - b0, space0: UserData (12 dwords): ud[2].y = slot 1 table (B)
// - t252, space1: descriptor table slot lists
// - ISG1: SV_VertexID, SV_InstanceID (no VB inputs)
// - OSG1: SV_Position (reg 0, xyzw, noperspective), TEXCOORD0 (reg 1, xy, linear)

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3];
};

ByteAddressBuffer t_tables : register(t252, space1);

static const uint HEAP_VIEW_SLOT = 606783u;
static const uint NULL_VIEW_SLOT = 999999u;
static const uint RAW_MAX_OFFSET = 2147483584u;

uint table_word(uint table_base, uint byte_off)
{
    return t_tables.Load(((table_base + byte_off) >> 5u) << 2u);
}

ByteAddressBuffer open_cbv(uint table_base, uint byte_off, out uint base_off)
{
    uint w = table_word(table_base, byte_off);
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : 0u;
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

struct VSOutput
{
    noperspective float4 pos : SV_Position;
    linear float2 uv : TEXCOORD0;
};

// Two CCW triangles (in NDC, where y decreases downward) covering [0, 8] x [0, 8]:
// Tri 0: (0,0) -> (0,8) -> (8,0)
// Tri 1: (8,0) -> (0,8) -> (8,8)
static const float2 TILE_CORNERS[6] = {
    float2(0.0f, 0.0f),
    float2(0.0f, 8.0f),
    float2(8.0f, 0.0f),
    float2(8.0f, 0.0f),
    float2(0.0f, 8.0f),
    float2(8.0f, 8.0f),
};

VSOutput main(uint vid : SV_VertexID, uint instId : SV_InstanceID)
{
    const uint tabB = ud[2].y;

    // Tile coordinate list: Buffer<float4> at table B + 0x20 (dword 8, slot_view (1,1)).
    Buffer<float4> tileList = ResourceDescriptorHeap[min(table_word(tabB, 32u), NULL_VIEW_SLOT)];
    uint packed = asuint(tileList.Load(min(instId, 134217727u)).x);
    float2 tileOrigin = float2(float(packed & 0xFFFFu), float(packed >> 16u));

    // Screen inverse resolution: CBV at table B + 0xe0 (dword 56), float2 at byte +16.
    uint cb9Base;
    ByteAddressBuffer cb9 = open_cbv(tabB, 224u, cb9Base);
    float2 invRes = asfloat(cb9.Load2(min(cb9Base + 16u, RAW_MAX_OFFSET)));

    float2 px = tileOrigin + TILE_CORNERS[vid % 6u];
    float2 ndc = mad(invRes + invRes, px, -1.0f);

    VSOutput o;
    o.pos = float4(ndc.x, -ndc.y, 0.0f, 1.0f);
    o.uv  = invRes * px;
    return o;
}
