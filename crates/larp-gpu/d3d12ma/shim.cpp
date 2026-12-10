// The layer's use of D3D12 Memory Allocator (D3D12MemAlloc.h, D3D12MemAlloc.cpp: AMD's, v3.3.0, as
// released; LICENSE.txt, NOTICES.txt), as C functions for `larp_gpu::texheap`.
//
// A texture is placed in a piece of a heap of one of three pools of the allocator's: by what the heap
// may hold (textures that are targets, and those that are not: as the lowest heap tier wants them),
// and the textures placed on 4 KiB apart from the others (below).
// The pools have a fixed heap size. That is what keeps the allocator's own budget rule out: in its
// default pools, and in a pool that sizes its heaps itself, an allocation made while the process is
// over the system's budget gets a heap of its own before the heaps there are looked at
// (`CalcAllocationParams`, `AllocateMemory`), so their free space is never taken again and every
// texture is a heap. A pool with a fixed heap size has no such path. Whether a pool may make a heap
// is the caller's word (`grow`).
//
// A small texture is placed on 4 KiB where the host allows it (`on_4k`): at the default alignment
// every texture takes a multiple of 64 KiB, and most streamed textures are smaller than that. The
// allocator asks for it only on its own `CreateResource` path, which would own the texture; here
// the caller's `AllocateMemory` is given the sizes the device answers. These textures have heaps of
// their own: tens of thousands of pieces of a few KiB, taken and given back among pieces of
// megabytes, leave free space in which no large texture fits, and a heap is then made for one with
// hundreds of megabytes free (a drive as a Series S: 12 heaps made so with 600 to 870 MB free).
//
// The piece is the texture's private data, so it goes back to the allocator when the host destroys
// the texture, whoever held it last.
#include "D3D12MemAlloc.h"
#include <cctype>
#include <cstdlib>
#include <cstring>

// Best-fit texture heap packing (`STRATEGY_MIN_MEMORY` by default; `LARP_TEXHEAP_FIT=0`
// restores D3D12MA's default balanced choice). Cuts stranded free VRAM inside texture heaps
// without adding any allocation locks.
static D3D12MA::ALLOCATION_FLAGS texheap_fit() {
    static const D3D12MA::ALLOCATION_FLAGS flags = [] {
        const char* v = std::getenv("LARP_TEXHEAP_FIT");
        return (v && std::strcmp(v, "0") == 0) ? D3D12MA::ALLOCATION_FLAG_NONE
                                               : D3D12MA::ALLOCATION_FLAG_STRATEGY_MIN_MEMORY;
    }();
    return flags;
}

// D3D12 Tight Alignment (`D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT`, Agility SDK 1.616+).
// Defined explicitly so MinGW headers without Agility SDK 1.616+ enums compile cleanly.
static constexpr D3D12_RESOURCE_FLAGS LARP_TIGHT_ALIGNMENT_FLAG =
    static_cast<D3D12_RESOURCE_FLAGS>(0x400);
static constexpr D3D12_FEATURE LARP_FEATURE_TIGHT_ALIGNMENT =
    static_cast<D3D12_FEATURE>(54);

struct LarpTightAlignmentFeature {
    UINT32 SupportTier;
};

static bool tight_alignment_disabled_by_env() {
    const char* v = std::getenv("LARP_TIGHT_ALIGNMENT");
    if (!v) return false;
    while (*v && std::isspace(static_cast<unsigned char>(*v))) ++v;
    const char* end = v + std::strlen(v);
    while (end > v && std::isspace(static_cast<unsigned char>(*(end - 1)))) --end;
    const size_t len = static_cast<size_t>(end - v);
    if (len == 0 || len > 5) return false;
    char lower[6] = {};
    for (size_t i = 0; i < len; ++i) {
        lower[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(v[i])));
    }
    return std::strcmp(lower, "0") == 0 || std::strcmp(lower, "off") == 0 ||
           std::strcmp(lower, "false") == 0 || std::strcmp(lower, "no") == 0;
}

static bool probe_tight_alignment(ID3D12Device* device) {
    if (tight_alignment_disabled_by_env()) return false;
    LarpTightAlignmentFeature feat = {};
    const HRESULT hr = device->CheckFeatureSupport(LARP_FEATURE_TIGHT_ALIGNMENT, &feat, sizeof(feat));
    return SUCCEEDED(hr) && feat.SupportTier >= 1;
}

// {5C2E8E1B-93F4-4B0C-A6D1-3E7F0B2A9C44}
static const GUID PIECE = { 0x5c2e8e1b, 0x93f4, 0x4b0c, { 0xa6, 0xd1, 0x3e, 0x7f, 0x0b, 0x2a, 0x9c, 0x44 } };

struct Heaps {
    D3D12MA::Allocator* allocator;
    // [0] textures that are no targets, [1] targets, [2] small textures placed on < 64 KiB (no targets).
    D3D12MA::Pool* pools[3];
    UINT64 block;
    bool tight_alignment;
};

static D3D12_HEAP_FLAGS holds(int target) {
    return target ? D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES : D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES;
}

// The allocator and its pools of heaps of `block` bytes.
extern "C" HRESULT larp_d3d12ma_create(ID3D12Device* device, IDXGIAdapter* adapter, UINT64 block, Heaps** heaps) {
    *heaps = nullptr;
    D3D12MA::ALLOCATOR_DESC desc = {};
    desc.pDevice = device;
    desc.pAdapter = adapter;
    // A heap is not zeroed at its making: a piece holds what the texture before it held anyway.
    desc.Flags = D3D12MA::ALLOCATOR_FLAG_DEFAULT_POOLS_NOT_ZEROED;
    Heaps made = {};
    made.block = block;
    made.tight_alignment = probe_tight_alignment(device);
    HRESULT hr = D3D12MA::CreateAllocator(&desc, &made.allocator);
    for (int i = 0; SUCCEEDED(hr) && i < 3; ++i) {
        D3D12MA::POOL_DESC pool = {};
        pool.HeapProperties.Type = D3D12_HEAP_TYPE_DEFAULT;
        pool.HeapFlags = holds(i == 1) | D3D12MA_RECOMMENDED_HEAP_FLAGS;
        pool.BlockSize = (i == 2) ? (8ULL << 20) : block;
        hr = made.allocator->CreatePool(&pool, &made.pools[i]);
    }
    if (FAILED(hr)) {
        for (D3D12MA::Pool* pool : made.pools)
            if (pool) pool->Release();
        if (made.allocator) made.allocator->Release();
        return hr;
    }
    *heaps = new Heaps(made);
    return S_OK;
}

// The most a texture takes at the default alignment for the small alignment to be asked for it.
// The host allows 4 KiB for a texture whose most detailed level is 64 KiB at most, and such a
// texture with all its levels takes under 128 KiB; the device says whether one asked is allowed.
static const UINT64 SMALL_MOST = 128 << 10;

// What `desc` takes placed on 4 KiB, where that is allowed and is less than `whole` (what it takes
// at the default alignment): `desc` then names that alignment, as the placed texture's description
// must. Not for a target (the host allows those only the default) nor a texture of several samples.
// A host that cannot place on 4 KiB answers with the default alignment, with a size made larger so
// that it can align the texture itself (vkd3d-proton, where the driver wants more), or with no
// size: each leaves `desc` as it was.
static bool on_4k(ID3D12Device* device, D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_ALLOCATION_INFO* whole) {
    if (whole->SizeInBytes > SMALL_MOST || desc->Alignment != 0 || desc->SampleDesc.Count != 1 ||
        desc->Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN || desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ||
        (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)))
        return false;
    desc->Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
    const D3D12_RESOURCE_ALLOCATION_INFO on = device->GetResourceAllocationInfo(0, 1, desc);
    if (on.SizeInBytes != UINT64_MAX && on.Alignment == D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT &&
        on.SizeInBytes < whole->SizeInBytes) {
        *whole = on;
        return true;
    }
    desc->Alignment = 0;
    return false;
}

// D3D12 Tight Alignment (`D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT`) for non-target, single-sample
// textures: when supported by the runtime/driver and strictly smaller than `*best` (and fitting
// inside a pooled heap block), updates `*desc` and `*best` and returns true. Otherwise leaves
// both unchanged.
static bool on_tight(ID3D12Device* device, const D3D12_RESOURCE_DESC* asked, UINT64 block,
                     D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_ALLOCATION_INFO* best) {
    if (asked->Alignment != 0 || asked->SampleDesc.Count != 1 ||
        asked->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ||
        (asked->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                         D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                         D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER)) != 0 ||
        asked->Layout == D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE ||
        asked->Layout == D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE)
        return false;
    D3D12_RESOURCE_DESC cand = *asked;
    cand.Alignment = 0;
    cand.Flags = static_cast<D3D12_RESOURCE_FLAGS>(cand.Flags | LARP_TIGHT_ALIGNMENT_FLAG);
    const D3D12_RESOURCE_ALLOCATION_INFO tight = device->GetResourceAllocationInfo(0, 1, &cand);
    if (tight.SizeInBytes != UINT64_MAX && tight.SizeInBytes > 0 && tight.SizeInBytes <= block &&
        (tight.SizeInBytes % 4) == 0 && tight.Alignment > 0 &&
        (tight.Alignment & (tight.Alignment - 1)) == 0 && tight.SizeInBytes < best->SizeInBytes) {
        *desc = cand;
        *best = tight;
        return true;
    }
    return false;
}

// A texture of `desc` in `state`, placed in a piece of `info`'s size and alignment (what the device
// answered for `desc`) of a heap, of the pool of the textures on 4 KiB with `on_small`; `how` as
// `larp_d3d12ma_texture`'s, without the 4.
static HRESULT place(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* desc,
                     const D3D12_RESOURCE_ALLOCATION_INFO* info, bool on_small, D3D12_RESOURCE_STATES state, BOOL grow,
                     ID3D12Resource** texture, UINT32* how) {
    *texture = nullptr;
    *how = 0;
    const int target = (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) != 0;
    D3D12MA::Allocation* piece = nullptr;
    HRESULT hr;
    if (info->SizeInBytes > heaps->block) {
        D3D12MA::ALLOCATION_DESC own = {};
        own.HeapType = D3D12_HEAP_TYPE_DEFAULT;
        own.ExtraHeapFlags = holds(target);
        own.Flags = D3D12MA::ALLOCATION_FLAG_COMMITTED;
        hr = heaps->allocator->AllocateMemory(&own, info, &piece);
        *how = 2;
    } else {
        D3D12MA::ALLOCATION_DESC in = {};
        in.CustomPool = heaps->pools[on_small ? 2 : target];
        const D3D12MA::ALLOCATION_FLAGS fit = texheap_fit();
        in.Flags = fit | (grow ? D3D12MA::ALLOCATION_FLAG_NONE : D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE);
        hr = heaps->allocator->AllocateMemory(&in, info, &piece);
        if (FAILED(hr) && !grow) {
            in.Flags = fit;
            hr = heaps->allocator->AllocateMemory(&in, info, &piece);
            *how = 1;
        }
    }
    if (FAILED(hr)) return hr;
    hr = device->CreatePlacedResource(piece->GetHeap(), piece->GetOffset(), desc, state, nullptr, IID_PPV_ARGS(texture));
    if (SUCCEEDED(hr)) hr = (*texture)->SetPrivateDataInterface(PIECE, piece);
    // The texture holds the piece now; where it does not, this gives the piece back.
    piece->Release();
    if (FAILED(hr) && *texture) {
        (*texture)->Release();
        *texture = nullptr;
    }
    return hr;
}

// A texture of `asked` in `state`, placed in a piece of a heap; `bytes` is the piece's size. With
// `grow` its pool may make a heap for it; without, it is placed in the heaps there are, and only
// where none has room is a heap made all the same (`how` 1: the texture is needed). A texture
// larger than a heap gets a heap of its own (`how` 2). `how` has 4 added for a texture placed on
// 4 KiB, and `saved` is what that took less than the default alignment would have. A texture the
// device said it places on 4 KiB and then does not is placed at the default alignment.
extern "C" HRESULT larp_d3d12ma_texture(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked,
                                           D3D12_RESOURCE_STATES state, BOOL grow, ID3D12Resource** texture,
                                           UINT64* bytes, UINT32* how, UINT64* saved) {
    *texture = nullptr;
    *how = 0;
    *saved = 0;
    D3D12_RESOURCE_DESC desc = *asked;
    const D3D12_RESOURCE_ALLOCATION_INFO whole = device->GetResourceAllocationInfo(0, 1, &desc);
    if (whole.SizeInBytes == UINT64_MAX) return E_INVALIDARG;
    D3D12_RESOURCE_ALLOCATION_INFO info = whole;
    bool smaller = on_4k(device, &desc, &info);
    if (heaps->tight_alignment && on_tight(device, asked, heaps->block, &desc, &info)) {
        smaller = true;
    }
    if (smaller) {
        const bool use_small_pool = info.Alignment < 65536 && info.SizeInBytes <= (1ULL << 20);
        *bytes = info.SizeInBytes;
        if (SUCCEEDED(place(heaps, device, &desc, &info, use_small_pool, state, grow, texture, how))) {
            *how += 4;
            *saved = whole.SizeInBytes - info.SizeInBytes;
            return S_OK;
        }
        desc = *asked;
    }
    *bytes = whole.SizeInBytes;
    return place(heaps, device, &desc, &whole, false, state, grow, texture, how);
}

// Whether D3D12 Tight Alignment is active on `heaps` (supported by the runtime/driver and not
// disabled via `LARP_TIGHT_ALIGNMENT=0`).
extern "C" BOOL larp_d3d12ma_tight_alignment(Heaps* heaps) {
    return (heaps && heaps->tight_alignment) ? 1 : 0;
}

// The bytes of the allocator's heaps of the card's own memory, and those of them in pieces taken (the
// allocator's own counts; no pass over its heaps).
extern "C" void larp_d3d12ma_bytes(Heaps* heaps, UINT64* all, UINT64* taken) {
    D3D12MA::Budget own = {};
    heaps->allocator->GetBudget(&own, nullptr);
    *all = own.Stats.BlockBytes;
    *taken = own.Stats.AllocationBytes;
}

// The pools' heaps: their count and bytes (a pass over them, for a line said now and then), and how
// many of them are empty and kept. What `larp_d3d12ma_bytes` counts beyond these bytes is in heaps
// of one texture.
extern "C" void larp_d3d12ma_blocks(Heaps* heaps, UINT64* count, UINT64* bytes, UINT64* spare) {
    *count = 0;
    *bytes = 0;
    *spare = 0;
    for (D3D12MA::Pool* pool : heaps->pools) {
        D3D12MA::Statistics s = {};
        pool->GetStatistics(&s);
        *count += s.BlockCount;
        *bytes += s.BlockBytes;
        *spare += pool->GetEmptyBlockCount();
    }
}

// How many empty heaps each pool keeps instead of giving them back to the driver (the number is
// `crate::cardmem`'s word); releases at most `max_release` oldest empty heaps past `count` across
// all pools per tick, returning nonzero if any pool still has excess empty heaps to trim.
extern "C" BOOL larp_d3d12ma_spares(Heaps* heaps, UINT64 count, UINT64 max_release) {
    bool has_more = false;
    UINT64 remaining = max_release;
    for (D3D12MA::Pool* pool : heaps->pools) {
        size_t released = 0;
        if (pool->SetSpareBlocks(static_cast<size_t>(count), static_cast<size_t>(remaining), &released)) {
            has_more = true;
        }
        remaining = (released < remaining) ? (remaining - released) : 0;
    }
    return has_more ? 1 : 0;
}
