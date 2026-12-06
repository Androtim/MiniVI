use std::ffi::c_void;

use larp_hle::modules::xmem::{
    XMemAllocatePhysicalPages, XMemFreePhysicalPages, XMemMapPhysicalPages,
    XMemMapPhysicalPagesScatter, XMemVirtualAlloc,
};
use windows_sys::Win32::Foundation::{ERROR_INVALID_PARAMETER, GetLastError};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READONLY,
    PAGE_READWRITE, VirtualFree, VirtualQuery,
};

const PAGE: usize = 64 << 10;
const CLUSTER: usize = 2 << 20;
const PAGES_PER_CLUSTER: usize = CLUSTER / PAGE;
const PAGE_COUNT: usize = 2 * PAGES_PER_CLUSTER;
const XMEM_CPU: u64 = 1;
const XMEM_MAPPABLE: u64 = 0x20;
const XMEM_2MB_CLUSTERS: u64 = 0x2000_0000;
const MEM_2MB_PAGES: u32 = 0x2000_0000;
const MEM_64K_PAGES: u32 = 0x2040_0000;

fn allocate<const N: usize>(flags: u64) -> [usize; N] {
    let mut pages = [0; N];
    let mut n = N;
    assert_ne!(XMemAllocatePhysicalPages(flags, &mut n, pages.as_mut_ptr()), 0);
    assert_eq!(n, N);
    pages
}

fn query(at: *mut c_void) -> MEMORY_BASIC_INFORMATION {
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: `info` is room for the complete result; the address is only queried.
    assert_ne!(unsafe { VirtualQuery(at, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) }, 0);
    info
}

fn release_placeholder(at: *mut c_void, len: usize) {
    let mut base = at as usize;
    while base < at as usize + len {
        let info = query(base as *mut c_void);
        assert_eq!(info.State, MEM_RESERVE);
        assert_eq!(info.AllocationBase as usize, base);
        // SAFETY: mapping was removed; `base` begins a whole host placeholder.
        assert_ne!(unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) }, 0);
        base += info.RegionSize;
    }
}

#[test]
fn supports_cluster_heads_and_preserves_xmem_alias_protection() {
    let ordinary = allocate::<1>(XMEM_CPU);
    let mut bad = [usize::MAX; PAGES_PER_CLUSTER + 1];
    let mut requested = bad.len();
    let invalid = XMemAllocatePhysicalPages(XMEM_2MB_CLUSTERS, &mut requested, bad.as_mut_ptr());
    assert_eq!((invalid, unsafe { GetLastError() }, requested), (0, ERROR_INVALID_PARAMETER, 0));
    assert_eq!(bad, [usize::MAX; PAGES_PER_CLUSTER + 1]);

    let pages = allocate::<PAGE_COUNT>(XMEM_2MB_CLUSTERS);
    let frames = PAGE / (4 << 10);
    assert_eq!(pages[0] % (frames * PAGES_PER_CLUSTER), 0);
    assert_eq!(pages[PAGES_PER_CLUSTER] % (frames * PAGES_PER_CLUSTER), 0);
    assert!(pages.windows(2).all(|p| p[1] - p[0] == frames));

    let reserve = |size, kind, protect| {
        let at = XMemVirtualAlloc(std::ptr::null_mut(), size, MEM_RESERVE | kind, XMEM_CPU | XMEM_MAPPABLE, protect);
        assert!(!at.is_null());
        at
    };
    let small = reserve(2 * CLUSTER, MEM_64K_PAGES, PAGE_READWRITE);
    // A partial page for a null base rounds to the full native page size.
    let large = reserve(CLUSTER + 1, MEM_2MB_PAGES, PAGE_READONLY);
    assert_eq!(large as usize % CLUSTER, 0);
    assert_eq!(query(large).RegionSize, 2 * CLUSTER);
    let second = large.wrapping_byte_add(CLUSTER);
    let unaligned = large.wrapping_byte_add(PAGE);

    // First expose one frame at a non-corresponding 64 KiB slot. This must
    // not break the later clustered alias of that physical allocation.
    let last = small;
    assert_ne!(XMemMapPhysicalPagesScatter(&last, 1, &pages[PAGE_COUNT - 1]), 0);
    // SAFETY: `last` is the writable first byte of a mapped 64 KiB frame.
    unsafe { last.cast::<u8>().write(0xf0) };
    let reversed = [pages[PAGES_PER_CLUSTER], pages[0]];
    assert_eq!(XMemMapPhysicalPages(large, reversed.len(), reversed.as_ptr()), large);
    // SAFETY: the clustered mapping includes all 32 frames, not just the head.
    assert_eq!(unsafe { large.cast::<u8>().add(CLUSTER - PAGE).read() }, 0xf0);

    assert_eq!(XMemMapPhysicalPages(small, pages.len(), pages.as_ptr()), small);
    let bytes = small.cast::<u8>();
    let alias = large.cast::<u8>();
    for (i, _) in pages.iter().enumerate() {
        // SAFETY: both successful mappings cover all 4 MiB.
        unsafe {
            bytes.add((i + 1) * PAGE - 1).write(i as u8);
            let other = (i + PAGES_PER_CLUSTER) % PAGE_COUNT;
            assert_eq!(alias.add((other + 1) * PAGE - 1).read(), i as u8);
        }
    }
    for at in [large, second] {
        let info = query(at);
        assert_eq!((info.State, info.Protect), (MEM_COMMIT, PAGE_READONLY));
    }

    assert!(XMemMapPhysicalPages(large, 1, ordinary.as_ptr()).is_null());
    assert!(XMemMapPhysicalPages(large, 1, &pages[1]).is_null());
    let ordered = [pages[0], pages[PAGES_PER_CLUSTER]];
    assert_eq!(XMemMapPhysicalPages(large, 2, ordered.as_ptr()), large);
    assert!(XMemMapPhysicalPages(unaligned, 1, reversed.as_ptr()).is_null());
    assert!(XMemMapPhysicalPages(second, 2, reversed.as_ptr()).is_null());
    assert_eq!(XMemMapPhysicalPagesScatter(&large, 1, reversed.as_ptr()), 0);
    assert_eq!(query(large).Protect, PAGE_READONLY);

    assert_eq!(XMemMapPhysicalPages(large, 1, std::ptr::null()), large);
    assert_eq!(query(large).State, MEM_RESERVE);
    assert_eq!(query(second).Protect, PAGE_READONLY);
    // SAFETY: the second 2 MiB mapping was not unmapped.
    assert_eq!(unsafe { second.cast::<u8>().add(PAGE - 1).read() }, PAGES_PER_CLUSTER as u8);
    assert_eq!(XMemMapPhysicalPages(large, 1, reversed.as_ptr()), large);

    assert_ne!(XMemFreePhysicalPages(1, &pages[PAGE_COUNT - 1]), 0);
    assert!(XMemMapPhysicalPages(large, 1, reversed.as_ptr()).is_null());
    assert_eq!(query(large).Protect, PAGE_READONLY);
    assert_eq!(XMemMapPhysicalPages(large, 2, std::ptr::null()), large);
    assert_eq!(XMemMapPhysicalPages(small, pages.len(), std::ptr::null()), small);
    release_placeholder(large, 2 * CLUSTER);
    release_placeholder(small, 2 * CLUSTER);
    assert_ne!(XMemFreePhysicalPages(pages.len() - 1, pages.as_ptr()), 0);
    assert_ne!(XMemFreePhysicalPages(ordinary.len(), ordinary.as_ptr()), 0);
}
