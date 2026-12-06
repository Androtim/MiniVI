use larp_hle::modules::xmem::XMemVirtualAlloc;
use windows_sys::Win32::System::Memory::{
    MEM_RELEASE, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, VirtualFree,
};

#[test]
fn xbox_placeholders_are_two_mib_aligned() {
    const TWO_MIB: usize = 2 << 20;
    const XMEM_CPU: u64 = 1;
    let addresses = [0x1_0000, 0x2_0000, 0x3_0000, TWO_MIB + 0x1_0000].map(|size| {
        XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            XMEM_CPU,
            PAGE_NOACCESS,
        )
    });
    let freed = addresses.map(|address| {
        if address.is_null() {
            return false;
        }
        // SAFETY: still a whole, unmapped placeholder from the call above.
        unsafe { VirtualFree(address, 0, MEM_RELEASE) != 0 }
    });
    for (address, freed) in addresses.into_iter().zip(freed) {
        assert!(!address.is_null(), "placeholder reservation failed");
        assert_eq!(address as usize % TWO_MIB, 0, "misaligned placeholder {address:p}");
        assert!(freed, "could not release placeholder {address:p}");
    }
}
