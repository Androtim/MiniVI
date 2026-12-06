use larp_hle::modules::xmem::{
    WorkingSet, XMemAllocatePhysicalPages, XMemFreePhysicalPages, XMemGetWorkingSetStatistics,
};

#[test]
fn title_statistics_count_allocated_pages_before_mapping_and_after_freeing() {
    const XMEM_WORKING_SET_TITLE: u32 = 0x2000_0001;
    const XMEM_GRAPHICS: u64 = 3;
    let count = || {
        let mut stats = WorkingSet::default();
        assert_ne!(XMemGetWorkingSetStatistics(XMEM_WORKING_SET_TITLE, &mut stats), 0);
        stats.physical_pages
    };
    let allocate = |pages: &mut [usize]| {
        let mut requested = pages.len();
        assert_ne!(XMemAllocatePhysicalPages(XMEM_GRAPHICS, &mut requested, pages.as_mut_ptr()), 0);
        assert_eq!(requested, pages.len());
    };
    let free = |pages: &[usize]| assert_ne!(XMemFreePhysicalPages(pages.len(), pages.as_ptr()), 0);

    let mut first = [0; 3];
    let mut second = [0; 2];
    assert_eq!(count(), 0);
    allocate(&mut first);
    assert_eq!(count(), 3);
    allocate(&mut second);
    assert_eq!(count(), 5);
    free(&first[..1]);
    assert_eq!(count(), 4);
    free(&second);
    assert_eq!(count(), 2);
    free(&first[1..]);
    assert_eq!(count(), 0);
}
