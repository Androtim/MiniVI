use super::gpu_readback::Reader;
use super::*;
use crate::{host, texevents};
use larp_formats::texture::Layout;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

type Color = [u8; 4];

const DESC: [u32; 14] = [
    3,
    0, // TEXTURE2D, padding
    0,
    0, // alignment
    16,
    0,
    8,             // width, height
    (3 << 16) | 2, // three mips, two array slices
    DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32,
    1,
    0, // one sample, default quality
    1,
    0,
    0, // linear console layout, flags, padding
];
const PATH: u32 = u32::from_be_bytes(*b"test");
const A: [Color; 4] = [
    [17, 34, 51, 255],
    [68, 85, 102, 255],
    [119, 136, 153, 255],
    [170, 187, 204, 255],
];
const FAILED: [Color; 2] = [[22, 39, 56, 255], [77, 94, 111, 255]];
const RETRY: [Color; 2] = [[131, 147, 163, 255], [179, 195, 211, 255]];
const COMPLETE: [Color; 6] = [RETRY[0], RETRY[1], A[0], A[1], A[2], A[3]];

static HARDWARE: Mutex<()> = Mutex::new(());

struct Fixture {
    handle: u64,
    layout: Layout,
    name_index: u32,
    view: View,
}

impl Fixture {
    fn new(first: u32, name_index: u32, slot: u64) -> Self {
        let layout = crate::resource::placed_layout(&DESC).expect("linear RGBA8 array layout");
        let handle = hand_out(&Range {
            kind: Kind::InPlace,
            texinfo: 0,
            class: 0,
            desc: DESC,
            first,
            size: layout.size,
            cpu_read: false,
            shifted: false,
            content: Some(Content {
                path: PATH,
                index: name_index,
            }),
        });
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MostDetailedMip: 0,
                    MipLevels: u32::MAX,
                    FirstArraySlice: 0,
                    ArraySize: 2,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        let mut words = [0; 16];
        words[..10].copy_from_slice(&crate::descriptor::host::view_words(&srv));
        words[10] = handle as u32;
        words[11] = (handle >> 32) as u32;
        view_of(&DESC, &words, slot, false);
        Self {
            handle,
            layout,
            name_index,
            view: View::Placed(false, DESC, words),
        }
    }

    fn request(&self, mip: u32, slice: u32, color: Color) -> Pending {
        let (from, to) = place(&self.layout, mip, slice);
        let level = &self.layout.mips[mip as usize];
        let row = level.width as usize * color.len();
        let texels = color.repeat((level.width * level.height) as usize);
        let mut image = vec![0; self.layout.size as usize];
        self.layout
            .tile(&mut image, mip, slice, &texels, row, texels.len())
            .expect("tile known solid color");
        let bytes = image[from as usize..to as usize].to_vec();
        let at = read_into(self.handle, from, to - from);
        let hold = destination(at as usize, bytes.len());
        assert!(
            matches!(hold, Destination::Buffer(_)),
            "request must hold its storage destination"
        );
        Pending {
            at,
            hold: Some(hold),
            bytes,
        }
    }

    fn request_levels(&self, first: u32, colors: &[Color]) -> Vec<Pending> {
        let requests = colors
            .iter()
            .enumerate()
            .map(|(i, &color)| self.request(first + i as u32 / 2, i as u32 % 2, color))
            .collect();
        issued(self.handle);
        requests
    }

    fn publications(&self) -> usize {
        OPS.lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|op| matches!(op, Op::Shows { handle, .. } if *handle == self.handle))
            .count()
    }

    fn cached(&self, first: u32) -> usize {
        let name = Name {
            path: PATH,
            index: self.name_index,
            first,
        };
        usize::from(with_mips(|m| m.store.by_name.contains_key(&name)))
    }

    fn observe(&self, reader: &Reader, mip_count: u32) -> Observation {
        Observation {
            publications: self.publications(),
            cache_entries: self.cached(0),
            colors: reader.read(mip_count),
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        release(self.handle);
    }
}

struct Pending {
    at: *mut u8,
    hold: Option<Destination>,
    bytes: Vec<u8>,
}

impl Pending {
    fn complete(mut self, ok: bool) {
        if ok {
            // SAFETY: the held destination is this request's separate buffer of bytes.len() bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(self.bytes.as_ptr(), self.at, self.bytes.len())
            };
        }
        landed(self.hold.take().unwrap(), ok);
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        if let Some(hold) = self.hold.take() {
            landed(hold, false);
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Observation {
    publications: usize,
    cache_entries: usize,
    colors: Vec<Color>,
}

fn expected(publications: usize, cache_entries: usize, colors: &[Color]) -> Observation {
    Observation {
        publications,
        cache_entries,
        colors: colors.to_vec(),
    }
}

enum Failure {
    Read,
    Upload,
}

fn upgrade_failure(failure: Failure, index: u32) {
    let _serial = HARDWARE.lock().unwrap_or_else(|e| e.into_inner());
    let host = host::host().expect("hardware D3D12 host");
    println!(
        "D3D12 adapter: {}",
        host::wait_test_support::adapter_name(host)
    );
    let reader = Reader::new(host);
    let texture = Fixture::new(1, index, reader.slot());
    for read in texture.request_levels(1, &A) {
        read.complete(true);
    }
    let initial = texture.observe(&reader, 2);

    let _ = set_levels(texture.handle, 0);
    let [first, second]: [Pending; 2] = texture.request_levels(0, &FAILED).try_into().ok().unwrap();
    first.complete(true);
    let pending = reads_pending(texture.handle);
    let during_read = texture.observe(&reader, 2);
    match failure {
        Failure::Read => second.complete(false),
        Failure::Upload => texevents::fail_next_upload_for_test(|| second.complete(true)),
    }
    let finished = !reads_pending(texture.handle);
    let after_failure = texture.observe(&reader, 2);

    let delayed = reader.delay(2);
    let _ = set_levels(texture.handle, 0);
    let wants_retry_reads = wants_reads(texture.handle);
    for read in texture.request_levels(0, &RETRY) {
        read.complete(true);
    }
    let publications = texture.publications();
    let cache_entries = texture.cached(0);
    delayed.drain();
    let delayed_colors = delayed.finish();
    let retry = Observation {
        publications,
        cache_entries,
        colors: reader.read(3),
    };

    println!(
        "A: {initial:?}\nfirst slice landed: {during_read:?}\nfailed attempt: {after_failure:?}\nretry: {retry:?}\ndelayed reader: {delayed_colors:?}"
    );
    assert_eq!(
        (
            initial,
            during_read,
            after_failure,
            retry,
            delayed_colors,
            pending,
            finished,
            wants_retry_reads
        ),
        (
            expected(1, 0, &A),
            expected(0, 0, &A),
            expected(0, 0, &A),
            expected(1, 1, &COMPLETE),
            A.to_vec(),
            true,
            true,
            true
        ),
    );
}

#[test]
#[ignore = "requires a hardware D3D12 adapter with enhanced barriers"]
fn streamed_mip_publication_read_failure() {
    upgrade_failure(Failure::Read, 5);
}

#[test]
#[ignore = "requires a hardware D3D12 adapter with enhanced barriers"]
fn streamed_mip_publication_upload_failure() {
    upgrade_failure(Failure::Upload, 6);
}

#[test]
#[ignore = "requires a hardware D3D12 adapter with enhanced barriers"]
fn streamed_mip_publication_first_load_failure() {
    let _serial = HARDWARE.lock().unwrap_or_else(|e| e.into_inner());
    let host = host::host().expect("hardware D3D12 host");
    println!(
        "D3D12 adapter: {}",
        host::wait_test_support::adapter_name(host)
    );
    let reader = Reader::new(host);
    let texture = Fixture::new(0, 7, reader.slot());
    let failed = [FAILED[0], FAILED[1], A[0], A[1], A[2], A[3]];
    for (i, read) in texture.request_levels(0, &failed).into_iter().enumerate() {
        read.complete(i != 1);
    }
    let publications = texture.publications();
    let cache_entries = texture.cached(0);
    host.execute(&[]);
    let visible = texevents::lookup(&texture.view).is_ok();
    let finished = !reads_pending(texture.handle);

    let _ = set_levels(texture.handle, 0);
    let wants_retry_reads = wants_reads(texture.handle);
    for read in texture.request_levels(0, &COMPLETE) {
        read.complete(true);
    }
    let retry = texture.observe(&reader, 3);

    println!(
        "failed first load: publications={publications}, cache entries={cache_entries}, visible={visible}\nretry: {retry:?}"
    );
    assert_eq!(
        (
            publications,
            cache_entries,
            visible,
            finished,
            wants_retry_reads,
            retry
        ),
        (0, 0, false, true, true, expected(1, 1, &COMPLETE)),
    );
}

#[test]
#[ignore = "requires a hardware D3D12 adapter with enhanced barriers"]
fn streamed_mip_publication_requires_inherited_pairs() {
    let _serial = HARDWARE.lock().unwrap_or_else(|e| e.into_inner());
    let host = host::host().expect("hardware D3D12 host");
    println!(
        "D3D12 adapter: {}",
        host::wait_test_support::adapter_name(host)
    );
    let reader = Reader::new(host);
    let texture = Fixture::new(2, 8, reader.slot());
    for read in texture.request_levels(2, &A[2..]) {
        read.complete(true);
    }
    let initial = texture.observe(&reader, 1);

    // The second upgrade expects the first to supply mip 1. Its own mip 0
    // uploads both finish while one of the first upgrade's reads is pending.
    let _ = set_levels(texture.handle, 1);
    let [first, second]: [Pending; 2] = texture.request_levels(1, &FAILED).try_into().ok().unwrap();
    first.complete(true);
    let _ = set_levels(texture.handle, 0);
    for read in texture.request_levels(0, &FAILED) {
        read.complete(true);
    }
    let before_failure = texture.observe(&reader, 1);
    second.complete(false);
    let after_failure = texture.observe(&reader, 1);
    let discarded_predecessor = texture.cached(1) == 0;
    let finished = !reads_pending(texture.handle);

    let _ = set_levels(texture.handle, 0);
    for read in texture.request_levels(0, &COMPLETE[..4]) {
        read.complete(true);
    }
    let retry = texture.observe(&reader, 3);

    println!(
        "A: {initial:?}\npredecessor pending: {before_failure:?}\npredecessor failed: {after_failure:?}\nretry: {retry:?}"
    );
    assert_eq!(
        (
            initial,
            before_failure,
            after_failure,
            retry,
            discarded_predecessor,
            finished
        ),
        (
            expected(1, 0, &A[2..]),
            expected(0, 0, &A[2..]),
            expected(0, 0, &A[2..]),
            expected(1, 1, &COMPLETE),
            true,
            true
        ),
    );
}

#[test]
fn failed_upgrade_leaves_shown_levels_and_next_set_levels_interval_intact() {
    let layout = crate::resource::placed_layout(&DESC).expect("linear RGBA8 array layout");
    let handle = hand_out(&Range {
        kind: Kind::InPlace,
        texinfo: 0,
        class: 0,
        desc: DESC,
        first: 2,
        size: layout.size,
        cpu_read: false,
        shifted: false,
        content: None,
    });
    // Mark initial change issued and failed with no host reads so it resolves without GPU hardware.
    let at = read_into(handle, 0, 64);
    let hold = destination(at as usize, 64);
    issued(handle);
    landed(hold, false);
    assert!(!reads_pending(handle));

    // Since the initial change failed and nothing is shown, `set_levels(handle, 1)`
    // must still request the full interval up to `mips == 3` rather than stopping at 2.
    assert_eq!(set_levels(handle, 1), Some(3));
    issued(handle);
    release(handle);
    assert_eq!(set_levels(handle, 0), None);
}
