//! Hands the redrawn icon movie to the title.
//!
//! The UI runtime asks one title function, through a pointer, for the address
//! of every movie it loads. [`install`] puts [`movie_address`] in that
//! pointer. The streaming store hands a movie over as an address in memory;
//! when that movie is the icon movie, a redrawn copy is kept. A movie that
//! later loads the icon movie by name is answered with the copy's address;
//! one that asks while the copy is still being drawn gets the original.
//! Nothing else about a request changes.

mod live;

use std::cell::OnceCell;
use std::ffi::{CString, c_char, c_void};
use std::mem::offset_of;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use larp_formats::gfx;
use larp_loader::{LoadedImage, SlotError};

use super::{HookOffsets, Refusal, Style, font::Fonts};

/// The size of the buffer a string's text is read into: text of 511 bytes
/// and its NUL at most.
const TEXT_BUFFER_BYTES: usize = 512;
/// The largest movie copied: the icon movie is 28 KB (supported build), and
/// a larger one costs a copy and a parse on the loading thread for nothing.
const LARGEST_MOVIE_BYTES: usize = 256 << 10;
/// The most distinct icon movies redrawn in one run; the title has one.
const MOST_DRAWN: usize = 8;
/// The most places in the store remembered at once; the oldest go first.
const MOST_STORED: usize = 64;
/// A UI runtime string is a pointer to a block, with flags in these bits
/// (seen in the strings the title passes, supported build).
const STRING_FLAG_MASK: usize = 3;
/// Where the text starts in a string's block, after a size and a count
/// (seen there too).
const STRING_TEXT_OFFSET_BYTES: usize = 12;

/// A UI runtime string: a pointer to a block, with flags in its low bits.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
struct UiString(usize);

/// The start of what the UI runtime passes to describe the movie it wants:
/// the kind of request and the movie's name. The parent's path follows, and
/// is not read.
#[repr(C)]
struct Location {
    kind: u32,
    name: UiString,
}

const _: () = assert!(offset_of!(Location, kind) == 0 && offset_of!(Location, name) == 8);

/// The requests the hook acts on, by the kind the record names (seen in the
/// title's requests while its first screen loads, supported build).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Request {
    /// Kind 0: the streaming store has just read the movie into memory.
    HandedOver,
    /// Kind 3: a movie loads another movie by name.
    LoadedByAMovie,
}

impl TryFrom<u32> for Request {
    type Error = u32;

    fn try_from(kind: u32) -> Result<Self, u32> {
        match kind {
            0 => Ok(Self::HandedOver),
            3 => Ok(Self::LoadedByAMovie),
            other => Err(other),
        }
    }
}

type BuildAddress = unsafe extern "system" fn(*mut c_void, *mut UiString, *const Location);
type AssignString = unsafe extern "system" fn(*mut UiString, *const c_char);

/// The title's own functions, set once before the pointer is replaced.
struct Title {
    build_address: BuildAddress,
    assign_string: AssignString,
}

/// How the icon-movie hook chooses which prompt style to serve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Fixed(Style),
    Dynamic(Style),
}

static TITLE: OnceLock<Title> = OnceLock::new();

/// How the hook chooses which prompt style to serve, set once with [`install`].
static MODE: OnceLock<Mode> = OnceLock::new();

/// Maximum distinct `(tag, name)` pairs tracked for one-shot serve/skip logs.
const MAX_LOGGED_PAIRS: usize = 256;

/// Distinct `(tag, name)` pairs already logged by [`serve`] or skipped by
/// the icon-movie allowlist.
static SERVED_LOGGED: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());
static SKIPPED_LOGGED: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());

fn mark_pair_once(list: &Mutex<Vec<(String, String)>>, tag: &str, name: &str) -> bool {
    let mut guard = list.lock().unwrap_or_else(PoisonError::into_inner);
    if guard.iter().any(|(t, n)| t == tag && n == name) || guard.len() >= MAX_LOGGED_PAIRS {
        return false;
    }
    guard.push((tag.to_owned(), name.to_owned()));
    true
}

/// Warnings logged once each, however often their cause comes back.
#[derive(Clone, Copy, Debug)]
enum Warning {
    Unreadable,
    NothingDrawn,
    TooManyMovies,
}

static WARNED: AtomicU8 = AtomicU8::new(0);

fn warn_once(warning: Warning) {
    let bit = 1 << warning as u8;
    if WARNED.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
        tracing::warn!(
            ?warning,
            "prompts: the icon movie keeps its gamepad pictures"
        );
    }
}

/// Redrawn variants of one icon movie, indexed by [`Style`] (`[Xbox, KeyCaps, PlayStation]`).
type Variants = [Option<&'static [u8]>; 3];

/// A movie the store handed over and our redrawn copies of it.
struct Drawn {
    original: Box<[u8]>,
    redrawn: Variants,
}

/// Where the store keeps a movie we have a redrawn copy of.
struct Stored {
    tag: String,
    address: usize,
    len: usize,
    redrawn: Variants,
}

/// The redrawn movies, one per distinct original; icon movies that could
/// not be redrawn; and where the store keeps each original. A redrawn movie
/// is never freed: the title may read it for as long as it runs.
struct Kept {
    drawn: Vec<Drawn>,
    refused: Vec<Box<[u8]>>,
    stored: Vec<Stored>,
}

/// Held only to look up or change an entry: never across a call into the
/// title, a redraw or a log line.
static KEPT: Mutex<Kept> = Mutex::new(Kept {
    drawn: Vec::new(),
    refused: Vec::new(),
    stored: Vec::new(),
});

fn kept() -> MutexGuard<'static, Kept> {
    KEPT.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Why the hook was not placed.
#[derive(Debug, thiserror::Error)]
pub enum Refused {
    #[error("the pointer does not lead to code of the image")]
    NotATitlePointer,
    #[error("the hook is already placed")]
    AlreadyPlaced,
    #[error(transparent)]
    Slot(#[from] SlotError),
}

/// Replaces the title's movie address pointer with [`movie_address`], which
/// answers with the icon movie redrawn according to `mode`. The pointer is
/// read and checked, and the title's functions kept, before it is written.
///
/// # Safety
///
/// `image` is the mapped and bound image of the build `offsets` belong to,
/// and no title thread runs yet.
pub unsafe fn install(
    image: &LoadedImage,
    offsets: HookOffsets,
    mode: Mode,
) -> Result<(), Refused> {
    let assign_string = image.code_address(offsets.string_assign.0)?;
    let slot = offsets.movie_address_builder.0;
    // SAFETY: no title thread runs, per the caller.
    let build_address = unsafe { image.read_pointer(slot) }?;
    let builder_offset = build_address
        .checked_sub(image.base())
        .and_then(|offset| u32::try_from(offset).ok())
        .ok_or(Refused::NotATitlePointer)?;
    if image.code_address(builder_offset).is_err() {
        return Err(Refused::NotATitlePointer);
    }
    // SAFETY: both addresses are code of the build the offsets belong to,
    // checked to lie in its code sections, and the types are those
    // functions' arguments.
    let title = unsafe {
        Title {
            build_address: std::mem::transmute::<usize, BuildAddress>(build_address),
            assign_string: std::mem::transmute::<usize, AssignString>(assign_string),
        }
    };
    TITLE.set(title).map_err(|_| Refused::AlreadyPlaced)?;
    MODE.set(mode).map_err(|_| Refused::AlreadyPlaced)?;
    let (initial, dynamic) = match mode {
        Mode::Fixed(style) => (style, false),
        Mode::Dynamic(style) => (style, true),
    };
    super::configure_style(initial, dynamic);
    let hook: BuildAddress = movie_address;
    // SAFETY: no title thread runs, per the caller.
    unsafe { image.write_pointer(slot, hook as usize) }?;
    if dynamic {
        // SAFETY: no title thread runs, per the caller.
        unsafe { live::install(image, offsets) }?;
    }
    Ok(())
}

/// A movie in memory, as the title's address text names it:
/// `memory:$<address, hex>,<length>,<number>:<tag>`.
#[derive(Debug, PartialEq, Eq)]
struct InMemory<'a> {
    address: usize,
    len: usize,
    tag: &'a str,
}

impl<'a> InMemory<'a> {
    /// `None` when the text names no movie, or one shorter than a movie's
    /// header or larger than this module copies.
    fn parse(text: &'a str) -> Option<Self> {
        let (fields, tag) = text.strip_prefix("memory:$")?.split_once(':')?;
        let mut fields = fields.split(',');
        let address = usize::from_str_radix(fields.next()?, 16).ok()?;
        let len: usize = fields.next()?.parse().ok()?;
        (address != 0 && (gfx::HEADER_BYTES..=LARGEST_MOVIE_BYTES).contains(&len)).then_some(Self {
            address,
            len,
            tag,
        })
    }
}

/// Returns `true` only when `name`'s basename (after the last `/` or `\`)
/// is `input_icons.gfx`, `input_icons_<suffix>.gfx`, `gamepad_icons.gfx`,
/// or `gamepad_icons_<suffix>.gfx` (case-insensitive).
fn is_icon_movie_name(name: &str) -> bool {
    const STEMS: [&[u8]; 2] = [b"input_icons", b"gamepad_icons"];
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name).as_bytes();
    let Some(stem_end) = base.len().checked_sub(4) else {
        return false;
    };
    let (stem, ext) = base.split_at(stem_end);
    if !ext.eq_ignore_ascii_case(b".gfx") {
        return false;
    }
    STEMS.iter().any(|&prefix| {
        stem.eq_ignore_ascii_case(prefix)
            || (stem.len() > prefix.len() + 1
                && stem[..prefix.len()].eq_ignore_ascii_case(prefix)
                && stem[prefix.len()] == b'_')
    })
}

/// The address text for one of our movies, tagged with a colon-free prefix
/// derived from the name the movie was asked for by. Using `darner_` instead
/// of `darner:` keeps the rewritten tag distinct from the store's own tag
/// while guaranteeing exactly two colons (`memory:` and the single delimiter
/// `:`) so path parsers do not treat the tag as a device-mount prefix.
fn address_text(movie: &[u8], name: &str) -> Option<CString> {
    let sanitized = name.replace(':', "_");
    CString::new(format!(
        "memory:${:016X},{},0:darner_{sanitized}",
        movie.as_ptr().addr(),
        movie.len()
    ))
    .ok()
}

/// The text of a UI runtime string, read into a buffer of our own.
struct UiText {
    bytes: [u8; TEXT_BUFFER_BYTES],
    len: usize,
}

impl UiText {
    fn as_str(&self) -> &str {
        self.bytes
            .get(..self.len)
            .and_then(|text| std::str::from_utf8(text).ok())
            .unwrap_or_default()
    }

    /// The text of `string`. `None` when it is empty, does not fit the
    /// buffer with its NUL, or is not UTF-8.
    ///
    /// # Safety
    ///
    /// `string` is a live UI runtime string that no other thread changes.
    unsafe fn read(string: UiString) -> Option<Self> {
        let block = string.0 & !STRING_FLAG_MASK;
        if block == 0 {
            return None;
        }
        let from = block.checked_add(STRING_TEXT_OFFSET_BYTES)? as *const u8;
        let mut text = Self {
            bytes: [0; TEXT_BUFFER_BYTES],
            len: 0,
        };
        for at in 0..TEXT_BUFFER_BYTES {
            // SAFETY: the text ends in a NUL, and the read stops at it.
            let byte = unsafe { from.add(at).read() };
            if byte == 0 {
                text.len = at;
                let valid = std::str::from_utf8(text.bytes.get(..at)?).is_ok();
                return (valid && at > 0).then_some(text);
            }
            *text.bytes.get_mut(at)? = byte;
        }
        None
    }
}

/// A copy of the movie at `memory`; `None` when its header does not name
/// an uncompressed movie of that length.
///
/// # Safety
///
/// `memory` names bytes the title holds readable for this call.
unsafe fn copy_of(memory: &InMemory) -> Option<Box<[u8]>> {
    let from = memory.address as *const u8;
    // SAFETY: the first bytes of the ones the title names; `InMemory`
    // names at least a header's worth.
    let header = unsafe { from.cast::<[u8; gfx::HEADER_BYTES]>().read_unaligned() };
    if !gfx::names_movie(&header, memory.len) {
        return None;
    }
    let mut copy = Vec::with_capacity(memory.len);
    // SAFETY: the title names these bytes, and the copy has room for them;
    // they are copied, since the store reuses its buffer.
    unsafe {
        from.copy_to_nonoverlapping(copy.as_mut_ptr(), memory.len);
        copy.set_len(memory.len);
    }
    Some(copy.into_boxed_slice())
}

/// The redrawn copies of `original`, drawn once for each distinct original.
/// `None` when it is not the icon movie or cannot be drawn; an icon movie
/// that cannot be drawn is remembered, and not tried again.
fn redrawn(original: Box<[u8]>) -> Option<Variants> {
    let drawn_before = |kept: &Kept| {
        kept.drawn
            .iter()
            .find(|drawn| drawn.original == original)
            .map(|drawn| drawn.redrawn)
    };
    {
        let kept = kept();
        if let Some(redrawn) = drawn_before(&kept) {
            return Some(redrawn);
        }
        if kept.refused.contains(&original) {
            return None;
        }
        if kept.drawn.len() >= MOST_DRAWN {
            drop(kept);
            warn_once(Warning::TooManyMovies);
            return None;
        }
    }
    let styles: &[Style] = match MODE.get().copied() {
        Some(Mode::Fixed(Style::Xbox)) => return None,
        Some(Mode::Fixed(Style::PlayStation)) => &[Style::PlayStation],
        Some(Mode::Dynamic(_)) => &[Style::KeyCaps, Style::PlayStation],
        Some(Mode::Fixed(Style::KeyCaps)) | None => &[Style::KeyCaps],
    };
    let fonts = OnceCell::new();
    let glyph = |character| fonts.get_or_init(Fonts::open).glyph(character);
    let mut drawn: [Option<Vec<u8>>; 3] = [None, None, None];
    let mut warning = Warning::NothingDrawn;
    for &style in styles {
        match style.redraw(&original, &glyph) {
            Ok(bytes) => drawn[style as usize] = Some(bytes),
            Err(Refusal::NotIconMovie) => return None,
            Err(Refusal::Unreadable) => warning = Warning::Unreadable,
            Err(Refusal::NothingDrawn) => warning = Warning::NothingDrawn,
        }
    }
    if drawn.iter().any(Option::is_some) {
        let mut kept = kept();
        if let Some(redrawn) = drawn_before(&kept) {
            return Some(redrawn);
        }
        let redrawn: Variants = drawn.map(|b| b.map(|v| &*Box::leak(v.into_boxed_slice())));
        let orig_for_live = matches!(MODE.get(), Some(Mode::Dynamic(_))).then(|| original.clone());
        kept.drawn.push(Drawn { original, redrawn });
        drop(kept);
        for (idx, variant) in redrawn.iter().enumerate() {
            if let Some(bytes) = variant {
                match Style::from_u8(idx as u8) {
                    Style::KeyCaps => tracing::info!(
                        bytes = bytes.len(),
                        "prompts: key caps drawn into the icon movie"
                    ),
                    Style::PlayStation => tracing::info!(
                        bytes = bytes.len(),
                        "prompts: PlayStation symbols drawn into the icon movie"
                    ),
                    Style::Xbox => {}
                }
            }
        }
        if let Some(orig) = orig_for_live {
            live::index_shapes(
                &orig,
                redrawn[Style::KeyCaps as usize],
                redrawn[Style::PlayStation as usize],
            );
        }
        return Some(redrawn);
    }
    let mut kept = kept();
    if kept.refused.len() < MOST_DRAWN && !kept.refused.contains(&original) {
        kept.refused.push(original);
    }
    drop(kept);
    warn_once(warning);
    None
}

/// Keeps a redrawn copy of the movie at `memory` when it is the icon movie,
/// and forgets what the store kept under its tag before.
///
/// # Safety
///
/// `memory` names bytes the title holds readable for this call.
unsafe fn keep(memory: &InMemory) {
    if memory.tag.starts_with("darner_") || memory.tag.starts_with("darner:") {
        return;
    }
    {
        let kept = kept();
        if kept.drawn.iter().any(|d| {
            d.redrawn
                .iter()
                .flatten()
                .any(|r| r.as_ptr().addr() == memory.address)
        }) {
            return;
        }
    }
    // SAFETY: forwarded from the caller.
    let redrawn = unsafe { copy_of(memory) }.and_then(redrawn);
    let mut kept = kept();
    kept.stored.retain(|stored| stored.tag != memory.tag);
    let Some(redrawn) = redrawn else {
        return;
    };
    if kept.stored.len() >= MOST_STORED {
        kept.stored.remove(0);
    }
    kept.stored.push(Stored {
        tag: memory.tag.to_owned(),
        address: memory.address,
        len: memory.len,
        redrawn,
    });
    drop(kept);
    tracing::info!(
        tag = memory.tag,
        len = memory.len,
        "prompts: stored icon movie"
    );
}

/// The redrawn copies of the movie the store keeps at `memory`.
fn served(memory: &InMemory) -> Option<Variants> {
    kept()
        .stored
        .iter()
        .find(|stored| {
            stored.tag == memory.tag && stored.address == memory.address && stored.len == memory.len
        })
        .map(|stored| stored.redrawn)
}

/// Answers a movie that loads the icon movie by name with our copy.
fn serve(title: &Title, out: *mut UiString, name: UiString, memory: &InMemory) {
    let style = super::active_style();
    let Some(movie) = served(memory).and_then(|v| v[style as usize]) else {
        return;
    };
    // SAFETY: the name in the caller's record, owned by the caller.
    let Some(name_text) = (unsafe { UiText::read(name) }) else {
        return;
    };
    let name_str = name_text.as_str();
    if !is_icon_movie_name(name_str) {
        if mark_pair_once(&SKIPPED_LOGGED, memory.tag, name_str) {
            tracing::warn!(
                tag = memory.tag,
                name = name_str,
                "prompts: skipping non-icon movie matching a stored icon movie"
            );
        }
        return;
    }
    let Some(text) = (if style == Style::PlayStation {
        address_text(movie, &format!("ps_{name_str}"))
    } else {
        address_text(movie, name_str)
    }) else {
        return;
    };
    // SAFETY: the title's own string assignment on the answer string, the
    // way the title's function has just assigned it; the text is copied.
    unsafe { (title.assign_string)(out, text.as_ptr()) };
    if mark_pair_once(&SERVED_LOGGED, memory.tag, &format!("{}:{name_str}", style as u8)) {
        match style {
            Style::KeyCaps => {
                tracing::info!(
                    tag = memory.tag,
                    name = name_str,
                    "prompts: the title loads the icon movie with key caps"
                );
            }
            Style::PlayStation => {
                tracing::info!(
                    tag = memory.tag,
                    name = name_str,
                    "prompts: the title loads the icon movie with PlayStation symbols"
                );
            }
            Style::Xbox => {}
        }
    }
}

/// The title's movie address function, with the icon movie's address
/// replaced by our copy's.
///
/// The UI runtime calls it from any thread that loads a movie. It takes the
/// [`KEPT`] lock to look up or change an entry, and redraws a movie the
/// store hands over outside it.
extern "system" fn movie_address(this: *mut c_void, out: *mut UiString, location: *const Location) {
    let Some(title) = TITLE.get() else {
        return;
    };
    // SAFETY: the title's own function with the title's own arguments.
    unsafe { (title.build_address)(this, out, location) };
    if out.is_null() || location.is_null() {
        return;
    }
    // SAFETY: the caller's record and its answer string, which the caller
    // owns for this call.
    let (Location { kind, name }, answer) =
        unsafe { (location.read_unaligned(), out.read_unaligned()) };
    let Ok(request) = Request::try_from(kind) else {
        return;
    };
    // SAFETY: the answer the title has just assigned, owned by the caller.
    let Some(answer) = (unsafe { UiText::read(answer) }) else {
        return;
    };
    let Some(memory) = InMemory::parse(answer.as_str()) else {
        return;
    };
    match request {
        // SAFETY: the store has just read the movie into the bytes it names.
        Request::HandedOver => unsafe { keep(&memory) },
        Request::LoadedByAMovie => serve(title, out, name, &memory),
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::{CStr, c_char, c_void};
    use std::sync::Mutex;

    use super::super::fixtures::{icon_movie, known_icons};
    use super::{
        InMemory, LARGEST_MOVIE_BYTES, Location, Request, TEXT_BUFFER_BYTES, TITLE, Title,
        UiString, UiText, address_text, is_icon_movie_name, kept, movie_address,
    };

    /// A UI runtime string block: twelve bytes of header, then the text and
    /// its NUL, in words so that it is aligned like the title's.
    fn block(text: &[u8]) -> Vec<u64> {
        let mut bytes = vec![0u8; 12];
        bytes.extend(text);
        bytes.push(0);
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        let (words, _) = bytes.as_chunks::<8>();
        words.iter().map(|word| u64::from_le_bytes(*word)).collect()
    }

    fn string(block: &[u64]) -> UiString {
        UiString(block.as_ptr().addr())
    }

    #[test]
    fn an_address_in_memory_gives_its_address_length_and_tag() {
        assert_eq!(
            InMemory::parse("memory:$00000000DEADBEEF,300,0:tag-one"),
            Some(InMemory {
                address: 0xDEAD_BEEF,
                len: 300,
                tag: "tag-one",
            })
        );
    }

    #[test]
    fn other_addresses_are_not_in_memory() {
        for text in [
            "disk:/our/movie",
            "memory:$0000000000000000,10,0:tag",
            "memory:$00000000DEADBEEF,0,0:tag",
            "memory:$00000000DEADBEEF,7,0:tag",
            "memory:$00000000DEADBEEF,ten,0:tag",
            "memory:$00000000DEADBEEF,10,0",
            "memory:$XYZ,10,0:tag",
        ] {
            assert_eq!(InMemory::parse(text), None, "{text}");
        }
        let too_large = format!("memory:$00000000DEADBEEF,{},0:tag", LARGEST_MOVIE_BYTES + 1);
        assert_eq!(InMemory::parse(&too_large), None);
        assert!(InMemory::parse("memory:$00000000DEADBEEF,8,0:tag").is_some());
    }

    #[test]
    fn our_address_text_parses_back_to_our_movie() {
        let movie = [1u8; 9];

        let text = address_text(&movie, "our.movie").unwrap();
        let text_str = text.to_str().unwrap();

        assert_eq!(text_str.bytes().filter(|&b| b == b':').count(), 2);
        assert_eq!(
            InMemory::parse(text_str),
            Some(InMemory {
                address: movie.as_ptr().addr(),
                len: 9,
                tag: "darner_our.movie",
            })
        );
    }

    #[test]
    fn address_text_has_exactly_two_colons_and_sanitizes_name_colons() {
        let movie = [1u8; 9];

        for (name, expected_tag) in [
            ("gamepad_icons.gfx", "darner_gamepad_icons.gfx"),
            ("device:gamepad_icons.gfx", "darner_device_gamepad_icons.gfx"),
            ("a:b:c.gfx", "darner_a_b_c.gfx"),
        ] {
            let text = address_text(&movie, name).unwrap();
            let s = text.to_str().unwrap();
            assert_eq!(s.bytes().filter(|&b| b == b':').count(), 2, "{s}");
            let parsed = InMemory::parse(s).expect("parses back");
            assert_eq!(parsed.tag, expected_tag);
            assert!(!parsed.tag.contains(':'));
            assert!(parsed.tag.starts_with("darner_"));
        }
    }

    #[test]
    fn a_string_gives_its_text_whatever_its_flag_bits() {
        let block = block(b"memory:$1,2,0:tag");

        // SAFETY: the block is ours and ends in a NUL.
        let read = unsafe { UiText::read(UiString(block.as_ptr().addr() | 2)) };

        assert_eq!(read.as_ref().map(UiText::as_str), Some("memory:$1,2,0:tag"));
    }

    #[test]
    fn a_null_an_empty_an_overlong_or_a_wrapping_string_gives_nothing() {
        let empty = block(b"");
        let longest = block(&[b'a'; TEXT_BUFFER_BYTES - 1]);
        let overlong = block(&[b'a'; TEXT_BUFFER_BYTES]);

        // SAFETY: a null string and one whose text would start past the end
        // of the address space are not read; the blocks are ours, end in a
        // NUL and are read no further than it.
        let read = unsafe {
            [
                UiText::read(UiString(1)).is_some(),
                UiText::read(UiString(usize::MAX)).is_some(),
                UiText::read(string(&empty)).is_some(),
                UiText::read(string(&longest)).is_some(),
                UiText::read(string(&overlong)).is_some(),
            ]
        };

        assert_eq!(read, [false, false, false, true, false]);
    }

    #[test]
    fn only_two_kinds_of_request_are_acted_on() {
        assert_eq!(Request::try_from(0), Ok(Request::HandedOver));
        assert_eq!(Request::try_from(3), Ok(Request::LoadedByAMovie));
        for kind in [1, 2, 4, u32::MAX] {
            assert_eq!(Request::try_from(kind), Err(kind));
        }
    }

    /// A stand-in for the title's function: the answer is the string its
    /// first argument names.
    unsafe extern "system" fn build_address(
        this: *mut c_void,
        out: *mut UiString,
        _: *const Location,
    ) {
        // SAFETY: the test passes a live answer slot.
        unsafe { out.write(UiString(this.addr())) };
    }

    static TEST_HOOK: Mutex<()> = Mutex::new(());

    fn init_test_title() {
        let _ = TITLE.set(Title {
            build_address,
            assign_string,
        });
    }

    static ASSIGNED: Mutex<Vec<String>> = Mutex::new(Vec::new());

    /// A stand-in for the title's string assignment: it records the text.
    unsafe extern "system" fn assign_string(_: *mut UiString, text: *const c_char) {
        // SAFETY: the hook passes NUL-terminated text.
        let text = unsafe { CStr::from_ptr(text) }.to_str().unwrap().to_owned();
        ASSIGNED.lock().unwrap().push(text);
    }

    /// Asks the hook as the UI runtime would: `kind` of request, the name
    /// `name` names, and the store's answer `answer` names. Returns the
    /// texts the hook assigned.
    fn ask(kind: u32, name: &[u64], answer: &[u64]) -> Vec<String> {
        let location = Location {
            kind,
            name: string(name),
        };
        let mut out = UiString(0);
        movie_address(
            answer.as_ptr().cast_mut().cast(),
            &raw mut out,
            &raw const location,
        );
        assert_eq!(out.0, answer.as_ptr().addr());
        std::mem::take(&mut *ASSIGNED.lock().unwrap())
    }

    fn in_memory(movie: &[u8], tag: &str) -> Vec<u64> {
        block(
            format!(
                "memory:${:016X},{},0:{tag}",
                movie.as_ptr().addr(),
                movie.len()
            )
            .as_bytes(),
        )
    }

    #[test]
    fn a_movie_loaded_by_name_is_answered_with_the_redrawn_copy_of_what_the_store_holds() {
        let _guard = TEST_HOOK.lock().unwrap_or_else(|e| e.into_inner());
        init_test_title();
        let name = block(b"gamepad_icons.gfx");
        let icons = icon_movie(&known_icons());
        let again = icons.clone();
        let other = [&b"GFX\x0b"[..], &13u32.to_le_bytes(), &[0; 5]].concat();
        let (one, two) = (in_memory(&icons, "tag-one"), in_memory(&again, "tag-two"));

        // Nothing is kept yet: the title's answer stands.
        assert_eq!(ask(3, &name, &one), [""; 0]);

        assert_eq!(ask(0, &name, &one), [""; 0]);
        let served = ask(3, &name, &one);
        assert_eq!(served.len(), 1);
        let ours = InMemory::parse(&served[0]).unwrap();
        assert_eq!(ours.tag, "darner_gamepad_icons.gfx");
        assert!(!ours.tag.contains(':'));
        assert_ne!(ours.address, icons.as_ptr().addr());
        // Only a movie loaded by a movie is answered with the copy.
        assert_eq!(ask(2, &name, &one), [""; 0]);

        // The same movie under another tag shares the copy.
        assert_eq!(ask(0, &name, &two), [""; 0]);
        assert_eq!(ask(3, &name, &two), served);

        // The tag at another address is not the movie the copy was made of.
        let moved = in_memory(&again, "tag-one");
        assert_eq!(ask(3, &name, &moved), [""; 0]);

        // Another movie handed over under the tag ends the copy's use there.
        let replaced = in_memory(&other, "tag-one");
        assert_eq!(ask(0, &name, &replaced), [""; 0]);
        assert_eq!(ask(3, &name, &one), [""; 0]);
        assert_eq!(ask(3, &name, &two), served);
    }

    #[test]
    fn icon_movie_allowlist_matches_only_icon_movie_basenames() {
        for accepted in [
            "input_icons.gfx",
            "INPUT_ICONS.GFX",
            "path/to/input_icons.gfx",
            "path\\to\\input_icons.gfx",
            "input_icons_xbox.gfx",
            "ui/sub\\Input_Icons_PS5.Gfx",
            "gamepad_icons.gfx",
            "GAMEPAD_ICONS.GFX",
            "path/to/gamepad_icons.gfx",
            "path\\to\\gamepad_icons.gfx",
            "gamepad_icons_xboxseriesx.gfx",
            "ui/sub\\Gamepad_Icons_PS5.Gfx",
        ] {
            assert!(is_icon_movie_name(accepted), "expected match: {accepted}");
        }
        for rejected in [
            "minigame_hud.gfx",
            "tv_game.gfx",
            "some/dir/other.gfx",
            "input_icons_.gfx",
            "input_icons.swf",
            "input_icons_xbox.swf",
            "other_input_icons.gfx",
            "input_icons.gfx/",
            "gamepad_icons_.gfx",
            "gamepad_icons.swf",
            "gamepad_icons_xbox.swf",
            "other_gamepad_icons.gfx",
            "",
            "/",
            "gamepad_icons.gfx/",
            "minigame_\u{00e9}\u{00e9}\u{00e9}\u{00e9}.gfx",
        ] {
            assert!(!is_icon_movie_name(rejected), "expected reject: {rejected}");
        }
    }

    #[test]
    fn non_icon_movie_names_are_never_rewritten_by_serve() {
        let _guard = TEST_HOOK.lock().unwrap_or_else(|e| e.into_inner());
        init_test_title();
        let icons = icon_movie(&known_icons());
        let stored = in_memory(&icons, "allowlist-test-tag");
        let icon_name = block(b"input_icons.gfx");
        assert_eq!(ask(0, &icon_name, &stored), [""; 0]);

        for non_icon in [
            "minigame_hud.gfx",
            "tv_game.gfx",
            "some/dir/other.gfx",
            "input_icons_.gfx",
            "gamepad_icons_.gfx",
        ] {
            let req = block(non_icon.as_bytes());
            assert_eq!(ask(3, &req, &stored), [""; 0], "should not rewrite {non_icon}");
        }

        for accepted in [
            "input_icons.gfx",
            "path/to/input_icons.gfx",
            "input_icons_xbox.gfx",
            "gamepad_icons.gfx",
            "path/to/gamepad_icons.gfx",
            "gamepad_icons_xboxseriesx.gfx",
        ] {
            let req = block(accepted.as_bytes());
            let served = ask(3, &req, &stored);
            assert_eq!(served.len(), 1, "expected rewrite for {accepted}");
            assert_eq!(served[0].bytes().filter(|&b| b == b':').count(), 2);
            let parsed = InMemory::parse(&served[0]).unwrap();
            assert_eq!(parsed.tag, format!("darner_{accepted}"));
            assert!(!parsed.tag.contains(':'));
        }
    }

    #[test]
    fn keep_ignores_darner_tags_and_redrawn_address_reentry() {
        let _guard = TEST_HOOK.lock().unwrap_or_else(|e| e.into_inner());
        init_test_title();
        let icons = icon_movie(&known_icons());
        let stored = in_memory(&icons, "reentry-seed-tag");
        let icon_name = block(b"gamepad_icons.gfx");

        assert_eq!(ask(0, &icon_name, &stored), [""; 0]);
        let served = ask(3, &icon_name, &stored);
        assert_eq!(served.len(), 1);
        let ours = InMemory::parse(&served[0]).unwrap();
        let drawn_before = kept().drawn.len();

        for darner_tag in ["darner_gamepad_icons.gfx", "darner:gamepad_icons.gfx"] {
            let entry = in_memory(&icons, darner_tag);
            assert_eq!(ask(0, &icon_name, &entry), [""; 0]);
            assert!(
                !kept().stored.iter().any(|s| s.tag == darner_tag),
                "{darner_tag} must not be stored"
            );
        }

        let redrawn_reentry = block(
            format!(
                "memory:${:016X},{},0:reentry-raw-tag",
                ours.address, ours.len
            )
            .as_bytes(),
        );
        assert_eq!(ask(0, &icon_name, &redrawn_reentry), [""; 0]);
        let kept = kept();
        assert!(
            !kept.stored.iter().any(|s| s.tag == "reentry-raw-tag"),
            "redrawn address must not be re-stored"
        );
        assert_eq!(kept.drawn.len(), drawn_before);
    }
}
