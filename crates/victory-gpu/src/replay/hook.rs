//! Methods of single COM objects replaced: an object's method table pointer
//! is set to a copy of its table ([`Shim`]) with some entries changed. Other
//! objects of the class keep theirs, so what is not asked for is untouched.
//!
//! Under Wine the runtime (vkd3d-proton) tells its objects by their table
//! pointer (`unsafe_impl_from_*`): an object pointing at a copy is not one of
//! its own to it, and the first call that hands it on (`MakeResident` with
//! the device's first texture) read through a null pointer. There the
//! entries are changed in the class's own table instead ([`inplace`]): every
//! object of the class goes through them, the ones the recorder was not
//! given included ([`state_of`] is `None` for those), and what the replaced
//! methods call is a copy of the table as it was.

use std::collections::{BTreeSet, HashMap};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Methods in a copied table: more than any D3D12 interface has (an
/// interface's private methods may follow its public ones).
pub(super) const SLOTS: usize = 512;
/// Entries copied from before the table (type information).
const PRE: usize = 4;

/// A copied method table. Objects point at `table`; what we keep for them
/// lies before it. Never freed: an object may still use it while it dies.
#[repr(C)]
struct Shim {
    state: *const c_void,
    orig: *const usize,
    pre: [usize; PRE],
    table: [usize; SLOTS],
}

const TO_ORIG: usize = std::mem::offset_of!(Shim, table) - std::mem::offset_of!(Shim, orig);

/// Whether entries are changed in the class's own table (see the module):
/// under Wine unless `VICTORY_RECORD_HOOK=copy`; elsewhere with
/// `VICTORY_RECORD_HOOK=inplace`.
pub(super) fn inplace() -> bool {
    #[cfg(test)]
    return TEST_INPLACE.get();
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| match std::env::var("VICTORY_RECORD_HOOK").as_deref() {
            Ok("copy") => false,
            Ok("inplace") => true,
            _ => on_wine(),
        })
    }
}

#[cfg(test)]
thread_local! {
    /// The tests' mode ([`inplace`]): copies unless a test says otherwise.
    static TEST_INPLACE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(not(test))]
fn on_wine() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    // SAFETY: plain lookups in ntdll, always loaded.
    unsafe {
        let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
        !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
    }
}

/// In place: each class's table as it was, by the table's address.
static CLASSES: Mutex<BTreeSet<(usize, usize)>> = Mutex::new(BTreeSet::new());
/// In place: what [`install`] was given for each object, by its address.
static STATES: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);
/// In place: the method each [`noted`] entry goes on to, by its `AT`.
static NOTED_ORIG: [std::sync::atomic::AtomicUsize; CLASSES_N * SLOTS] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; CLASSES_N * SLOTS];
/// The [`noted_entry`] functions handed out, and their `AT`.
static NOTED_MADE: Mutex<BTreeSet<(usize, usize)>> = Mutex::new(BTreeSet::new());

/// In place: the copy of the table `at` as it was.
fn class_orig(at: usize) -> Option<usize> {
    CLASSES.lock().unwrap_or_else(|e| e.into_inner()).range((at, 0)..=(at, usize::MAX)).next().map(|&(_, o)| o)
}

/// What [`install`] was given for the object, if it was given it (in place,
/// objects of a hooked class it was not called for have none).
///
/// # Safety
/// As [`state`].
pub(super) unsafe fn state_of<T>(this: *mut c_void) -> Option<&'static T> {
    if inplace() {
        let states = STATES.lock().unwrap_or_else(|e| e.into_inner());
        let at = *states.as_ref()?.get(&(this as usize))?;
        // SAFETY: the caller's.
        return (at != 0).then(|| unsafe { &*(at as *const T) });
    }
    // SAFETY: the caller's.
    Some(unsafe { state(this) })
}

/// Writes `entries` (slot, value) into the table at `at`, which may be
/// read-only data of the runtime's.
unsafe fn write_table(at: usize, entries: &[(usize, usize)]) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let Some(&(last, _)) = entries.iter().max_by_key(|e| e.0) else {
        return true;
    };
    let len = (last + 1) * 8;
    let mut old = 0u32;
    // SAFETY: the table's own pages, made writable for the writes alone.
    unsafe {
        if VirtualProtect(at as *const c_void, len, PAGE_READWRITE, &mut old) == 0 {
            return false;
        }
        for &(slot, value) in entries {
            (at as *mut usize).add(slot).write_volatile(value);
        }
        let mut was = 0u32;
        VirtualProtect(at as *const c_void, len, old, &mut was);
    }
    true
}

/// [`install`] in place: the class's own table is changed once, for every
/// object of it; the object's `state` is kept by its address.
unsafe fn install_inplace(this: *mut c_void, state: *const c_void, patch: impl FnOnce(&mut [usize; SLOTS])) -> bool {
    let mut states = STATES.lock().unwrap_or_else(|e| e.into_inner());
    let states = states.get_or_insert_with(HashMap::new);
    if states.contains_key(&(this as usize)) {
        return false;
    }
    // SAFETY: a live COM object starts with its table's address.
    let at = unsafe { *this.cast::<usize>() };
    if class_orig(at).is_none() {
        let mut orig = Box::new([0usize; SLOTS]);
        let have = readable(at, SLOTS * 8) / 8;
        // SAFETY: `have` entries are readable.
        unsafe { std::ptr::copy_nonoverlapping(at as *const usize, orig.as_mut_ptr(), have) };
        let mut new = *orig;
        patch(&mut new);
        let changed: Vec<(usize, usize)> = (0..have).filter(|&i| new[i] != orig[i]).map(|i| (i, new[i])).collect();
        // The counting entries go on to the method as it was.
        let made = NOTED_MADE.lock().unwrap_or_else(|e| e.into_inner());
        for &(slot, value) in &changed {
            if let Some(&(_, noted_at)) = made.range((value, 0)..=(value, usize::MAX)).next() {
                NOTED_ORIG[noted_at].store(orig[slot], Ordering::Relaxed);
            }
        }
        drop(made);
        let orig: &'static [usize; SLOTS] = Box::leak(orig);
        // (Known before the table changes: a call may come at once.)
        CLASSES.lock().unwrap_or_else(|e| e.into_inner()).insert((at, orig.as_ptr() as usize));
        // SAFETY: the table's entries, of the methods' types.
        if !unsafe { write_table(at, &changed) } {
            CLASSES.lock().unwrap_or_else(|e| e.into_inner()).remove(&(at, orig.as_ptr() as usize));
            return false;
        }
    }
    states.insert(this as usize, state as usize);
    true
}

/// The shims made, by the address objects point at.
static MADE: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());

unsafe fn shim(this: *mut c_void) -> *const Shim {
    // SAFETY: the caller's object points into a shim.
    unsafe {
        let table = *this.cast::<*const u8>();
        table.sub(std::mem::offset_of!(Shim, table)).cast()
    }
}

/// The object's own method table, as `T` (an interface's `_Vtbl`).
///
/// # Safety
/// `this` is an object [`install`] was called for, of an interface `T` is
/// the table of.
pub(super) unsafe fn orig<T>(this: *mut c_void) -> &'static T {
    if inplace() {
        // SAFETY: a live object of a class [`install_inplace`] changed.
        let at = unsafe { *this.cast::<usize>() };
        let orig = class_orig(at).expect("an object of a class whose table was changed");
        // SAFETY: the copy is of the class's table.
        return unsafe { &*(orig as *const T) };
    }
    // SAFETY: the caller's.
    unsafe { &*(*shim(this)).orig.cast::<T>() }
}

/// What [`install`] was given for the object.
///
/// # Safety
/// As [`orig`]; `T` is what `state` pointed at.
pub(super) unsafe fn state<T>(this: *mut c_void) -> &'static T {
    if inplace() {
        // SAFETY: the caller's.
        return unsafe { state_of(this) }.expect("an object install was called for");
    }
    // SAFETY: the caller's.
    unsafe { &*(*shim(this)).state.cast::<T>() }
}

/// Bytes readable from `at` on (up to a limit): what is copied of a table
/// must not run past its module's data.
fn readable(at: usize, most: usize) -> usize {
    use windows_sys::Win32::System::Memory::*;
    let mut end = at;
    while end < at + most {
        // SAFETY: a plain query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: as above.
        let n = unsafe {
            VirtualQuery(
                end as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        const READ: u32 = PAGE_READONLY
            | PAGE_READWRITE
            | PAGE_WRITECOPY
            | PAGE_EXECUTE_READ
            | PAGE_EXECUTE_READWRITE
            | PAGE_EXECUTE_WRITECOPY;
        if n == 0
            || info.State != MEM_COMMIT
            || info.Protect & READ == 0
            || info.Protect & PAGE_GUARD != 0
        {
            break;
        }
        end = info.BaseAddress as usize + info.RegionSize;
    }
    end.min(at + most) - at
}

/// Gives the object a table of its own, changed by `patch`. `state` is what
/// [`state`] answers; it must live for good. False if the object has one
/// already (then nothing changes).
///
/// # Safety
/// `this` is a live COM object no other thread uses yet; what `patch` puts
/// into the table are functions of the methods' types.
pub(super) unsafe fn install(
    this: *mut c_void,
    state: *const c_void,
    patch: impl FnOnce(&mut [usize; SLOTS]),
) -> bool {
    if inplace() {
        // SAFETY: the caller's.
        return unsafe { install_inplace(this, state, patch) };
    }
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: a live COM object starts with its table's address.
    let at = unsafe { *this.cast::<usize>() };
    if made.contains(&at) {
        return false;
    }
    let mut new = Box::new(Shim {
        state,
        orig: at as *const usize,
        pre: [0; PRE],
        table: [0; SLOTS],
    });
    let have = readable(at, SLOTS * 8) / 8;
    // SAFETY: `have` entries are readable; the object's table is at least
    // as long as its interface, and what lies behind it is only copied.
    unsafe { std::ptr::copy_nonoverlapping(at as *const usize, new.table.as_mut_ptr(), have) };
    if readable(at - PRE * 8, PRE * 8) == PRE * 8 {
        // SAFETY: as above.
        unsafe {
            std::ptr::copy_nonoverlapping((at as *const usize).sub(PRE), new.pre.as_mut_ptr(), PRE)
        };
    }
    patch(&mut new.table);
    let new: &'static Shim = Box::leak(new);
    made.insert(new.table.as_ptr() as usize);
    // SAFETY: the object's first word, its table's address.
    unsafe { this.cast::<*const usize>().write(new.table.as_ptr()) };
    true
}

/// The table the object points at.
///
/// # Safety
/// `this` is a live COM object.
pub(super) unsafe fn table(this: *mut c_void) -> usize {
    // SAFETY: the caller's.
    unsafe { *this.cast::<usize>() }
}

/// Whether the object points at a shim of ours.
///
/// # Safety
/// `this` is a live COM object.
pub(super) unsafe fn ours(this: *mut c_void) -> bool {
    // SAFETY: the caller's.
    let at = unsafe { table(this) };
    if inplace() {
        let given = STATES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|s| s.contains_key(&(this as usize)));
        return given && class_orig(at).is_some();
    }
    MADE.lock().unwrap_or_else(|e| e.into_inner()).contains(&at)
}

/// After a method that may have set the object's table pointer anew: it
/// points at its shim (`before`, where it pointed) again. A table it did
/// not have before gets a shim of its own.
///
/// # Safety
/// As [`install`]; `before` is a shim's table.
pub(super) unsafe fn again(
    this: *mut c_void,
    before: usize,
    patch: impl FnOnce(&mut [usize; SLOTS]),
) {
    // SAFETY: the caller's.
    unsafe {
        let now = table(this);
        if now == before {
            return;
        }
        if inplace() {
            // A table of another class: changed too, the object's state kept.
            let state = state_of::<c_void>(this).map_or(std::ptr::null(), std::ptr::from_ref);
            if let Some(states) = STATES.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                states.remove(&(this as usize));
            }
            install_inplace(this, state, patch);
            return;
        }
        let shim = (before as *const u8)
            .sub(std::mem::offset_of!(Shim, table))
            .cast::<Shim>();
        if (*shim).orig as usize == now {
            this.cast::<usize>().write(before);
        } else {
            install(this, (*shim).state, patch);
        }
    }
}

/// Gives the object its own table back, if it points at a shim of ours
/// (tests).
///
/// # Safety
/// `this` is a live object, used by no other thread now.
pub(super) unsafe fn remove(this: *mut c_void) {
    if inplace() {
        // (The class's table stays changed: other objects share it.)
        if let Some(states) = STATES.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            states.remove(&(this as usize));
        }
        return;
    }
    let made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: as in `install`.
    unsafe {
        let at = *this.cast::<usize>();
        if made.contains(&at) {
            let own = (*shim(this)).orig;
            this.cast::<*const usize>().write(own);
        }
    }
}

/// Classes of [`uncounted`] calls.
pub(super) const LIST: usize = 0;
pub(super) const DEVICE: usize = 1;
pub(super) const QUEUE: usize = 2;
const CLASSES_N: usize = 3;

#[allow(clippy::declare_interior_mutable_const)]
const ZERO: AtomicU64 = AtomicU64::new(0);
static COUNTS: [AtomicU64; CLASSES_N * SLOTS] = [ZERO; CLASSES_N * SLOTS];

/// How often a method the recorder does not record was called.
pub(super) fn count(class: usize, slot: usize) -> u64 {
    COUNTS[class * SLOTS + slot].load(Ordering::Relaxed)
}

/// A method the recorder does not know how to record: counts the call in
/// [`COUNTS`] and goes on to the object's own. Any arguments pass as they
/// are: only the scratch register `rax` is used.
#[unsafe(naked)]
unsafe extern "system" fn noted<const AT: usize>() {
    core::arch::naked_asm!(
        "lock inc qword ptr [rip + {counts} + {at} * 8]",
        "mov rax, [rcx]",
        "mov rax, [rax - {orig}]",
        "jmp qword ptr [rax + ({at} % {slots}) * 8]",
        counts = sym COUNTS,
        at = const AT,
        orig = const TO_ORIG,
        slots = const SLOTS,
    )
}

/// [`noted`] in place: the method it goes on to is in [`NOTED_ORIG`].
#[unsafe(naked)]
unsafe extern "system" fn noted_inplace<const AT: usize>() {
    core::arch::naked_asm!(
        "lock inc qword ptr [rip + {counts} + {at} * 8]",
        "jmp qword ptr [rip + {orig} + {at} * 8]",
        counts = sym COUNTS,
        orig = sym NOTED_ORIG,
        at = const AT,
    )
}

/// [`noted`] for method `SLOT` of a class, `AT` being `class * SLOTS + slot`.
pub(super) fn noted_entry<const AT: usize>() -> usize {
    if inplace() {
        let entry = noted_inplace::<AT> as *const () as usize;
        NOTED_MADE.lock().unwrap_or_else(|e| e.into_inner()).insert((entry, AT));
        return entry;
    }
    noted::<AT> as *const () as usize
}

/// The slot of a method in its table.
macro_rules! method {
    ($vtbl:ident . $name:ident) => {
        std::mem::offset_of!(windows::Win32::Graphics::Direct3D12::$vtbl, $name) / 8
    };
}
pub(super) use method;

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    struct Vtbl {
        methods: [usize; 8],
    }

    #[repr(C)]
    struct Object {
        vtbl: *const Vtbl,
        value: u64,
    }

    unsafe extern "system" fn add(
        this: *mut c_void,
        a: u64,
        b: u64,
        c: u64,
        d: u64,
        e: f64,
    ) -> u64 {
        // SAFETY: one of the test's objects.
        unsafe { (*this.cast::<Object>()).value + a + b + c + d + e as u64 }
    }

    type Add = unsafe extern "system" fn(*mut c_void, u64, u64, u64, u64, f64) -> u64;

    unsafe extern "system" fn double(
        this: *mut c_void,
        a: u64,
        b: u64,
        c: u64,
        d: u64,
        e: f64,
    ) -> u64 {
        // SAFETY: an object with a shim whose first method is `add`.
        unsafe {
            let first = orig::<[Add; 1]>(this)[0];
            first(this, a, b, c, d, e) * 2 + *state::<u64>(this)
        }
    }

    unsafe fn call(object: &mut Object, slot: usize) -> u64 {
        // SAFETY: an entry of `Add`'s type.
        unsafe {
            let f: Add = std::mem::transmute((*object.vtbl).methods[slot]);
            f((&raw mut *object).cast(), 1, 2, 3, 4, 5.0)
        }
    }

    #[test]
    fn one_object_is_changed_and_changed_back() {
        static STATE: u64 = 1000;
        let vtbl = Vtbl {
            methods: [add as *const () as usize; 8],
        };
        let mut a = Object {
            vtbl: &vtbl,
            value: 100,
        };
        let mut b = Object {
            vtbl: &vtbl,
            value: 200,
        };
        // SAFETY: the test's objects; entries of `Add`'s type.
        unsafe {
            let this: *mut c_void = (&raw mut a).cast();
            let patch = |t: &mut [usize; SLOTS]| {
                t[0] = double as *const () as usize;
                t[2] = noted_entry::<{ QUEUE * SLOTS + 2 }>();
            };
            assert!(install(this, (&raw const STATE).cast(), patch));
            assert!(
                !install(this, (&raw const STATE).cast(), patch),
                "only once"
            );
            assert_eq!(call(&mut a, 0), 230 + 1000);
            assert_eq!(call(&mut a, 1), 115);
            assert_eq!(call(&mut b, 0), 215, "other objects are untouched");
            // Counted, and passed on with all its arguments.
            let before = count(QUEUE, 2);
            assert_eq!(call(&mut a, 2), 115);
            assert_eq!(call(&mut a, 2), 115);
            assert_eq!(count(QUEUE, 2), before + 2);
            // A method that set the table pointer anew.
            let shim = table(this);
            assert!(ours(this));
            a.vtbl = &vtbl;
            assert!(!ours(this));
            again(this, shim, patch);
            assert_eq!(table(this), shim);
            // Or to another table.
            let other = Vtbl {
                methods: [add as *const () as usize; 8],
            };
            a.vtbl = &other;
            again(this, shim, patch);
            assert!(ours(this) && table(this) != shim);
            assert_eq!(call(&mut a, 0), 230 + 1000);
            remove(this);
            assert!(std::ptr::eq(a.vtbl, &other));
            assert_eq!(call(&mut a, 0), 115);
        }
    }
    #[test]
    fn in_place_the_class_table_changes_and_the_old_methods_stay_callable() {
        static STATE: u64 = 1000;
        TEST_INPLACE.set(true);
        // (A table of its own: the class's table is changed for good.)
        let vtbl: &'static mut Vtbl = Box::leak(Box::new(Vtbl { methods: [add as *const () as usize; 8] }));
        let mut a = Object { vtbl, value: 100 };
        let mut b = Object { vtbl: a.vtbl, value: 200 };
        // SAFETY: the test's objects; entries of `Add`'s type.
        unsafe {
            let this: *mut c_void = (&raw mut a).cast();
            let other: *mut c_void = (&raw mut b).cast();
            let patch = |t: &mut [usize; SLOTS]| {
                t[0] = double as *const () as usize;
                t[2] = noted_entry::<{ LIST * SLOTS + 2 }>();
            };
            let before_table = table(this);
            assert!(install(this, (&raw const STATE).cast(), patch));
            assert!(!install(this, (&raw const STATE).cast(), patch), "only once");
            // The object keeps the runtime's table pointer; the table changed.
            assert_eq!(table(this), before_table);
            assert_eq!((*a.vtbl).methods[0], double as *const () as usize);
            assert_eq!(call(&mut a, 0), 230 + 1000);
            // The method as it was, for the replaced one to call.
            assert_eq!(orig::<Vtbl>(this).methods[0], add as *const () as usize);
            // Counted, and passed on to the method as it was.
            let before = count(LIST, 2);
            assert_eq!(call(&mut a, 2), 115);
            assert_eq!(call(&mut b, 2), 215);
            assert_eq!(count(LIST, 2), before + 2);
            // Only the object install was called for has a state.
            assert!(ours(this));
            assert!(!ours(other));
            assert!(state_of::<u64>(other).is_none());
            assert_eq!(state_of::<u64>(this).copied(), Some(1000));
        }
        TEST_INPLACE.set(false);
    }

}
