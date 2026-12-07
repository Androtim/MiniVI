use std::cell::{Cell, RefCell};

use larp_shader::emit::SAMPLER_SPACE;
use windows::Win32::Foundation::{E_ABORT, E_INVALIDARG};
use windows::Win32::Graphics::Direct3D12::*;

use super::{Fallback, serialize_root_signature, with_rect_fallback};

/// What a creation does: made, refused by the host, or passed over
/// because its blob is on disk (`super::super::blobs::unless_on_disk`).
#[derive(Clone, Copy)]
enum Outcome {
    Made,
    Refused,
    PassedOver,
}

/// Runs [`with_rect_fallback`] with creations that end as `outcomes`, in
/// order; returns how it ended, the stages asked for, and the retries.
fn run(gs: bool, outcomes: &[Outcome]) -> (Fallback<u32>, Vec<bool>, u32) {
    // Like `super::super::blobs::passed_over`: about the last creation.
    let passed = Cell::new(false);
    let asked = RefCell::new(Vec::new());
    let retries = Cell::new(0);
    let made = with_rect_fallback(
        gs,
        |with_gs| {
            let mut asked = asked.borrow_mut();
            let outcome = outcomes[asked.len()];
            asked.push(with_gs);
            passed.set(matches!(outcome, Outcome::PassedOver));
            match outcome {
                Outcome::Made => Ok(7),
                Outcome::Refused => Err(E_INVALIDARG.into()),
                Outcome::PassedOver => Err(E_ABORT.into()),
            }
        },
        || passed.get(),
        || retries.set(retries.get() + 1),
    );
    (made, asked.into_inner(), retries.get())
}

#[test]
fn the_fallback_without_the_geometry_stage_passed_over_is_not_refused() {
    // The geometry stage refused, the pipeline without it on disk: a warm
    // start, nothing for the host to refuse.
    let (made, asked, retries) = run(true, &[Outcome::Refused, Outcome::PassedOver]);
    assert!(matches!(made, Fallback::PassedOver), "{made:?}");
    assert_eq!(asked, [true, false]);
    assert_eq!(retries, 1);
}

#[test]
fn a_pipeline_passed_over_with_the_geometry_stage_is_not_tried_without_it() {
    let (made, asked, retries) = run(true, &[Outcome::PassedOver]);
    assert!(matches!(made, Fallback::PassedOver), "{made:?}");
    assert_eq!(asked, [true]);
    assert_eq!(retries, 0);
}

#[test]
fn a_geometry_stage_the_host_refuses_falls_back_without_it() {
    let (made, asked, retries) = run(true, &[Outcome::Refused, Outcome::Made]);
    assert!(matches!(made, Fallback::Made(7, false)), "{made:?}");
    assert_eq!(asked, [true, false]);
    assert_eq!(retries, 1);
}

#[test]
fn refused_with_and_without_the_geometry_stage_is_refused() {
    let (made, asked, _) = run(true, &[Outcome::Refused, Outcome::Refused]);
    assert!(
        matches!(made, Fallback::Refused(ref e) if e.code() == E_INVALIDARG),
        "{made:?}"
    );
    assert_eq!(asked, [true, false]);
}

#[test]
fn a_pipeline_made_with_the_geometry_stage_keeps_it() {
    let (made, asked, retries) = run(true, &[Outcome::Made]);
    assert!(matches!(made, Fallback::Made(7, true)), "{made:?}");
    assert_eq!(asked, [true]);
    assert_eq!(retries, 0);
}

#[test]
fn without_a_geometry_stage_a_refusal_is_not_retried() {
    let (made, asked, retries) = run(false, &[Outcome::Refused]);
    assert!(matches!(made, Fallback::Refused(_)), "{made:?}");
    assert_eq!(asked, [false]);
    assert_eq!(retries, 0);
    let (made, ..) = run(false, &[Outcome::PassedOver]);
    assert!(matches!(made, Fallback::PassedOver), "{made:?}");
}

/// One static sampler with `TITLE[0]`'s state, as a translated shader
/// gives it.
fn title_sampler() -> D3D12_STATIC_SAMPLER_DESC {
    D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(0x15),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(3),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(3),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(3),
        MipLODBias: 0.0,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC(1),
        BorderColor: D3D12_STATIC_BORDER_COLOR(0),
        MinLOD: 0.0,
        MaxLOD: 12.0,
        ShaderRegister: 0,
        RegisterSpace: SAMPLER_SPACE,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// The bytes of the root signature with the title sampler, and the
/// sentinel of `places` as `HostPipeline::new` adds it.
fn root(places: &[u8], compute: bool) -> Vec<u8> {
    let mut samplers = vec![title_sampler()];
    samplers.extend(super::super::samplers::sentinel(places));
    serialize_root_signature(&[], &samplers, compute).expect("serialized")
}

/// Where the places are empty (AMD, Intel, Wine) the root signature is
/// the one before the sentinel; with places (NVIDIA, native Windows) it
/// and the blob's name differ from it, so blobs named before the sentinel
/// (MiniXS 2.0.x / larp 1.2.2, 1.2.3) are not read, and other places give
/// other bytes.
#[test]
fn static_sampler_root_differs_with_sentinel() {
    let title = [b"sampler places".as_slice(), &0u32.to_le_bytes()].concat();
    let other = [title.as_slice(), &1234u128.to_le_bytes()].concat();
    for compute in [true, false] {
        let before = serialize_root_signature(&[], &[title_sampler()], compute).expect("serialized");
        assert_eq!(root(&[], compute), before, "compute {compute}: unchanged without places");

        let with = root(&title, compute);
        assert_ne!(with, before, "compute {compute}");
        assert_ne!(root(&other, compute), with, "compute {compute}: other places");
        assert_eq!(root(&title, compute), with, "compute {compute}: same places");

        // The blob names, the places appended as `HostPipeline::new` does.
        let kind = if compute { "compute" } else { "graphics" };
        let named = |mut root: Vec<u8>| {
            root.extend(&title);
            super::super::blobs::name(kind, &root, &[b"code"], "")
        };
        assert_ne!(named(with), named(before), "compute {compute}: blob name");
    }
}
