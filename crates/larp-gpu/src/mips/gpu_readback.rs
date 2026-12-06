use std::time::Duration;

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::descriptor::{self, Heap};
use crate::host::wait_test_support::{QueueGate, queue_state};
use crate::host::{self, Host, HostList};
use crate::hostmem::Pool;
use crate::list::Detached;
use crate::queues::GRAPHICS;

const ARRAY_SLICES: u32 = 2;
const MAX_MIP_LEVELS: u32 = 3;
const READBACK_BYTES: u64 = (ARRAY_SLICES * MAX_MIP_LEVELS) as u64 * 8;
const VIEW_SLOT: u32 = 0;

const SHADER: &str = r#"
Texture2DArray<float4> texture_view : register(t0);
RWByteAddressBuffer output : register(u0);
cbuffer Observation : register(b0) { uint mip_count; };

uint rgba8(float4 value) {
    uint4 rgba = (uint4)round(saturate(value) * 255);
    return rgba.x | (rgba.y << 8) | (rgba.z << 16) | (rgba.w << 24);
}

[numthreads(2, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint mip = id.y;
    uint slice = id.x;
    if (mip >= mip_count)
        return;
    uint width, height, slices, mips;
    texture_view.GetDimensions(mip, width, height, slices, mips);
    uint offset = 8 * (2 * mip + slice);
    [branch]
    if (width == 0 || height == 0 || slice >= slices || mip >= mips) {
        output.Store2(offset, uint2(0, 0xffffffff));
        return;
    }
    uint first = rgba8(texture_view.Load(int4(0, 0, slice, mip)));
    uint differing = 0;
    for (uint y = 0; y < height; ++y) {
        for (uint x = 0; x < width; ++x) {
            uint texel = rgba8(texture_view.Load(int4(x, y, slice, mip)));
            differing += (texel != first);
        }
    }
    output.Store2(offset, uint2(first, differing));
}
"#;

/// A GPU reader of the host SRV that the mip drain mirrors from the guest slot.
pub(super) struct Reader {
    host: &'static Host,
    heap: Box<Heap>,
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

impl Reader {
    pub(super) fn new(host: &'static Host) -> Self {
        let range = D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            ..Default::default()
        };
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: &range,
                    },
                },
            },
            host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            host::root_param_constants(0, 1),
        ];
        let root = host::root_signature_from_params(&host.device, &params)
            .expect("shader reader root signature");
        let code =
            host::compile(SHADER, s!("main"), s!("cs_5_1")).expect("compile mip readback shader");
        // SAFETY: the root signature and shader bytecode remain live through creation.
        let pipeline = unsafe {
            host.device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
        }
        .expect("mip readback compute pipeline");
        let heap = descriptor::test_mirrored_view_heap();
        heap.host().expect("shader-visible heap");
        Self {
            host,
            heap,
            root,
            pipeline,
        }
    }

    pub(super) fn slot(&self) -> u64 {
        self.heap.handle(VIEW_SLOT).expect("guest SRV slot")
    }

    fn record(&self, mip_count: u32) -> (HostList, Readback) {
        assert!((1..=MAX_MIP_LEVELS).contains(&mip_count));
        let readback = Readback {
            buffer: self
                .host
                .read_back_buffer(Pool::Diagnostics, READBACK_BYTES)
                .expect("shader readback buffer"),
            mip_count,
        };
        let output = self
            .host
            .uav_buffer(Pool::Diagnostics, READBACK_BYTES)
            .expect("shader output buffer");
        let views = self.heap.host().unwrap();
        let commands = self.host.new_list().expect("mip readback list");
        commands.keep(&output);
        commands.keep(&readback.buffer);
        commands.keep(&views.heap);
        commands.keep(&self.root);
        commands.keep(&self.pipeline);
        // SAFETY: the list is open, both buffers have READBACK_BYTES bytes, and
        // the list keeps all objects it refers to live through execution.
        unsafe {
            let list = &commands.list;
            list.SetDescriptorHeaps(&[Some(views.heap.clone())]);
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pipeline);
            list.SetComputeRootDescriptorTable(0, views.gpu_handle(VIEW_SLOT));
            list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
            list.SetComputeRoot32BitConstant(2, mip_count, 0);
            list.ResourceBarrier(&[host::transition(
                &output,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            list.Dispatch(1, mip_count, 1);
            list.ResourceBarrier(&[host::transition(
                &output,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyBufferRegion(&readback.buffer, 0, &output, 0, READBACK_BYTES);
        }
        commands.close();
        (commands, readback)
    }

    pub(super) fn read(&self, mip_count: u32) -> Vec<[u8; 4]> {
        let (commands, readback) = self.record(mip_count);
        // Host submission drains texture copies before the recorded dispatch.
        self.host.execute(&[&commands]);
        readback.colors(self.host)
    }

    pub(super) fn delay(&self, mip_count: u32) -> Delayed<'_> {
        assert!(
            host::late(),
            "hardware test requires deferred host submissions"
        );
        let (commands, readback) = self.record(mip_count);
        let gate = QueueGate::new(self.host, GRAPHICS, Duration::from_secs(10));
        let before = queue_state(self.host, GRAPHICS).signalled;
        self.submit(commands);
        let sequence = queue_state(self.host, GRAPHICS).signalled;
        let delayed = Delayed {
            reader: self,
            gate: Some(gate),
            sequence,
            readback,
        };
        assert!(sequence > before, "old mip reader was not submitted");
        delayed.assert_pending();
        delayed
    }

    fn submit(&self, commands: HostList) {
        self.host.execute_late(
            vec![Detached::for_test(commands)],
            vec![0],
            GRAPHICS,
            [0; 2],
        );
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        crate::texevents::not_shown(self.slot());
    }
}

struct Readback {
    buffer: ID3D12Resource,
    mip_count: u32,
}

impl Readback {
    fn colors(&self, host: &Host) -> Vec<[u8; 4]> {
        let mut data = std::ptr::null_mut();
        let words = (self.mip_count * ARRAY_SLICES * 2) as usize;
        let bytes = words * size_of::<u32>();
        // SAFETY: execution's fence has finished and the read lies in the buffer.
        unsafe {
            host.device
                .GetDeviceRemovedReason()
                .expect("mip readback device");
            self.buffer
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: bytes,
                    }),
                    Some(&mut data),
                )
                .expect("map mip readback");
        }
        // SAFETY: the readback buffer is mapped and contains `words` u32s.
        let result = unsafe { std::slice::from_raw_parts(data.cast::<u32>(), words) }
            .chunks_exact(2)
            .enumerate()
            .map(|(index, observation)| {
                let sample = observation[0].to_le_bytes();
                match observation[1] {
                    0 => sample,
                    differing => {
                        let slices = ARRAY_SLICES as usize;
                        eprintln!(
                            "SRV mip {}, slice {}: first RGBA8 sample {sample:?}, differing texels {differing}",
                            index / slices,
                            index % slices,
                        );
                        // Fixture colors exclude this sentinel.
                        [255; 4]
                    }
                }
            })
            .collect();
        // SAFETY: the buffer was mapped read-only and the returned values are owned.
        unsafe {
            self.buffer
                .Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }))
        };
        result
    }
}

pub(super) struct Delayed<'a> {
    reader: &'a Reader,
    gate: Option<QueueGate>,
    sequence: u64,
    readback: Readback,
}

impl Delayed<'_> {
    fn assert_pending(&self) {
        let state = queue_state(self.reader.host, GRAPHICS);
        assert!(
            self.gate.as_ref().unwrap().is_closed(),
            "old reader's GPU gate timed out"
        );
        assert!(
            state.completed < self.sequence,
            "old reader already completed"
        );
    }

    /// Ask the real mip drain to send the new generation while the prior read remains pending.
    pub(super) fn drain(&self) {
        self.assert_pending();
        let commands = self.reader.host.new_list().expect("mip drain list");
        commands.close();
        self.reader.submit(commands);
        assert!(
            queue_state(self.reader.host, GRAPHICS).signalled > self.sequence,
            "mip drain was not submitted"
        );
        self.assert_pending();
    }

    fn release(&mut self) {
        if let Some(gate) = self.gate.take() {
            drop(gate);
            host::settle_for_fence();
        }
    }

    pub(super) fn finish(mut self) -> Vec<[u8; 4]> {
        self.assert_pending();
        self.release();
        self.readback.colors(self.reader.host)
    }
}

impl Drop for Delayed<'_> {
    fn drop(&mut self) {
        self.release();
    }
}
