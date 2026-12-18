//! OpenQuantum Vulkan SPIR-V formation check for affine KV-cache kernels
//! (`attention_append_k8v4`, `attention_decode_k8v4`, `attention_prefill_k8v4`).
//!
//! Runs offline on any host via `glslang` + Seismic's uniformity/contract verifier
//! across every Vulkan base target (NVIDIA Wave32, AMD Wave64, MATRIX=0/1,
//! MAXIMAL_RECONVERGENCE=0/1) so Vulkan shaders are verified before packaging.

use magnitude_kernels::constants::{AFFINE_GROUP, AFFINE_KEY_BITS, AFFINE_VALUE_BITS};
use seismic::coverage::{form_requests_on_bases, InProcess, Progress, Toolchain};
use seismic::{BackendName, Element, Entry, KernelRequest};

fn request<E: Entry>(elements: &[(&str, Element)], form: &[(&str, u64)]) -> KernelRequest {
    let implementation =
        seismic::generated::native_implementation_for_backend::<E>(BackendName::Vulkan)
            .unwrap()
            .unwrap_or_else(|| panic!("{} has a Vulkan implementation", E::NAME));
    let statics = implementation
        .statics
        .iter()
        .map(|name| {
            let (_, value) = form
                .iter()
                .find(|(candidate, _)| candidate == name)
                .unwrap_or_else(|| {
                    panic!("{} declares `{name}` static, which the form does not bind", E::NAME)
                });
            (name.clone(), *value)
        })
        .collect();
    KernelRequest {
        backend: BackendName::Vulkan,
        entry: E::NAME,
        elements: elements.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
        statics,
    }
}

fn affine_planes(width: u64) -> [(&'static str, u64); 4] {
    let coefficients = 2 * width / AFFINE_GROUP;
    [
        ("KC", width * AFFINE_KEY_BITS / 32),
        ("KP", coefficients),
        ("VC", width * AFFINE_VALUE_BITS / 32),
        ("VP", coefficients),
    ]
}

#[test]
fn openquantum_vulkan_affine_kv_forms_on_all_bases() {
    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let elements = [("A", Element::bf16())];
    let mut requests = Vec::new();

    // Qwen4-35B-A3B geometry (W = 256 -> Hadamard / Clifford FWHT-256 active)
    // plus W = 128 geometry (verifies non-256 specialization folds cleanly).
    for (p, s, i_gate) in [(32u64, 192u64, 256u64), (32u64, 64u64, 0u64)] {
        let width = 2 * p + s;
        let planes = affine_planes(width);

        let append_form = [
            &[
                ("KV", 2),
                ("P", p),
                ("S", s),
                ("F", 1),
                ("N", 1),
                ("NV", 0),
                ("RA", 0),
                ("RT", 0),
                ("VK", 0),
            ][..],
            &planes[..],
        ]
        .concat();
        requests.push(request::<magnitude_kernels::attention_append_k8v4::Entry>(
            &elements,
            &append_form,
        ));

        let decode_form = [
            &[
                ("KV", 2),
                ("G", 8),
                ("P", p),
                ("S", s),
                ("I", i_gate),
                ("U", 0),
                ("F", 1),
                ("NQ", 1),
                ("N", 1),
                ("NV", 0),
                ("SK", 0),
                ("RA", 0),
                ("RT", 0),
                ("RO", 0),
                ("VK", 0),
            ][..],
            &planes[..],
        ]
        .concat();
        requests.push(request::<magnitude_kernels::attention_decode_k8v4::Entry>(
            &elements,
            &decode_form,
        ));

        let prefill_form = [
            &[
                ("KV", 2),
                ("G", 8),
                ("P", p),
                ("S", s),
                ("I", i_gate),
                ("U", 0),
                ("F", 1),
                ("NQ", 1),
                ("N", 1),
                ("NV", 0),
                ("B", 0),
                ("SK", 0),
                ("RA", 0),
                ("RT", 0),
                ("RO", 0),
                ("VK", 0),
            ][..],
            &planes[..],
        ]
        .concat();
        requests.push(request::<magnitude_kernels::attention_prefill_k8v4::Entry>(
            &elements,
            &prefill_form,
        ));
    }

    let results = form_requests_on_bases(
        &module,
        &toolchain,
        &InProcess,
        &requests,
        &Progress::default(),
    );
    let failed: Vec<String> = requests
        .iter()
        .zip(results)
        .filter_map(|(req, res)| match res {
            Ok(()) => {
                eprintln!("[OpenQuantum Vulkan OK] {req}");
                None
            }
            Err(err) => {
                eprintln!("[OpenQuantum Vulkan FAIL] {req}: {err:?}");
                Some(format!("{req}: {err:?}"))
            }
        })
        .collect();
    assert!(
        failed.is_empty(),
        "OpenQuantum Vulkan KV formation failed for {} / {} requests (KEY_BITS={}, GROUP={}):\n{:#?}",
        failed.len(),
        requests.len(),
        AFFINE_KEY_BITS,
        AFFINE_GROUP,
        failed
    );
    eprintln!(
        "[OpenQuantum] Formed all {} Vulkan affine KV requests (KEY_BITS={}, VALUE_BITS={}, GROUP={}) across Wave32/Wave64/MATRIX bases.",
        requests.len(),
        AFFINE_KEY_BITS,
        AFFINE_VALUE_BITS,
        AFFINE_GROUP
    );
}
