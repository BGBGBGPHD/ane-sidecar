//! Stateful CoreML execution (`MLState`, macOS 15+) and N-D tensor construction helpers.

use std::cell::RefCell;
use std::ffi::c_void;
use std::ptr::NonNull;

use anyhow::{bail, ensure, Context, Result};
use block2::StackBlock;
use half::f16;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::AnyThread;
use objc2_core_ml::{
    MLDictionaryFeatureProvider, MLFeatureProvider, MLFeatureValue, MLMultiArray,
    MLMultiArrayDataType, MLState,
};
use objc2_foundation::{NSArray, NSDictionary, NSInteger, NSNumber, NSString};

use crate::chip::detect_chip_profile;
use crate::{tensor, CoreMLModel};

/// Owned handle to CoreML model state buffers (`MLState`, macOS 15+).
///
/// Each stateful prediction using the same `CoreMLState` must be serialized; this API enforces
/// exclusivity via `&mut CoreMLState` on [`CoreMLModel::predict_with_state`].
/// The underlying Objective-C object is released inside an `autoreleasepool` on drop.
pub struct CoreMLState {
    inner: Option<Retained<MLState>>,
    pool_id: u64,
    slot_idx: usize,
}

// SAFETY: Access to the underlying `MLState` is serialized by `&mut CoreMLState` during
// stateful predictions, and `MLState` itself is safe to transfer across threads.
unsafe impl Send for CoreMLState {}

impl CoreMLState {
    pub(crate) fn inner(&self) -> &MLState {
        self.inner
            .as_ref()
            .expect("CoreMLState accessed after being dropped")
    }

    /// Pool ID of the `CoreMLModel` that created this state.
    pub fn pool_id(&self) -> u64 {
        self.pool_id
    }

    /// Pool slot index of the `MLModel` handle that created this state.
    pub fn slot_idx(&self) -> usize {
        self.slot_idx
    }
}

impl Drop for CoreMLState {
    fn drop(&mut self) {
        if let Some(state) = self.inner.take() {
            autoreleasepool(|_| {
                drop(state);
            });
        }
    }
}

/// Borrowed N-D tensor view used to construct CoreML `MLMultiArray` inputs.
#[derive(Debug, Clone, Copy)]
pub enum FeatureTensor<'a> {
    Int32 { shape: &'a [usize], data: &'a [i32] },
    Float16FromF32 { shape: &'a [usize], data: &'a [f32] },
    Float32 { shape: &'a [usize], data: &'a [f32] },
}

impl<'a> FeatureTensor<'a> {
    /// Return the declared shape slice.
    pub fn shape(&self) -> &'a [usize] {
        match *self {
            FeatureTensor::Int32 { shape, .. }
            | FeatureTensor::Float16FromF32 { shape, .. }
            | FeatureTensor::Float32 { shape, .. } => shape,
        }
    }
}

/// Construct an N-D `MLMultiArray` from a [`FeatureTensor`], respecting the array's reported strides.
pub fn make_nd_array(tensor: FeatureTensor<'_>) -> Result<Retained<MLMultiArray>> {
    let shape = tensor.shape();
    ensure!(
        !shape.is_empty(),
        "tensor shape must have at least 1 dimension"
    );
    let expected_len =
        shape.iter().try_fold(
            1usize,
            |acc, &d| {
                if d == 0 {
                    None
                } else {
                    acc.checked_mul(d)
                }
            },
        );
    let expected_len = expected_len.with_context(|| {
        format!("tensor shape {shape:?} contains a zero dimension or overflows usize")
    })?;

    let (dtype, elem_count) = match tensor {
        FeatureTensor::Int32 { data, .. } => (MLMultiArrayDataType::Int32, data.len()),
        FeatureTensor::Float16FromF32 { data, .. } => (MLMultiArrayDataType::Float16, data.len()),
        FeatureTensor::Float32 { data, .. } => (MLMultiArrayDataType::Float32, data.len()),
    };

    ensure!(
        elem_count == expected_len,
        "tensor data length {elem_count} does not match shape {shape:?} product ({expected_len})"
    );

    autoreleasepool(|_| {
        let mut shape_nums = Vec::with_capacity(shape.len());
        for &dim in shape {
            let dim_i = isize::try_from(dim)
                .with_context(|| format!("shape dimension {dim} overflows NSInteger"))?;
            shape_nums.push(NSNumber::numberWithInteger(dim_i));
        }
        let ns_shape = NSArray::from_retained_slice(&shape_nums);

        let array = unsafe {
            MLMultiArray::initWithShape_dataType_error(MLMultiArray::alloc(), &ns_shape, dtype)
        }
        .map_err(|err| {
            anyhow::anyhow!(
                "failed to allocate MLMultiArray shape {shape:?} dtype raw=0x{:x}: {}",
                dtype.0,
                err.localizedDescription()
            )
        })?;

        let write_result: RefCell<Option<Result<()>>> = RefCell::new(None);
        let block = StackBlock::new(
            |bytes: NonNull<c_void>,
             byte_len: NSInteger,
             strides_ptr: NonNull<NSArray<NSNumber>>| {
                let res = (|| -> Result<()> {
                    let byte_len_usize =
                        usize::try_from(byte_len).context("negative MLMultiArray buffer size")?;
                    let strides_ns = unsafe { strides_ptr.as_ref() };
                    ensure!(
                        strides_ns.count() == shape.len(),
                        "expected {}D strides for shape {shape:?}, got {}",
                        shape.len(),
                        strides_ns.count()
                    );

                    let mut strides = Vec::with_capacity(shape.len());
                    for i in 0..shape.len() {
                        let s = strides_ns.objectAtIndex(i).integerValue();
                        ensure!(
                            s >= 0,
                            "negative stride {s} at axis {i} for shape {shape:?} is not supported"
                        );
                        strides.push(s as usize);
                    }

                    let max_offset = shape
                        .iter()
                        .zip(strides.iter())
                        .try_fold(0usize, |acc, (&d, &s)| {
                            (d - 1).checked_mul(s).and_then(|t| acc.checked_add(t))
                        })
                        .context("MLMultiArray stride offset overflow")?;

                    let dst_ptr = bytes.as_ptr();
                    match tensor {
                        FeatureTensor::Int32 { data, .. } => {
                            let cap_elems = byte_len_usize / std::mem::size_of::<i32>();
                            ensure!(
                                max_offset < cap_elems,
                                "MLMultiArray Int32 buffer capacity {cap_elems} too small for max offset {max_offset}"
                            );
                            write_nd(dst_ptr.cast::<i32>(), shape, &strides, data, |v| v)?;
                        }
                        FeatureTensor::Float16FromF32 { data, .. } => {
                            let cap_elems = byte_len_usize / std::mem::size_of::<u16>();
                            ensure!(
                                max_offset < cap_elems,
                                "MLMultiArray Float16 buffer capacity {cap_elems} too small for max offset {max_offset}"
                            );
                            write_nd(dst_ptr.cast::<u16>(), shape, &strides, data, |v| {
                                f16::from_f32(v).to_bits()
                            })?;
                        }
                        FeatureTensor::Float32 { data, .. } => {
                            let cap_elems = byte_len_usize / std::mem::size_of::<f32>();
                            ensure!(
                                max_offset < cap_elems,
                                "MLMultiArray Float32 buffer capacity {cap_elems} too small for max offset {max_offset}"
                            );
                            write_nd(dst_ptr.cast::<f32>(), shape, &strides, data, |v| v)?;
                        }
                    }

                    Ok(())
                })();
                *write_result.borrow_mut() = Some(res);
            },
        );

        unsafe {
            array.getMutableBytesWithHandler(&block);
        }

        match write_result.into_inner() {
            Some(Ok(())) => Ok(array),
            Some(Err(e)) => Err(e),
            None => bail!("MLMultiArray::getMutableBytesWithHandler did not invoke handler"),
        }
    })
}

fn is_contiguous_row_major(shape: &[usize], strides: &[usize]) -> bool {
    let mut expected: usize = 1;
    for (&dim, &stride) in shape.iter().rev().zip(strides.iter().rev()) {
        if dim > 1 && stride != expected {
            return false;
        }
        match expected.checked_mul(dim) {
            Some(next) => expected = next,
            None => return false,
        }
    }
    true
}

fn write_nd<Src: Copy + 'static, Dst: Copy + 'static>(
    dst: *mut Dst,
    shape: &[usize],
    strides: &[usize],
    src: &[Src],
    convert: impl Fn(Src) -> Dst,
) -> Result<()> {
    if is_contiguous_row_major(shape, strides) {
        if std::any::TypeId::of::<Src>() == std::any::TypeId::of::<Dst>()
            && std::mem::size_of::<Src>() == std::mem::size_of::<Dst>()
        {
            // Fast raw copy when source and destination types match identically.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr().cast::<Dst>(), dst, src.len());
            }
        } else {
            for (i, &val) in src.iter().enumerate() {
                unsafe {
                    dst.add(i).write_unaligned(convert(val));
                }
            }
        }
        return Ok(());
    }

    let rank = shape.len();
    let mut coords = vec![0usize; rank];

    for &val in src {
        let mut offset = 0usize;
        for d in 0..rank {
            let term = coords[d]
                .checked_mul(strides[d])
                .context("stride multiply overflow")?;
            offset = offset.checked_add(term).context("stride add overflow")?;
        }
        unsafe {
            dst.add(offset).write_unaligned(convert(val));
        }

        for d in (0..rank).rev() {
            coords[d] += 1;
            if coords[d] < shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }

    Ok(())
}

pub(crate) fn build_feature_provider_from_arrays(
    inputs: &[(&str, &MLMultiArray)],
) -> Result<Retained<MLDictionaryFeatureProvider>> {
    ensure!(!inputs.is_empty(), "at least one input feature is required");

    let keys: Vec<Retained<NSString>> = inputs
        .iter()
        .map(|(name, _)| NSString::from_str(name))
        .collect();
    let key_refs: Vec<&NSString> = keys.iter().map(|k| &**k).collect();
    let values: Vec<Retained<AnyObject>> = inputs
        .iter()
        .map(|(_, arr)| {
            let val = unsafe { MLFeatureValue::featureValueWithMultiArray(arr) };
            Retained::<AnyObject>::from(val)
        })
        .collect();

    let dict: Retained<NSDictionary<NSString, AnyObject>> =
        NSDictionary::from_retained_objects(&key_refs, &values);

    unsafe {
        MLDictionaryFeatureProvider::initWithDictionary_error(
            MLDictionaryFeatureProvider::alloc(),
            &dict,
        )
    }
    .map_err(|err| {
        anyhow::anyhow!(
            "failed to build MLDictionaryFeatureProvider: {}",
            err.localizedDescription()
        )
    })
}

fn build_feature_provider(
    inputs: &[(&str, FeatureTensor<'_>)],
) -> Result<Retained<MLDictionaryFeatureProvider>> {
    ensure!(!inputs.is_empty(), "at least one input feature is required");

    let mut owned_arrays: Vec<(&str, Retained<MLMultiArray>)> = Vec::with_capacity(inputs.len());
    for &(name, ref ft) in inputs {
        let arr = make_nd_array(*ft)
            .with_context(|| format!("failed to construct input tensor '{name}'"))?;
        owned_arrays.push((name, arr));
    }

    let array_refs: Vec<(&str, &MLMultiArray)> = owned_arrays
        .iter()
        .map(|(name, arr)| (*name, &**arr))
        .collect();
    build_feature_provider_from_arrays(&array_refs)
}

pub(crate) fn extract_output_array(
    output_provider: &ProtocolObject<dyn MLFeatureProvider>,
    output_name: &str,
) -> Result<Retained<MLMultiArray>> {
    let out_key = NSString::from_str(output_name);
    let Some(out_value) = (unsafe { output_provider.featureValueForName(&out_key) }) else {
        let available = unsafe { output_provider.featureNames() }
            .to_vec()
            .into_iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>();
        bail!(
            "output feature '{output_name}' not found (available outputs: {})",
            available.join(", ")
        );
    };

    unsafe { out_value.multiArrayValue() }
        .with_context(|| format!("output feature '{output_name}' is not an MLMultiArray"))
}

impl CoreMLModel {
    /// Allocate a fresh [`CoreMLState`] bound to this model's declared state buffers (macOS 15+).
    pub fn new_state(&self) -> Result<CoreMLState> {
        let chip = detect_chip_profile();
        if chip.macos_major > 0 && chip.macos_major < 15 {
            bail!(
                "CoreML MLState requires macOS 15+, detected macOS {}",
                chip.macos_version
            );
        }

        let (slot_idx, guard) = self.acquire_slot_with_index()?;
        autoreleasepool(|_| {
            let state = unsafe { guard.0.newState() };
            Ok(CoreMLState {
                inner: Some(state),
                pool_id: self.pool_id,
                slot_idx,
            })
        })
    }

    /// Run stateful inference with arbitrary named N-D input tensors and an exclusive mutable
    /// [`CoreMLState`], returning the named output tensor as a contiguous `Vec<f32>`.
    pub fn predict_with_state(
        &self,
        inputs: &[(&str, FeatureTensor<'_>)],
        state: &mut CoreMLState,
        output_name: &str,
    ) -> Result<Vec<f32>> {
        ensure!(
            state.pool_id == self.pool_id,
            "CoreMLState belongs to model pool {} but was passed to pool {}",
            state.pool_id,
            self.pool_id
        );
        autoreleasepool(|_| {
            let provider = build_feature_provider(inputs)?;
            let input_proto: &ProtocolObject<dyn MLFeatureProvider> =
                ProtocolObject::from_ref(&*provider);

            let guard = self.acquire_slot_index(state.slot_idx)?;
            let output_provider = unsafe {
                guard
                    .0
                    .predictionFromFeatures_usingState_error(input_proto, state.inner())
            }
            .map_err(|err| {
                anyhow::anyhow!(
                    "CoreML stateful prediction failed (target={}): {}",
                    self.target,
                    err.localizedDescription()
                )
            })?;

            let out_array = extract_output_array(&output_provider, output_name)?;
            tensor::extract_f32_vec(&out_array)
        })
    }

    /// Run stateless inference with arbitrary named N-D input tensors, returning the named
    /// output tensor as a contiguous `Vec<f32>`.
    pub fn predict_features(
        &self,
        inputs: &[(&str, FeatureTensor<'_>)],
        output_name: &str,
    ) -> Result<Vec<f32>> {
        autoreleasepool(|_| {
            let provider = build_feature_provider(inputs)?;
            let input_proto: &ProtocolObject<dyn MLFeatureProvider> =
                ProtocolObject::from_ref(&*provider);

            let guard = self.acquire_slot()?;
            let output_provider = unsafe { guard.0.predictionFromFeatures_error(input_proto) }
                .map_err(|err| {
                    anyhow::anyhow!(
                        "CoreML prediction failed (target={}): {}",
                        self.target,
                        err.localizedDescription()
                    )
                })?;

            let out_array = extract_output_array(&output_provider, output_name)?;
            tensor::extract_f32_vec(&out_array)
        })
    }

    /// Run stateful inference from pre-built `MLMultiArray` inputs and an exclusive mutable
    /// [`CoreMLState`], returning the raw retained output `MLMultiArray` for zero-copy
    /// multi-stage stateful pipeline chaining.
    pub fn predict_arrays_with_state_raw(
        &self,
        inputs: &[(&str, &MLMultiArray)],
        state: &mut CoreMLState,
        output_name: &str,
    ) -> Result<Retained<MLMultiArray>> {
        ensure!(
            state.pool_id == self.pool_id,
            "CoreMLState belongs to model pool {} but was passed to pool {}",
            state.pool_id,
            self.pool_id
        );
        autoreleasepool(|_| {
            let provider = build_feature_provider_from_arrays(inputs)?;
            let input_proto: &ProtocolObject<dyn MLFeatureProvider> =
                ProtocolObject::from_ref(&*provider);

            let guard = self.acquire_slot_index(state.slot_idx)?;
            let output_provider = unsafe {
                guard
                    .0
                    .predictionFromFeatures_usingState_error(input_proto, state.inner())
            }
            .map_err(|err| {
                anyhow::anyhow!(
                    "CoreML stateful pipeline stage prediction failed (target={}): {}",
                    self.target,
                    err.localizedDescription()
                )
            })?;

            extract_output_array(&output_provider, output_name)
        })
    }

    /// Run stateless inference from pre-built `MLMultiArray` inputs and return the raw retained
    /// output `MLMultiArray` for zero-copy pipeline chaining.
    pub(crate) fn predict_arrays_raw(
        &self,
        inputs: &[(&str, &MLMultiArray)],
        output_name: &str,
    ) -> Result<Retained<MLMultiArray>> {
        autoreleasepool(|_| {
            let provider = build_feature_provider_from_arrays(inputs)?;
            let input_proto: &ProtocolObject<dyn MLFeatureProvider> =
                ProtocolObject::from_ref(&*provider);

            let guard = self.acquire_slot()?;
            let output_provider = unsafe { guard.0.predictionFromFeatures_error(input_proto) }
                .map_err(|err| {
                    anyhow::anyhow!(
                        "CoreML pipeline stage prediction failed (target={}): {}",
                        self.target,
                        err.localizedDescription()
                    )
                })?;

            extract_output_array(&output_provider, output_name)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_i32_strided(arr: &MLMultiArray, shape: &[usize]) -> Vec<i32> {
        let strides = tensor::read_strides(arr).unwrap();
        let count: usize = shape.iter().product();
        autoreleasepool(|_| {
            let out = RefCell::new(Vec::with_capacity(count));
            let block = StackBlock::new(|bytes: NonNull<c_void>, _len: NSInteger| {
                let ptr = bytes.as_ptr().cast::<i32>();
                let mut coords = vec![0usize; shape.len()];
                let mut vals = Vec::with_capacity(count);
                for _ in 0..count {
                    let offset: usize = coords
                        .iter()
                        .zip(strides.iter())
                        .map(|(&c, &s)| c * (s as usize))
                        .sum();
                    vals.push(unsafe { ptr.add(offset).read_unaligned() });
                    for d in (0..shape.len()).rev() {
                        coords[d] += 1;
                        if coords[d] < shape[d] {
                            break;
                        }
                        coords[d] = 0;
                    }
                }
                *out.borrow_mut() = vals;
            });
            unsafe {
                arr.getBytesWithHandler(&block);
            }
            out.into_inner()
        })
    }

    #[test]
    fn make_nd_array_1d_2d_3d_4d_int32_f16_f32() {
        // 1D Int32 (e.g. write_start: [1])
        let arr_1d = make_nd_array(FeatureTensor::Int32 {
            shape: &[1],
            data: &[512],
        })
        .unwrap();
        assert_eq!(tensor::read_shape(&arr_1d).unwrap(), vec![1]);
        assert_eq!(unsafe { arr_1d.dataType() }, MLMultiArrayDataType::Int32);
        assert_eq!(read_i32_strided(&arr_1d, &[1]), vec![512]);

        // 2D Int32 (e.g. input_ids / pos_ids: [1, 4])
        let data_2d = vec![101i32, 2003, 102, 0];
        let arr_2d = make_nd_array(FeatureTensor::Int32 {
            shape: &[1, 4],
            data: &data_2d,
        })
        .unwrap();
        assert_eq!(tensor::read_shape(&arr_2d).unwrap(), vec![1, 4]);
        assert_eq!(read_i32_strided(&arr_2d, &[1, 4]), data_2d);

        // 3D Float32 (e.g. hidden_states: [2, 2, 3])
        let data_3d: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 2.0).collect();
        let arr_3d = make_nd_array(FeatureTensor::Float32 {
            shape: &[2, 2, 3],
            data: &data_3d,
        })
        .unwrap();
        assert_eq!(tensor::read_shape(&arr_3d).unwrap(), vec![2, 2, 3]);
        assert_eq!(unsafe { arr_3d.dataType() }, MLMultiArrayDataType::Float32);
        assert_eq!(tensor::extract_f32_vec(&arr_3d).unwrap(), data_3d);

        // 4D Float16FromF32 (e.g. causal_mask: [1, 1, 3, 4])
        let data_4d = vec![
            0.0f32, -1e4, -1e4, -1e4, //
            0.0, 0.0, -1e4, -1e4, //
            0.0, 0.0, 0.0, -1e4, //
        ];
        let arr_4d = make_nd_array(FeatureTensor::Float16FromF32 {
            shape: &[1, 1, 3, 4],
            data: &data_4d,
        })
        .unwrap();
        assert_eq!(tensor::read_shape(&arr_4d).unwrap(), vec![1, 1, 3, 4]);
        assert_eq!(unsafe { arr_4d.dataType() }, MLMultiArrayDataType::Float16);
        assert_eq!(tensor::extract_f32_vec(&arr_4d).unwrap(), data_4d);
    }

    #[test]
    fn make_nd_array_validates_shape_and_length() {
        assert!(make_nd_array(FeatureTensor::Int32 {
            shape: &[],
            data: &[],
        })
        .is_err());

        assert!(make_nd_array(FeatureTensor::Float32 {
            shape: &[1, 0, 4],
            data: &[],
        })
        .is_err());

        assert!(make_nd_array(FeatureTensor::Float16FromF32 {
            shape: &[1, 1, 2, 2],
            data: &[0.0, 0.0, 0.0],
        })
        .is_err());
    }

    #[test]
    fn write_nd_respects_non_contiguous_strides() {
        // Shape [2, 3] with padded row stride [5, 1] => 10 backing elements.
        let src = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut backing = [-999.0f32; 10];
        write_nd(backing.as_mut_ptr(), &[2, 3], &[5, 1], &src, |v| v).unwrap();
        assert_eq!(
            backing,
            [1.0, 2.0, 3.0, -999.0, -999.0, 4.0, 5.0, 6.0, -999.0, -999.0]
        );

        // 4D Float16 conversion with non-contiguous stride on axis 2: shape [1, 1, 2, 2], strides [8, 8, 4, 1].
        let mask_src = [0.0f32, -1e4, 0.0, 0.0];
        let mut mask_backing = [0xFFFFu16; 8];
        write_nd(
            mask_backing.as_mut_ptr(),
            &[1, 1, 2, 2],
            &[8, 8, 4, 1],
            &mask_src,
            |v| f16::from_f32(v).to_bits(),
        )
        .unwrap();
        let zero_bits = f16::from_f32(0.0).to_bits();
        let neg_bits = f16::from_f32(-1e4).to_bits();
        assert_eq!(mask_backing[0], zero_bits);
        assert_eq!(mask_backing[1], neg_bits);
        assert_eq!(mask_backing[2], 0xFFFF);
        assert_eq!(mask_backing[3], 0xFFFF);
        assert_eq!(mask_backing[4], zero_bits);
        assert_eq!(mask_backing[5], zero_bits);
        assert_eq!(mask_backing[6], 0xFFFF);
        assert_eq!(mask_backing[7], 0xFFFF);
    }
}
