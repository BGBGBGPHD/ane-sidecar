//! Helpers for constructing input `MLMultiArray` tensors and extracting output buffers.

use std::cell::RefCell;
use std::ffi::c_void;
use std::ptr::NonNull;

use anyhow::{bail, ensure, Context, Result};
use block2::StackBlock;
use half::f16;
use objc2::rc::{autoreleasepool, Retained};
use objc2::AnyThread;
use objc2_core_ml::{MLMultiArray, MLMultiArrayDataType};
use objc2_foundation::{NSArray, NSInteger, NSNumber};

/// Create an `MLMultiArray` of shape `[1, seq_len]` with `MLMultiArrayDataType::Int32`
/// populated from `data`, respecting the array's reported strides.
pub fn make_i32_input_array(data: &[i32], seq_len: usize) -> Result<Retained<MLMultiArray>> {
    make_i32_2d_array(data, 1, seq_len)
}

/// Overwrite an existing Int32 `MLMultiArray` of shape `[batch_size, seq_len]` in place
/// from row-major `data`, respecting the array's reported strides.
pub fn write_i32_2d_array(
    array: &MLMultiArray,
    data: &[i32],
    batch_size: usize,
    seq_len: usize,
) -> Result<()> {
    ensure!(batch_size > 0, "batch_size must be greater than 0");
    ensure!(seq_len > 0, "seq_len must be greater than 0");
    let expected = batch_size
        .checked_mul(seq_len)
        .context("batch_size * seq_len overflow")?;
    ensure!(
        data.len() == expected,
        "input slice length {} does not match batch_size * seq_len ({})",
        data.len(),
        expected
    );

    let write_result: RefCell<Option<Result<()>>> = RefCell::new(None);
    let block = StackBlock::new(
        |bytes: NonNull<c_void>, byte_len: NSInteger, strides_ptr: NonNull<NSArray<NSNumber>>| {
            let res = (|| -> Result<()> {
                let byte_len_usize =
                    usize::try_from(byte_len).context("negative MLMultiArray buffer size")?;
                ensure!(
                    byte_len_usize >= std::mem::size_of::<i32>(),
                    "unexpected MLMultiArray Int32 buffer byte length: {byte_len_usize}"
                );
                let cap_elems = byte_len_usize / std::mem::size_of::<i32>();

                let strides = unsafe { strides_ptr.as_ref() };
                ensure!(
                    strides.count() == 2,
                    "expected 2D strides for [{batch_size}, {seq_len}] MLMultiArray, got {}",
                    strides.count()
                );
                let stride_b = strides.objectAtIndex(0).integerValue();
                let stride_s = strides.objectAtIndex(1).integerValue();
                ensure!(
                    stride_b >= 0 && stride_s >= 0,
                    "negative strides [{stride_b}, {stride_s}] are not supported"
                );
                let stride_b = stride_b as usize;
                let stride_s = stride_s as usize;

                let max_offset = (batch_size - 1)
                    .checked_mul(stride_b)
                    .and_then(|b| {
                        (seq_len - 1)
                            .checked_mul(stride_s)
                            .and_then(|s| b.checked_add(s))
                    })
                    .context("stride offset overflow")?;
                ensure!(
                    max_offset < cap_elems,
                    "MLMultiArray Int32 buffer capacity {cap_elems} too small for max offset {max_offset}"
                );

                let dst = bytes.as_ptr().cast::<i32>();
                if stride_s == 1 && (batch_size == 1 || stride_b == seq_len) {
                    // Fast contiguous copy.
                    unsafe {
                        std::ptr::copy_nonoverlapping(data.as_ptr(), dst, expected);
                    }
                } else {
                    for b in 0..batch_size {
                        let row_src = &data[b * seq_len..(b + 1) * seq_len];
                        let row_dst_base = b * stride_b;
                        if stride_s == 1 {
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    row_src.as_ptr(),
                                    dst.add(row_dst_base),
                                    seq_len,
                                );
                            }
                        } else {
                            for (s, &val) in row_src.iter().enumerate() {
                                unsafe {
                                    dst.add(row_dst_base + s * stride_s).write(val);
                                }
                            }
                        }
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
        Some(Ok(())) => Ok(()),
        Some(Err(e)) => Err(e),
        None => bail!("MLMultiArray::getMutableBytesWithHandler did not invoke handler"),
    }
}

/// Create an `MLMultiArray` of shape `[batch_size, seq_len]` with `MLMultiArrayDataType::Int32`
/// populated from row-major `data`, respecting the array's reported strides.
pub fn make_i32_2d_array(
    data: &[i32],
    batch_size: usize,
    seq_len: usize,
) -> Result<Retained<MLMultiArray>> {
    ensure!(batch_size > 0, "batch_size must be greater than 0");
    ensure!(seq_len > 0, "seq_len must be greater than 0");
    let expected = batch_size
        .checked_mul(seq_len)
        .context("batch_size * seq_len overflow")?;
    ensure!(
        data.len() == expected,
        "input slice length {} does not match batch_size * seq_len ({})",
        data.len(),
        expected
    );

    autoreleasepool(|_| {
        let shape_nums = [
            NSNumber::numberWithInteger(
                isize::try_from(batch_size).context("batch_size overflows NSInteger")?,
            ),
            NSNumber::numberWithInteger(
                isize::try_from(seq_len).context("seq_len overflows NSInteger")?,
            ),
        ];
        let shape = NSArray::from_retained_slice(&shape_nums);

        let array = unsafe {
            MLMultiArray::initWithShape_dataType_error(
                MLMultiArray::alloc(),
                &shape,
                MLMultiArrayDataType::Int32,
            )
        }
        .map_err(|err| {
            anyhow::anyhow!(
                "failed to allocate MLMultiArray [{batch_size}, {seq_len}]: {}",
                err.localizedDescription()
            )
        })?;

        write_i32_2d_array(&array, data, batch_size, seq_len)?;
        Ok(array)
    })
}

/// Overwrite an existing additive 4D attention mask bias `MLMultiArray` of shape
/// `[batch_size, 1, 1, seq_len]` in place.
///
/// Writes `0.0` where `attention_mask != 0` and `-1e4` where `attention_mask == 0`,
/// using `Float16` if `use_f16` is `true` and `Float32` otherwise. Respects reported strides.
pub fn write_mask_bias_4d_array(
    array: &MLMultiArray,
    attention_mask: &[i32],
    batch_size: usize,
    seq_len: usize,
    use_f16: bool,
) -> Result<()> {
    ensure!(batch_size > 0, "batch_size must be greater than 0");
    ensure!(seq_len > 0, "seq_len must be greater than 0");
    let expected = batch_size
        .checked_mul(seq_len)
        .context("batch_size * seq_len overflow")?;
    ensure!(
        attention_mask.len() == expected,
        "attention_mask length {} does not match batch_size * seq_len ({})",
        attention_mask.len(),
        expected
    );

    let write_result: RefCell<Option<Result<()>>> = RefCell::new(None);
    let block = StackBlock::new(
        |bytes: NonNull<c_void>, byte_len: NSInteger, strides_ptr: NonNull<NSArray<NSNumber>>| {
            let res = (|| -> Result<()> {
                let byte_len_usize =
                    usize::try_from(byte_len).context("negative MLMultiArray buffer size")?;
                let elem_size = if use_f16 {
                    std::mem::size_of::<u16>()
                } else {
                    std::mem::size_of::<f32>()
                };
                let cap_elems = byte_len_usize / elem_size;

                let strides = unsafe { strides_ptr.as_ref() };
                ensure!(
                    strides.count() == 4,
                    "expected 4D strides for [{batch_size}, 1, 1, {seq_len}] MLMultiArray, got {}",
                    strides.count()
                );
                let stride_b = strides.objectAtIndex(0).integerValue();
                let stride_s = strides.objectAtIndex(3).integerValue();
                ensure!(
                    stride_b >= 0 && stride_s >= 0,
                    "negative strides [{stride_b}, _, _, {stride_s}] are not supported"
                );
                let stride_b = stride_b as usize;
                let stride_s = stride_s as usize;

                let max_offset = (batch_size - 1)
                    .checked_mul(stride_b)
                    .and_then(|b| {
                        (seq_len - 1)
                            .checked_mul(stride_s)
                            .and_then(|s| b.checked_add(s))
                    })
                    .context("stride offset overflow")?;
                ensure!(
                    max_offset < cap_elems,
                    "MLMultiArray mask_bias buffer capacity {cap_elems} too small for max offset {max_offset}"
                );

                let contiguous = stride_s == 1 && (batch_size == 1 || stride_b == seq_len);
                if use_f16 {
                    let keep = f16::from_f32(0.0).to_bits();
                    let mask_val = f16::from_f32(-1e4).to_bits();
                    let dst = bytes.as_ptr().cast::<u16>();
                    if contiguous {
                        for (i, &m) in attention_mask.iter().enumerate() {
                            unsafe {
                                dst.add(i).write(if m != 0 { keep } else { mask_val });
                            }
                        }
                    } else {
                        for b in 0..batch_size {
                            let row = &attention_mask[b * seq_len..(b + 1) * seq_len];
                            let base = b * stride_b;
                            for (s, &m) in row.iter().enumerate() {
                                unsafe {
                                    dst.add(base + s * stride_s).write(if m != 0 {
                                        keep
                                    } else {
                                        mask_val
                                    });
                                }
                            }
                        }
                    }
                } else {
                    let dst = bytes.as_ptr().cast::<f32>();
                    if contiguous {
                        for (i, &m) in attention_mask.iter().enumerate() {
                            unsafe {
                                dst.add(i).write(if m != 0 { 0.0 } else { -1e4 });
                            }
                        }
                    } else {
                        for b in 0..batch_size {
                            let row = &attention_mask[b * seq_len..(b + 1) * seq_len];
                            let base = b * stride_b;
                            for (s, &m) in row.iter().enumerate() {
                                unsafe {
                                    dst.add(base + s * stride_s).write(if m != 0 {
                                        0.0
                                    } else {
                                        -1e4
                                    });
                                }
                            }
                        }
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
        Some(Ok(())) => Ok(()),
        Some(Err(e)) => Err(e),
        None => bail!("MLMultiArray::getMutableBytesWithHandler did not invoke handler"),
    }
}

/// Create an additive 4D attention mask bias `MLMultiArray` of shape `[batch_size, 1, 1, seq_len]`.
///
/// Writes `0.0` where `attention_mask != 0` and `-1e4` where `attention_mask == 0`,
/// using `Float16` if `use_f16` is `true` and `Float32` otherwise. Respects reported strides.
pub fn make_mask_bias_4d_array(
    attention_mask: &[i32],
    batch_size: usize,
    seq_len: usize,
    use_f16: bool,
) -> Result<Retained<MLMultiArray>> {
    ensure!(batch_size > 0, "batch_size must be greater than 0");
    ensure!(seq_len > 0, "seq_len must be greater than 0");
    let expected = batch_size
        .checked_mul(seq_len)
        .context("batch_size * seq_len overflow")?;
    ensure!(
        attention_mask.len() == expected,
        "attention_mask length {} does not match batch_size * seq_len ({})",
        attention_mask.len(),
        expected
    );

    autoreleasepool(|_| {
        let shape_nums = [
            NSNumber::numberWithInteger(
                isize::try_from(batch_size).context("batch_size overflows NSInteger")?,
            ),
            NSNumber::numberWithInteger(1),
            NSNumber::numberWithInteger(1),
            NSNumber::numberWithInteger(
                isize::try_from(seq_len).context("seq_len overflows NSInteger")?,
            ),
        ];
        let shape = NSArray::from_retained_slice(&shape_nums);
        let dtype = if use_f16 {
            MLMultiArrayDataType::Float16
        } else {
            MLMultiArrayDataType::Float32
        };

        let array = unsafe {
            MLMultiArray::initWithShape_dataType_error(MLMultiArray::alloc(), &shape, dtype)
        }
        .map_err(|err| {
            anyhow::anyhow!(
                "failed to allocate MLMultiArray [{batch_size}, 1, 1, {seq_len}]: {}",
                err.localizedDescription()
            )
        })?;

        write_mask_bias_4d_array(&array, attention_mask, batch_size, seq_len, use_f16)?;
        Ok(array)
    })
}

/// Extract the contents of an `MLMultiArray` into a contiguous row-major `Vec<f32>`.
///
/// Handles `Float32`, `Float16`, and `Float64` arrays while respecting arbitrary strides.
pub fn extract_f32_vec(array: &MLMultiArray) -> Result<Vec<f32>> {
    autoreleasepool(|_| {
        let data_type = unsafe { array.dataType() };
        let count_raw = unsafe { array.count() };
        let count = usize::try_from(count_raw)
            .with_context(|| format!("negative MLMultiArray count: {count_raw}"))?;
        if count == 0 {
            return Ok(Vec::new());
        }

        let shape = read_shape(array)?;
        let strides = read_strides(array)?;
        ensure!(
            shape.len() == strides.len(),
            "MLMultiArray shape rank ({}) does not match strides rank ({})",
            shape.len(),
            strides.len()
        );

        let expected_count = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .context("MLMultiArray shape product overflow")?;
        ensure!(
            expected_count == count,
            "MLMultiArray count ({count}) does not match shape product ({expected_count})"
        );

        let read_result: RefCell<Option<Result<Vec<f32>>>> = RefCell::new(None);
        let block = StackBlock::new(|bytes: NonNull<c_void>, byte_len: NSInteger| {
            let res = (|| -> Result<Vec<f32>> {
                let byte_len_usize =
                    usize::try_from(byte_len).context("negative MLMultiArray byte length")?;
                let base_ptr = bytes.as_ptr().cast::<u8>();

                match data_type {
                    MLMultiArrayDataType::Float32 => extract_typed::<f32>(
                        base_ptr,
                        byte_len_usize,
                        &shape,
                        &strides,
                        count,
                        |v| v,
                    ),
                    MLMultiArrayDataType::Float16 => extract_typed::<u16>(
                        base_ptr,
                        byte_len_usize,
                        &shape,
                        &strides,
                        count,
                        |bits| f16::from_bits(bits).to_f32(),
                    ),
                    MLMultiArrayDataType::Float64 => extract_typed::<f64>(
                        base_ptr,
                        byte_len_usize,
                        &shape,
                        &strides,
                        count,
                        |v| v as f32,
                    ),
                    other => bail!(
                        "unsupported MLMultiArray output dataType raw value 0x{:x} (expected Float32, Float16, or Float64)",
                        other.0
                    ),
                }
            })();
            *read_result.borrow_mut() = Some(res);
        });

        unsafe {
            array.getBytesWithHandler(&block);
        }

        match read_result.into_inner() {
            Some(res) => res,
            None => bail!("MLMultiArray::getBytesWithHandler did not invoke handler"),
        }
    })
}

/// Read the shape of an `MLMultiArray` as a `Vec<usize>`.
pub fn read_shape(array: &MLMultiArray) -> Result<Vec<usize>> {
    autoreleasepool(|_| {
        let shape_arr = unsafe { array.shape() };
        let len = shape_arr.count();
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let dim = shape_arr.objectAtIndex(i).integerValue();
            out.push(
                usize::try_from(dim).with_context(|| {
                    format!("negative MLMultiArray shape dim {dim} at axis {i}")
                })?,
            );
        }
        Ok(out)
    })
}

/// Read the strides of an `MLMultiArray` as a `Vec<isize>`.
pub fn read_strides(array: &MLMultiArray) -> Result<Vec<isize>> {
    autoreleasepool(|_| {
        let strides_arr = unsafe { array.strides() };
        let len = strides_arr.count();
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push(strides_arr.objectAtIndex(i).integerValue());
        }
        Ok(out)
    })
}

fn is_contiguous_row_major(shape: &[usize], strides: &[isize]) -> bool {
    let mut expected: isize = 1;
    for (&dim, &stride) in shape.iter().rev().zip(strides.iter().rev()) {
        if dim > 1 && stride != expected {
            return false;
        }
        match isize::try_from(dim)
            .ok()
            .and_then(|d| expected.checked_mul(d))
        {
            Some(next) => expected = next,
            None => return false,
        }
    }
    true
}

fn extract_typed<T: Copy>(
    base_ptr: *const u8,
    byte_len: usize,
    shape: &[usize],
    strides: &[isize],
    count: usize,
    convert: impl Fn(T) -> f32,
) -> Result<Vec<f32>> {
    let elem_size = std::mem::size_of::<T>();
    let cap_elems = byte_len / elem_size;
    let src = base_ptr.cast::<T>();

    if is_contiguous_row_major(shape, strides) {
        ensure!(
            count <= cap_elems,
            "MLMultiArray buffer capacity {cap_elems} elements smaller than count {count}"
        );
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let val = unsafe { src.add(i).read_unaligned() };
            out.push(convert(val));
        }
        return Ok(out);
    }

    // General strided extraction in row-major coordinate order.
    let rank = shape.len();
    let mut coords = vec![0usize; rank];
    let mut out = Vec::with_capacity(count);

    for _ in 0..count {
        let mut offset: isize = 0;
        for d in 0..rank {
            let c = isize::try_from(coords[d]).context("coordinate overflows isize")?;
            let term = c
                .checked_mul(strides[d])
                .context("stride multiply overflow")?;
            offset = offset.checked_add(term).context("stride add overflow")?;
        }
        let offset_usize =
            usize::try_from(offset).with_context(|| format!("negative strided offset {offset}"))?;
        ensure!(
            offset_usize < cap_elems,
            "strided offset {offset_usize} out of bounds for buffer capacity {cap_elems}"
        );

        let val = unsafe { src.add(offset_usize).read_unaligned() };
        out.push(convert(val));

        // Increment multi-index from innermost axis outward.
        for d in (0..rank).rev() {
            coords[d] += 1;
            if coords[d] < shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_i32_input_array() {
        let ids = vec![101i32, 2054, 2003, 102, 0, 0];
        let arr = make_i32_input_array(&ids, ids.len()).expect("create i32 array");
        let shape = read_shape(&arr).unwrap();
        assert_eq!(shape, vec![1, 6]);
        let strides = read_strides(&arr).unwrap();
        assert_eq!(strides.len(), 2);

        autoreleasepool(|_| {
            let extracted = RefCell::new(Vec::new());
            let block = StackBlock::new(|bytes: NonNull<c_void>, _len: NSInteger| {
                let ptr = bytes.as_ptr().cast::<i32>();
                let mut v = Vec::with_capacity(ids.len());
                for i in 0..ids.len() {
                    v.push(unsafe { ptr.add(i * strides[1] as usize).read() });
                }
                *extracted.borrow_mut() = v;
            });
            unsafe {
                arr.getBytesWithHandler(&block);
            }
            assert_eq!(extracted.into_inner(), ids);
        });
    }

    #[test]
    fn roundtrip_i32_2d_and_mask_bias_4d() {
        let data = vec![10i32, 20, 30, 40, 50, 60];
        let arr2d = make_i32_2d_array(&data, 2, 3).expect("create 2d i32 array");
        assert_eq!(read_shape(&arr2d).unwrap(), vec![2, 3]);
        let strides = read_strides(&arr2d).unwrap();
        autoreleasepool(|_| {
            let extracted = RefCell::new(Vec::new());
            let block = StackBlock::new(|bytes: NonNull<c_void>, _len: NSInteger| {
                let ptr = bytes.as_ptr().cast::<i32>();
                let mut v = Vec::with_capacity(data.len());
                for b in 0..2 {
                    for s in 0..3 {
                        v.push(unsafe {
                            ptr.add(b * strides[0] as usize + s * strides[1] as usize)
                                .read()
                        });
                    }
                }
                *extracted.borrow_mut() = v;
            });
            unsafe {
                arr2d.getBytesWithHandler(&block);
            }
            assert_eq!(extracted.into_inner(), data);
        });

        let mask = vec![1i32, 1, 0, 1, 0, 0];
        let expected = vec![0.0f32, 0.0, -1e4, 0.0, -1e4, -1e4];

        let bias_f16 = make_mask_bias_4d_array(&mask, 2, 3, true).expect("mask_bias f16");
        assert_eq!(read_shape(&bias_f16).unwrap(), vec![2, 1, 1, 3]);
        assert_eq!(
            unsafe { bias_f16.dataType() },
            MLMultiArrayDataType::Float16
        );
        assert_eq!(extract_f32_vec(&bias_f16).unwrap(), expected);

        let bias_f32 = make_mask_bias_4d_array(&mask, 2, 3, false).expect("mask_bias f32");
        assert_eq!(read_shape(&bias_f32).unwrap(), vec![2, 1, 1, 3]);
        assert_eq!(
            unsafe { bias_f32.dataType() },
            MLMultiArrayDataType::Float32
        );
        assert_eq!(extract_f32_vec(&bias_f32).unwrap(), expected);
    }

    #[test]
    fn extract_f32_f16_f64_and_strided() {
        autoreleasepool(|_| {
            let shape = NSArray::from_retained_slice(&[
                NSNumber::numberWithInteger(2),
                NSNumber::numberWithInteger(3),
            ]);

            // Float32 contiguous.
            let arr32 = unsafe {
                MLMultiArray::initWithShape_dataType_error(
                    MLMultiArray::alloc(),
                    &shape,
                    MLMultiArrayDataType::Float32,
                )
            }
            .unwrap();
            let src32: [f32; 6] = [1.0, -2.5, 3.25, 0.0, 42.0, -0.5];
            let write32 = StackBlock::new(
                |bytes: NonNull<c_void>, _len: NSInteger, _strides: NonNull<NSArray<NSNumber>>| unsafe {
                    std::ptr::copy_nonoverlapping(
                        src32.as_ptr(),
                        bytes.as_ptr().cast::<f32>(),
                        src32.len(),
                    );
                },
            );
            unsafe { arr32.getMutableBytesWithHandler(&write32) };
            assert_eq!(extract_f32_vec(&arr32).unwrap(), src32);

            // Float16 contiguous.
            let arr16 = unsafe {
                MLMultiArray::initWithShape_dataType_error(
                    MLMultiArray::alloc(),
                    &shape,
                    MLMultiArrayDataType::Float16,
                )
            }
            .unwrap();
            let src16: [u16; 6] = src32.map(|v| f16::from_f32(v).to_bits());
            let write16 = StackBlock::new(
                |bytes: NonNull<c_void>, _len: NSInteger, _strides: NonNull<NSArray<NSNumber>>| unsafe {
                    std::ptr::copy_nonoverlapping(
                        src16.as_ptr(),
                        bytes.as_ptr().cast::<u16>(),
                        src16.len(),
                    );
                },
            );
            unsafe { arr16.getMutableBytesWithHandler(&write16) };
            assert_eq!(extract_f32_vec(&arr16).unwrap(), src32);

            // Float64 contiguous.
            let arr64 = unsafe {
                MLMultiArray::initWithShape_dataType_error(
                    MLMultiArray::alloc(),
                    &shape,
                    MLMultiArrayDataType::Float64,
                )
            }
            .unwrap();
            let src64: [f64; 6] = src32.map(|v| v as f64);
            let write64 = StackBlock::new(
                |bytes: NonNull<c_void>, _len: NSInteger, _strides: NonNull<NSArray<NSNumber>>| unsafe {
                    std::ptr::copy_nonoverlapping(
                        src64.as_ptr(),
                        bytes.as_ptr().cast::<f64>(),
                        src64.len(),
                    );
                },
            );
            unsafe { arr64.getMutableBytesWithHandler(&write64) };
            assert_eq!(extract_f32_vec(&arr64).unwrap(), src32);

            // Non-contiguous strided Float32: shape [2, 3], strides [4, 1].
            let strides = NSArray::from_retained_slice(&[
                NSNumber::numberWithInteger(4),
                NSNumber::numberWithInteger(1),
            ]);
            let arr_strided = unsafe {
                MLMultiArray::initWithShape_dataType_strides(
                    MLMultiArray::alloc(),
                    &shape,
                    MLMultiArrayDataType::Float32,
                    &strides,
                )
            };
            let padded: [f32; 8] = [1.0, 2.0, 3.0, 999.0, 4.0, 5.0, 6.0, 888.0];
            let write_strided = StackBlock::new(
                |bytes: NonNull<c_void>, _len: NSInteger, _strides: NonNull<NSArray<NSNumber>>| unsafe {
                    std::ptr::copy_nonoverlapping(
                        padded.as_ptr(),
                        bytes.as_ptr().cast::<f32>(),
                        padded.len(),
                    );
                },
            );
            unsafe { arr_strided.getMutableBytesWithHandler(&write_strided) };
            assert_eq!(
                extract_f32_vec(&arr_strided).unwrap(),
                vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
            );
        });
    }

    #[test]
    fn write_in_place_overwrites_i32_and_mask_bias_arrays() {
        autoreleasepool(|_| {
            // In-place overwrite for Int32 [2, 3].
            let ids = make_i32_2d_array(&[1, 2, 3, 4, 5, 6], 2, 3).unwrap();
            write_i32_2d_array(&ids, &[10, 20, 30, 40, 50, 60], 2, 3).unwrap();
            let got_ids = unsafe {
                (0..6)
                    .map(|i| ids.objectAtIndexedSubscript(i).integerValue() as i32)
                    .collect::<Vec<_>>()
            };
            assert_eq!(got_ids, vec![10, 20, 30, 40, 50, 60]);

            // In-place overwrite for Float16 mask_bias [2, 1, 1, 3].
            let m16 = make_mask_bias_4d_array(&[1, 1, 0, 1, 0, 0], 2, 3, true).unwrap();
            write_mask_bias_4d_array(&m16, &[0, 1, 1, 0, 0, 1], 2, 3, true).unwrap();
            assert_eq!(
                extract_f32_vec(&m16).unwrap(),
                vec![-10000.0, 0.0, 0.0, -10000.0, -10000.0, 0.0]
            );

            // In-place overwrite for Float32 mask_bias [2, 1, 1, 3].
            let m32 = make_mask_bias_4d_array(&[1, 0, 1, 0, 1, 0], 2, 3, false).unwrap();
            write_mask_bias_4d_array(&m32, &[1, 1, 1, 0, 0, 0], 2, 3, false).unwrap();
            assert_eq!(
                extract_f32_vec(&m32).unwrap(),
                vec![0.0, 0.0, 0.0, -10000.0, -10000.0, -10000.0]
            );
        });
    }
}
