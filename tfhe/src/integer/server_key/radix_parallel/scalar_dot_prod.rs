use crate::core_crypto::prelude::{CastInto, Numeric, OverflowingAdd, UnsignedInteger};
use crate::integer::block_decomposition::{BlockDecomposer, DecomposableInto};
use crate::integer::{BooleanBlock, IntegerRadixCiphertext, RadixCiphertext, ServerKey};
use std::ops::{AddAssign, Mul};

use crate::prelude::CastFrom;
use rayon::prelude::*;

impl ServerKey {
    // Does [b * c for (b,c) in zip(boolean_blocks, clears)]
    fn boolean_vec_scalar_mul<Clear, T>(
        &self,
        boolean_blocks: &[BooleanBlock],
        clears: &[Clear],
        n_blocks: u32,
        inner_shift: u32,
    ) -> Vec<T>
    where
        Clear: Numeric
            + DecomposableInto<u64>
            + CastInto<usize>
            + CastFrom<u128>
            + Mul<Clear, Output = Clear>
            + AddAssign<Clear>
            + OverflowingAdd<Clear, Output = Clear>,
        T: IntegerRadixCiphertext,
    {
        // How many boolean blocks we pack together
        let mut packing_size = 1;
        let mut packed_noise_level = 1;
        for _ in 1..self.message_modulus().0.ilog2() {
            packed_noise_level = (packed_noise_level * 2) + 1;
            if packed_noise_level > self.key.max_noise_level.get() {
                break;
            }

            packing_size += 1;
        }

        let packed = boolean_blocks
            .par_chunks(packing_size)
            .map(|chunk| {
                let mut result = chunk[0].0.clone();

                for other in chunk[1..].iter() {
                    self.key.unchecked_scalar_mul_assign(&mut result, 2);
                    self.key.unchecked_add_assign(&mut result, &other.0);
                }

                result
            })
            .collect::<Vec<_>>();

        let message_bits = self.message_modulus().0.ilog2();
        let block_mask = u64::from(self.message_modulus().0 - 1);

        let many_lut_chunk =
            ((self.message_modulus().0 * self.carry_modulus().0) / (1 << packing_size)) as usize;
        let result = packed
            .par_iter()
            .zip(clears.par_chunks(packing_size))
            .map(|(block, clear_chunk)| {
                // For this chunk try to see, if the summed value actually needs
                // `n_blocks` or if it could be less
                let mut summed_clear = Clear::ZERO;
                let mut overflowed;
                let mut real_n_blocks = 0;
                for c in clear_chunk.iter() {
                    if *c < Clear::ZERO {
                        real_n_blocks = n_blocks;
                        break;
                    }
                    (summed_clear, overflowed) = summed_clear.overflowing_add(*c);
                    if overflowed {
                        real_n_blocks = n_blocks;
                        break;
                    }
                }

                if real_n_blocks == 0 {
                    real_n_blocks =
                        BlockDecomposer::with_early_stop_at_zero(summed_clear, message_bits)
                            .count()
                            .min(n_blocks as usize) as u32;
                }

                let funcs = (0..real_n_blocks)
                    .map(|block_index| {
                        // The LUT is going to do a part of the dot prod for the corresponding
                        // block
                        move |block| {
                            let (lo, high) = sum_chunk_with_carry(clear_chunk, block);
                            let shift = block_index * message_bits;
                            let extracted =
                                extract_block_with_carry(lo, high, shift, message_bits, block_mask);
                            (extracted << inner_shift).cast_into()
                        }
                    })
                    .collect::<Vec<_>>();

                let mut blocks = funcs
                    .par_chunks(many_lut_chunk)
                    .flat_map(|chunk| {
                        let funcs_ref = chunk
                            .iter()
                            .map(|f| f as &dyn Fn(u64) -> u64)
                            .collect::<Vec<_>>();

                        let lut = self.key.generate_many_lookup_table(funcs_ref.as_slice());
                        self.key.apply_many_lookup_table(block, &lut)
                    })
                    .collect::<Vec<_>>();

                blocks.resize_with(n_blocks as usize, || self.key.create_trivial(0));

                T::from(blocks)
            })
            .collect::<Vec<_>>();

        result
    }

    /// Computes the dot product between encrypted booleans and clear values
    ///
    /// * `n_blocks` number of blocks in the resulting ciphertext
    ///
    /// # Panic
    ///
    /// * Panics if `boolean_blocks` and `clears` do not have the same lengths
    /// * Panics if `boolean_blocks` or `clears` is empty
    pub fn unchecked_boolean_scalar_dot_prod_parallelized<Clear, T>(
        &self,
        boolean_blocks: &[BooleanBlock],
        clears: &[Clear],
        n_blocks: u32,
    ) -> T
    where
        Clear: Numeric
            + DecomposableInto<u64>
            + CastInto<usize>
            + CastFrom<u128>
            + Mul<Clear, Output = Clear>
            + AddAssign<Clear>
            + OverflowingAdd<Clear, Output = Clear>,
        T: IntegerRadixCiphertext,
    {
        assert_eq!(
            boolean_blocks.len(),
            clears.len(),
            "both operands must have the same number of elements"
        );

        assert!(!boolean_blocks.is_empty(), "operands must not be empty");

        let inner_shift = 0;
        let to_be_summed =
            self.boolean_vec_scalar_mul(boolean_blocks, clears, n_blocks, inner_shift);

        self.unchecked_sum_ciphertexts_vec_parallelized(to_be_summed)
            .expect("empty input")
    }

    /// Computes the dot product between encrypted booleans and clear values
    ///
    /// * `n_blocks` number of blocks in the resulting ciphertext
    ///
    /// # Panic
    ///
    /// * Panics if `boolean_blocks` and `clears` do not have the same lengths
    /// * Panics if `boolean_blocks` or `clears` is empty
    pub fn boolean_scalar_dot_prod_parallelized<Clear, T>(
        &self,
        boolean_blocks: &[BooleanBlock],
        clears: &[Clear],
        n_blocks: u32,
    ) -> T
    where
        Clear: Numeric
            + DecomposableInto<u64>
            + CastInto<usize>
            + CastFrom<u128>
            + Mul<Clear, Output = Clear>
            + AddAssign<Clear>
            + OverflowingAdd<Clear, Output = Clear>,
        T: IntegerRadixCiphertext,
    {
        let boolean_blocks = self.cleaned_boolean_blocks(boolean_blocks);

        self.unchecked_boolean_scalar_dot_prod_parallelized(&boolean_blocks, clears, n_blocks)
    }

    /// Computes the dot product between encrypted booleans and clear values
    ///
    /// * `boolean_blocks` must be 'one-hot' i.e. at most 1 BooleanBlock can encrypt a `true`
    /// * `n_blocks` number of blocks in the resulting ciphertext
    ///
    /// # Panic
    ///
    /// * Panics if `boolean_blocks` and `clears` do not have the same lengths
    /// * Panics if `boolean_blocks` or `clears` is empty
    /// * Panics if the output ciphertext has fewer bits than `Clear::BITS`
    pub fn unchecked_boolean_scalar_one_hot_dot_prod_parallelized<Clear>(
        &self,
        boolean_blocks: &[BooleanBlock],
        clears: &[Clear],
        n_blocks: u32,
    ) -> RadixCiphertext
    where
        Clear: UnsignedInteger + DecomposableInto<u64> + CastInto<usize>,
    {
        assert_eq!(
            boolean_blocks.len(),
            clears.len(),
            "both operands must have the same number of elements"
        );

        assert!(!boolean_blocks.is_empty(), "operands must not be empty");

        let inner_shift = self.message_modulus().0.ilog2();
        let to_be_reduced =
            self.boolean_vec_scalar_mul(boolean_blocks, clears, n_blocks, inner_shift);

        self.aggregate_one_hot_vector_with_noise_trick(to_be_reduced)
    }

    /// Computes the dot product between encrypted booleans and clear values
    ///
    /// * `boolean_blocks` must be 'one-hot' i.e. at most 1 BooleanBlock can encrypt a `true`
    /// * `n_blocks` number of blocks in the resulting ciphertext
    ///
    /// # Panic
    ///
    /// * Panics if `boolean_blocks` and `clears` do not have the same lengths
    /// * Panics if `boolean_blocks` or `clears` is empty
    /// * Panics if the output ciphertext has fewer bits than `Clear::BITS`
    pub fn boolean_scalar_one_hot_dot_prod_parallelized<Clear>(
        &self,
        boolean_blocks: &[BooleanBlock],
        clears: &[Clear],
        n_blocks: u32,
    ) -> RadixCiphertext
    where
        Clear: UnsignedInteger + DecomposableInto<u64> + CastInto<usize>,
    {
        let boolean_blocks = self.cleaned_boolean_blocks(boolean_blocks);

        self.unchecked_boolean_scalar_one_hot_dot_prod_parallelized(
            &boolean_blocks,
            clears,
            n_blocks,
        )
    }
}

/// Computes the exact two's-complement sum of the selected elements of `clear_chunk`,
/// returning `(lo, high)` such that the mathematical sum is `high * 2^Clear::BITS + bits(lo)`,
/// where `bits(lo)` is the unsigned `Clear::BITS`-bit pattern of `lo`.
fn sum_chunk_with_carry<Clear>(clear_chunk: &[Clear], block: u64) -> (Clear, i64)
where
    Clear: Numeric + OverflowingAdd<Clear, Output = Clear>,
{
    let mut lo = Clear::ZERO;
    let mut carry: i64 = 0;
    for (i, c) in clear_chunk.iter().rev().enumerate() {
        if (block >> i) & 1 != 0 {
            let (sum, overflowed) = lo.overflowing_add(*c);
            lo = sum;
            if overflowed {
                if Clear::IS_SIGNED && *c < Clear::ZERO {
                    carry -= 1;
                } else {
                    carry += 1;
                }
            }
        }
    }

    let high = if Clear::IS_SIGNED && lo < Clear::ZERO {
        carry - 1
    } else {
        carry
    };

    (lo, high)
}

/// Extracts `message_bits` bits starting at bit offset `shift` from the extended
/// two's-complement value represented by `(lo, high)`.
fn extract_block_with_carry<Clear>(
    lo: Clear,
    high: i64,
    shift: u32,
    message_bits: u32,
    block_mask: u64,
) -> u64
where
    Clear: Numeric + DecomposableInto<u64>,
{
    let clear_bits = Clear::BITS as u32;
    if shift >= clear_bits {
        let high_shift = shift - clear_bits;
        let high_word = if high_shift >= i64::BITS {
            if high < 0 {
                !0u64
            } else {
                0u64
            }
        } else {
            (high >> high_shift) as u64
        };
        high_word & block_mask
    } else if shift + message_bits <= clear_bits {
        (lo >> shift).cast_into() & block_mask
    } else {
        let low_bits_count = clear_bits - shift;
        let low_mask = (1u64 << low_bits_count) - 1;
        let low_part = (lo >> shift).cast_into() & low_mask;
        let high_part = (high as u64) << low_bits_count;
        (low_part | high_part) & block_mask
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reconstruct_unsigned<Clear>(
        clears: &[Clear],
        mask: u64,
        message_bits: u32,
        n_blocks: u32,
    ) -> u128
    where
        Clear: Numeric + DecomposableInto<u64> + OverflowingAdd<Clear, Output = Clear>,
    {
        let block_mask = (1u64 << message_bits) - 1;
        let (lo, high) = sum_chunk_with_carry(clears, mask);
        let mut out = 0u128;
        for block_index in 0..n_blocks {
            let b = extract_block_with_carry(
                lo,
                high,
                block_index * message_bits,
                message_bits,
                block_mask,
            );
            out |= u128::from(b) << (block_index * message_bits);
        }
        out
    }

    #[test]
    fn test_narrow_clear_accumulator_u8_i8() {
        // Unsigned u8 overflowing into u16 (reproducer from #4412)
        assert_eq!(reconstruct_unsigned(&[200u8, 200u8], 0b11, 2, 8), 400);
        // Signed i8 negative overflow into i16 (reproducer from #4412)
        assert_eq!(
            reconstruct_unsigned(&[-100i8, -100i8], 0b11, 2, 8) as u16 as i16,
            -200
        );
        // Signed i8 positive overflow into i16
        assert_eq!(
            reconstruct_unsigned(&[100i8, 100i8], 0b11, 2, 8) as u16 as i16,
            200
        );
        // Straddling word boundary (message_bits = 3, Clear::BITS = 8 -> block 2 covers bits 6..9)
        assert_eq!(reconstruct_unsigned(&[200u8, 200u8], 0b11, 3, 6), 400);
        assert_eq!(
            reconstruct_unsigned(&[-100i8, -100i8], 0b11, 3, 6) as u16 as i16,
            -200
        );
        // Mixed signs and 3 elements
        assert_eq!(
            reconstruct_unsigned(&[127i8, 127i8, 127i8], 0b111, 2, 8) as u16 as i16,
            381
        );
        assert_eq!(
            reconstruct_unsigned(&[-128i8, -128i8, -128i8], 0b111, 2, 8) as u16 as i16,
            -384
        );
        assert_eq!(
            reconstruct_unsigned(&[-128i8, -128i8, 127i8], 0b111, 2, 8) as u16 as i16,
            -129
        );
        assert_eq!(
            reconstruct_unsigned(&[100i8, 100i8, -50i8], 0b111, 2, 8) as u16 as i16,
            150
        );
        assert_eq!(
            reconstruct_unsigned(&[0i8, -1i8], 0b11, 2, 8) as u16 as i16,
            -1
        );
        // Shift beyond Clear::BITS + 64 (sign extension vs zero extension)
        assert_eq!(extract_block_with_carry(-1i8, -1, 100, 2, 0b11), 0b11);
        assert_eq!(extract_block_with_carry(1u8, 0, 100, 2, 0b11), 0);
    }
}
