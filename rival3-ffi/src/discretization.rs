use num_enum::TryFromPrimitive;
use rival::Discretization;
use rug::Float;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, TryFromPrimitive)]
pub enum RivalDiscType {
    Bool = 0,
    F32 = 1,
    F64 = 2,
    /// Signed 64-bit integer, rounded to nearest with ties to even.
    /// A rounded value outside [-2^63, 2^63 - 1] is an invalid output.
    I64 = 3,
}

#[derive(Clone)]
pub struct RivalDiscretization {
    precision: u32,
    types: Vec<RivalDiscType>,
}

impl RivalDiscretization {
    pub(crate) fn new(types: Vec<RivalDiscType>, precision: u32) -> Self {
        let precision = if types.contains(&RivalDiscType::I64) {
            precision.max(64)
        } else {
            precision
        };
        Self { precision, types }
    }

    pub(crate) fn invalid_output(&self, idx: usize, value: &Float) -> bool {
        self.types[idx] == RivalDiscType::I64 && !self.convert(idx, value).is_finite()
    }
}

impl Discretization for RivalDiscretization {
    fn target(&self) -> u32 {
        self.precision
    }

    fn convert(&self, idx: usize, v: &Float) -> Float {
        match self.types[idx] {
            RivalDiscType::F64 => Float::with_val(f64::MANTISSA_DIGITS, v.to_f64()),
            RivalDiscType::F32 => Float::with_val(f32::MANTISSA_DIGITS, v.to_f32()),
            RivalDiscType::Bool => v.clone(),
            RivalDiscType::I64 => {
                let rounded = v.clone().round_even();
                // Overflow sentinels let equal out-of-range endpoints converge.
                // Output validation turns them into InvalidInput (or partial NaN).
                if rounded < i64::MIN {
                    Float::with_val(64, rug::float::Special::NegInfinity)
                } else if rounded > i64::MAX {
                    Float::with_val(64, rug::float::Special::Infinity)
                } else {
                    Float::with_val(64, rounded)
                }
            }
        }
    }

    fn distance(&self, idx: usize, lo: &Float, hi: &Float) -> usize {
        match self.types[idx] {
            RivalDiscType::Bool => {
                if lo == hi {
                    0
                } else {
                    2
                }
            }
            RivalDiscType::I64 => {
                if lo == hi {
                    0
                } else if lo.is_finite() && hi.is_finite() {
                    let lo = lo.to_integer().unwrap().to_i64().unwrap();
                    let hi = hi.to_integer().unwrap().to_i64().unwrap();
                    lo.abs_diff(hi).min(2) as usize
                } else {
                    2
                }
            }
            RivalDiscType::F32 => ordinal_distance_f32(lo.to_f32(), hi.to_f32()),
            RivalDiscType::F64 => ordinal_distance_f64(lo.to_f64(), hi.to_f64()),
        }
    }
}

fn ordinal_distance_f32(x: f32, y: f32) -> usize {
    if x == y {
        return 0;
    }
    let to_ordinal = |v: f32| -> i32 {
        if v == 0.0 {
            return 0;
        }
        let bits = v.to_bits() as i32;
        if bits < 0 { !bits } else { bits }
    };
    to_ordinal(y).wrapping_sub(to_ordinal(x)).unsigned_abs() as usize
}

fn ordinal_distance_f64(x: f64, y: f64) -> usize {
    if x == y {
        return 0;
    }
    let to_ordinal = |v: f64| -> i64 {
        if v == 0.0 {
            return 0;
        }
        let bits = v.to_bits() as i64;
        if bits < 0 { !bits } else { bits }
    };
    to_ordinal(y).wrapping_sub(to_ordinal(x)).unsigned_abs() as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_rounding_and_distance() {
        let disc = RivalDiscretization::new(vec![RivalDiscType::I64], 53);
        assert_eq!(disc.target(), 64);
        for (input, expected) in [
            (0.5, 0),
            (1.5, 2),
            (2.5, 2),
            (-0.5, 0),
            (-1.5, -2),
            (-2.5, -2),
            (1.6, 2),
            (-1.6, -2),
        ] {
            assert_eq!(disc.convert(0, &Float::with_val(100, input)), expected);
        }
        let min = Float::with_val(64, i64::MIN);
        let max = Float::with_val(64, i64::MAX);
        assert_eq!(disc.convert(0, &min), min);
        assert_eq!(disc.convert(0, &max), max);
        assert_eq!(disc.distance(0, &min, &max), 2);
        assert_eq!(disc.distance(0, &max, &max), 0);
        assert_eq!(
            disc.distance(0, &Float::with_val(64, i64::MAX - 1), &max),
            1
        );
        assert_eq!(
            disc.distance(0, &Float::with_val(64, -1), &Float::with_val(64, 0)),
            1
        );
    }

    #[test]
    fn integer_overflow_boundaries() {
        let disc = RivalDiscretization::new(vec![RivalDiscType::I64], 53);
        let mut upper = Float::with_val(100, i64::MAX);
        upper += 0.25;
        assert!(!disc.invalid_output(0, &upper));
        upper += 0.25; // MAX is odd, so the tie rounds out of range.
        assert!(disc.invalid_output(0, &upper));
        let mut lower = Float::with_val(100, i64::MIN);
        lower -= 0.5; // MIN is even, so this tie is still in range.
        assert!(!disc.invalid_output(0, &lower));
        lower -= 0.25;
        assert!(disc.invalid_output(0, &lower));
        for special in [
            rug::float::Special::Infinity,
            rug::float::Special::NegInfinity,
            rug::float::Special::Nan,
        ] {
            assert!(disc.invalid_output(0, &Float::with_val(64, special)));
        }
    }
}
