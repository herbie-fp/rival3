use num_enum::TryFromPrimitive;
use rival::Discretization;
use rug::{float::Round, Float};

/// Codes 0–3 retain their original nearest-rounding meanings. Additional
/// codes encode rounding modes for real formats only; booleans have no modes.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, TryFromPrimitive)]
pub enum RivalDiscType {
    Bool = 0,
    F32 = 1,
    F64 = 2,
    /// 70-bit MPFR precision for integer-valued MPFR outputs.
    Bf70 = 3,
    F32Up = 4, F64Up = 5, Bf70Up = 6,
    F32Down = 7, F64Down = 8, Bf70Down = 9,
    F32Zero = 10, F64Zero = 11, Bf70Zero = 12,
    F32Away = 13, F64Away = 14, Bf70Away = 15,
}

impl RivalDiscType {
    fn precision(self) -> u32 {
        match self.format() {
            0 => 2,
            1 => f32::MANTISSA_DIGITS,
            2 => f64::MANTISSA_DIGITS,
            _ => 70,
        }
    }

    fn format(self) -> u32 {
        let code = self as u32;
        if code < 4 { code } else { (code - 4) % 3 + 1 }
    }
    fn round(self) -> Round {
        match self as u32 {
            0..=3 => Round::Nearest,
            4..=6 => Round::Up,
            7..=9 => Round::Down,
            10..=12 => Round::Zero,
            _ => Round::AwayZero,
        }
    }
}

#[derive(Clone)]
pub struct RivalDiscretization {
    precision: u32,
    types: Vec<RivalDiscType>,
}

impl RivalDiscretization {
    pub(crate) fn new(types: Vec<RivalDiscType>, precision: Option<u32>) -> Self {
        let precision = precision.unwrap_or_else(|| {
            types.iter().map(|t| t.precision()).max().expect("machine requires an output")
        });
        Self { precision, types }
    }

    pub(crate) fn convert(&self, idx: usize, v: &Float) -> Float {
        let ty = self.types[idx];
        match ty.format() {
            2 => Float::with_val(ty.precision(), v.to_f64_round(ty.round())),
            1 => Float::with_val(ty.precision(), v.to_f32_round(ty.round())),
            0 => v.clone(),
            _ => Float::with_val_round(ty.precision(), v, ty.round()).0,
        }
    }
}

impl Discretization for RivalDiscretization {
    fn target(&self) -> u32 { self.precision }
    fn convert(&self, idx: usize, v: &Float) -> Float { self.convert(idx, v) }
    fn distance(&self, idx: usize, lo: &Float, hi: &Float) -> usize {
        match self.types[idx].format() {
            0 => if lo == hi { 0 } else { 2 },
            3 => if lo == hi { 0 } else {
                let mut next = lo.clone(); next.next_up(); if &next == hi { 1 } else { 2 }
            },
            1 => ordinal_distance_f32(lo.to_f32(), hi.to_f32()),
            _ => ordinal_distance_f64(lo.to_f64(), hi.to_f64()),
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
