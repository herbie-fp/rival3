//! Tagged text transport for language bindings, retaining exact input values.

use crate::discretization::{RivalDiscType, truncated_integer};
use crate::machine::{RivalHints, RivalMachine, machine_hints, output_policy};
use crate::{OutputPolicyCode, RivalError, c_slice, c_slice_mut, status};
use rival::{Discretization, Input};
use rug::{Integer, Rational};
use std::ffi::{CStr, CString, c_char};
use std::ptr;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RivalInputKind {
    Integer = 0,
    Float = 1,
    Rational = 2,
    Boolean = 3,
}

#[repr(C)]
pub struct RivalTextInput {
    pub kind: u32,
    pub value: *const c_char,
}

fn integer(text: &str) -> Result<Integer, RivalError> {
    Integer::parse(text)
        .map(Integer::from)
        .map_err(|_| RivalError::Misuse)
}

fn parse_input(kind: u32, text: &str) -> Result<Input, RivalError> {
    Ok(match kind {
            x if x == RivalInputKind::Integer as u32 => {
                let value = text;
                let value = integer(value)?;
                Input::Integer(value)
            }
            // Parse as f64 before MPFR so Python floats keep their binary value
            // and signed zero. Nonfinite floats become invalid point inputs.
            x if x == RivalInputKind::Float as u32 => Input::F64(
                text.parse::<f64>().map_err(|_| RivalError::Misuse)?,
            ),
            x if x == RivalInputKind::Boolean as u32 => match text {
                "0" => Input::Bool(false),
                "1" => Input::Bool(true),
                _ => return Err(RivalError::Misuse),
            },
            x if x == RivalInputKind::Rational as u32 => {
                let (num, den) = text.split_once('/').ok_or(RivalError::Misuse)?;
                let (num, den) = (integer(num)?, integer(den)?);
                if den == 0 {
                    return Err(RivalError::Misuse);
                }
                Input::Rational(Rational::from((num, den)))
            }
            _ => return Err(RivalError::Misuse),
    })
}

/// Evaluate text inputs with separate kind tags. Values are decimal integers,
/// f64 representations, `0`/`1` booleans, or rational numerator/denominator.
/// Inputs are retained exactly and rounded at the precision requested by the evaluator.
/// Every declared argument must have a non-null, NUL-terminated input string.
///
/// On success, each output is newly allocated decimal text, or NULL for an
/// invalid output under AllowPartial. Bool outputs are "0" or "1". Integer
/// outputs truncate toward zero. Free each non-null output with
/// `rival_string_free`. Output slots are untouched on error. Do not pass slots
/// that still own strings from a previous call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rival_machine_apply_text(
    machine: *mut RivalMachine,
    args: *const RivalTextInput,
    n_args: usize,
    hints: *const RivalHints,
    policy: OutputPolicyCode,
    out: *mut *mut c_char,
    n_out: usize,
) -> RivalError {
    status(|| {
        let machine = unsafe { machine.as_mut() }.ok_or(RivalError::Misuse)?;
        if n_args != machine.n_vars || n_out != machine.n_exprs {
            return Err(RivalError::Misuse);
        }
        let policy = output_policy(policy)?;
        let hints = unsafe { machine_hints(machine, hints)? };
        let args = unsafe { c_slice(args, n_args)? };
        let out = unsafe { c_slice_mut(out, n_out)? };
        let inputs = args
            .iter()
            .map(|arg| {
                if arg.value.is_null() {
                    return Err(RivalError::Misuse);
                }
                let text = unsafe { CStr::from_ptr(arg.value) }
                    .to_str()
                    .map_err(|_| RivalError::Misuse)?;
                parse_input(arg.kind, text)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let outputs = machine.machine.apply(&inputs, hints, policy)?;
        let disc = machine.machine.discretization();
        // Allocate all strings before publishing any pointers, including when
        // an integer conversion cannot produce a finite result.
        let strings = outputs
            .iter()
            .enumerate()
            .map(|(i, value)| {
                if value.error_flags().total() {
                    return Ok(None);
                }
                let text = match disc.type_at(i) {
                    RivalDiscType::Int => truncated_integer(value.lo())
                        .ok_or(RivalError::Unsamplable)?
                        .to_string(),
                    RivalDiscType::Bool => if value.lo().is_zero() { "0" } else { "1" }.to_owned(),
                    RivalDiscType::F32 | RivalDiscType::F64 => {
                        disc.convert(i, value.lo()).to_f64().to_string()
                    }
                };
                Ok(Some(CString::new(text).map_err(|_| RivalError::Misuse)?))
            })
            .collect::<Result<Vec<_>, RivalError>>()?;
        for (slot, value) in out.iter_mut().zip(strings) {
            *slot = value.map_or(ptr::null_mut(), CString::into_raw);
        }
        Ok(())
    })
}

/// Free one string returned by `rival_machine_apply_text`. NULL is allowed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rival_string_free(value: *mut c_char) {
    if !value.is_null() {
        unsafe { drop(CString::from_raw(value)) };
    }
}
