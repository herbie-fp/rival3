use crate::discretization::{RivalDiscType, RivalDiscretization};
use crate::expr::{RivalExpr, RivalExprBuilder};
use crate::options::RivalMachineOptions;
use crate::profile::InstructionNames;
use crate::{
    DiscTypeCode, OutputPolicyCode, RivalError, c_slice, c_slice_mut, mpfr_srcptr, status,
};
use gmp_mpfr_sys::mpfr;
use num_enum::TryFromPrimitive;
use rival::{Discretization, Hint, Input, InputRange, Ival, Machine, MachineBuilder, OutputPolicy};
use rug::{Float, Rational};
use std::ffi::{CStr, c_char};

pub struct RivalMachine {
    pub(crate) machine: Machine<RivalDiscretization>,
    mpfr_outputs: Vec<Float>,
    pub(crate) instruction_names: InstructionNames,
    pub(crate) n_vars: usize,
    pub(crate) n_exprs: usize,
}

pub struct RivalHints {
    hints: Vec<Hint>,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, TryFromPrimitive)]
pub enum RivalInputKind {
    Text = 0,
    F64 = 1,
    Bool = 2,
    I64 = 3,
    U64 = 4,
    Mpfr = 5,
    Rational = 6,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union RivalInputValue {
    pub text: *const c_char,
    pub f64_value: f64,
    pub bool_value: bool,
    pub i64_value: i64,
    pub u64_value: u64,
    pub mpfr_value: mpfr_srcptr,
    pub rational_value: *const RivalRational,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RivalInput {
    pub kind: u32,
    pub value: RivalInputValue,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RivalRational {
    pub numerator: i64,
    pub denominator: u64,
}

// Exact copy of MPFR value
unsafe fn copy_mpfr(value: mpfr_srcptr) -> Result<Float, RivalError> {
    if value.is_null() {
        return Err(RivalError::Misuse);
    }
    let precision = u32::try_from(unsafe { mpfr::get_prec(value) })
        .map_err(|_| RivalError::Misuse)?
        .max(2);
    let mut float = Float::new(precision);
    unsafe { mpfr::set(float.as_raw_mut(), value, mpfr::rnd_t::RNDN) };
    Ok(float)
}

unsafe fn parse_input(input: &RivalInput) -> Result<Input, RivalError> {
    let kind = RivalInputKind::try_from(input.kind)?;
    Ok(match kind {
        RivalInputKind::Text => {
            let text = unsafe { input.value.text };
            if text.is_null() {
                return Err(RivalError::Misuse);
            }
            let text = unsafe { CStr::from_ptr(text) }
                .to_str()
                .map_err(|_| RivalError::Misuse)?;
            Input::Text(text.to_owned())
        }
        RivalInputKind::F64 => Input::F64(unsafe { input.value.f64_value }),
        RivalInputKind::Bool => Input::Bool(unsafe { input.value.bool_value }),
        RivalInputKind::I64 => Input::from(unsafe { input.value.i64_value }),
        RivalInputKind::U64 => Input::from(unsafe { input.value.u64_value }),
        RivalInputKind::Mpfr => Input::Float(unsafe { copy_mpfr(input.value.mpfr_value) }?),
        RivalInputKind::Rational => {
            let value = unsafe { input.value.rational_value.as_ref() }.ok_or(RivalError::Misuse)?;
            if value.denominator == 0 {
                return Err(RivalError::Misuse);
            }
            Input::Rational(Rational::from((value.numerator, value.denominator)))
        }
    })
}

fn write_analysis(
    failure: &Ival,
    converged: bool,
    hints: Vec<Hint>,
    out_analysis: &mut RivalAnalysis,
    out_converged: Option<&mut bool>,
    out_hints: Option<&mut *mut RivalHints>,
) {
    *out_analysis = if !failure.lo().is_zero() {
        RivalAnalysis::Invalid
    } else if !failure.hi().is_zero() {
        RivalAnalysis::MaybeInvalid
    } else {
        RivalAnalysis::Valid
    };
    if let Some(out_converged) = out_converged {
        *out_converged = converged;
    }
    if let Some(out_hints) = out_hints {
        *out_hints = Box::into_raw(Box::new(RivalHints { hints }));
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, TryFromPrimitive)]
pub enum RivalOutputPolicy {
    RequireAll = 0,
    AllowPartial = 1,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RivalAnalysis {
    Valid = 0,
    MaybeInvalid = 1,
    Invalid = 2,
}

fn output_policy(code: OutputPolicyCode) -> Result<OutputPolicy, RivalError> {
    Ok(match RivalOutputPolicy::try_from(code)? {
        RivalOutputPolicy::RequireAll => OutputPolicy::RequireAll,
        RivalOutputPolicy::AllowPartial => OutputPolicy::AllowPartial,
    })
}

unsafe fn machine_hints<'a>(
    machine: &RivalMachine,
    hints: *const RivalHints,
) -> Result<Option<&'a [Hint]>, RivalError> {
    match unsafe { hints.as_ref() } {
        Some(hints) if hints.hints.len() != machine.machine.instruction_count() => {
            Err(RivalError::Misuse)
        }
        hints => Ok(hints.map(|hints| hints.hints.as_slice())),
    }
}

// Include target-format overflow in the same policy as domain-invalid outputs.
fn invalid_outputs(
    outputs: &[Ival],
    disc: &RivalDiscretization,
    policy: OutputPolicy,
) -> Result<Vec<bool>, RivalError> {
    let invalid: Vec<bool> = outputs
        .iter()
        .enumerate()
        .map(|(i, val)| val.error_flags().total() || disc.invalid_output(i, val.lo()))
        .collect();
    let reject = match policy {
        OutputPolicy::RequireAll => invalid.iter().any(|&bad| bad),
        OutputPolicy::AllowPartial => !invalid.is_empty() && invalid.iter().all(|&bad| bad),
    };
    if reject {
        Err(RivalError::InvalidInput)
    } else {
        Ok(invalid)
    }
}

fn write_outputs(
    machine: &mut RivalMachine,
    outputs: &[Ival],
    policy: OutputPolicy,
    out: &mut [mpfr_srcptr],
) -> Result<(), RivalError> {
    let invalid = invalid_outputs(outputs, machine.machine.discretization(), policy)?;
    machine.mpfr_outputs = outputs
        .iter()
        .zip(invalid)
        .map(|(val, invalid)| {
            if invalid {
                Float::with_val(2, rug::float::Special::Nan)
            } else {
                val.lo().clone()
            }
        })
        .collect();
    for (slot, value) in out.iter_mut().zip(&machine.mpfr_outputs) {
        *slot = value.as_raw();
    }
    Ok(())
}

fn write_f64_outputs(
    outputs: &[Ival],
    disc: &RivalDiscretization,
    policy: OutputPolicy,
    out: &mut [f64],
) -> Result<(), RivalError> {
    let invalid = invalid_outputs(outputs, disc, policy)?;
    for (i, ((slot, val), invalid)) in out.iter_mut().zip(outputs).zip(invalid).enumerate() {
        *slot = if invalid {
            f64::NAN
        } else {
            disc.convert(i, val.lo()).to_f64()
        };
    }
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rival_machine_new(
    builder: *const RivalExprBuilder,
    expr_handles: *const RivalExpr,
    types: *const DiscTypeCode,
    n_exprs: usize,
    options: *const RivalMachineOptions,
    out: *mut *mut RivalMachine,
) -> RivalError {
    status(|| {
        let builder = unsafe { builder.as_ref() }.ok_or(RivalError::Misuse)?;
        let out = unsafe { out.as_mut() }.ok_or(RivalError::Misuse)?;
        let handles = unsafe { c_slice(expr_handles, n_exprs)? };
        let types = unsafe { c_slice(types, n_exprs)? };
        let defaults = RivalMachineOptions::default();
        let options = unsafe { options.as_ref() }.unwrap_or(&defaults);

        let types = types
            .iter()
            .map(|&code| RivalDiscType::try_from(code))
            .collect::<Result<Vec<_>, _>>()?;
        let outputs = builder.outputs(handles).ok_or(RivalError::Misuse)?;

        let n_vars = builder.expressions.argument_count();
        let disc = RivalDiscretization::new(types, options.target_precision());
        let machine = options
            .configure(MachineBuilder::new(disc))
            .build(&builder.expressions, &outputs);
        let instruction_names = InstructionNames::new(&machine.instruction_names());

        let machine = Box::new(RivalMachine {
            machine,
            mpfr_outputs: Vec::new(),
            instruction_names,
            n_vars,
            n_exprs,
        });
        *out = Box::into_raw(machine);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rival_machine_free(machine: *mut RivalMachine) {
    if !machine.is_null() {
        unsafe { drop(Box::from_raw(machine)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rival_hints_free(hints: *mut RivalHints) {
    if !hints.is_null() {
        unsafe { drop(Box::from_raw(hints)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rival_machine_instruction_count(machine: *const RivalMachine) -> usize {
    unsafe { machine.as_ref() }.map_or(0, |machine| machine.machine.instruction_count())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rival_machine_var_count(machine: *const RivalMachine) -> usize {
    unsafe { machine.as_ref() }.map_or(0, |machine| machine.n_vars)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rival_machine_expr_count(machine: *const RivalMachine) -> usize {
    unsafe { machine.as_ref() }.map_or(0, |machine| machine.n_exprs)
}

/// Apply MPFR point inputs. Adaptive evaluation stops when refinement cannot progress.
/// Outputs are borrowed working-precision endpoints, not converted target values.
/// Convert them to the chosen format with nearest, ties-to-even rounding.
/// I64 overflow is invalid under the selected output policy; partial invalid
/// outputs are NaN. Pointers remain valid until the next apply call or free.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rival_machine_apply_mpfr_to_mpfr(
    machine: *mut RivalMachine,
    args: *const mpfr_srcptr,
    n_args: usize,
    hints: *const RivalHints,
    policy: OutputPolicyCode,
    out: *mut mpfr_srcptr,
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

        let inputs: Vec<Input> = args
            .iter()
            .map(|&ptr| unsafe { copy_mpfr(ptr).map(Input::from) })
            .collect::<Result<_, _>>()?;
        let outputs = machine.machine.apply(&inputs, hints, policy)?;
        write_outputs(machine, &outputs, policy, out)?;
        Ok(())
    })
}

/// Apply typed point values. Text inputs are parsed by Rust at each
/// instruction's working precision. Output endpoints and I64 overflow follow
/// the same contract as `rival_machine_apply_mpfr_to_mpfr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rival_machine_apply_any_to_mpfr(
    machine: *mut RivalMachine,
    args: *const RivalInput,
    n_args: usize,
    hints: *const RivalHints,
    policy: OutputPolicyCode,
    out: *mut mpfr_srcptr,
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
            .map(|input| unsafe { parse_input(input) })
            .collect::<Result<Vec<_>, _>>()?;
        let outputs = machine.machine.apply(&inputs, hints, policy)?;
        write_outputs(machine, &outputs, policy, out)?;
        Ok(())
    })
}

/// Apply binary64 inputs and return full-working-precision MPFR endpoints.
/// Output pointers are borrowed from the machine, as with `rival_machine_apply_any_to_mpfr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rival_machine_apply_f64_to_mpfr(
    machine: *mut RivalMachine,
    args: *const f64,
    n_args: usize,
    hints: *const RivalHints,
    policy: OutputPolicyCode,
    out: *mut mpfr_srcptr,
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

        let inputs: Vec<Input> = args.iter().copied().map(Input::from).collect();
        let outputs = machine.machine.apply(&inputs, hints, policy)?;
        write_outputs(machine, &outputs, policy, out)?;
        Ok(())
    })
}

/// Apply binary64 point inputs, converting results to the selected discretization
/// and then to binary64. I64 results beyond 53 significant bits may lose precision
/// in this transport; use an MPFR-returning entrypoint for exact I64 extraction.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rival_machine_apply_f64_to_f64(
    machine: *mut RivalMachine,
    args: *const f64,
    n_args: usize,
    hints: *const RivalHints,
    policy: OutputPolicyCode,
    out: *mut f64,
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

        let inputs: Vec<Input> = args.iter().copied().map(Input::from).collect();
        let outputs = machine.machine.apply(&inputs, hints, policy)?;
        write_f64_outputs(&outputs, machine.machine.discretization(), policy, out)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rival_machine_analyze_mpfr(
    machine: *mut RivalMachine,
    rect: *const mpfr_srcptr,
    n_args: usize,
    hints: *const RivalHints,
    policy: OutputPolicyCode,
    out_analysis: *mut RivalAnalysis,
    out_converged: *mut bool,
    out_hints: *mut *mut RivalHints,
) -> RivalError {
    status(|| {
        let machine = unsafe { machine.as_mut() }.ok_or(RivalError::Misuse)?;
        let out_analysis = unsafe { out_analysis.as_mut() }.ok_or(RivalError::Misuse)?;
        let out_converged = unsafe { out_converged.as_mut() };
        let out_hints = unsafe { out_hints.as_mut() };
        if n_args != machine.n_vars {
            return Err(RivalError::Misuse);
        }
        let policy = output_policy(policy)?;
        let hints = unsafe { machine_hints(machine, hints)? };
        let rect = unsafe { c_slice(rect, 2 * n_args)? };

        let bounds = rect
            .chunks_exact(2)
            .map(|pair| {
                let lo = unsafe { copy_mpfr(pair[0])? };
                let hi = unsafe { copy_mpfr(pair[1])? };
                Ok(Input::from(InputRange::new(lo, hi)))
            })
            .collect::<Result<Vec<_>, RivalError>>()?;
        let (failure, hints, converged) =
            machine.machine.analyze_with_hints(&bounds, hints, policy)?;

        write_analysis(
            &failure,
            converged,
            hints,
            out_analysis,
            out_converged,
            out_hints,
        );
        Ok(())
    })
}

/// Analyze typed bounds supplied as `[lo0, hi0, lo1, hi1, ...]`.
/// Text values are parsed as exact decimal or integer-fraction numerals. Other
/// kinds carry native f64, bool, integer, or MPFR values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rival_machine_analyze(
    machine: *mut RivalMachine,
    bounds: *const RivalInput,
    n_args: usize,
    hints: *const RivalHints,
    policy: OutputPolicyCode,
    out_analysis: *mut RivalAnalysis,
    out_converged: *mut bool,
    out_hints: *mut *mut RivalHints,
) -> RivalError {
    status(|| {
        let machine = unsafe { machine.as_mut() }.ok_or(RivalError::Misuse)?;
        let out_analysis = unsafe { out_analysis.as_mut() }.ok_or(RivalError::Misuse)?;
        let out_converged = unsafe { out_converged.as_mut() };
        let out_hints = unsafe { out_hints.as_mut() };
        if n_args != machine.n_vars {
            return Err(RivalError::Misuse);
        }
        let policy = output_policy(policy)?;
        let hints = unsafe { machine_hints(machine, hints)? };
        let n_bounds = n_args.checked_mul(2).ok_or(RivalError::Misuse)?;
        let bounds = unsafe { c_slice(bounds, n_bounds)? };
        let bounds = bounds
            .chunks_exact(2)
            .map(|pair| unsafe {
                Ok(Input::from(InputRange::new(
                    parse_input(&pair[0])?,
                    parse_input(&pair[1])?,
                )))
            })
            .collect::<Result<Vec<_>, RivalError>>()?;
        let (failure, hints, converged) =
            machine.machine.analyze_with_hints(&bounds, hints, policy)?;
        write_analysis(
            &failure,
            converged,
            hints,
            out_analysis,
            out_converged,
            out_hints,
        );
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rival_machine_analyze_f64(
    machine: *mut RivalMachine,
    bounds: *const f64,
    n_args: usize,
    hints: *const RivalHints,
    policy: OutputPolicyCode,
    out_analysis: *mut RivalAnalysis,
    out_converged: *mut bool,
    out_hints: *mut *mut RivalHints,
) -> RivalError {
    status(|| {
        let machine = unsafe { machine.as_mut() }.ok_or(RivalError::Misuse)?;
        let out_analysis = unsafe { out_analysis.as_mut() }.ok_or(RivalError::Misuse)?;
        let out_converged = unsafe { out_converged.as_mut() };
        let out_hints = unsafe { out_hints.as_mut() };
        if n_args != machine.n_vars {
            return Err(RivalError::Misuse);
        }
        let policy = output_policy(policy)?;
        let hints = unsafe { machine_hints(machine, hints)? };
        let n_bounds = n_args.checked_mul(2).ok_or(RivalError::Misuse)?;
        let bounds = unsafe { c_slice(bounds, n_bounds)? };
        let bounds: Vec<Input> = bounds
            .chunks_exact(2)
            .map(|pair| Input::from(InputRange::new(pair[0], pair[1])))
            .collect();
        let (failure, hints, converged) =
            machine.machine.analyze_with_hints(&bounds, hints, policy)?;
        write_analysis(
            &failure,
            converged,
            hints,
            out_analysis,
            out_converged,
            out_hints,
        );
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{rival_expr_builder_free, rival_expr_builder_new, rival_expr_var};
    use std::ffi::CString;
    use std::ptr::{null, null_mut};

    struct TestMachine(*mut RivalMachine);
    impl TestMachine {
        fn new(types: &[RivalDiscType]) -> Self {
            let names: Vec<_> = (0..types.len())
                .map(|i| CString::new(format!("x{i}")).unwrap())
                .collect();
            let ptrs: Vec<_> = names.iter().map(|name| name.as_ptr()).collect();
            let mut builder = null_mut();
            let mut machine = null_mut();
            unsafe {
                assert_eq!(
                    rival_expr_builder_new(ptrs.as_ptr(), ptrs.len(), &mut builder),
                    RivalError::Ok
                );
                let handles: Vec<_> = ptrs
                    .iter()
                    .map(|&name| rival_expr_var(builder, name))
                    .collect();
                let codes: Vec<_> = types.iter().map(|&ty| ty as u32).collect();
                assert_eq!(
                    rival_machine_new(
                        builder,
                        handles.as_ptr(),
                        codes.as_ptr(),
                        codes.len(),
                        null(),
                        &mut machine
                    ),
                    RivalError::Ok
                );
                rival_expr_builder_free(builder);
            }
            Self(machine)
        }

        fn apply(&self, values: &[&str], policy: u32) -> Result<Vec<Float>, RivalError> {
            let text: Vec<_> = values.iter().map(|s| CString::new(*s).unwrap()).collect();
            let inputs: Vec<_> = text
                .iter()
                .map(|s| RivalInput {
                    kind: RivalInputKind::Text as u32,
                    value: RivalInputValue { text: s.as_ptr() },
                })
                .collect();
            let mut out = vec![null(); values.len()];
            unsafe {
                let status = rival_machine_apply_any_to_mpfr(
                    self.0,
                    inputs.as_ptr(),
                    inputs.len(),
                    null(),
                    policy,
                    out.as_mut_ptr(),
                    out.len(),
                );
                if status != RivalError::Ok {
                    return Err(status);
                }
                out.into_iter().map(|p| copy_mpfr(p)).collect()
            }
        }
    }
    impl Drop for TestMachine {
        fn drop(&mut self) {
            unsafe { rival_machine_free(self.0) };
        }
    }

    #[test]
    fn integer_ffi_rounding_and_overflow() {
        let machine = TestMachine::new(&[RivalDiscType::I64]);
        let disc = RivalDiscretization::new(vec![RivalDiscType::I64], 53);
        for (text, expected) in [
            ("1.5", 2),
            ("2.5", 2),
            ("-1.5", -2),
            ("9223372036854775807", i64::MAX),
            ("-9223372036854775808", i64::MIN),
            ("9223372036854775807.25", i64::MAX),
            ("-9223372036854775808.5", i64::MIN),
        ] {
            let out = machine.apply(&[text], 0).unwrap();
            assert_eq!(disc.convert(0, &out[0]), expected, "{text}");
        }
        for text in [
            "9223372036854775807.5",
            "9223372036854775808",
            "-9223372036854775808.75",
            "1e1000",
            "-1e1000",
        ] {
            for policy in [0, 1] {
                assert_eq!(
                    machine.apply(&[text], policy),
                    Err(RivalError::InvalidInput),
                    "{text}"
                );
            }
        }
    }

    #[test]
    fn mixed_formats_and_partial_overflow() {
        let types = [
            RivalDiscType::F64,
            RivalDiscType::F32,
            RivalDiscType::Bool,
            RivalDiscType::I64,
        ];
        let machine = TestMachine::new(&types);
        let disc = RivalDiscretization::new(types.to_vec(), 53);
        let values = ["16777217", "16777217", "true", "9007199254740993"];
        let out = machine.apply(&values, 0).unwrap();
        for (i, expected) in [16777217i64, 16777216, 1, 9007199254740993]
            .into_iter()
            .enumerate()
        {
            assert_eq!(disc.convert(i, &out[i]), expected);
        }
        let values = ["1", "2", "true", "9223372036854775808"];
        assert_eq!(machine.apply(&values, 0), Err(RivalError::InvalidInput));
        let out = machine.apply(&values, 1).unwrap();
        assert_eq!(out[0], 1);
        assert!(out[3].is_nan());
    }

    #[test]
    fn homogeneous_entrypoints_check_overflow() {
        let machine = TestMachine::new(&[RivalDiscType::I64]);
        unsafe {
            let arg = 2f64.powi(63);
            let mut out = null();
            assert_eq!(
                rival_machine_apply_f64_to_mpfr(machine.0, &arg, 1, null(), 0, &mut out, 1),
                RivalError::InvalidInput
            );
            let value = Float::with_val(100, arg);
            let ptr = value.as_raw();
            assert_eq!(
                rival_machine_apply_mpfr_to_mpfr(machine.0, &ptr, 1, null(), 0, &mut out, 1),
                RivalError::InvalidInput
            );
            let mut output = 0.;
            assert_eq!(
                rival_machine_apply_f64_to_f64(machine.0, &arg, 1, null(), 0, &mut output, 1),
                RivalError::InvalidInput
            );
            let arg = 2.5;
            assert_eq!(
                rival_machine_apply_f64_to_f64(machine.0, &arg, 1, null(), 0, &mut output, 1),
                RivalError::Ok
            );
            assert_eq!(output, 2.);
        }
    }
}
