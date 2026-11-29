"""ctypes interface and Python expression compiler for the Rival C ABI."""

from __future__ import annotations

import ast
import ctypes as C
import ctypes.util
from enum import IntEnum
import math
import keyword
from dataclasses import dataclass
import os
import platform
import warnings
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

ABI_VERSION = 4
INVALID_EXPR = 0xFFFFFFFF


class UnaryOp(IntEnum):
    NEG = 0
    FABS = 1
    SQRT = 2
    CBRT = 3
    POW2 = 4
    EXP = 5
    EXP2 = 6
    EXPM1 = 7
    LOG = 8
    LOG2 = 9
    LOG10 = 10
    LOG1P = 11
    LOGB = 12
    SIN = 13
    COS = 14
    TAN = 15
    ASIN = 16
    ACOS = 17
    ATAN = 18
    SINH = 19
    COSH = 20
    TANH = 21
    ASINH = 22
    ACOSH = 23
    ATANH = 24
    ERF = 25
    ERFC = 26
    LGAMMA = 27
    TGAMMA = 28
    RINT = 29
    ROUND = 30
    CEIL = 31
    FLOOR = 32
    TRUNC = 33
    NOT = 34
    ERROR = 36


class BinaryOp(IntEnum):
    ADD = 0
    SUB = 1
    MUL = 2
    DIV = 3
    POW = 4
    HYPOT = 5
    FMIN = 6
    FMAX = 7
    FDIM = 8
    COPYSIGN = 9
    FMOD = 10
    REMAINDER = 11
    ATAN2 = 12
    AND = 13
    OR = 14
    EQ = 15
    NE = 16
    LT = 17
    LE = 18
    GT = 19
    GE = 20


class TernaryOp(IntEnum):
    FMA = 0
    IF = 1


class DiscType(IntEnum):
    BOOL = 0
    F32 = 1
    F64 = 2
    BF70 = 3


class OutputPolicy(IntEnum):
    REQUIRE_ALL = 0
    ALLOW_PARTIAL = 1


class RivalError(RuntimeError):
    """Base class for errors returned by the native Rival library."""


class InvalidInputError(RivalError):
    """The expression is invalid for the supplied point."""


class UnsamplableError(RivalError):
    """Rival could not determine a result within the configured limits."""


class MisuseError(RivalError):
    """The native API rejected an invalid call or handle."""


class ABIError(ImportError):
    """The native library is missing or has an incompatible ABI."""


_ERRORS = {-1: InvalidInputError, -2: UnsamplableError, -3: MisuseError}


def _library_path() -> Path:
    system = platform.system()
    machine = platform.machine().lower()
    arch = {"amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64"}.get(machine, machine)
    if system == "Windows":
        subdir, filename = f"{arch}-windows", "rival3_ffi.dll"
    elif system == "Darwin":
        subdir, filename = f"{arch}-apple-darwin", "librival3_ffi.dylib"
    else:
        subdir, filename = f"{arch}-unknown-linux-gnu", "librival3_ffi.so"
    packaged = Path(__file__).parent / "private" / "native" / subdir / filename
    if packaged.is_file():
        return packaged
    # Editable installs import directly from the source tree. The setup build
    # compiles the Rust library into the repository's Cargo target directory,
    # rather than copying it into the source package as it does for wheels.
    source_root = Path(__file__).resolve().parents[2]
    for profile in ("release", "debug"):
        built = source_root / "rival3-ffi" / "target" / profile / filename
        if built.is_file():
            return built
    env_path = os.environ.get("RIVAL3_LIBRARY")
    if env_path:
        return Path(env_path)
    raise ABIError(f"Rival native library not found for {system} {arch}; looked for {packaged}")


try:
    _lib = C.CDLL(str(_library_path()))
except OSError as exc:
    raise ABIError(f"Could not load Rival native library: {exc}") from exc


def _fn(name: str, restype, argtypes):
    try:
        fn = getattr(_lib, name)
    except AttributeError as exc:
        raise ABIError(f"Native Rival library is missing required symbol {name}; rebuild rival3-ffi") from exc
    fn.restype = restype
    fn.argtypes = argtypes
    return fn


_voidp = C.c_void_p
_size = C.c_size_t
_u32 = C.c_uint32
_i32 = C.c_int32
_charp = C.c_char_p


class _InputKind(IntEnum):
    TEXT = 0
    F64 = 1
    BOOL = 2
    I64 = 3
    U64 = 4
    MPFR = 5
    RATIONAL = 6


class _RivalRational(C.Structure):
    _fields_ = [("numerator", C.c_int64), ("denominator", C.c_uint64)]


class MPFRPointer:
    """Borrow an initialized MPFR value, retaining its owner without freeing it.

    The caller must keep the value valid for every apply call. The wrapper
    cannot verify that the pointer addresses a valid, ABI-compatible MPFR value.
    """

    def __init__(self, pointer, *, owner):
        if not isinstance(pointer, (C.c_void_p, C._Pointer)):
            raise TypeError("pointer must be a ctypes pointer or c_void_p")
        if not pointer:
            raise ValueError("MPFR pointer must not be null")
        if owner is None:
            raise TypeError("owner must retain the initialized MPFR value")
        self._pointer = pointer
        self._owner = owner


class _InputValue(C.Union):
    _fields_ = [("text", _charp), ("f64_value", C.c_double),
                ("bool_value", C.c_bool), ("i64_value", C.c_int64),
                ("u64_value", C.c_uint64), ("mpfr_value", _voidp),
                ("rational_value", _voidp)]


class _RivalInput(C.Structure):
    _fields_ = [("kind", _u32), ("value", _InputValue)]


class _Execution(C.Structure):
    _fields_ = [("instruction_idx", _i32), ("precision", _u32),
                ("time_ms", C.c_double), ("iteration", _u32)]
_version = _fn("rival_version", _u32, [])

if _version() != ABI_VERSION:
    raise ABIError(f"Rival ABI mismatch: expected {ABI_VERSION}, got {_version()}")

_builder_new = _fn("rival_expr_builder_new", _i32, [C.POINTER(_charp), _size, C.POINTER(_voidp)])
_builder_free = _fn("rival_expr_builder_free", None, [_voidp])
_expr_var = _fn("rival_expr_var", _u32, [_voidp, _charp])
_expr_f64 = _fn("rival_expr_f64", _u32, [_voidp, C.c_double])
_expr_bigint = _fn("rival_expr_bigint", _u32, [_voidp, _charp])
_expr_bigrational = _fn("rival_expr_bigrational", _u32, [_voidp, _charp, _charp])
_expr_pi = _fn("rival_expr_pi", _u32, [_voidp])
_expr_e = _fn("rival_expr_e", _u32, [_voidp])
_expr_inf = _fn("rival_expr_infinity", _u32, [_voidp])
_expr_unary = _fn("rival_expr_unary", _u32, [_voidp, _u32, _u32])
_expr_binary = _fn("rival_expr_binary", _u32, [_voidp, _u32, _u32, _u32])
_expr_ternary = _fn("rival_expr_ternary", _u32, [_voidp, _u32, _u32, _u32, _u32])
_options_new = _fn("rival_machine_options_new", _i32, [C.POINTER(_voidp)])
_options_free = _fn("rival_machine_options_free", None, [_voidp])
_options_max_precision = _fn("rival_machine_options_set_max_precision", _i32, [_voidp, _u32])
_options_profile_capacity = _fn("rival_machine_options_set_profile_capacity", _i32, [_voidp, _size])
_machine_new = _fn("rival_machine_new", _i32, [_voidp, C.POINTER(_u32), C.POINTER(_u32), _size, _voidp, C.POINTER(_voidp)])
_machine_free = _fn("rival_machine_free", None, [_voidp])
# Typed inputs preserve exact Python integers and rational strings.
_apply_any = _fn("rival_machine_apply_any_to_mpfr", _i32, [_voidp, C.POINTER(_RivalInput), _size, _voidp, _u32, C.POINTER(_voidp), _size])
_mpfr = C.CDLL(C.util.find_library("mpfr") or "libmpfr.so")
_mpfr_get_d = _mpfr.mpfr_get_d
_mpfr_get_d.argtypes = [_voidp, C.c_int]
_mpfr_get_d.restype = C.c_double
_mpfr_zero_p = _mpfr.mpfr_zero_p
_mpfr_zero_p.argtypes = [_voidp]
_mpfr_zero_p.restype = C.c_int
_mpfr_number_p = _mpfr.mpfr_number_p
_mpfr_number_p.argtypes = [_voidp]
_mpfr_number_p.restype = C.c_int
_mpfr_get_prec = _mpfr.mpfr_get_prec
_mpfr_get_prec.argtypes = [_voidp]
_mpfr_get_prec.restype = C.c_long
_mpfr_get_str = _mpfr.mpfr_get_str
_mpfr_get_str.argtypes = [_voidp, C.POINTER(C.c_long), C.c_int, C.c_size_t, _voidp, C.c_int]
_mpfr_get_str.restype = _voidp

def _mpfr_to_int(ptr) -> int:
    if not _mpfr_number_p(ptr):
        raise OverflowError("int64 output is NaN or infinite")
    precision = _mpfr_get_prec(ptr)
    exponent = C.c_long()
    digits = C.create_string_buffer(precision + 2)
    _mpfr_get_str(digits, C.byref(exponent), 2, precision, ptr, 0)
    text = digits.value.decode("ascii")
    negative = text.startswith("-")
    if negative:
        text = text[1:]
    significand = int(text, 2) if text else 0
    shift = exponent.value - len(text)
    if significand == 0:
        result = 0
    elif shift >= 0:
        if exponent.value > 64:
            raise OverflowError("rounded result is outside the int64 range")
        result = significand << shift
    else:
        right = -shift
        if right >= significand.bit_length() or significand & ((1 << right) - 1):
            raise RuntimeError("int64 output MPFR value is not integral")
        result = significand >> right
    if negative:
        result = -result
    if result < -(1 << 63) or result > (1 << 63) - 1:
        raise OverflowError("rounded result is outside the int64 range")
    return result
_set_profiling = _fn("rival_machine_set_profiling", _i32, [_voidp, C.c_bool])
_get_profiling = _fn("rival_machine_get_profiling", C.c_bool, [_voidp])
_profiler_reset = _fn("rival_machine_profiler_reset", _i32, [_voidp])
_profiler_executions = _fn("rival_machine_profiler_executions", _i32, [_voidp, C.POINTER(_Execution), _size, C.POINTER(_size)])
_instruction_names = _fn("rival_machine_instruction_names", _i32, [_voidp, C.POINTER(C.POINTER(_charp)), C.POINTER(_size)])
_iterations = _fn("rival_machine_iterations", _u32, [_voidp])
_bumps = _fn("rival_machine_bumps", _u32, [_voidp])


def _check(status: int) -> None:
    if status:
        error = _ERRORS.get(status, RivalError)
        raise error(f"Rival call failed with status {status}")


_UNARY = {
    "neg": UnaryOp.NEG, "fabs": UnaryOp.FABS, "abs": UnaryOp.FABS,
    "sqrt": UnaryOp.SQRT, "cbrt": UnaryOp.CBRT, "pow2": UnaryOp.POW2,
    "exp": UnaryOp.EXP, "exp2": UnaryOp.EXP2, "expm1": UnaryOp.EXPM1,
    "log": UnaryOp.LOG, "log2": UnaryOp.LOG2, "log10": UnaryOp.LOG10,
    "log1p": UnaryOp.LOG1P, "logb": UnaryOp.LOGB, "sin": UnaryOp.SIN,
    "cos": UnaryOp.COS, "tan": UnaryOp.TAN, "asin": UnaryOp.ASIN,
    "acos": UnaryOp.ACOS, "atan": UnaryOp.ATAN, "sinh": UnaryOp.SINH,
    "cosh": UnaryOp.COSH, "tanh": UnaryOp.TANH, "asinh": UnaryOp.ASINH,
    "acosh": UnaryOp.ACOSH, "atanh": UnaryOp.ATANH, "erf": UnaryOp.ERF,
    "erfc": UnaryOp.ERFC, "lgamma": UnaryOp.LGAMMA, "tgamma": UnaryOp.TGAMMA,
    "rint": UnaryOp.RINT, "round": UnaryOp.ROUND, "ceil": UnaryOp.CEIL,
    "floor": UnaryOp.FLOOR, "trunc": UnaryOp.TRUNC, "not": UnaryOp.NOT,
    "error": UnaryOp.ERROR,
}
_BINARY = {ast.Add: BinaryOp.ADD, ast.Sub: BinaryOp.SUB, ast.Mult: BinaryOp.MUL,
           ast.Div: BinaryOp.DIV, ast.Pow: BinaryOp.POW}
_CALLS = {name: (code, 1) for name, code in _UNARY.items()}
_CALLS.update({"pow": (BinaryOp.POW, 2), "hypot": (BinaryOp.HYPOT, 2),
               "fmin": (BinaryOp.FMIN, 2), "fmax": (BinaryOp.FMAX, 2),
               "fdim": (BinaryOp.FDIM, 2), "copysign": (BinaryOp.COPYSIGN, 2),
               "fmod": (BinaryOp.FMOD, 2), "remainder": (BinaryOp.REMAINDER, 2),
               "atan2": (BinaryOp.ATAN2, 2), "and": (BinaryOp.AND, 2),
               "or": (BinaryOp.OR, 2), "fma": (TernaryOp.FMA, 3)})
_COMPARE = {ast.Eq: BinaryOp.EQ, ast.NotEq: BinaryOp.NE, ast.Lt: BinaryOp.LT,
            ast.LtE: BinaryOp.LE, ast.Gt: BinaryOp.GT, ast.GtE: BinaryOp.GE}
_REAL_UNARY = {name for name, code in _UNARY.items() if code not in (UnaryOp.NOT, UnaryOp.ERROR)}
_REAL_BINARY = {"pow", "hypot", "fmin", "fmax", "fdim", "copysign", "fmod", "remainder", "atan2"}


# This function tries infer type of a variable given expected output type of an expression
def _infer_type(node: ast.AST, variables: dict[str, Optional[str]], expected: str) -> str:
    
    def require(actual: Optional[str], wanted: str, what: str) -> str:
        if actual != wanted:
            raise TypeError(f"{what} must be {wanted}, got {actual}")
        return wanted

    if isinstance(node, ast.Constant):
        actual = "bool" if isinstance(node.value, bool) else "real" if isinstance(node.value, (int, float)) else None
        if actual is None:
            raise ValueError("Only numeric and boolean literals are supported")
        return require(actual, expected, f"literal {node.value}")
    if isinstance(node, ast.Name):
        if node.id in {"PI", "E", "INF", "NAN"}:
            return require("real", expected, node.id)
        if node.id not in variables:
            raise ValueError(f"Variable {node.id!r} was not declared")
        if variables[node.id] is None:
            variables[node.id] = expected
        else:
            require(variables[node.id], expected, f"input {node.id!r}")
        return variables[node.id]
    if isinstance(node, ast.UnaryOp):
        wanted = "bool" if isinstance(node.op, ast.Not) else "real"
        if not isinstance(node.op, (ast.Not, ast.USub, ast.UAdd)):
            raise ValueError("Unsupported unary operator")
        require(expected, wanted, "unary expression")
        _infer_type(node.operand, variables, wanted)
        return wanted
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.BitXor):
            wanted, operand_type = "bool", "bool"
        elif type(node.op) in _BINARY:
            wanted, operand_type = "real", "real"
        else:
            raise ValueError("Unsupported binary operator")
        require(expected, wanted, "binary expression")
        _infer_type(node.left, variables, operand_type)
        _infer_type(node.right, variables, operand_type)
        return wanted
    if isinstance(node, ast.Compare):
        if not all(type(op) in _COMPARE for op in node.ops):
            raise ValueError("Unsupported comparison operator")
        require(expected, "bool", "comparison")
        _infer_type(node.left, variables, "real")
        for operand in node.comparators:
            _infer_type(operand, variables, "real")
        return "bool"
    if isinstance(node, ast.BoolOp):
        if not isinstance(node.op, (ast.And, ast.Or)):
            raise ValueError("Unsupported boolean operator")
        require(expected, "bool", "boolean expression")
        for value in node.values:
            _infer_type(value, variables, "bool")
        return "bool"
    if isinstance(node, ast.IfExp):
        _infer_type(node.test, variables, "bool")
        _infer_type(node.body, variables, expected)
        _infer_type(node.orelse, variables, expected)
        return expected
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name, args = node.func.id, node.args
        if name in _REAL_UNARY and len(args) == 1:
            wanted, arg_types = "real", ("real",)
        elif name == "not" and len(args) == 1:
            wanted, arg_types = "bool", ("bool",)
        elif name == "error" and len(args) == 1:
            wanted, arg_types = "bool", ("real",)
        elif name in _REAL_BINARY and len(args) == 2:
            wanted, arg_types = "real", ("real", "real")
        elif name in {"and", "or"} and len(args) == 2:
            wanted, arg_types = "bool", ("bool", "bool")
        elif name == "fma" and len(args) == 3:
            wanted, arg_types = "real", ("real", "real", "real")
        else:
            raise ValueError(f"Unsupported function or arity: {name}/{len(args)}")
        require(expected, wanted, name)
        for arg, arg_type in zip(args, arg_types):
            _infer_type(arg, variables, arg_type)
        return wanted
    raise ValueError(f"Unsupported expression: {ast.dump(node, include_attributes=False)}")


def _lower(node: ast.AST, builder: int, source: str) -> int:
    # boolean literal
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return _expr_f64(builder, 1.0 if node.value else 0.0)
    # This avoids Python roundings!
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if isinstance(node.value, int):
            return _expr_bigint(builder, str(node.value).encode())
        literal = ast.get_source_segment(source, node)
        if literal is None:
            raise ValueError("Could not recover numeric literal from expression")
        literal = literal.replace("_", "")
        exact = Fraction(Decimal(literal))
        return _expr_bigrational(builder, str(exact.numerator).encode(), str(exact.denominator).encode())
    if isinstance(node, ast.Name):
        constants = {"PI": _expr_pi, "E": _expr_e, "INF": _expr_inf}
        if node.id in constants:
            return constants[node.id](builder)
        if node.id == "NAN":
            return _expr_f64(builder, math.nan)
        return _expr_var(builder, node.id.encode())
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            return _expr_unary(builder, int(UnaryOp.NEG), _lower(node.operand, builder, source))
        if isinstance(node.op, ast.Not):
            return _expr_unary(builder, int(UnaryOp.NOT), _lower(node.operand, builder, source))
        if isinstance(node.op, ast.UAdd):
            return _lower(node.operand, builder, source)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        return _expr_binary(builder, int(_BINARY[type(node.op)]), _lower(node.left, builder, source), _lower(node.right, builder, source))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitXor):
        return _expr_binary(builder, int(BinaryOp.NE), _lower(node.left, builder, source), _lower(node.right, builder, source))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name = node.func.id
        if name in _CALLS:
            code, arity = _CALLS[name]
            if len(node.args) != arity:
                raise ValueError(f"{name} expects {arity} argument(s)")
            args = [_lower(arg, builder, source) for arg in node.args]
            if arity == 1:
                return _expr_unary(builder, int(code), args[0])
            return _expr_ternary(builder, int(code), *args) if arity == 3 else _expr_binary(builder, int(code), *args)
    if isinstance(node, ast.IfExp):
        return _expr_ternary(builder, int(TernaryOp.IF), _lower(node.test, builder, source), _lower(node.body, builder, source), _lower(node.orelse, builder, source))
    if isinstance(node, ast.Compare):
        result = None
        left = node.left
        for op, right in zip(node.ops, node.comparators):
            if type(op) not in _COMPARE:
                raise ValueError("Unsupported comparison operator")
            comparison = _expr_binary(builder, int(_COMPARE[type(op)]), _lower(left, builder, source), _lower(right, builder, source))
            result = comparison if result is None else _expr_binary(builder, int(BinaryOp.AND), result, comparison)
            left = right
        return result
    if isinstance(node, ast.BoolOp) and len(node.values) >= 2:
        code = BinaryOp.AND if isinstance(node.op, ast.And) else BinaryOp.OR
        result = _lower(node.values[0], builder, source)
        for value in node.values[1:]:
            result = _expr_binary(builder, int(code), result, _lower(value, builder, source))
        return result
    raise ValueError(f"Unsupported expression syntax: {ast.dump(node, include_attributes=False)}")


_MIN_I64 = -(1 << 63)
_MAX_I64 = (1 << 63) - 1
_MAX_U64 = (1 << 64) - 1


def _validate_input(value: object, expected: Optional[str], name: str) -> None:
    if expected == "bool" and not isinstance(value, bool):
        raise TypeError(f"Input {name!r} must be bool")
    if expected == "real" and isinstance(value, bool):
        raise TypeError(f"Input {name!r} must be a real input, not bool")
    if not isinstance(value, (bool, int, float, Fraction, str, MPFRPointer)):
        raise TypeError(f"Input {name!r} must be int, float, bool, Fraction, str, or MPFRPointer")


def _encode_input(value: object) -> tuple[_RivalInput, object]:
    """Return the ABI value and storage to retain through the native call."""
    def tagged(kind, **fields):
        return _RivalInput(kind, _InputValue(**fields)), None

    def text_input(text):
        if "\0" in text:
            raise ValueError("Input string contains an embedded NUL character")
        owner = text.encode("utf-8")
        return _RivalInput(_InputKind.TEXT, _InputValue(text=owner)), owner

    if isinstance(value, bool):
        return tagged(_InputKind.BOOL, bool_value=value)
    if isinstance(value, MPFRPointer):
        return _RivalInput(_InputKind.MPFR, _InputValue(mpfr_value=C.cast(value._pointer, _voidp))), value
    if isinstance(value, int):
        if _MIN_I64 <= value <= _MAX_I64:
            return tagged(_InputKind.I64, i64_value=value)
        if 0 <= value <= _MAX_U64:
            return tagged(_InputKind.U64, u64_value=value)
        return text_input(str(Decimal(value)))
    if isinstance(value, Fraction):
        numerator, denominator = value.numerator, value.denominator
        if _MIN_I64 <= numerator <= _MAX_I64 and 1 <= denominator <= _MAX_U64:
            owner = _RivalRational(numerator, denominator)
            return _RivalInput(_InputKind.RATIONAL, _InputValue(rational_value=C.cast(C.pointer(owner), _voidp))), owner
        return text_input(f"{Decimal(numerator)}/{Decimal(denominator)}")
    if isinstance(value, str):
        return text_input(value)
    if isinstance(value, float):
        return tagged(_InputKind.F64, f64_value=value)
    raise TypeError(f"Unsupported input type: {type(value).__name__}")


class Machine:
    """A compiled Rival expression set. Close it when finished."""

    def __init__(self, handle: int, variables: Sequence[str], input_types: Mapping[str, Optional[str]], discs: Sequence[str], roundings: Sequence[Optional[str]]):
        self._handle = handle
        self.variables = tuple(variables)
        self.input_types = dict(input_types)
        self.discs = tuple(discs)
        self.roundings = tuple(roundings)
        self.output_count = len(discs)

    def close(self) -> None:
        if self._handle:
            _machine_free(self._handle)
            self._handle = None

    def __enter__(self):
        if not self._handle:
            raise RuntimeError("Machine is closed")
        return self

    def __exit__(self, *_exc):
        self.close()

    def apply(self, *point: object):
        # Require every output to be valid and correctly rounded.
        policy = OutputPolicy.REQUIRE_ALL

        if not self._handle:
            raise RuntimeError("Machine is closed")
        if len(point) != len(self.variables):
            raise ValueError(f"Expected {len(self.variables)} input value(s) in variable order {self.variables}")

        for name, value in zip(self.variables, point):
            _validate_input(value, self.input_types[name], name)

        encoded = [_encode_input(value) for value in point]
        # Keep encoded alive: it owns text, rational storage, and MPFR owners.
        args = (_RivalInput * len(encoded))(*(item for item, owner in encoded))
        out = (_voidp * self.output_count)()
        _check(_apply_any(self._handle, args, len(args), None, int(policy), out, len(out)))
        mpfr_roundings = {"nearest": 0, "toward_zero": 1, "up": 2, "down": 3, "away_zero": 4}
        values = tuple(
            (not _mpfr_zero_p(ptr)) if typ == "bool" else _mpfr_to_int(ptr) if typ == "int64"
            else _mpfr_get_d(ptr, mpfr_roundings[rounding or "nearest"])
            for ptr, typ, rounding in zip(out, self.discs, self.roundings)
        )
        return values[0] if self.output_count == 1 else values

    @property
    def profiling_enabled(self) -> bool:
        return bool(_get_profiling(self._handle))

    @profiling_enabled.setter
    def profiling_enabled(self, enabled: bool) -> None:
        _check(_set_profiling(self._handle, bool(enabled)))

    @property
    def profiling_info(self) -> list[dict[str, object]]:
        """Return a snapshot of recorded instruction executions."""
        names_ptr = C.POINTER(_charp)()
        name_count = _size()
        _check(_instruction_names(self._handle, C.byref(names_ptr), C.byref(name_count)))
        names = [names_ptr[i].decode("utf-8") for i in range(name_count.value)]

        count = _size()
        _check(_profiler_executions(self._handle, None, 0, C.byref(count)))
        records = (_Execution * count.value)()
        _check(_profiler_executions(self._handle, records, len(records), C.byref(count)))
        return [
            {"instruction": names[record.instruction_idx],
             "precision": record.precision,
             "time_ms": record.time_ms,
             "iteration": record.iteration}
            for record in records[:count.value]
        ]

    def reset_profiling(self) -> None:
        """Clear recorded instruction executions."""
        _check(_profiler_reset(self._handle))

    


@dataclass(frozen=True, init=False)
class Var:
    """A named input with logical type 'real' or 'bool'."""

    name: str
    type: str

    def __init__(self, name: str, *, type: str):
        if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
            raise ValueError("Variable names must be Python identifiers, excluding keywords")
        if name in {"PI", "E", "INF", "NAN"}:
            raise ValueError(f"Variable name {name!r} is reserved for a constant")
        if type not in ("real", "bool"):
            raise ValueError("Variable type must be 'real' or 'bool'")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "type", type)


@dataclass(frozen=True, init=False)
class Expr:
    """An expression with float64, int64, or boolean output."""

    expr: str
    format: str
    rounding: Optional[str]

    def __init__(self, expr: str, *, format: str, rounding: Optional[str] = None):
        if not isinstance(expr, str):
            raise TypeError("Expression must be a string")
        if format not in ("float64", "bool", "int64"):
            raise ValueError("Output format must be 'float64', 'int64', or 'bool'")
        if format == "bool":
            if rounding is not None:
                raise ValueError("Boolean outputs do not support rounding")
        else:
            if rounding is None:
                rounding = "nearest"
            if rounding not in ("nearest", "up", "down", "toward_zero", "away_zero"):
                raise ValueError("rounding must be 'nearest', 'up', 'down', 'toward_zero', or 'away_zero'")
        object.__setattr__(self, "expr", expr)
        object.__setattr__(self, "format", format)
        object.__setattr__(self, "rounding", rounding)


def compile(*, vars: list[Var], exprs: list[Expr], max_precision: int = 10000, profile_capacity: int = 10000) -> Machine:
    """Compile typed inputs and output specifications, in their supplied order."""
    if not isinstance(vars, list) or not isinstance(exprs, list):
        raise TypeError("vars and exprs must be lists")
    if any(not isinstance(var, Var) for var in vars):
        raise TypeError("Every variable must be a Var")
    if any(not isinstance(expr, Expr) for expr in exprs):
        raise TypeError("Every expression must be an Expr")
    variables = tuple(var.name for var in vars)
    if not exprs:
        raise ValueError("Provide at least one expression")
    seen_variables = set()
    for var in vars:
        if var.name in seen_variables:
            raise ValueError(f"Variable name {var.name!r} is declared more than once")
        seen_variables.add(var.name)
    expressions = [expr.expr for expr in exprs]
    discs = [expr.format for expr in exprs]
    parsed = []
    for index, source in enumerate(expressions):
        try:
            parsed.append(ast.parse(source, mode="eval").body)
        except SyntaxError as exc:
            raise SyntaxError(
                f"Invalid output expression #{index + 1} {source!r}: {exc.msg}"
                + (f" (line {exc.lineno}, column {exc.offset})" if exc.lineno else "")
            ) from exc
    disc_types = {"bool": DiscType.BOOL, "float64": DiscType.F64, "int64": DiscType.BF70}
    itypes = {var.name: var.type for var in vars}
    for index, (tree, disc, source) in enumerate(zip(parsed, discs, expressions), start=1):
        try:
            _infer_type(tree, itypes, "bool" if disc == "bool" else "real")
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"Invalid output expression #{index} {source!r}: {exc}") from exc

    names = (_charp * len(variables))(*(v.encode() for v in variables))
    builder = _voidp()
    _check(_builder_new(names, len(names), C.byref(builder)))
    options = _voidp()
    machine = _voidp()
    try:
        handles = []
        for index, (tree, source) in enumerate(zip(parsed, expressions), start=1):
            try:
                handles.append(_lower(tree, builder, source))
            except (TypeError, ValueError, ArithmeticError) as exc:
                raise type(exc)(f"Could not compile output expression #{index} {source!r}: {exc}") from exc
        rounded_handles = []
        for expr, handle in zip(exprs, handles):
            if expr.format != "int64":
                rounded_handles.append(handle)
            elif expr.rounding == "nearest":
                rounded_handles.append(_expr_unary(builder, int(UnaryOp.ROUND), handle))
            elif expr.rounding == "toward_zero":
                rounded_handles.append(_expr_unary(builder, int(UnaryOp.TRUNC), handle))
            elif expr.rounding == "up":
                rounded_handles.append(_expr_unary(builder, int(UnaryOp.CEIL), handle))
            elif expr.rounding == "down":
                rounded_handles.append(_expr_unary(builder, int(UnaryOp.FLOOR), handle))
            else:  # away_zero = ceil(x) for x >= 0, floor(x) otherwise.
                zero = _expr_f64(builder, 0.0)
                nonnegative = _expr_binary(builder, int(BinaryOp.GE), handle, zero)
                up = _expr_unary(builder, int(UnaryOp.CEIL), handle)
                down = _expr_unary(builder, int(UnaryOp.FLOOR), handle)
                rounded_handles.append(
                    _expr_ternary(builder, int(TernaryOp.IF), nonnegative, up, down)
                )
        handles = rounded_handles
        if any(handle == INVALID_EXPR for handle in handles):
            raise ValueError("Could not compile expression")
        _check(_options_new(C.byref(options)))
        _check(_options_max_precision(options, max_precision))
        _check(_options_profile_capacity(options, profile_capacity))
        handle_array = (_u32 * len(handles))(*handles)
        round_groups = {"nearest": 0, "up": 1, "down": 2, "toward_zero": 3, "away_zero": 4}
        types = (_u32 * len(handles))(*( 
            int(disc_types[expr.format]) if expr.format == "bool" or expr.rounding == "nearest"
            else 4 + 3 * (round_groups[expr.rounding] - 1) + int(disc_types[expr.format]) - 1
            for expr in exprs
        ))
        _check(_machine_new(builder, handle_array, types, len(handles), options, C.byref(machine)))
        used_variables = {
            node.id
            for tree in parsed
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and node.id in itypes
        }
        unused_variables = [name for name in variables if name not in used_variables]
        if unused_variables:
            names = ", ".join(repr(name) for name in unused_variables)
            warnings.warn(
                f"Declared variable(s) {names} are not used by any output expression; "
                "values must still be supplied to Machine.apply()",
                UserWarning,
                stacklevel=2,
            )
        return Machine(machine.value, variables, itypes, discs, [expr.rounding for expr in exprs])
    finally:
        if options:
            _options_free(options)
        _builder_free(builder)
