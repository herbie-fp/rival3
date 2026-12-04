# Rival 3 for Python

Python bindings to Rival 3. Expressions are written as Python-like strings and
compiled to a reusable machine:

```python
from rival3 import Expr, Var, compile

with compile(
    vars=[
        Var("x", type="real"),
        Var("y", type="real"),
        Var("enabled", type="bool"),
    ],
    exprs=[
        Expr("x + y if enabled else x", format="float64", rounding="nearest"),
        Expr("x > y", format="bool"),
    ],
) as machine:
    result = machine.apply(2, 3, True)  # (5.0, False)
```

`compile` takes keyword-only `vars` and `exprs` lists. Arguments to `apply`
follow the order of `vars`; results follow the order of `exprs`. One expression
returns a scalar; multiple expressions return a tuple.

`Var` requires a unique name and an explicit `type="real"` or `type="bool"`.
These are logical types, independent of the numeric representation supplied to
`apply`. Operations are checked against declared types at compilation, including
bare variables and boolean conditions. Runtime inputs are checked against the
same declarations, even for unused variables.

`Expr` requires an expression string and `format="float64"`, `format="bool"` or `format="int"`.
Numeric outputs default to `rounding="nearest"` (ties to even). Both `float64`
and `int64` outputs accept the same modes: `nearest`, `up`, `down`,
`toward_zero`, and `away_zero`. Omit rounding for boolean outputs; specifying
one raises `ValueError`.

Real inputs accept Python `int`, `float`, `fractions.Fraction`, and `str`;
boolean inputs require `bool`. Inputs can be mixed in one call.

Integers and fractions retain their exact values. Small integers and fractions
use native FFI fields; larger values use exact text without rounding to float.
Python floats preserve their existing binary values. For example:

```python
from fractions import Fraction

with compile(
    vars=[Var("x", type="real")],
    exprs=[Expr("x * 3 - 1", format="float64")],
) as machine:
    assert machine.apply(Fraction(1, 3)) == 0.0
    assert machine.apply("1/3") == 0.0
```

Strings are passed unchanged as UTF-8 to the native parser.
The parser supports decimal/scientific notation and integer fractions
such as `"1/3"`. 
Malformed native input raises a `RivalError` subclass.

`Decimal` and MPFR pointers are not accepted as inputs.

To run the binding tests from the repository root:

```sh
cargo build --manifest-path rival3-ffi/Cargo.toml
PYTHONPATH=rival3-python RIVAL3_LIBRARY="$PWD/rival3-ffi/target/debug/librival3_ffi.so" \
    python3 -m unittest discover -s rival3-python/tests -v
```

Use the corresponding native-library filename on other platforms.
