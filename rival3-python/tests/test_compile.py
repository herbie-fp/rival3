import unittest
import math
from fractions import Fraction
from rival3 import Expr, InvalidInputError, Range, Var, compile


class CompileTest(unittest.TestCase):
    def test_float64_rounding_modes_reach_python_result(self):
        modes = ("nearest", "up", "down", "toward_zero", "away_zero")
        with compile(vars=[Var("x", type="real")],
                     exprs=[Expr("x", format="float64", rounding=mode) for mode in modes]) as machine:
            positive = machine.apply(Fraction(1, 3))
            negative = machine.apply(Fraction(-1, 3))
        nearest = float(Fraction(1, 3))
        above = math.nextafter(nearest, math.inf)
        below = math.nextafter(nearest, -math.inf)
        self.assertEqual(positive, (nearest, above, nearest, nearest, above))
        self.assertEqual(negative, (-nearest, -nearest, -above, -nearest, -above))

    def test_defaults_and_explicit_rounding(self):
        self.assertEqual(Expr("x", format="float64").rounding, "nearest")
        self.assertIsNone(Expr("x", format="bool").rounding)
        with compile(
            vars=[Var("x", type="real"), Var("y", type="real"), Var("enabled", type="bool")],
            exprs=[Expr("x + y if enabled else x", format="float64", rounding="nearest"),
                   Expr("x > y", format="bool")],
        ) as machine:
            self.assertEqual(machine.apply(2, 3, True), (5., False))
            self.assertEqual(machine.variables, ("x", "y", "enabled"))
            self.assertEqual(machine.discs, ("float64", "bool"))

    def test_invalid_specifications(self):
        for name in ("", "not valid", "if", "PI", "E", "INF", "NAN"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                Var(name, type="real")
        for type in ("float64", "boolean", None):
            with self.assertRaises(ValueError):
                Var("x", type=type)
        for format in ("float", "float32", "real", None):
            with self.assertRaises(ValueError):
                Expr("x", format=format)
        for rounding in ("unknown",):
            with self.assertRaises(ValueError):
                Expr("x", format="float64", rounding=rounding)
        with self.assertRaises(ValueError):
            Expr("x", format="bool", rounding="nearest")
        with self.assertRaises(TypeError):
            Expr(42, format="float64")
        for constructor in (Var, Expr):
            with self.assertRaises(TypeError):
                constructor("x")
            with self.assertRaises(TypeError):
                constructor("x", "real")

    def test_compile_validation(self):
        for vars, exprs, error in [
            (["x"], [Expr("x", format="float64")], TypeError),
            ([Var("x", type="real")], ["x"], TypeError),
            ([], [], ValueError),
            ([Var("x", type="real"), Var("x", type="bool")], [Expr("1", format="float64")], ValueError),
            ([], [Expr("x", format="float64")], ValueError),
            ({}, [Expr("1", format="float64")], TypeError),
        ]:
            with self.assertRaises(error):
                compile(vars=vars, exprs=exprs)
        with self.assertRaises(TypeError):
            compile(["x"], ["x"], discs=["float"])

    def test_declared_types(self):
        for expr, format in [("b + x", "float64"), ("not x", "bool"),
                             ("x if x else 0", "float64"), ("x + 1", "bool"),
                             ("b", "float64"), ("x", "bool")]:
            with self.subTest(expr=expr), self.assertRaises(TypeError):
                compile(vars=[Var("x", type="real"), Var("b", type="bool")],
                        exprs=[Expr(expr, format=format)])
        with self.assertWarns(UserWarning):
            machine = compile(vars=[Var("unused", type="bool")],
                              exprs=[Expr("1", format="float64")])
        with machine:
            self.assertEqual(machine.apply(True), 1.)
            with self.assertRaises(TypeError):
                machine.apply(1.)

    def test_expression_errors_include_output_and_source(self):
        with self.assertRaisesRegex(TypeError, r"output expression #2 'x \+ flag'.*input 'flag'"):
            compile(
                vars=[Var("x", type="real"), Var("flag", type="bool")],
                exprs=[Expr("x", format="float64"), Expr("x + flag", format="float64")],
            )
        with self.assertRaisesRegex(SyntaxError, r"output expression #1 'x \+':.*column"):
            compile(vars=[Var("x", type="real")], exprs=[Expr("x +", format="float64")])
        with self.assertRaisesRegex(ValueError, r"'missing \+ 1'.*missing"):
            compile(vars=[], exprs=[Expr("missing + 1", format="float64")])

    def test_unused_variables_warn_and_remain_required(self):
        with self.assertWarnsRegex(UserWarning, r"'unused'.*not used.*must still be supplied"):
            machine = compile(
                vars=[Var("x", type="real"), Var("unused", type="bool")],
                exprs=[Expr("x + 1", format="float64")],
            )
        with machine:
            self.assertEqual(machine.apply(2, False), 3.)
            with self.assertRaises(ValueError):
                machine.apply(2)

    def test_apply_range_returns_typed_output_enclosures(self):
        with compile(
            vars=[Var("x", type="real")],
            exprs=[
                Expr("x", format="float64"),
                Expr("x", format="int64", rounding="nearest"),
                Expr("x > 2", format="bool"),
            ],
        ) as machine:
            real, integer, boolean = machine.apply_range(Range("1.2", "3.8"))
        self.assertLessEqual(real.lower, 1.2)
        self.assertGreaterEqual(real.upper, 3.8)
        self.assertEqual(integer, Range(1, 4))
        self.assertEqual(boolean, Range(False, True))

    def test_apply_range_single_output_and_validation(self):
        with compile(
            vars=[Var("x", type="bool")],
            exprs=[Expr("x", format="bool")],
        ) as machine:
            self.assertEqual(machine.apply_range((False, True)), Range(False, True))
            with self.assertRaises(TypeError):
                machine.apply_range(False)

        with compile(
            vars=[Var("x", type="real")],
            exprs=[Expr("sqrt(x)", format="float64")],
        ) as machine:
            with self.assertRaises(InvalidInputError):
                machine.apply_range((-1, 1))
