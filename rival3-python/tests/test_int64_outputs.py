import unittest
from fractions import Fraction

from rival3 import Expr, InvalidInputError, Var, compile


class Int64OutputTest(unittest.TestCase):
    def evaluate(self, expression, mode, value):
        with compile(
            vars=[Var("x", type="real")],
            exprs=[Expr(expression, format="int64", rounding=mode)],
        ) as machine:
            return machine.apply(value)

    def test_rounding_modes(self):
        cases = {
            "nearest": [("0.5", 0), ("1.5", 2), ("2.5", 2), ("-1.5", -2), ("-2.5", -2)],
            "away_zero": [("0", 0), ("0.01", 1), ("-0.01", -1), ("2", 2), ("-2", -2)],
            "toward_zero": [("1.99", 1), ("-1.99", -1), ("0.99", 0), ("-0.99", 0)],
            "up": [("1.01", 2), ("-1.01", -1)],
            "down": [("1.99", 1), ("-1.01", -2)],
        }
        for mode, values in cases.items():
            for value, expected in values:
                with self.subTest(mode=mode, value=value):
                    self.assertEqual(self.evaluate("x", mode, value), expected)

    def test_exact_input_and_i64_boundaries(self):
        with compile(
            vars=[Var("x", type="real"), Var("y", type="real")],
            exprs=[Expr("x - y", format="int64")],
        ) as machine:
            self.assertEqual(machine.apply(2**100 + 1, 2**100), 1)
            self.assertEqual(machine.apply(Fraction(3, 2), 0), 2)

        with compile(
            vars=[Var("x", type="real")],
            exprs=[Expr("x", format="int64")],
        ) as machine:
            self.assertEqual(machine.apply(-(2**63)), -(2**63))
            self.assertEqual(machine.apply(2**63 - 1), 2**63 - 1)
            with self.assertRaises(OverflowError):
                machine.apply(2**63)

    def test_rounded_overflow_and_nonfinite(self):
        with compile(
            vars=[Var("x", type="real")],
            exprs=[Expr("x", format="int64", rounding="nearest")],
        ) as machine:
            self.assertEqual(machine.apply("9223372036854775807.25"), 2**63 - 1)
            with self.assertRaises(OverflowError):
                machine.apply("9223372036854775807.5")
            with self.assertRaises(InvalidInputError):
                machine.apply("INF")
            with self.assertRaises(InvalidInputError):
                machine.apply("NAN")

        with compile(vars=[], exprs=[Expr("INF", format="int64")]) as machine:
            with self.assertRaises(OverflowError):
                machine.apply()

    def test_integer_literal_bases_and_mixed_outputs(self):
        with compile(
            vars=[],
            exprs=[
                Expr("0xff + 0b10 + 0o3", format="int64"),
                Expr("1.25", format="float64"),
                Expr("True", format="bool"),
            ],
        ) as machine:
            self.assertEqual(machine.apply(), (260, 1.25, True))

    def test_expression_forms_and_decimal_literals(self):
        with compile(
            vars=[Var("x", type="real"), Var("y", type="real"), Var("flag", type="bool")],
            exprs=[
                Expr("fma(x, y, 1)", format="float64"),
                Expr("x < y < 5", format="bool"),
                Expr("x + 0.1 if flag else y", format="int64", rounding="toward_zero"),
            ],
        ) as machine:
            self.assertEqual(machine.apply(2, 3, True), (7.0, True, 2))
            self.assertEqual(machine.apply(2, 3, False), (7.0, True, 3))

        for expression in ('"text"', "x // 2", "x.real", "sqrt(x, 1)"):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                compile(
                    vars=[Var("x", type="real")],
                    exprs=[Expr(expression, format="float64")],
                )

    def test_rounding_specification_and_input_types(self):
        self.assertEqual(Expr("x", format="int64").rounding, "nearest")
        for mode in ("RNE", "RAZ", "RTZ", "bad"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                Expr("x", format="int64", rounding=mode)

        with compile(
            vars=[Var("x", type="real")],
            exprs=[Expr("x", format="int64")],
        ) as machine:
            with self.assertRaises(TypeError):
                machine.apply(True)
            with self.assertRaises(ValueError):
                machine.apply("1\0bad")


if __name__ == "__main__":
    unittest.main()
