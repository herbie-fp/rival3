import unittest
from fractions import Fraction

import rival3 as r


class Int64OutputTest(unittest.TestCase):
    def evaluate(self, mode, value):
        with r.machine() as machine:
            x = machine.real_var("x")
            machine.add(x, dtype=r.int64(rnd=mode))
            return machine.apply(value)

    def test_rounding_modes(self):
        cases = {
            r.nearest: [("0.5", 0), ("1.5", 2), ("2.5", 2), ("-1.5", -2), ("-2.5", -2)],
            r.away_zero: [("0", 0), ("0.01", 1), ("-0.01", -1), ("2", 2), ("-2", -2)],
            r.toward_zero: [("1.99", 1), ("-1.99", -1), ("0.99", 0), ("-0.99", 0)],
            r.up: [("1.01", 2), ("-1.01", -1)],
            r.down: [("1.99", 1), ("-1.01", -2)],
        }
        for mode, values in cases.items():
            for value, expected in values:
                with self.subTest(mode=mode, value=value):
                    self.assertEqual(self.evaluate(mode, value), expected)

    def test_exact_input_and_i64_boundaries(self):
        with r.machine() as machine:
            x, y = machine.real_var("x"), machine.real_var("y")
            machine.add(x - y, dtype=r.int64)
            self.assertEqual(machine.apply(2**100 + 1, 2**100), 1)
            self.assertEqual(machine.apply(Fraction(3, 2), 0), 2)

        with r.machine() as machine:
            x = machine.real_var("x")
            machine.add(x, dtype=r.int64)
            self.assertEqual(machine.apply(-(2**63)), -(2**63))
            self.assertEqual(machine.apply(2**63 - 1), 2**63 - 1)
            with self.assertRaises(OverflowError):
                machine.apply(2**63)

    def test_rounded_overflow_and_nonfinite(self):
        with r.machine() as machine:
            x = machine.real_var("x")
            machine.add(x, dtype=r.int64(rnd=r.nearest))
            self.assertEqual(machine.apply("9223372036854775807.25"), 2**63 - 1)
            with self.assertRaises(OverflowError):
                machine.apply("9223372036854775807.5")
            with self.assertRaises(r.InvalidInputError):
                machine.apply("INF")
            with self.assertRaises(r.InvalidInputError):
                machine.apply("NAN")

        with r.machine() as machine:
            machine.add(r.INF, dtype=r.int64)
            with self.assertRaises(OverflowError):
                machine.apply()

    def test_integer_literal_bases_and_mixed_outputs(self):
        with r.machine() as machine:
            machine.add(r.real_lit(0xff) + r.real_lit(0b10) + r.real_lit(0o3), dtype=r.int64)
            machine.add(r.real_lit("1.25"), dtype=r.float64)
            machine.add(r.bool_lit(True), dtype=r.bool)
            self.assertEqual(machine.apply(), (260, 1.25, True))

    def test_expression_forms_and_decimal_literals(self):
        with r.machine() as machine:
            x, y, flag = machine.real_var("x"), machine.real_var("y"), machine.bool_var("flag")
            machine.add(r.fma(x, y, r.real_lit(1)), dtype=r.float64)
            machine.add((x < y) & (y < r.real_lit(5)), dtype=r.bool)
            machine.add(flag.ite(x + r.real_lit("0.1"), y), dtype=r.int64(rnd=r.toward_zero))
            self.assertEqual(machine.apply(2, 3, True), (7.0, True, 2))
            self.assertEqual(machine.apply(2, 3, False), (7.0, True, 3))

    def test_rounding_specification_and_input_types(self):
        with r.machine() as machine:
            x = machine.real_var("x")
            for mode in ("nearest", "RNE", "RAZ", "RTZ", "bad"):
                with self.subTest(mode=mode), self.assertRaises(TypeError):
                    machine.add(x, dtype=r.int64(rnd=mode))
            machine.add(x, dtype=r.int64)
            self.assertEqual(machine.roundings, (r.nearest,))
            with self.assertRaises(TypeError):
                machine.apply(True)
            with self.assertRaises(ValueError):
                machine.apply("1\0bad")


if __name__ == "__main__":
    unittest.main()
