"""Run with unittest discover; set RIVAL3_LIBRARY to a built FFI library."""
import ctypes as C
from decimal import Decimal
from fractions import Fraction
import unittest

from rival3 import Expr, Var, RivalError, compile
from rival3 import _rival3 as binding


class InputsTest(unittest.TestCase):
    def test_tags_and_boundaries(self):
        cases = [
            (False, 2), (True, 2), (1.25, 1), ("1/3", 0),
            (-(2**63), 3), (2**63 - 1, 3), (2**63, 4),
            (2**64 - 1, 4), (-(2**63) - 1, 0), (2**64, 0),
            (Fraction(-(2**63), 3), 6), (Fraction(2**63 - 1, 2), 6),
            (Fraction(1, 2**64 - 1), 6), (Fraction(1, 2**64), 0),
            (Fraction(2**63, 3), 0), (Fraction(-(2**63) - 1, 2), 0),
        ]
        for value, tag in cases:
            with self.subTest(value=value):
                encoded, owner = binding._encode_input(value)
                self.assertEqual(encoded.kind, tag)
                disc = "bool" if isinstance(value, bool) else "float64"
                with compile(vars=[Var('x', type="bool" if disc == "bool" else "real")], exprs=[Expr('x', format=disc)]) as m:
                    expected = float(Fraction(value)) if isinstance(value, str) else float(value)
                    self.assertEqual(m.apply(value), expected)

    def test_exact_cancellation(self):
        with compile(vars=[Var('x', type="real"), Var('y', type="real")], exprs=[Expr('x - y', format="float64")]) as m:
            for n in (2**53, 2**63, 2**64, 2**200):
                self.assertEqual(m.apply(n + 1, n), 1.0)
            self.assertEqual(m.apply(Fraction(2**100 + 1, 3), Fraction(2**100, 3)), 1 / 3)
        with compile(vars=[Var('x', type="real")], exprs=[Expr('x * 3 - 1', format="float64")]) as m:
            self.assertEqual(m.apply(Fraction(1, 3)), 0.0)
            self.assertEqual(m.apply("1/3"), 0.0)
        # Exceeds Python's default 4300-digit int-to-string limit.
        huge = 10**5000
        for value in (huge, Fraction(huge, 3)):
            encoded, owner = binding._encode_input(value)
            self.assertEqual(encoded.kind, 0)
            self.assertTrue(owner.startswith(b"1" + b"0" * 5000))
        with compile(vars=[Var('x', type="real"), Var('y', type="real")], exprs=[Expr('x / y', format="float64")]) as m:
            self.assertEqual(m.apply(huge, huge), 1.0)

    def test_strings_and_errors(self):
        with compile(vars=[Var('x', type="real")], exprs=[Expr('x', format="float64")]) as m:
            for text, expected in [("1.25", 1.25), ("1e-3", .001), ("1/3", 1/3)]:
                self.assertEqual(m.apply(text), expected)
            for text in ("bad", "1/0", "☃"):
                with self.assertRaises(RivalError):
                    m.apply(text)
            with self.assertRaises(ValueError):
                m.apply("1\0garbage")
            for value in (object(), 1j, Decimal("1"), None):
                with self.assertRaisesRegex(TypeError, "'x'"):
                    m.apply(value)
        # Pass spelling through; native parser, rather than Python, interprets it.
        encoded, owner = binding._encode_input("true")
        self.assertEqual(encoded.value.text, b"true")

    def test_boolean_validation(self):
        with compile(vars=[Var('a', type="bool"), Var('b', type="bool"), Var('c', type="bool")], exprs=[Expr('a and b or not c', format="bool")]) as m:
            self.assertEqual(m.input_types, dict(a="bool", b="bool", c="bool"))
            self.assertTrue(m.apply(True, True, False))
            for point in ((1., 1., 0.), (True, 1, False)):
                with self.assertRaises(TypeError):
                    m.apply(*point)
        with compile(vars=[Var('x', type="bool")], exprs=[Expr('x', format="bool")]) as m:
            self.assertFalse(m.apply(False))
            with self.assertRaises(TypeError):
                m.apply(0.)
        with compile(vars=[Var('x', type="real")], exprs=[Expr('x + 1', format="float64")]) as m:
            with self.assertRaises(TypeError):
                m.apply(True)
        with self.assertRaises(TypeError):
            compile(vars=[Var('x', type="real")], exprs=[Expr('x', format="float64"), Expr('not x', format="bool")])

    def test_mixed_and_output_shapes(self):
        with compile(vars=[Var('x', type="real"), Var('y', type="real"), Var('flag', type="bool"), Var('z', type="real")], exprs=[Expr('x + y if flag else z', format="float64"), Expr('x < y', format="bool")]) as m:
            self.assertEqual(m.apply(Fraction(1, 2), 2., True, "9"), (2.5, True))
        with compile(vars=[Var('x', type="real"), Var('y', type="real")], exprs=[Expr('x + y', format="float64"), Expr('x < y', format="bool")]) as m:
            self.assertEqual(m.apply(1., 2.), (3., True))
            self.assertEqual(m.apply(1, 2), (3., True))
            with self.assertRaises(ValueError):
                m.apply(1)
        with self.assertRaises(RuntimeError):
            m.apply(1, 2)
        with compile(vars=[], exprs=[Expr('1', format="float64")]) as m:
            self.assertEqual(m.apply(), 1.)


class PointerInputTest(unittest.TestCase):
    def test_ctypes_pointer_is_rejected(self):
        with compile(vars=[Var("x", type="real")], exprs=[Expr("x", format="float64")]) as machine:
            with self.assertRaises(TypeError):
                machine.apply(C.c_void_p(1))


if __name__ == "__main__":
    unittest.main()
