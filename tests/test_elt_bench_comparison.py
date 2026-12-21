import tempfile
import unittest
from pathlib import Path

from elt_environment.elt_bench_comparison import compare_csv


class MartComparisonTests(unittest.TestCase):
    def compare(self, reference, candidate, keys=None):
        with tempfile.TemporaryDirectory() as directory:
            expected, actual = Path(directory) / "gold.csv", Path(directory) / "candidate.csv"
            expected.write_text(reference)
            actual.write_text(candidate)
            return compare_csv(expected, actual, keys or [])

    def test_integer_identifiers_and_declared_keys_are_exact(self):
        for key, keys in (("customer_id", []), ("customer", ["CUSTOMER"])):
            with self.subTest(key=key):
                self.assertFalse(self.compare(f"{key},amount\n1000,17\n", f"{key},amount\n1005,17\n", keys)["match"])
        self.assertFalse(self.compare("id\n999999999999999999\n", "id\n1000000000000000000\n")["match"])
        self.assertFalse(self.compare("id\n001\n", "id\n1\n")["match"])

    def test_literal_na_and_null_are_distinct(self):
        for value in ("NA", "NULL", "NaN"):
            with self.subTest(value=value):
                self.assertFalse(self.compare("id,status\n1,\n", f"id,status\n1,{value}\n")["match"])
                self.assertTrue(self.compare(f"id,status\n1,{value}\n", f"id,status\n1,{value}\n")["match"])

    def test_row_and_column_order_are_irrelevant_and_duplicates_count(self):
        expected = "label,amount\nB,1\nA,2\nA,2\n"
        self.assertTrue(self.compare(expected, "amount,label\n2,A\n1,B\n2,A\n")["match"])
        self.assertFalse(self.compare(expected, "amount,label\n2,A\n1,B\n1,B\n")["match"])
        self.assertFalse(self.compare(expected, "amount,label\n2,A\n1,B\n")["match"])

    def test_numeric_serialization_and_measure_tolerance_are_preserved(self):
        self.assertTrue(self.compare("id,revenue\n1,100\n", "ID,revenue\n1.000,100.5\n")["match"])
        self.assertFalse(self.compare("id,revenue\n1,100\n", "ID,revenue\n1.000,105\n")["match"])
