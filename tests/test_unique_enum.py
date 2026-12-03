import unittest

from schema_generator.value_generator import GenerationValidator, generate_values


class UniqueEnumTest(unittest.TestCase):
    def test_enum_items_are_sampled_without_replacement(self):
        validator = GenerationValidator({
            "type": "array", "items": {"enum": ["compact", "portable", "durable"]},
            "minItems": 3, "maxItems": 10, "uniqueItems": True,
        })
        rows = generate_values(validator, 100, "en", None, None, seed=42)
        self.assertEqual(len(rows), 100)
        self.assertTrue(all(set(row) == {"compact", "portable", "durable"} for row in rows))
