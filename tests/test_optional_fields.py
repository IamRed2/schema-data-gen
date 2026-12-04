import unittest

from jsonschema.exceptions import ValidationError

from schema_generator.value_generator import GenerationValidator, generate_values


class OptionalFieldsTest(unittest.TestCase):
    def generate(self, schema, **options):
        GenerationValidator.check_schema(schema)
        return generate_values(GenerationValidator(schema), 1, "ko", None, None, seed=42, **options)[0]

    def test_max_properties_reserves_space_for_required_fields(self):
        schema = {"type": "object", "maxProperties": 1, "required": ["id"],
                  "properties": {"label": {"const": "optional"}, "id": {"const": 1}}}
        self.assertEqual(self.generate(schema), {"id": 1})

    def test_optional_infeasible_fields_are_omitted(self):
        schema = {"type": "object", "required": ["id"], "properties": {
            "id": {"const": 1}, "prohibited": False,
            "tags": {"type": "array", "minItems": 1, "maxItems": 0},
        }}
        self.assertEqual(self.generate(schema), {"id": 1})

    def test_required_infeasible_array_still_fails(self):
        schema = {"type": "object", "required": ["tags"], "properties": {
            "tags": {"type": "array", "minItems": 1, "items": False},
        }}
        with self.assertRaisesRegex(ValueError, "array bounds"):
            self.generate(schema)

    def test_optional_backend_failure_can_be_omitted(self):
        def fail(request, seed):
            raise RuntimeError("Model unavailable")

        schema = {"type": "object", "properties": {"note": {"type": "string"}}}
        self.assertEqual(self.generate(schema, backend=fail), {})

    def test_omission_does_not_bypass_min_properties(self):
        schema = {"type": "object", "minProperties": 1, "additionalProperties": False,
                  "properties": {"prohibited": False}}
        with self.assertRaises(ValidationError):
            self.generate(schema)

    def test_missing_min_items_allows_empty_array(self):
        for schema in (
            {"type": "array", "items": False},
            {"type": "array", "maxItems": 0},
            {"type": "array", "maxItems": 0, "items": {"contains": {"const": 1}}},
            {"type": "array", "prefixItems": [False, {"type": "integer"}]},
        ):
            with self.subTest(schema=schema):
                self.assertEqual(self.generate(schema), [])

    def test_missing_max_items_can_honor_larger_minimum(self):
        schema = {"type": "array", "minItems": 5, "items": {"const": "item"}}
        self.assertEqual(self.generate(schema), ["item"] * 5)

    def test_bad_optional_key_can_be_omitted(self):
        schema = {"type": "object", "propertyNames": {"pattern": "^[a-z]+$"},
                  "properties": {"id": {"const": 1}, "BAD": {"const": 2}}}
        self.assertEqual(self.generate(schema), {"id": 1})

    def test_min_properties_uses_permitted_extra_keys(self):
        schema = {"type": "object", "minProperties": 2, "propertyNames": {"enum": ["id", "label"]},
                  "properties": {"id": {"const": 1}}, "additionalProperties": {"const": "extra"}}
        self.assertEqual(self.generate(schema), {"id": 1, "label": "extra"})

    def test_union_tries_valid_null_after_impossible_integer(self):
        schema = {"type": ["integer", "null"], "minimum": 2, "maximum": 1}
        self.assertIsNone(self.generate(schema))

    def test_unique_finite_items(self):
        self.assertEqual(self.generate({"type": "array", "uniqueItems": True, "items": {"const": 1},
                                        "minItems": 1, "maxItems": 3}), [1])
        schema = {"type": "array", "uniqueItems": True, "items": {"type": "boolean"}, "minItems": 2}
        self.assertEqual(set(self.generate(schema)), {False, True})

    def test_empty_string_needs_no_model(self):
        self.assertEqual(self.generate({"type": "string", "maxLength": 0}), "")

    def test_required_unlisted_property_without_additional_properties_fails_clearly(self):
        schema = {"type": "object", "properties": {}, "required": ["id"], "additionalProperties": False}
        with self.assertRaisesRegex(ValueError, "false schema"):
            self.generate(schema)
