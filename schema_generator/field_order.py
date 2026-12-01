"""Resolve clear dependencies between fields in the same JSON object."""

import re

from schema_generator.common_fields import (
    EVENT_NOTICE_FIELDS, RATE_LIMIT_FIELDS, describes_event_notice, describes_rate_limit,
)


def generation_order(properties):
    dependencies = {}
    for field, schema in properties.items():
        required = set()
        if (isinstance(schema, dict) and schema.get("type", "string") == "string"
                and not {"const", "enum", "properties", "items", "prefixItems"}.intersection(schema)):
            description = schema.get("description", "").casefold()
            explicit = schema.get("x-context-fields")
            if isinstance(explicit, list):
                required.update(key for key in explicit if isinstance(key, str))
            required.update(key for key in properties if re.search(
                rf"(?<![\w]){re.escape(key.casefold())}(?![\w])", description
            ))
            if field == "notice" and describes_event_notice(description):
                required.update(EVENT_NOTICE_FIELDS)
            if field == "message" and describes_rate_limit(description):
                required.update(RATE_LIMIT_FIELDS)
            if field == "event_name":
                required.add("event_type")
        dependencies[field] = required.intersection(properties) - {field}

    pending = dict.fromkeys(properties)
    while pending:
        # A circular reference cannot be satisfied in both directions.
        field = next((key for key in pending if dependencies[key].isdisjoint(pending)), None)
        if field is None:
            field = next(iter(pending))
        del pending[field]
        yield field
