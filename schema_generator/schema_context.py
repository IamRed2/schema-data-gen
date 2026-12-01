"""Compact, value-free schema context shared by training and generation."""

import json


def summarize_schema(schema):
    if not isinstance(schema, dict):
        return {}
    summary = {key: schema[key][:240] for key in ("title", "description")
               if isinstance(schema.get(key), str) and schema[key].strip()}
    fields = []

    def visit(node, path, depth):
        if not isinstance(node, dict) or depth > 8 or len(fields) >= 24:
            return
        for name, child in node.get("properties", {}).items():
            if len(fields) >= 24:
                break
            child_path = f"{path}[{json.dumps(name, ensure_ascii=False)}]"
            info = {"path": child_path}
            if isinstance(child, dict):
                if "type" in child:
                    info["type"] = child["type"]
                if isinstance(child.get("description"), str):
                    info["description"] = child["description"][:96]
            fields.append(info)
            visit(child, child_path, depth + 1)
        for index, child in enumerate(node.get("prefixItems", [])):
            if len(fields) >= 24:
                break
            visit(child, f"{path}[{index}]", depth + 1)
        visit(node.get("items"), f"{path}[]", depth + 1)

    visit(schema, "$", 0)
    if fields:
        summary["fields"] = fields
    return summary
