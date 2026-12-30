"""Local equivalent validator. The skill's Python resource was unavailable."""
import argparse
import json
import sys
from pathlib import Path

import jsonschema
import yaml


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        keys = [self.construct_object(k, deep=deep) for k, _ in node.value]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate key")
        return super().construct_mapping(node, deep=deep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("contract", type=Path)
    ap.add_argument("--schema", type=Path)
    args = ap.parse_args()
    try:
        f = args.schema or args.contract.with_name("research-contract.schema.json")
        schema = json.loads(f.read_text(encoding="utf-8"))
        validator = jsonschema.Draft202012Validator
        validator.check_schema(schema)
    except (OSError, ValueError, jsonschema.SchemaError) as exc:
        print(exc, file=sys.stderr)
        return 2
    try:
        data = yaml.load(args.contract.read_text(encoding="utf-8"), Loader=UniqueLoader)
        validator(schema).validate(data)
    except (OSError, ValueError, TypeError, yaml.YAMLError, jsonschema.ValidationError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print("Contract validated.")


if __name__ == "__main__":
    sys.exit(main())
