
import argparse
import json
import os
import time
from pathlib import Path
from collections import defaultdict

from dotenv import load_dotenv
from openai import OpenAI


SYSTEM = (
    "You are a domain knowledge acquisition assistant "
    "for tabular data cleaning. Respond with JSON only."
)

INSTR = """
Given the validated historical corrections for one attribute,
derive at most one reusable domain rule.

Requirements:
- Generalize recurring correction patterns.
- Do not memorize individual record-specific corrections.
- Do not introduce unsupported constraints or assumptions.
- Preserve semantic meaning and numerical precision.
- Specify applicability conditions and exceptions when necessary.
- Return null if no reliable reusable rule can be derived.
- Identify the correction IDs supporting the rule.

Return:
{
    "rule": <string or null>,
    "supporting_cases": [<case IDs>],
    "justification": <string>
}
"""


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_env():
    script_dir = Path(__file__).resolve().parent

    for parent in [script_dir, *script_dir.parents]:
        env_path = parent / "backend" / ".env"

        if env_path.is_file():
            load_dotenv(env_path, override=True)
            print(f"Loaded environment: {env_path}")
            return

    raise FileNotFoundError("Cannot find backend/.env")


def get_client(model):
    if model == "local":
        cli = OpenAI(
            base_url=os.getenv(
                "OLLAMA_URL",
                "http://localhost:11434/v1"
            ),
            api_key="ollama"
        )

        name = os.getenv(
            "LOCAL_MODEL",
            "qwen2.5:7b-instruct"
        )

        extra = {}

    else:
        api_key = (
            os.getenv("STRONG_LLM_API_KEY")
            or os.getenv("STRONG_API_KEY")
            or os.getenv("DEEPSEEK_API_KEY")
        )

        base_url = (
            os.getenv("STRONG_LLM_BASE_URL")
            or os.getenv("STRONG_BASE_URL")
            or os.getenv("DEEPSEEK_BASE_URL")
            or "https://api.deepseek.com"
        )

        name = (
            os.getenv("STRONG_MODEL")
            or os.getenv("DEEPSEEK_MODEL")
            or "deepseek-v4-flash"
        )

        if not api_key:
            raise ValueError("Strong LLM API key not found")

        cli = OpenAI(
            base_url=base_url,
            api_key=api_key
        )

        extra = {
            "extra_body": {
                "thinking": {"type": "disabled"}
            }
        }

    return cli, name, extra


def build_prompt(attr, cases):
    return (
        f"Target attribute: {attr}\n\n"
        "Validated historical corrections:\n"
        + json.dumps(
            cases, ensure_ascii=False, indent=2
        )
        + "\n\n"
        + INSTR
    )


def call_llm(cli, name, extra, prompt, valid_ids):

    for attempt in range(5):
        try:
            start = time.perf_counter()

            response = cli.chat.completions.create(
                model=name,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt}
                ],
                temperature=0,
                max_tokens=1000,
                response_format={"type": "json_object"},
                **extra
            )

            latency_ms = round(
                (time.perf_counter() - start) * 1000, 2
            )

            raw = response.choices[0].message.content
            result = json.loads(raw)

            if not isinstance(result, dict):
                raise ValueError("Invalid JSON object")

            if "rule" not in result:
                raise ValueError("Missing rule field")

            rule = result["rule"]

            if rule is not None and (
                not isinstance(rule, str)
                or not rule.strip()
            ):
                raise ValueError("Invalid rule")

            supporting = result.get(
                "supporting_cases", []
            )

            if not isinstance(supporting, list):
                raise ValueError("Invalid supporting_cases")

            supporting = list(dict.fromkeys(
                str(cid) for cid in supporting
            ))

            if not set(supporting).issubset(valid_ids):
                raise ValueError("Unknown correction IDs")

            if rule is not None and not supporting:
                raise ValueError("Rule has no supporting cases")

            result["supporting_cases"] = supporting

            usage = response.usage

            metadata = {
                "served_model": response.model,
                "latency_ms": latency_ms,
                "input_tokens": (
                    usage.prompt_tokens if usage else None
                ),
                "output_tokens": (
                    usage.completion_tokens if usage else None
                )
            }

            return result, raw, metadata

        except Exception as e:
            print(f"Attempt {attempt + 1}/5 failed: {e}")

            if attempt == 4:
                raise

            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("folder", type=Path)

    parser.add_argument(
        "--model",
        choices=["local", "strong"],
        default="strong"
    )

    parser.add_argument("--columns", default=None)

    parser.add_argument(
        "--cl",
        default="cl.json",
        help="Input correction log filename"
    )

    parser.add_argument(
        "--out",
        default="log_acquisition.jsonl",
        help="Output acquisition log filename"
    )

    args = parser.parse_args()

    load_env()

    folder = args.folder
    cl_path = folder / args.cl
    log_path = folder / args.out

    if log_path.exists():
        raise FileExistsError(
            f"{log_path} already exists. "
            "Archive the previous log first."
        )

    cases = load_json(cl_path)

    grouped = defaultdict(list)

    for case in cases:
        grouped[case["attr"]].append(case)

    if args.columns:
        columns = [
            c.strip()
            for c in args.columns.split(",")
            if c.strip()
        ]

    elif (folder / "columns.json").exists():
        columns = load_json(folder / "columns.json")

    else:
        columns = list(grouped.keys())

    if not isinstance(columns, list) or not all(
        isinstance(c, str) for c in columns
    ):
        raise ValueError("Invalid columns")

    columns = list(dict.fromkeys(columns))

    if not columns:
        raise ValueError("No attributes selected")

    cli, name, extra = get_client(args.model)

    generated = 0

    print(f"Dataset: {folder.name}")
    print(f"Model: {name}")
    print(f"CL source: {cl_path}")
    print(f"Attributes: {len(columns)}")
    print(f"Historical corrections: {len(cases)}")
    print(f"Output: {log_path}")

    with open(log_path, "x", encoding="utf-8") as log:

        for i, attr in enumerate(columns, start=1):

            attr_cases = grouped.get(attr, [])

            print(
                f"\n[{i}/{len(columns)}] "
                f"{attr}: {len(attr_cases)} cases"
            )

            if not attr_cases:
                entry = {
                    "id": f"R{i}",
                    "attr": attr,
                    "text": None,
                    "supporting_cases": [],
                    "justification": "No historical corrections.",
                    "source_cl": args.cl,
                    "num_cases": 0,
                    "model": args.model,
                    "requested_model": name,
                    "status": "no_cases"
                }

            else:
                prompt = build_prompt(attr, attr_cases)

                valid_ids = {
                    str(c["id"]) for c in attr_cases
                }

                result, raw, metadata = call_llm(
                    cli, name, extra, prompt, valid_ids
                )

                rule = result["rule"]

                entry = {
                    "id": f"R{i}",
                    "attr": attr,
                    "text": rule,
                    "supporting_cases": result["supporting_cases"],
                    "justification": result.get(
                        "justification", ""
                    ),
                    "source_cl": args.cl,
                    "num_cases": len(attr_cases),
                    "model": args.model,
                    "requested_model": name,
                    **metadata,
                    "status": (
                        "generated"
                        if rule is not None
                        else "no_rule"
                    ),
                    "system": SYSTEM,
                    "prompt": prompt,
                    "raw": raw
                }

                if rule is not None:
                    generated += 1

            log.write(
                json.dumps(entry, ensure_ascii=False) + "\n"
            )

            log.flush()

            print(f"  Rule: {entry['text']}")
            print(
                f"  Supporting cases: "
                f"{entry['supporting_cases']}"
            )

    print("\nAcquisition completed.")
    print(f"Attributes: {len(columns)}")
    print(f"Generated rules: {generated}")
    print(f"No rule: {len(columns) - generated}")
    print(f"Output: {log_path}")


if __name__ == "__main__":
    main()
