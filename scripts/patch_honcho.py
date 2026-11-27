#!/usr/bin/env python3
"""Idempotently patch vendored honcho to make every LLM-judge Plexus-routable.

Honcho's bench judges are hardcoded to specific models and (for longmem/locomo/
molecular/coverage) build their OpenAI client without a base_url, so they hit
api.openai.com regardless of the gateway. This script makes the judge transport
env-driven so the WHOLE suite can run against Plexus with one key. See
docs/BENCH_RUNNER_SPEC.md §3 for the source contract.

Patches applied (all idempotent — safe to re-run):
  1. runner_common.py `create_openai_client` — default `base_url` to
     `LLM_OPENAI_COMPATIBLE_BASE_URL` when not explicitly passed. This single
     change covers longmem, locomo, molecular (--provider openai), coverage.
  2. longmem_common.py judge model → `os.getenv("LONGMEM_JUDGE_MODEL", "gpt-4o-2024-08-06")`.
  3. locomo_common.py judge model → `os.getenv("LOCOMO_JUDGE_MODEL", "gpt-4o-mini")`.
  4. beam.py data_dir → `BEAM_DATA_DIR` env override.
  5. runner_common.py `create_anthropic_client` — route through
     `LLM_ANTHROPIC_BASE_URL` (Plexus serves /v1/messages) and return None
     instead of raising when no key, so the eagerly-constructed client in
     longmem/locomo doesn't crash the default (dialectic) context mode.
  6. longmem.py / locomo.py `claude-sonnet-4-5` anthropic-judge model →
     `ANTHROPIC_JUDGE_MODEL` env override.

Usage: python scripts/patch_honcho.py [path/to/honcho]   (default _vendor/honcho)
"""
from __future__ import annotations

import sys
from pathlib import Path

_BENCH = Path(__file__).resolve().parent.parent / "_vendor" / "honcho" / "tests" / "bench"

# (relative_path, old_string, new_string)
PATCHES = [
    (
        "runner_common.py",
        # exact source block
        '    key = api_key or os.getenv(env_key_name)\n'
        '    if not key:\n'
        '        raise ValueError(f"{env_key_name} is not set")\n'
        '\n'
        '    if base_url:',
        '    key = api_key or os.getenv(env_key_name)\n'
        '    if not key:\n'
        '        raise ValueError(f"{env_key_name} is not set")\n'
        '\n'
        '    if base_url is None:\n'
        '        base_url = os.getenv("LLM_OPENAI_COMPATIBLE_BASE_URL")\n'
        '\n'
        '    if base_url:',
    ),
    (
        "longmem_common.py",
        '            model="gpt-4o-2024-08-06",',
        '            model=os.getenv("LONGMEM_JUDGE_MODEL", "gpt-4o-2024-08-06"),',
    ),
    (
        "locomo_common.py",
        '            model="gpt-4o-mini",',
        '            model=os.getenv("LOCOMO_JUDGE_MODEL", "gpt-4o-mini"),',
    ),
    (
        "beam.py",
        '    data_dir = Path(__file__).parent / "beam_data"',
        '    data_dir = Path(os.environ.get("BEAM_DATA_DIR", str(Path(__file__).parent / "beam_data")))',
    ),
    (
        "runner_common.py",
        '    if api_key:\n'
        '        return AsyncAnthropic(api_key=api_key)\n'
        '\n'
        '    env_key = os.getenv("LLM_ANTHROPIC_API_KEY")\n'
        '    if not env_key:\n'
        '        raise ValueError("LLM_ANTHROPIC_API_KEY is not set")\n'
        '    return AsyncAnthropic(api_key=env_key)',
        '    base_url = os.getenv("LLM_ANTHROPIC_BASE_URL")\n'
        '    if api_key:\n'
        '        return AsyncAnthropic(api_key=api_key, base_url=base_url)\n'
        '\n'
        '    env_key = os.getenv("LLM_ANTHROPIC_API_KEY")\n'
        '    if not env_key:\n'
        '        return None  # eager construction must not fail for non-anthropic modes\n'
        '    return AsyncAnthropic(api_key=env_key, base_url=base_url)',
    ),
    (
        "longmem.py",
        '                response = await self.anthropic_client.messages.create(\n'
        '                    model="claude-sonnet-4-5",',
        '                response = await self.anthropic_client.messages.create(\n'
        '                    model=os.getenv("ANTHROPIC_JUDGE_MODEL", "claude-sonnet-4-5"),',
    ),
    (
        "locomo.py",
        '                    response = await self.anthropic_client.messages.create(\n'
        '                        model="claude-sonnet-4-5",',
        '                    response = await self.anthropic_client.messages.create(\n'
        '                        model=os.getenv("ANTHROPIC_JUDGE_MODEL", "claude-sonnet-4-5"),',
    ),
    (
        # 文言：v3.7.0 之遷移建 Vector(1536)，而 .env 定 768，驗證拒之；
        # 故於 provision 之後、起 API 之前，依 .env 正其維度。單池二途共此。
        "harness.py",
        '        print(f"[Instance {self.instance_id}] Database provisioned successfully")\n',
        '        print(f"[Instance {self.instance_id}] Database provisioned successfully")\n'
        '\n'
        '        # 文言：僅 alembic 建表，向量維度仍為 1536；.env 指定 768，啟動驗證必拒。\n'
        '        # 故於 provision 之後、起 API 之前，依 .env 調整向量維度。\n'
        '        configure_script = self.project_root / "scripts" / "configure_embeddings.py"\n'
        '        configure_result = subprocess.run(\n'
        '            [sys.executable, str(configure_script), "--yes"],\n'
        '            cwd=self.project_root,\n'
        '            capture_output=True,\n'
        '            text=True,\n'
        '            env=env,\n'
        '        )\n'
        '        if configure_result.returncode != 0:\n'
        '            print(\n'
        '                f"[Instance {self.instance_id}] Failed to configure embeddings: "\n'
        '                f"{configure_result.stderr}"\n'
        '            )\n'
        '            sys.exit(1)\n'
        '        print(f"[Instance {self.instance_id}] Embedding dimension configured")\n',
    ),
    (
        # 文言：longmem 之判，改用決策之問；其問備述於 instructions。
        "longmem_common.py",
        '        response = await openai_client.chat.completions.create(\n'
        '            model=os.getenv("LONGMEM_JUDGE_MODEL", "gpt-4o-2024-08-06"),\n'
        '            max_tokens=10,\n'
        '            temperature=0,\n'
        '            n=1,\n'
        '            messages=[{"role": "user", "content": prompt}],\n'
        '        )\n'
        '\n'
        '        if not response.choices:\n'
        '            raise ValueError("OpenAI returned empty response")\n'
        '\n'
        '        eval_response = response.choices[0].message.content\n'
        '        if eval_response is None:\n'
        '            raise ValueError("No text content in response")\n'
        '\n'
        '        # Match official evaluation: check if "yes" appears in lowercased response\n'
        '        passed = "yes" in eval_response.lower()\n'
        '\n'
        '        return {\n'
        '            "passed": passed,\n'
        '            "reasoning": eval_response.strip(),\n'
        '        }',
        '        from bench.decisions import judge_contains  # via PYTHONPATH (v2 repo root)\n'
        '        # 文言：以決策模型代對話判官。\n'
        '        v = await judge_contains(\n'
        '            question=question,\n'
        '            expected=expected_answer,\n'
        '            actual=actual_response,\n'
        '        )\n'
        '        return {"passed": v["passed"], "reasoning": v["reasoning"]}',
    ),
    (
        "longmem_common.py",
        '    except Exception as e:\n'
        '        logger.error(f"Error judging response: {e}")\n'
        '        # Fallback to simple string matching\n'
        '        is_correct = expected_answer.lower() in actual_response.lower()\n'
        '        return {\n'
        '            "passed": is_correct,\n'
        '            "reasoning": f"Fallback string matching due to error: {\'Match found\' if is_correct else \'No match found\'}",\n'
        '        }',
        '    except Exception as e:\n'
        '        logger.error(f"Error judging response: {e}")\n'
        '        # 文言：判官既敗，則判事不成；逕拋，勿以子串代判。\n'
        '        raise',
    ),

    (
        # 文言：locomo 之判，改用決策之問；其問備述於 instructions。
        "locomo_common.py",
        '        response = await openai_client.chat.completions.create(\n'
        '            model=os.getenv("LOCOMO_JUDGE_MODEL", "gpt-4o-mini"),\n'
        '            max_tokens=1024,\n'
        '            temperature=0,\n'
        '            n=1,\n'
        '            messages=[\n'
        '                {"role": "system", "content": system_prompt},\n'
        '                {"role": "user", "content": user_prompt},\n'
        '            ],\n'
        '        )\n'
        '\n'
        '        if not response.choices:\n'
        '            raise ValueError("OpenAI returned empty response")\n'
        '\n'
        '        eval_response = response.choices[0].message.content\n'
        '        if eval_response is None:\n'
        '            raise ValueError("No text content in response")\n'
        '\n'
        '        # Parse JSON response\n'
        '        try:\n'
        '            # Strip any markdown code blocks if present\n'
        '            json_str = eval_response.strip()\n'
        '            if json_str.startswith("```"):\n'
        '                json_str = json_str.split("```")[1]\n'
        '                if json_str.startswith("json"):\n'
        '                    json_str = json_str[4:]\n'
        '                json_str = json_str.strip()\n'
        '\n'
        '            result = json.loads(json_str)\n'
        '            passed = result.get("is_sufficient", False)\n'
        '            reasoning = result.get("final_reasoning", eval_response.strip())\n'
        '\n'
        '            return {\n'
        '                "passed": passed,\n'
        '                "reasoning": reasoning,\n'
        '                "arguments_for_sufficient": result.get("arguments_for_sufficient", ""),\n'
        '                "arguments_for_insufficient": result.get(\n'
        '                    "arguments_for_insufficient", ""\n'
        '                ),\n'
        '            }\n'
        '        except json.JSONDecodeError:\n'
        '            # Fallback: check for "sufficient" in the response\n'
        '            passed = \'is_sufficient": true\' in eval_response.lower() or (\n'
        '                "sufficient" in eval_response.lower()\n'
        '                and "insufficient" not in eval_response.lower()\n'
        '            )\n'
        '            return {\n'
        '                "passed": passed,\n'
        '                "reasoning": eval_response.strip(),\n'
        '            }',
        '        from bench.decisions import judge_sufficiency  # via PYTHONPATH\n'
        '        # 文言：以決策模型代對話判官；無降級。\n'
        '        v = await judge_sufficiency(\n'
        '            question=question,\n'
        '            expected=expected_answer,\n'
        '            actual=actual_response,\n'
        '            evidence=evidence_context,\n'
        '        )\n'
        '        return {\n'
        '            "passed": v["passed"],\n'
        '            "reasoning": v["reasoning"],\n'
        '            "arguments_for_sufficient": v["arguments_for_sufficient"],\n'
        '            "arguments_for_insufficient": v["arguments_for_insufficient"],\n'
        '        }',
    ),
    (
        "locomo_common.py",
        '    except Exception as e:\n'
        '        logger.error(f"Error judging response: {e}")\n'
        '        # Fallback to simple string matching\n'
        '        is_correct = expected_answer.lower() in actual_response.lower()\n'
        '        return {\n'
        '            "passed": is_correct,\n'
        '            "reasoning": f"Fallback string matching due to error: {\'Match found\' if is_correct else \'No match found\'}",\n'
        '        }',
        '    except Exception as e:\n'
        '        logger.error(f"Error judging response: {e}")\n'
        '        # 文言：判官既敗，則判事不成；逕拋，勿以子串代判。\n'
        '        raise',
    ),
]


# 文言：此二條乃先導：僅改舊判官之模型名，使決策版之舊文得合；
# 其文終為決策版所併，故 --strict 不責其存。
PREPARATORY = {
    ("longmem_common.py",
     '            model=os.getenv("LONGMEM_JUDGE_MODEL", "gpt-4o-2024-08-06"),'),
    ("locomo_common.py",
     '            model=os.getenv("LOCOMO_JUDGE_MODEL", "gpt-4o-mini"),'),
}

def apply(bench_dir: Path) -> list[str]:
    applied = []
    for rel, old, new in PATCHES:
        path = bench_dir / rel
        try:
            text = path.read_text()
        except OSError:
            print(f"  SKIP {rel}: file not found")
            continue
        if new in text:
            continue  # already patched
        if (rel, new) in PREPARATORY and old not in text:
            continue  # 文言：先導之條，已為後條所併。
        if old not in text:
            print(f"  SKIP {rel}: target block not found (already patched differently?)")
            continue
        path.write_text(text.replace(old, new, 1))
        applied.append(rel)
    return applied


def main() -> int:
    # 文言：--strict 者，補丁既施，仍驗其文悉在；缺則以非零退出，使啟動即敗，
    # 不待中途耗費而後覺。
    strict = "--strict" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    bench_dir = Path(args[0]) / "tests" / "bench" if args else _BENCH
    if not bench_dir.exists():
        print(f"error: bench dir not found: {bench_dir}", file=sys.stderr)
        return 1
    applied = apply(bench_dir)
    if applied:
        print(f"patched {len(applied)} block(s): {', '.join(dict.fromkeys(applied))}")
    else:
        print("no changes (already patched or blocks absent)")
    if strict:
        missing = []
        for rel, old, new in PATCHES:
            if (rel, new) in PREPARATORY:
                continue
            try:
                text = (bench_dir / rel).read_text()
            except OSError:
                text = ""
            if new not in text:
                missing.append(rel)
        if missing:
            print(f"STRICT MODE: seams missing after patching: {sorted(set(missing))}",
                  file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
