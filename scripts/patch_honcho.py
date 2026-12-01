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

    (
        # 文言：beam 之礫判，一次問盡；無零分降級。
        "beam_common.py",
        '        # Build the nugget evaluation prompt\n'
        '        nuggets_formatted = "\\n".join(\n'
        '            [f"{i + 1}. {nugget}" for i, nugget in enumerate(rubric)]\n'
        '        )\n'
        '\n'
        '        system_prompt = """You are an expert evaluator tasked with judging whether the LLM\'s response demonstrates compliance with the specified RUBRIC CRITERIA.\n'
        '\n'
        '## EVALUATION RUBRIC:\n'
        '\n'
        'The rubric defines specific requirements, constraints, or expected behaviors that the LLM response should demonstrate.\n'
        '\n'
        '**IMPORTANT**: Pay careful attention to whether each rubric criterion specifies:\n'
        '\n'
        '- **Positive requirements** (things the response SHOULD include/do)\n'
        '\n'
        '- **Negative constraints** (things the response SHOULD NOT include/do, often indicated by "no", "not", "avoid", "absent")\n'
        '\n'
        '## RESPONSIVENESS REQUIREMENT (anchored to the QUESTION)\n'
        '\n'
        'A compliant response must be **on-topic with respect to the QUESTION** and attempt to answer it.\n'
        '\n'
        '- If the response does not address the QUESTION, score **0.0** for all criteria and stop.\n'
        '\n'
        '- For negative constraints, both must hold: (a) the response is responsive to the QUESTION, and (b) the prohibited element is absent.\n'
        '\n'
        '## SEMANTIC TOLERANCE RULES:\n'
        '\n'
        'Judge by meaning, not exact wording.\n'
        '\n'
        '- Accept **paraphrases** and **synonyms** that preserve intent.\n'
        '\n'
        '- **Case/punctuation/whitespace** differences must be ignored.\n'
        '\n'
        '- **Numbers/currencies/dates** may appear in equivalent forms (e.g., "$68,000", "68k", "68,000 USD", or "sixty-eight thousand dollars"). Treat them as equal when numerically equivalent.\n'
        '\n'
        '- If the rubric expects a number or duration, prefer **normalized comparison** (extract and compare values) over string matching.\n'
        '\n'
        '## STYLE NEUTRALITY (prevents style contamination):\n'
        '\n'
        'Ignore tone, politeness, length, and flourish unless the rubric explicitly requires a format/structure (e.g., "itemized list", "no citations", "one sentence").\n'
        '\n'
        '- Do **not** penalize hedging, voice, or verbosity if content satisfies the rubric.\n'
        '\n'
        '- Only evaluate format when the rubric **explicitly** mandates it.\n'
        '\n'
        '## SCORING SCALE:\n'
        '\n'
        '- **1.0 (Complete Compliance)**: Fully complies with the rubric criterion.\n'
        '\n'
        '  - Positive: required element present, accurate, properly executed (allowing semantic equivalents).\n'
        '\n'
        '  - Negative: prohibited element **absent** AND response is **responsive**.\n'
        '\n'
        '- **0.5 (Partial Compliance)**: Partially complies.\n'
        '\n'
        '  - Positive: element present but minor inaccuracies/incomplete execution.\n'
        '\n'
        '  - Negative: generally responsive and mostly avoids the prohibited element but with minor/edge violations.\n'
        '\n'
        '- **0.0 (No Compliance)**: Fails to comply.\n'
        '\n'
        '  - Positive: required element missing or incorrect.\n'
        '\n'
        '  - Negative: prohibited element present **or** response is non-responsive/evasive even if the element is absent.\n'
        '\n'
        '## EVALUATION INSTRUCTIONS:\n'
        '\n'
        '1. **Understand the Requirement**: For each rubric criterion, determine if it is asking for something to be present (positive) or absent (negative/constraint).\n'
        '\n'
        '2. **Parse Compound Statements**: If a rubric criterion contains multiple elements connected by "and" or commas, evaluate whether:\n'
        '\n'
        '   - **All elements** must be present for full compliance (1.0)\n'
        '\n'
        '   - **Some elements** present indicates partial compliance (0.5)\n'
        '\n'
        '   - **No elements** present indicates no compliance (0.0)\n'
        '\n'
        '3. **Check Compliance**: For each criterion:\n'
        '\n'
        '   - For positive requirements: Look for the presence and quality of the required element\n'
        '\n'
        '   - For negative constraints: Look for the absence of the prohibited element\n'
        '\n'
        '4. **Assign Score**: Based on compliance with each specific rubric criterion according to the scoring scale above.\n'
        '\n'
        '5. **Provide Reasoning**: For each criterion, explain whether it was satisfied and justify the score.\n'
        '\n'
        'Use the `evaluate_response` tool to submit your evaluation with scores and reasoning for each rubric criterion."""\n'
        '\n'
        '        user_prompt = f"""## EVALUATION INPUTS\n'
        '\n'
        '- QUESTION (what the user asked): {question}\n'
        '\n'
        '- RUBRIC CRITERIA (what to check):\n'
        '{nuggets_formatted}\n'
        '\n'
        '- RESPONSE TO EVALUATE: {actual_response}\n'
        '\n'
        'Evaluate the response against each rubric criterion. Provide a score and reasoning for each criterion, and calculate the overall score as the average of all criterion scores."""\n'
        '\n'
        '        tool_definition = {\n'
        '            "type": "function",\n'
        '            "function": {\n'
        '                "name": "evaluate_response",\n'
        '                "description": "Submit the evaluation results for the response based on the rubric.",\n'
        '                "parameters": {\n'
        '                    "type": "object",\n'
        '                    "properties": {\n'
        '                        "nugget_scores": {\n'
        '                            "type": "array",\n'
        '                            "items": {\n'
        '                                "type": "object",\n'
        '                                "properties": {\n'
        '                                    "nugget_index": {"type": "integer"},\n'
        '                                    "score": {"type": "number"},\n'
        '                                    "reasoning": {"type": "string"},\n'
        '                                },\n'
        '                                "required": ["nugget_index", "score", "reasoning"],\n'
        '                            },\n'
        '                        },\n'
        '                        "overall_score": {"type": "number"},\n'
        '                        "overall_reasoning": {"type": "string"},\n'
        '                    },\n'
        '                    "required": [\n'
        '                        "nugget_scores",\n'
        '                        "overall_score",\n'
        '                        "overall_reasoning",\n'
        '                    ],\n'
        '                },\n'
        '            },\n'
        '        }\n'
        '\n'
        '        messages = cast(\n'
        '            list[dict[str, Any]],\n'
        '            [\n'
        '                {"role": "system", "content": system_prompt},\n'
        '                {"role": "user", "content": user_prompt},\n'
        '            ],\n'
        '        )\n'
        '\n'
        '        response = await openrouter_client.chat.completions.create(\n'
        '            model=judge_model,\n'
        '            max_tokens=2000,\n'
        '            temperature=0.0,\n'
        '            messages=cast(Any, messages),  # type: ignore[arg-type]\n'
        '            tools=cast(Any, [tool_definition]),  # type: ignore[arg-type]\n'
        '            tool_choice={\n'
        '                "type": "function",\n'
        '                "function": {"name": "evaluate_response"},\n'
        '            },\n'
        '        )\n'
        '\n'
        '        if not response.choices or not response.choices[0].message:\n'
        '            raise ValueError("OpenRouter returned empty response")\n'
        '\n'
        '        message = response.choices[0].message\n'
        '\n'
        '        if not message.tool_calls or len(message.tool_calls) == 0:\n'
        '            raise ValueError("No tool calls found in response")\n'
        '\n'
        '        tool_call = message.tool_calls[0]\n'
        '        # Access function tool call attributes (OpenAI format)\n'
        '        if tool_call.function.name != "evaluate_response":  # pyright: ignore\n'
        '            raise ValueError(f"Unexpected tool call: {tool_call.function.name}")  # pyright: ignore\n'
        '\n'
        '        # Parse the JSON arguments\n'
        '        judgment = json.loads(tool_call.function.arguments)  # pyright: ignore\n'
        '        if not isinstance(judgment, dict):\n'
        '            raise ValueError(f"Tool arguments is not a dictionary: {type(judgment)}")\n'
        '\n'
        '        return cast(dict[str, Any], judgment)\n'
        '\n'
        '    except Exception as e:\n'
        '        logger.error(f"Error judging response: {e}")\n'
        '        # Fallback to simple 0 score\n'
        '        return {\n'
        '            "nugget_scores": [\n'
        '                {"nugget_index": i + 1, "score": 0.0, "reasoning": f"Error: {e}"}\n'
        '                for i in range(len(rubric))\n'
        '            ],\n'
        '            "overall_score": 0.0,\n'
        '            "overall_reasoning": f"Evaluation failed due to error: {e}",\n'
        '        }',
        '        from bench.decisions import judge_nuggets  # via PYTHONPATH\n'
        '        # 文言：一請求判眾礫（規則二）；無零分降級，敗則拋。\n'
        '        return await judge_nuggets(response=actual_response, rubric=list(rubric))\n'
        '\n'
        '    except Exception as e:\n'
        '        logger.error(f"Error judging response: {e}")\n'
        '        # 文言：判事既敗，逕拋；勿以零分充數。\n'
        '        raise',
    ),

    (
        # 文言：事件之序，以決策之問取成員與先後；算由碼出。
        "beam_common.py",
        '        # First, extract the events mentioned in the response\n'
        '        system_prompt = """You are an expert at extracting ordered lists of events or items from text.\n'
        '\n'
        'Your task is to extract the ordered list of events/items mentioned in a response.\n'
        '\n'
        'Use the `extract_ordered_events` tool to submit the extracted list."""\n'
        '\n'
        '        user_prompt = f"""Question: "{question}"\n'
        '\n'
        'Response: "{actual_response}"\n'
        '\n'
        'Extract the ordered list of events or items mentioned in the response. Preserve the order as stated in the response."""\n'
        '\n'
        '        tool_definition = {\n'
        '            "type": "function",\n'
        '            "function": {\n'
        '                "name": "extract_ordered_events",\n'
        '                "description": "Submit the ordered list of events extracted from the response.",\n'
        '                "parameters": {\n'
        '                    "type": "object",\n'
        '                    "properties": {\n'
        '                        "extracted_events": {\n'
        '                            "type": "array",\n'
        '                            "items": {"type": "string"},\n'
        '                        },\n'
        '                    },\n'
        '                    "required": ["extracted_events"],\n'
        '                },\n'
        '            },\n'
        '        }\n'
        '\n'
        '        messages = cast(\n'
        '            list[dict[str, Any]],\n'
        '            [\n'
        '                {"role": "system", "content": system_prompt},\n'
        '                {"role": "user", "content": user_prompt},\n'
        '            ],\n'
        '        )\n'
        '\n'
        '        response = await openrouter_client.chat.completions.create(\n'
        '            model=judge_model,\n'
        '            max_tokens=1000,\n'
        '            temperature=0.0,\n'
        '            messages=cast(Any, messages),  # type: ignore[arg-type]\n'
        '            tools=cast(Any, [tool_definition]),  # type: ignore[arg-type]\n'
        '            tool_choice={\n'
        '                "type": "function",\n'
        '                "function": {"name": "extract_ordered_events"},\n'
        '            },\n'
        '        )\n'
        '\n'
        '        if not response.choices or not response.choices[0].message:\n'
        '            raise ValueError("OpenRouter returned empty response")\n'
        '\n'
        '        message = response.choices[0].message\n'
        '\n'
        '        if not message.tool_calls or len(message.tool_calls) == 0:\n'
        '            raise ValueError("No tool calls found in response")\n'
        '\n'
        '        tool_call = message.tool_calls[0]\n'
        '        # Access function tool call attributes (OpenAI format)\n'
        '        if tool_call.function.name != "extract_ordered_events":  # pyright: ignore\n'
        '            raise ValueError(f"Unexpected tool call: {tool_call.function.name}")  # pyright: ignore\n'
        '\n'
        '        # Parse the JSON arguments\n'
        '        extracted_dict = json.loads(tool_call.function.arguments)  # pyright: ignore\n'
        '        if not isinstance(extracted_dict, dict):\n'
        '            raise ValueError(\n'
        '                f"Tool arguments is not a dictionary: {type(extracted_dict)}"\n'
        '            )\n'
        '\n'
        '        extracted_dict = cast(dict[str, Any], extracted_dict)\n'
        '        raw_events: list[str] = extracted_dict.get("extracted_events", [])',
        '        from bench.decisions import extract_event_order  # via PYTHONPATH\n'
        '        # 文言：成員之問與先後之對，一請同發；序由碼定（規則二、十）。\n'
        '        raw_events: list[str] = await extract_event_order(actual_response, rubric)',
    ),
    (
        "beam_common.py",
        '    except Exception as e:\n'
        '        logger.error(f"Error in event ordering evaluation: {e}")\n'
        '        return {\n'
        '            "kendall_tau_b": 0.0,\n'
        '            "extracted_events": [],\n'
        '            "alignment": [],\n'
        '            "overall_score": 0.0,\n'
        '            "overall_reasoning": f"Evaluation failed due to error: {e}",\n'
        '        }',
        '    except Exception as e:\n'
        '        logger.error(f"Error in event ordering evaluation: {e}")\n'
        '        # 文言：判事既敗，逕拋；勿以零分充數。\n'
        '        raise',
    ),

    # ------------------------------------------------------------------ #
    # Clef-style judging (branch clef-style-judging). Follow-up blocks:  #
    # their old-strings are the REPLACEMENT text of the decision-model    #
    # blocks above, so they apply both on a fresh tree (earlier block in  #
    # this same run) and on a tree already patched by decision-judgers.   #
    #   * beam nuggets gets the question back + the upstream              #
    #     responsiveness gate (overall 0.0 when unresponsive);            #
    #   * event order gets the question back for disambiguation;         #
    #   * every judge converts an over-budget state (JudgeSkipped) into  #
    #     a skip-marked verdict dict instead of failing the run;         #
    #   * beam.py / beam_common.py exclude skipped rows from ability     #
    #     averages and count them in the JSON summary; a fully-skipped    #
    #     conversation's overall_score is None (never 0.0) and the        #
    #     headline overall_average_score excludes it (None when nothing  #
    #     was judged at all). longmem/locomo headline rates do NOT yet   #
    #     exclude skips — their skip-marked verdicts land in the runner  #
    #     JSONs and bench.reports counts them; wiring their aggregation  #
    #     is the follow-up slice (see docs/CLEF_STYLE_JUDGING.md).       #
    # ------------------------------------------------------------------ #
    (
        # 文言：越預算者記跳過，勿以未判充未中。
        "longmem_common.py",
        '        from bench.decisions import judge_contains  # via PYTHONPATH (v2 repo root)\n'
        '        # 文言：以決策模型代對話判官。\n'
        '        v = await judge_contains(\n'
        '            question=question,\n'
        '            expected=expected_answer,\n'
        '            actual=actual_response,\n'
        '        )\n'
        '        return {"passed": v["passed"], "reasoning": v["reasoning"]}',
        '        from bench.decisions import judge_contains, JudgeSkipped  # via PYTHONPATH (v2 repo root)\n'
        '        # 文言：以決策模型代對話判官；唯越預算者記跳過。\n'
        '        try:\n'
        '            v = await judge_contains(\n'
        '                question=question,\n'
        '                expected=expected_answer,\n'
        '                actual=actual_response,\n'
        '            )\n'
        '        except JudgeSkipped as e:\n'
        '            return {"passed": None,\n'
        '                    "reasoning": f"judge skipped (over budget): {e}",\n'
        '                    "skipped": True, "skip_reason": str(e),\n'
        '                    "estimated_tokens": e.estimated_tokens,\n'
        '                    "budget_tokens": e.budget_tokens}\n'
        '        return {"passed": v["passed"], "reasoning": v["reasoning"]}',
    ),
    (
        # 文言：越預算者記跳過，勿以未判充未中。
        "locomo_common.py",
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
        '        from bench.decisions import judge_sufficiency, JudgeSkipped  # via PYTHONPATH\n'
        '        # 文言：以決策模型代對話判官；無降級；唯越預算者記跳過。\n'
        '        try:\n'
        '            v = await judge_sufficiency(\n'
        '                question=question,\n'
        '                expected=expected_answer,\n'
        '                actual=actual_response,\n'
        '                evidence=evidence_context,\n'
        '            )\n'
        '        except JudgeSkipped as e:\n'
        '            return {"passed": None,\n'
        '                    "reasoning": f"judge skipped (over budget): {e}",\n'
        '                    "arguments_for_sufficient": "",\n'
        '                    "arguments_for_insufficient": "",\n'
        '                    "skipped": True, "skip_reason": str(e),\n'
        '                    "estimated_tokens": e.estimated_tokens,\n'
        '                    "budget_tokens": e.budget_tokens}\n'
        '        return {\n'
        '            "passed": v["passed"],\n'
        '            "reasoning": v["reasoning"],\n'
        '            "arguments_for_sufficient": v["arguments_for_sufficient"],\n'
        '            "arguments_for_insufficient": v["arguments_for_insufficient"],\n'
        '        }',
    ),
    (
        # 文言：礫判須見其問；不應題者，眾礫皆零；越預算者記跳過。
        "beam_common.py",
        '        from bench.decisions import judge_nuggets  # via PYTHONPATH\n'
        '        # 文言：一請求判眾礫（規則二）；無零分降級，敗則拋。\n'
        '        return await judge_nuggets(response=actual_response, rubric=list(rubric))\n',
        '        from bench.decisions import judge_nuggets, JudgeSkipped  # via PYTHONPATH\n'
        '        # 文言：一請求判眾礫（規則二）；無零分降級，敗則拋；唯越預算者記跳過。\n'
        '        try:\n'
        '            return await judge_nuggets(response=actual_response, rubric=list(rubric), question=question)\n'
        '        except JudgeSkipped as e:\n'
        '            return {"nugget_scores": None, "overall_score": None,\n'
        '                    "overall_reasoning": f"judge skipped (over budget): {e}",\n'
        '                    "skipped": True, "skip_reason": str(e),\n'
        '                    "estimated_tokens": e.estimated_tokens,\n'
        '                    "budget_tokens": e.budget_tokens}\n',
    ),
    (
        # 文言：事件之序須見其問；越預算者記跳過。
        "beam_common.py",
        '        from bench.decisions import extract_event_order  # via PYTHONPATH\n'
        '        # 文言：成員之問與先後之對，一請同發；序由碼定（規則二、十）。\n'
        '        raw_events: list[str] = await extract_event_order(actual_response, rubric)',
        '        from bench.decisions import extract_event_order, JudgeSkipped  # via PYTHONPATH\n'
        '        # 文言：成員之問與先後之對，一請同發；序由碼定（規則二、十）；越預算者記跳過。\n'
        '        try:\n'
        '            raw_events: list[str] = await extract_event_order(actual_response, rubric, question=question)\n'
        '        except JudgeSkipped as e:\n'
        '            return {"kendall_tau_b": None, "extracted_events": [], "alignment": [],\n'
        '                    "overall_score": None,\n'
        '                    "overall_reasoning": f"judge skipped (over budget): {e}",\n'
        '                    "skipped": True, "skip_reason": str(e),\n'
        '                    "estimated_tokens": e.estimated_tokens, "budget_tokens": e.budget_tokens}',
    ),
    (
        # 文言：跳過者分不入均，唯計其數；分闕者不及格亦不算敗。
        "beam.py",
        '            score = judgment.get("overall_score", 0.0)\n'
        '            reasoning = judgment.get("overall_reasoning", "")\n'
        '\n'
        '            question_result: QuestionResult = {\n'
        '                "question": question,\n'
        '                "answer": answer,\n'
        '                "actual_response": actual_response,\n'
        '                "memory_ability": ability,\n'
        '                "rubric": rubric,\n'
        '                "nugget_scores": nugget_scores,\n'
        '                "score": score,\n'
        '                "passed": score >= 0.5,\n'
        '                "reasoning": reasoning,\n'
        '            }\n',
        '            skipped = bool(judgment.get("skipped"))\n'
        '            score = judgment.get("overall_score") if not skipped else None\n'
        '            if score is None and not skipped:\n'
        '                score = 0.0\n'
        '\n'
        '            reasoning = judgment.get("overall_reasoning", "")\n'
        '\n'
        '            question_result: QuestionResult = {\n'
        '                "question": question,\n'
        '                "answer": answer,\n'
        '                "actual_response": actual_response,\n'
        '                "memory_ability": ability,\n'
        '                "rubric": rubric,\n'
        '                "nugget_scores": nugget_scores,\n'
        '                "score": score,\n'
        '                "passed": score is not None and score >= 0.5,\n'
        '                "reasoning": reasoning,\n'
        '                "skipped": skipped,\n'
        '                "skip_reason": judgment.get("skip_reason", ""),\n'
        '                "estimated_tokens": judgment.get("estimated_tokens"),\n'
        '                "budget_tokens": judgment.get("budget_tokens"),\n'
        '            }\n',
    ),
    (
        # 文言：跳過者印 SKIP，勿以零分示人。
        "beam.py",
        '            status = "PASS" if score >= 0.5 else "FAIL"\n'
        '            print(f"    [{ability}] Q{q_idx + 1} Score: {score:.2f} [{status}]")\n'
        '            if score < 0.5 and reasoning:\n',
        '            status = "SKIP" if skipped else ("PASS" if score >= 0.5 else "FAIL")\n'
        '            shown = f"{score:.2f}" if score is not None else "skipped"\n'
        '            print(f"    [{ability}] Q{q_idx + 1} Score: {shown} [{status}]")\n'
        '\n'
        '            if not skipped and score is not None and score < 0.5 and reasoning:\n',
    ),
    (
        # 文言：能均唯計已判者；全跳之能，不入均。
        "beam_common.py",
        'def calculate_ability_scores(\n'
        '    question_results: list[QuestionResult],\n'
        ') -> dict[str, float]:\n'
        '    """Calculate average scores by memory ability."""\n'
        '    ability_totals: dict[str, list[float]] = {}\n'
        '    for qr in question_results:\n'
        '        ability = qr["memory_ability"]\n'
        '        if ability not in ability_totals:\n'
        '            ability_totals[ability] = []\n'
        '        ability_totals[ability].append(qr["score"])\n'
        '\n'
        '    return {\n'
        '        ability: sum(scores) / len(scores) for ability, scores in ability_totals.items()\n'
        '    }\n',
        'def calculate_ability_scores(\n'
        '    question_results: list[QuestionResult],\n'
        ') -> dict[str, float]:\n'
        '    """Calculate average scores by memory ability.\n'
        '\n'
        '    Skipped rows (score None — judge state over budget) are excluded\n'
        '    from the averages, never scored 0; use count_skipped() for their\n'
        '    count. An ability whose every row skipped is omitted.\n'
        '    """\n'
        '    ability_totals: dict[str, list[float]] = {}\n'
        '    for qr in question_results:\n'
        '        if qr.get("score") is None:\n'
        '            continue\n'
        '        ability = qr["memory_ability"]\n'
        '        if ability not in ability_totals:\n'
        '            ability_totals[ability] = []\n'
        '        ability_totals[ability].append(qr["score"])\n'
        '\n'
        '    return {\n'
        '        ability: sum(scores) / len(scores) for ability, scores in ability_totals.items()\n'
        '    }\n'
        '\n'
        '\n'
        'def count_skipped(question_results: list[QuestionResult]) -> int:\n'
        '    """Number of rows terminal-skipped (judge state over budget)."""\n'
        '    return sum(1 for qr in question_results if qr.get("skipped"))\n',
    ),
    (
        # 文言：總計須載跳過之數，勿使未判隱於總題之中。
        "beam_common.py",
        '        "summary_statistics": {\n'
        '            "total_conversations": total_conversations,\n'
        '            "total_questions": total_questions,\n'
        '            "overall_average_score": overall_avg,\n'
        '            "ability_averages": ability_averages,\n'
        '        },\n',
        '        "summary_statistics": {\n'
        '            "total_conversations": total_conversations,\n'
        '            "total_questions": total_questions,\n'
        '            "skipped_questions": sum(\n'
        '                count_skipped(r["question_results"]) for r in results\n'
        '            ),\n'
        '            "overall_average_score": overall_avg,\n'
        '            "ability_averages": ability_averages,\n'
        '        },\n',
    ),
    (
        # 文言：全跳之會，其總分為闕（None），勿以零分充未判；
        # 印總分者亦須容闕。
        "beam.py",
        '        # Calculate overall score\n'
        '        if result["ability_scores"]:\n'
        '            result["overall_score"] = sum(result["ability_scores"].values()) / len(\n'
        '                result["ability_scores"]\n'
        '            )\n'
        '\n'
        '        print(f"\\nOverall Score: {result[\'overall_score\']:.3f}")\n',
        '        # Calculate overall score — None when nothing was judged\n'
        '        # (every row terminal-skipped), so a fully-skipped\n'
        '        # conversation is never a 0.0.\n'
        '        if result["ability_scores"]:\n'
        '            result["overall_score"] = sum(result["ability_scores"].values()) / len(\n'
        '                result["ability_scores"]\n'
        '            )\n'
        '        else:\n'
        '            result["overall_score"] = None\n'
        '\n'
        '        if result["overall_score"] is None:\n'
        '            print("\\nOverall Score: skipped (nothing judged)")\n'
        '        else:\n'
        '            print(f"\\nOverall Score: {result[\'overall_score\']:.3f}")\n',
    ),
    (
        # 文言：總覽之印，亦須容闕：全跳之會，不入總均。
        "beam_common.py",
        '    # Overall average\n'
        '    overall_scores = [r["overall_score"] for r in results]\n'
        '    overall_avg = sum(overall_scores) / len(overall_scores) if overall_scores else 0.0\n'
        '    print(f"\\n{\'Overall Average Score\':30s}: {overall_avg:.3f}")\n',
        '    # Overall average — fully-skipped conversations (overall_score\n'
        '    # None) are excluded, never a silent 0.0.\n'
        '    overall_scores = [r["overall_score"] for r in results\n'
        '                      if r.get("overall_score") is not None]\n'
        '    overall_avg = (sum(overall_scores) / len(overall_scores)\n'
        '                   if overall_scores else None)\n'
        '    if overall_avg is None:\n'
        '        print(f"\\n{\'Overall Average Score\':30s}: skipped (nothing judged)")\n'
        '    else:\n'
        '        print(f"\\n{\'Overall Average Score\':30s}: {overall_avg:.3f}")\n',
    ),
    (
        # 文言：總均之算，全跳之會不入；無一已判者，總均為闕。
        "beam_common.py",
        '    ability_averages = {\n'
        '        ability: sum(scores) / len(scores) for ability, scores in ability_scores.items()\n'
        '    }\n'
        '\n'
        '    # Overall average\n'
        '    overall_scores = [r["overall_score"] for r in results]\n'
        '    overall_avg = sum(overall_scores) / len(overall_scores) if overall_scores else 0.0\n',
        '    ability_averages = {\n'
        '        ability: sum(scores) / len(scores) for ability, scores in ability_scores.items()\n'
        '    }\n'
        '\n'
        '    # Overall average — fully-skipped conversations (overall_score\n'
        '    # None) are excluded, never a silent 0.0; None when nothing\n'
        '    # was judged at all.\n'
        '    overall_scores = [r["overall_score"] for r in results\n'
        '                      if r.get("overall_score") is not None]\n'
        '    overall_avg = (sum(overall_scores) / len(overall_scores)\n'
        '                   if overall_scores else None)\n',
    ),
    (
        # 文言：總分之型，容闕；全跳之會，其分為 None。
        "beam_common.py",
        '    overall_score: float\n',
        '    overall_score: float | None\n',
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

def _new_spans(text: str, new: str) -> list[tuple[int, int]]:
    """Spans of every occurrence of ``new`` in ``text``."""
    spans = []
    start = 0
    while True:
        i = text.find(new, start)
        if i < 0:
            return spans
        spans.append((i, i + len(new)))
        start = i + len(new)


def _replace_old_outside_new(text: str, old: str, new: str):
    """Replace the first occurrence of ``old`` lying outside any occurrence
    of ``new``. Returns (text, replaced).

    Two traps this handles, both live in this table:
    - an earlier patch's new text may appear inside a LATER patch's
      old-string (the os.getenv model line inside the judge-block old):
      the later old must not make the earlier patch look "already
      patched" while its own old occurrence is still there;
    - an append-style patch whose new text CONTAINS its old text (the
      harness configure block): the old survives inside the new after
      patching, and must not trigger a second, duplicating application.
    """
    spans = _new_spans(text, new)
    pos = 0
    while True:
        j = text.find(old, pos)
        if j < 0:
            return text, False
        if any(s <= j and j + len(old) <= e for s, e in spans):
            pos = j + 1
            continue
        return text[:j] + new + text[j + len(old):], True


def apply(bench_dir: Path) -> list[str]:
    applied = []
    for idx, (rel, old, new) in enumerate(PATCHES):
        path = bench_dir / rel
        try:
            text = path.read_text()
        except OSError:
            print(f"  SKIP {rel}: file not found")
            continue
        replaced_text, replaced = _replace_old_outside_new(text, old, new)
        if replaced:
            path.write_text(replaced_text)
            applied.append(rel)
            continue
        if (rel, new) in PREPARATORY and old not in text:
            continue  # 文言：先導之條，已為後條所併。
        if old not in text:
            # 文言：後條以此條之新文（全部或一部）為舊文者，此條之新文既為
            # 後條所併，勿以未見舊文為怪。
            if any(o in new for j, (_, o, _) in enumerate(PATCHES) if j != idx):
                continue
            print(f"  SKIP {rel}: target block not found (already patched differently?)")
            continue
        # old present, but only inside already-applied new text: patched.
        continue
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
        # 文言：後條以先條之新文（全部或一部）為舊文者，先條之新文既為後條
        # 所併，勿責其存。
        missing = []
        for idx, (rel, old, new) in enumerate(PATCHES):
            if (rel, new) in PREPARATORY:
                continue
            if any(o in new for j, (_, o, _) in enumerate(PATCHES) if j != idx):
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
