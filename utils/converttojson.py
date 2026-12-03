import json
import os
import sys
import argparse
import pandas as pd
from tqdm import tqdm
import requests 


from langchain.prompts import PromptTemplate
from pydantic import ValidationError

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "../../.."))

if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from TripCraft.memory.utils.validatejson import TravelPlan
from TripCraft.agents.prompts import format_to_json_prefix

def validate_plan(raw_output):
    try:
        # Convert JSON string into Python objects
        data = json.loads(raw_output)

        # Validate against Pydantic schema
        validated = TravelPlan.model_validate(data)

        return validated.model_dump(), True

    except json.JSONDecodeError as e:
        print("Invalid JSON:", e)
    except ValidationError as e:
        print("Schema validation failed:")
        print(e)

    return None, False

def converttojson(output) -> str:

    agent_prompt_postprocess: PromptTemplate = format_to_json_prefix

    prompt = agent_prompt_postprocess.format(output=output)
    response = requests.post(
        "http://localhost:30000/v1/chat/completions",
        json={
            "model": "Qwen3.8-27B-NVFP4",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a travel-plan JSON conversion assistant. "
                        "Convert the provided travel plan into the required JSON format. "
                        "Preserve all original information. Do not invent, modify, "
                        "or omit details. Return only JSON."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.0,
            "max_tokens": 16384,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "travel_plan",
                    "schema": TravelPlan.model_json_schema()
                }
            }
        },
        timeout=600
    )
    response.raise_for_status()
    response_data = response.json()

    result = response_data["choices"][0]["message"]["content"]

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # parser.add_argument("--model_name", type=str, default="qwen")
    parser.add_argument("--output_dir", type=str, default="qwen")
    parser.add_argument("--input", type=str, default="qwen")
    args = parser.parse_args()

    data = pd.read_csv(args.input)

    result_list = data.to_dict(orient='records')

    for number, result in enumerate(tqdm(result_list, desc="Processing data")):
        raw_json = converttojson(result)
        json_results = raw_json.split("</think>")[-1].strip()
        if json_results.startswith("```"):
            json_results = json_results.strip("`").removeprefix("json").strip()

        parsed_plan, is_valid = validate_plan(json_results)

        if is_valid:
            print("Valid travel plan!")

            filename = f"{number+1}_planner_parsed.json"
            with open(os.path.join(args.output_dir, filename), "w", encoding="utf-8") as f:
                json.dump(parsed_plan, f, indent=4, ensure_ascii=False)
                
        else:
            print("Invalid generated plan!")
            generated_plan = None