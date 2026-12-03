import argparse
import json
import os
import pandas as pd
import sys
import time
from datetime import datetime
from pydantic import ValidationError
from tqdm import tqdm


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "../../.."))

if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
    
from TripCraft.agents.prompts import planner_agent_prompt_direct_og
from TripCraft.memory.source.integrated_api import Planner
from TripCraft.memory.source.memory_manager import Memory_Manager
from TripCraft.memory.utils.validatejson import TravelPlan
from TripCraft.memory.utils.checkMemories import check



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



def extract_json(raw_output):
    decoder = json.JSONDecoder()

    # Find the first JSON array
    start = raw_output.find('[')

    if start == -1:
        raise ValueError("No JSON array found")

    # Decode only the first complete JSON object
    parsed, end = decoder.raw_decode(raw_output[start:])

    if not isinstance(parsed, list):
        raise ValueError("Expected a JSON array")

    return parsed

def load_csv_data(filename):
    data = pd.read_csv(filename)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="qwen")
    parser.add_argument("--output_dir", type=str, default="./")
    parser.add_argument("--input", type=str, required=True, help="Path to the reference_info.csv file")
    args = parser.parse_args()

    data = load_csv_data(args.input)

    all_data = data.to_dict(orient='records')
    chunk_size = 4
    chunked_list = [
        all_data[i : i + chunk_size]
        for i in range(0, len(all_data), chunk_size)
    ]

    for test_index,query_data_list in enumerate(tqdm(chunked_list,desc="Processing Test")):

        planner = Planner(model_name=args.model_name, agent_prompt=planner_agent_prompt_direct_og)
        memory = Memory_Manager()
        metrics_rows = []
        postprocess_metrics_rows = []
        results_rows = []
        postprocess_results_rows = []
        iter_dir = os.path.join(args.output_dir, f"batch_{test_index + 1}")
        os.makedirs(iter_dir, exist_ok=True)
        for conv_idx, query_data in enumerate(tqdm(query_data_list, desc="Processing data")):

            reference_information = query_data['reference_information']
            if pd.isna(query_data['persona']) or query_data['persona'] == "": 
                memory_context = memory.retrieve_memory(query_data['query'],query_data['user_id'])
                memory.add_memory(query_data['query'],query_data['user_id'],time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            else :
                memory_context = memory.retrieve_memory(query_data['query'],query_data['user_id'], query_data['persona'])
                memory.add_memory(query_data['query'],query_data['user_id'],query_data['persona'],datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

            planner_results = planner.run(reference_information, query_data['query'],query_data['persona'],memory_context)
            results = planner_results.split("</think>")[-1].strip()

            raw_json = planner.postprocess(results)
            json_results = raw_json.split("</think>")[-1].strip()
            if json_results.startswith("```"):
                json_results = json_results.strip("`").removeprefix("json").strip()

            parsed_plan, is_valid = validate_plan(json_results)

            if is_valid:
                print("Valid travel plan!")

                filename = f"{conv_idx+1}_planner_parsed.json"
                with open(os.path.join(iter_dir, filename), "w", encoding="utf-8") as f:
                    json.dump(parsed_plan, f, indent=4, ensure_ascii=False)
                    
            else:
                print("Invalid generated plan!")
                generated_plan = None

            metrics_rows.append({
                "query_id": conv_idx + 1,
                "model": args.model_name,
                **(planner.last_metrics or {})
            })
            results_rows.append({
                "query_id": conv_idx + 1,
                "model": args.model_name,
                "generated_plan": results
            })
            postprocess_results_rows.append({
                "query_id": conv_idx + 1,
                "model": args.model_name,
                "generated_plan": json_results
            })
            postprocess_metrics_rows.append({
                "query_id": conv_idx +1,
                "model": args.model_name,
                **(planner.last_metrics_postprocess or {})
            })


        metrics_file = os.path.join(
            iter_dir,
            f"{args.model_name}_metrics.csv"
        )
        postprocess_metrics_file = os.path.join(
            iter_dir,
            f"{args.model_name}_postprocess_metrics.csv"
        )
        results_file = os.path.join(
            iter_dir,
            f"{args.model_name}_results.csv"
        )
        postprocess_results_file = os.path.join(
            iter_dir,
            f"{args.model_name}_postprocessresults.csv"
        )
        pd.DataFrame(results_rows).to_csv(results_file, index=False)

        pd.DataFrame(metrics_rows).to_csv(metrics_file, index=False)

        pd.DataFrame(postprocess_metrics_rows).to_csv(postprocess_metrics_file, index=False)
        
        pd.DataFrame(postprocess_results_rows).to_csv(postprocess_results_file, index=False)

        print(f"Metrics saved to: {iter_dir}")

        check(test_index,iter_dir)
