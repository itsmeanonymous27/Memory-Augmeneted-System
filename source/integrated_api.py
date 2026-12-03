import os
import requests
import sys
import time
from langchain.prompts import PromptTemplate

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "../../.."))

if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from TripCraft.agents.prompts import planner_agent_prompt_direct_og, format_to_json_prefix
from TripCraft.memory.utils.validatejson import TravelPlan

class Planner:
    def __init__(self,
                 agent_prompt: PromptTemplate = planner_agent_prompt_direct_og,
                 model_name: str = 'qwen',
                 ) -> None:
        self.agent_prompt = agent_prompt
        self.agent_prompt_postprocess: PromptTemplate = format_to_json_prefix
        self.model_name = model_name
        self.last_metrics = None
        self.last_metrics_postprocess = None
        
        if model_name in ['qwen']:
            if model_name == 'qwen':
                self.sglang_url = "http://localhost:30000/generate"

        print(f"PlannerAgent {model_name} loaded.")

    
    def run(self, text, query, persona, memory_context="",log_file=None) -> str:

        self.last_metrics = None

        prompt = self._build_agent_prompt(
            text, query, persona, memory_context
        )

        if log_file:
            log_file.write('\n---------------Planner\n' + prompt)

        start_time = time.perf_counter()

        if self.model_name == 'qwen':
            response = requests.post(
                self.sglang_url,
                json={
                    "text": prompt,
                    "sampling_params": {
                        "temperature": 0.0,
                        "max_new_tokens": 16384
                    }
                },
                timeout=600
            )
            response.raise_for_status()
            response_data = response.json()

            result = response_data["text"]
            meta = response_data.get("meta_info", {})

            input_tokens = meta.get("prompt_tokens")
            output_tokens = meta.get("completion_tokens")

            latency = time.perf_counter() - start_time

            total_tokens = (
                input_tokens + output_tokens
                if input_tokens is not None and output_tokens is not None
                else None
            )

            self.last_metrics = {
                "latency_seconds": latency,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens
            }

            return result

    def postprocess(self, output) -> str:
    
            self.last_metrics_postprocess = None
            prompt = self._build_agent_prompt_postprocess(
                        output
                    )
            
    
            start_time = time.perf_counter()
    
            if self.model_name == 'qwen':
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
                usage = response_data.get("usage", {})
                input_tokens = usage.get("prompt_tokens")
                output_tokens = usage.get("completion_tokens")
                total_tokens = usage.get("total_tokens")
                    
                latency = time.perf_counter() - start_time
    
                total_tokens = (
                    input_tokens + output_tokens
                    if input_tokens is not None and output_tokens is not None
                    else None
                )
    
                self.last_metrics_postprocess = {
                    "latency_seconds": latency,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens
                }
    
                return result
    
        

    def _build_agent_prompt(self, text, query, persona, memory_context="") -> str:

        return self.agent_prompt.format(text=text, query=query, persona=persona, memory_context=memory_context)

    def _build_agent_prompt_postprocess(self, output) -> str:
    
        return self.agent_prompt_postprocess.format(output=output)

