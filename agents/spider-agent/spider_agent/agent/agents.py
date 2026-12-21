import logging
import os
import re
from typing import Dict, List, Optional

from spider_agent.agent.prompts import ELT_ACTION_HELP, ELT_SYSTEM
from spider_agent.agent.action import (
    Action, Bash, Terminate, CreateFile, EditFile, SNOWFLAKE_EXEC_SQL,
    SF_GET_TABLES, SF_GET_TABLE_INFO, SF_SAMPLE_ROWS,
)
from spider_agent.envs.spider_agent import Spider_Agent_Env
from spider_agent.agent.models import call_llm


logger = logging.getLogger("spider_agent")
MAX_PROVIDER_ATTEMPTS = 4
MAX_CONSECUTIVE_PARSE_FAILURES = 4


class PromptAgent:
    def __init__(
        self,
        model="gpt-4",
        max_tokens=1500,
        top_p=0.9,
        temperature=0.5,
        max_memory_length=10,
        max_steps=15,
        use_plan=False
    ):
        
        if min(max_steps, max_tokens, max_memory_length) <= 0:
            raise ValueError("Use positive step, token and memory limits")
        self.model = model
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.temperature = temperature
        self.max_memory_length = max_memory_length
        self.max_steps = max_steps
        
        self.thoughts = []
        self.responses = []
        self.actions = []
        self.observations = []
        self.system_message = ""
        self.history_messages = []
        self.env = None
        self.codes = []
        self.work_dir = "/workspace"
        if use_plan:
            raise ValueError("ELT runs exclude reference plans from solver instructions")
        
    def set_env_and_task(self, env: Spider_Agent_Env):
        self.env = env
        self.thoughts = []
        self.responses = []
        self.actions = []
        self.observations = []
        self.codes = []
        self.history_messages = []
        self.instruction = self.env.task_config['instruction']
        
        self._AVAILABLE_ACTION_CLASSES = [Bash, Terminate, CreateFile, EditFile, SNOWFLAKE_EXEC_SQL, SF_GET_TABLES, SF_GET_TABLE_INFO, SF_SAMPLE_ROWS]
        action_space = "\n\n".join(ELT_ACTION_HELP[cls.__name__] for cls in self._AVAILABLE_ACTION_CLASSES)
        self.system_message = ELT_SYSTEM.format(work_dir=self.work_dir, action_space=action_space, task=self.instruction, max_steps=self.max_steps)

        
        self.history_messages.append({
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": self.system_message 
                },
            ]
        })
        
    def predict(self, obs: Dict=None) -> List:
        """
        Predict the next action(s) based on the current observation.
        """    
        
        assert len(self.observations) == len(self.actions) and len(self.actions) == len(self.thoughts) \
            , "The number of observations and actions should be the same."

        step_cost = 0
        for _ in range(MAX_PROVIDER_ATTEMPTS):
            messages = self.history_messages.copy()
            messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Observation: {}\n".format(str(obs))
                    }
                ]
            })  
            status, response, cost = call_llm({
                "model": self.model,
                "messages": messages,
                "max_tokens": self.max_tokens,
                "top_p": self.top_p,
                "temperature": self.temperature
            })
            step_cost += cost
            response = response.strip() if isinstance(response, str) else ""
            if status:
                break
            if response not in ("context_length_exceeded", "rate_limit_exceeded",
                                "max_tokens", "unknown_error"):
                raise RuntimeError(f"Failed to call LLM, response: {response}")
            if response == "context_length_exceeded":
                if os.environ.get("ELT_PILOT_TRACE"):
                    raise RuntimeError(response)
                pairs = (len(self.history_messages) - 1) // 2
                self.history_messages = self.history_messages[:1] + self.history_messages[1 + 2 * ((pairs + 1) // 2):]
            # Retry transient errors with the same history.
        else:
            raise RuntimeError(f"Failed to call LLM after {MAX_PROVIDER_ATTEMPTS} attempts")

        thought_match = re.search(r'Thought:(.*?)Action', response, flags=re.DOTALL)
        thought = thought_match.group(1).strip() if thought_match else response
        try:
            action = self.parse_action(response)
        except ValueError:
            logger.warning("Failed to parse action from response")
            action = None
        

        self._add_message(obs, thought, action)
        self.observations.append(obs)
        self.thoughts.append(thought)
        self.responses.append(response)
        self.actions.append(action)

        # if action is not None:
        #     self.codes.append(action.code)
        # else:
        #     self.codes.append(None)

        return response, action, step_cost
        
    
    def _add_message(self, observations: str, thought: str, action: Action):
        self.history_messages.append({
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Observation: {}".format(observations)
                }
            ]
        })
        self.history_messages.append({
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "Thought: {}\n\nAction: {}".format(thought, str(action))
                }
            ]
        })
        if len(self.history_messages) > self.max_memory_length*2+1:
            self.history_messages = [self.history_messages[0]] + self.history_messages[-self.max_memory_length*2:]
    
    def parse_action(self, output: Optional[str]) -> Optional[Action]:
        """ Parse action from text """
        if not output:
            return None
        action_string = ""
        patterns = [r'["\']?Action["\']?:? (.*?)Observation',r'["\']?Action["\']?:? (.*?)Thought', r'["\']?Action["\']?:? (.*?)$', r'^(.*?)Observation']

        for p in patterns:
            match = re.search(p, output, flags=re.DOTALL)
            if match:
                action_string = match.group(1).strip()
                break
        if action_string == "":
            action_string = output.strip()
        
        output_action = None
        for action_cls in self._AVAILABLE_ACTION_CLASSES:
            action = action_cls.parse_action_from_text(action_string)
            if action is not None:
                output_action = action
                break
        if output_action is None:
            action_string = action_string.replace(r"\_", "_").replace("'''", "```")
            for action_cls in self._AVAILABLE_ACTION_CLASSES:
                action = action_cls.parse_action_from_text(action_string)
                if action is not None:
                    output_action = action
                    break
        
        return output_action
    

    
    def run(self):
        assert self.env is not None, "Environment is not set."
        obs = "You are in the folder now."
        parse_failures = 0
        last_action = None
        last_observation = None
        total_cost = 0
        for step_idx in range(1, self.max_steps + 1):
            _, action, step_cost = self.predict(obs)
            total_cost += step_cost
            logger.info("Step %d: %s; total cost: %.2f", step_idx, action, total_cost)
            if action is None:
                parse_failures += 1
                if (os.getenv("ELT_PILOT_EXPLICIT_FINISH") != "1"
                        and parse_failures >= MAX_CONSECUTIVE_PARSE_FAILURES):
                    logger.info("Failed to parse action from response, stop.")
                    break
                obs = "Failed to parse action from your response, make sure you provide a valid action."
                continue

            parse_failures = 0
            observation, done = self.env.step(action)
            if done:
                logger.info("The task is done.")
                return True, action.output if isinstance(action, Terminate) else ""

            obs = observation
            if action == last_action and observation == last_observation:
                obs = (
                    f"{observation}\n[The same action returned the same observation. "
                    "If polling for progress, wait before polling again. Otherwise try a different action.]"
                )
            last_action, last_observation = action, observation

        return False, ""

    def get_trajectory(self):
        trajectory = []
        for i in range(len(self.observations)):
            trajectory.append({
                "observation": self.observations[i],
                "thought": self.thoughts[i],
                "action": str(self.actions[i]),
                # "code": self.codes[i],
                "response": self.responses[i]
            })
        trajectory_log = {
            "Task": self.instruction,
            "system_message": self.system_message,
            "trajectory": trajectory
        }
        return trajectory_log
