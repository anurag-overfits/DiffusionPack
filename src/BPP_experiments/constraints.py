from openai import OpenAI
from pydantic import BaseModel
from BPP_experiments.prompts import PROJECT_PROMPT, GUIDE_PROMPT
from BPP_experiments.config import color_to_index, LLMConfig, COLORS_CUBOIDS, Weights
from BPP_experiments.util import plot_cuboids_pretty_plotly
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os 
import ipdb

class ProjectionFormat(BaseModel):
    code: str

class GuidanceFormat(BaseModel):
    code: str

class LLMPrompt:
    def __init__(self, resp_type="projection",config=None):
        openai_key = os.getenv("OPENAI_API_KEY")
        # Build the client lazily: without a key the app can still run model
        # inference + projection; only the LLM-based preference features need it.
        self.client = OpenAI(api_key=openai_key) if openai_key else None
        self.config = config
        self.resp_type=resp_type

    @property
    def available(self):
        """True if an OpenAI client is configured (i.e. OPENAI_API_KEY is set)."""
        return self.client is not None

    def call_llm(self, messages):
        """
        Send messages to the LLM and return the assistant's reply.
        type: either projection or guidance
        """
        if self.client is None:
            raise RuntimeError(
                "OPENAI_API_KEY is not set; LLM-based preference generation is "
                "unavailable. Set the key to enable soft/hard preferences."
            )
        response = self.client.chat.completions.parse(
            model="gpt-4o-2024-08-06",
            messages=messages,
            temperature=self.config.llm_temperature,
            response_format=ProjectionFormat if self.resp_type=="projection" else GuidanceFormat,
        )
        return response

    def generate_code(self, command):
        """Generate code from natural language command."""
        system_prompt = {"role": "system", "content": PROJECT_PROMPT if self.resp_type=="projection" else GUIDE_PROMPT }
        user_prompt = {
            "role": "user",
            "content": f"Generate the function for this command:\n\n{command}",
        }
        response = self.call_llm([system_prompt, user_prompt])
        return response
    
    def extract_info(self, response):
        info=response.choices[0].message.parsed
        return info.code

    def update_centroids(self, centroids, dimensions, index_dict, code_str):
        """Generates and executes LLM code to update centroids."""
        # Prepare local variables to pass into exec
        local_vars = {
            "torch": torch,
            "centroids": centroids.clone(),  # clone to avoid in-place ops
            "dimensions": dimensions,
            "index_dict": index_dict,
        }

        try:
            # Dynamically define the function from the LLM response
            exec(code_str, {}, local_vars)
            print("LLM Code:\n", code_str)

            # Assume the function defined is called project_centroids
            updated = local_vars["project_centroids"](
                local_vars["centroids"],
                local_vars["dimensions"],
                local_vars["index_dict"],
            )
            return updated

        except Exception as e:
            print("Error executing generated function:", e)
            print("LLM Code:\n", code_str)
            return centroids  # return original if failed
        
    def get_cost_function(self, code_str):
        """Generates and executes LLM code to compute cost with torch access."""

        # Create a restricted execution context with torch, nn, and F available
        local_context = {
            "torch": torch,
            "nn": nn,
            "F": F,
        }

        try:
            # Dynamically define the function from the LLM response
            exec(code_str, local_context)

            print("LLM Code:\n", code_str)

            # Assume the function defined is called cost_function
            return local_context.get("cost_function")

        except Exception as e:
            print("Error executing generated function:", e)
            print("LLM Code:\n", code_str)
            return None
        
    def compute_gradient(self, cost_function, positions, dimensions):
        """
        Computes the gradient of a given cost function with respect to positions.
        Returns a tensor shape: [BS,Horizon,channels=3]
        """
        with torch.enable_grad():
            positions.requires_grad_(True)
            dimensions.requires_grad_(True)
            costs = cost_function(positions, dimensions, color_to_index) 
            # print(positions.shape, dimensions.shape, costs.shape, costs, cost_function)
            if costs.shape[0] != positions.shape[0]:
                raise ValueError("The cost function must return a cost of following shape (BS,Horizon)")
            gradients = torch.autograd.grad(
                outputs=costs,
                inputs=positions,
                grad_outputs=torch.ones_like(costs),
                retain_graph=False,
                create_graph=True, 
                allow_unused=True,
            )[0]
        return gradients 

if __name__ == "__main__":
    data = torch.tensor(
        np.array(
            [
                [[0.95, 0.3, 0.95], [0.1, 0.6, 0.1]],
                [[0.5, 0.25, 0.45], [1.0, 0.5, 0.9]],
                [[0.5, 0.75, 0.45], [1.0, 0.5, 0.9]],
                [[0.5, 0.75, 0.95], [1.0, 0.3, 0.1]],
                [[0.15, 0.95, 0.95], [0.3, 0.1, 0.1]],
                [[0.65, 0.95, 0.95], [0.7, 0.1, 0.1]],
                [[0.2, 0.3, 0.95], [0.4, 0.6, 0.1]],
                [[0.65, 0.3, 0.95], [0.5, 0.6, 0.1]],
            ]
        )
    )

    inpainting_constraints = "All the objects should be on the ground. Make sure that red stays aligned to the left wall"
    soft_constraints="Keep the heavier objects on the bottom"
    centroids = data[:, 0, :].reshape(1, 8, 3).repeat(16, 1, 1)
    dimensions = data[:, 1, :].reshape(1, 8, 3).repeat(16, 1, 1)
    config = LLMConfig()
    projection_agent = LLMPrompt(config=config,resp_type="projection")
    guidance_agent = LLMPrompt(config=config,resp_type="guidance")

    response = projection_agent.generate_code(inpainting_constraints)
    code_str=projection_agent.extract_info(response)
    # feedback loop here
    updated_centroids= projection_agent.update_centroids(
        centroids, dimensions, color_to_index, code_str
    )

    plot_cuboids_pretty_plotly(centroids[0],dimensions[0],colors=COLORS_CUBOIDS)
    plot_cuboids_pretty_plotly(updated_centroids[0],dimensions[0],colors=COLORS_CUBOIDS)

    response=guidance_agent.generate_code(soft_constraints)
    code_str=guidance_agent.extract_info(response)
    
    import ipdb
    ipdb.set_trace()

    # Get cost function
    response = guidance_agent.generate_code(soft_constraints)
    code_str = guidance_agent.extract_info(response)
    cost_function = guidance_agent.get_cost_function(code_str)

    cost = cost_function(
                centroids.clone(),
                dimensions,
                color_to_index,
    )
    
    print("Cost of the updated centroids:", cost)
    gradients = guidance_agent.compute_gradient(
        cost_function,
        centroids,
        dimensions
    )
    print("Gradients shape:", gradients.shape)
    print("Gradients:", gradients)
