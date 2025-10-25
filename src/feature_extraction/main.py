import ollama
from pydantic import BaseModel, Field
from typing import List
import json


class ProductFeatures(BaseModel):
    product_type: str = Field(..., description="The type of product the user wants, e.g., 'T-shirt', 'mug', 'cap'.")
    descriptors: List[str] = Field(..., description="A list of descriptive features for the product, e.g., 'pink-coloured', 'batman themed'.")

def extract_features(prompt: str):
    """
    Extracts product features from a user prompt using an Ollama model.
    """
    try:
        response = ollama.chat(
            model='llama3',
            messages=[
                {
                    'role': 'system',
                    'content': 'You are an expert at extracting product information from user prompts. Your task is to identify the product type and a list of descriptors. Respond with a JSON object that conforms to the Pydantic schema.',
                },
                {
                    'role': 'user',
                    'content': f"Extract the product type and descriptors from this prompt: '{prompt}'. Schema: {ProductFeatures.model_json_schema()}",
                },
            ],
        )

        # The response content should be a JSON string, which we can validate with Pydantic
        features = ProductFeatures.model_validate_json(response['message']['content'])

        if not features.product_type:
            return "Please specify a product type (e.g., T-shirt, mug, cap)."

        if not features.descriptors:
            return "Please provide at least one descriptor for your product."

        return features

    except Exception as e:
        print(f"An error occurred: {e}")
        return "Sorry, I had trouble understanding your request. Please try again."

if __name__ == '__main__':
    # --- Mock Ollama for local testing ---
    USE_MOCK = True

    def mock_ollama_chat_feature_extraction(model, messages):
        # Simulate the response from Ollama based on the prompt
        user_prompt = messages[1]['content']

        if "no product" in user_prompt:
            response_data = {
                "product_type": "",
                "descriptors": ["batman Arkham knight-themed", "purple coloured", "steam-punk-inspired"]
            }
        elif "no descriptors" in user_prompt:
            response_data = {
                "product_type": "T-shirt",
                "descriptors": []
            }
        elif "A red mug with a picture of a cat on it" in user_prompt:
            response_data = {
                "product_type": "mug",
                "descriptors": ["red", "with a picture of a cat on it"]
            }
        else:
            response_data = {
                "product_type": "T-shirt",
                "descriptors": ["batman Arkham knight-themed", "purple coloured", "steam-punk-inspired"]
            }

        return {
            'message': {
                'content': json.dumps(response_data)
            }
        }

    if USE_MOCK:
        ollama.chat = mock_ollama_chat_feature_extraction
    # --- End Mock ---

    # Example usage
    user_prompt = "batman Arkham knight-themed, purple coloured, steam-punk-inspired T-shirt."
    extracted_features = extract_features(user_prompt)
    print(f"Prompt: '{user_prompt}'\nFeatures: {extracted_features}\n")

    user_prompt_no_product = "no product batman Arkham knight-themed, purple coloured, steam-punk-inspired"
    extracted_features = extract_features(user_prompt_no_product)
    print(f"Prompt: '{user_prompt_no_product}'\nFeatures: {extracted_features}\n")

    user_prompt_no_descriptors = "no descriptors A T-shirt"
    extracted_features = extract_features(user_prompt_no_descriptors)
    print(f"Prompt: '{user_prompt_no_descriptors}'\nFeatures: {extracted_features}\n")
