import sys
import os
import json
import ollama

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

def mock_ollama_chat_prompt_enhancement(model, messages):
    # Simulate the response from Ollama for prompt enhancement
    user_prompt = messages[1]['content']

    if "mug" in user_prompt:
        response_data = {
            "enhanced_prompt": "A photorealistic image of a red mug with a cute cat picture on it. The mug is sitting on a wooden table, with soft morning light coming from a window."
        }
    else:
        response_data = {
            "enhanced_prompt": "A photorealistic image of a batman Arkham knight-themed, purple coloured, steam-punk-inspired T-shirt, with intricate details on the design. The T-shirt is displayed on a mannequin against a neutral background to emphasize the product."
        }

    return {
        'message': {
            'content': json.dumps(response_data)
        }
    }

# --- End Mock ---

# Add the src directory to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from feature_extraction.main import extract_features
from prompt_enhancement.main import enhance_prompt
from image_generation.main import generate_image

def main():
    """
    The main function of the AI agent.
    """
    print("Welcome to the AI Custom Merch Generator!")

    if len(sys.argv) > 1:
        user_prompt = " ".join(sys.argv[1:])
    else:
        user_prompt = "A batman Arkham knight-themed, purple coloured, steam-punk-inspired T-shirt."

    print(f"Processing prompt: '{user_prompt}'")

    # --- Mock Ollama for local testing ---
    if USE_MOCK:
        original_chat = ollama.chat
        def mock_chat_router(model, messages):
            if "Enhance this prompt" in messages[1]['content']:
                return mock_ollama_chat_prompt_enhancement(model, messages)
            else:
                return mock_ollama_chat_feature_extraction(model, messages)
        ollama.chat = mock_chat_router
    # --- End Mock ---

    # 1. Feature Extraction
    features = extract_features(user_prompt)

    if isinstance(features, str):
        print(features)
        return

    product_type = features.product_type
    descriptors = features.descriptors

    print(f"\nExtracted Product Type: {product_type}")
    print(f"Extracted Descriptors: {descriptors}\n")

    # 2. Prompt Enhancement
    enhanced_prompt = enhance_prompt(product_type, descriptors)
    print(f"Enhanced Prompt: {enhanced_prompt}\n")

    # 3. Image Generation
    if not os.path.exists('outputs'):
        os.makedirs('outputs')

    output_path = f"outputs/{product_type.replace(' ', '_')}_{'_'.join(descriptors[:2])}.png"
    generate_image(enhanced_prompt, output_path)

    print(f"Image generated and saved to {output_path}")

if __name__ == '__main__':
    main()
