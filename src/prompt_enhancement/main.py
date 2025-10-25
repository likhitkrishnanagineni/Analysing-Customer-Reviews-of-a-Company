import ollama
import json


def enhance_prompt(product_type: str, descriptors: list) -> str:
    """
    Enhances a prompt for an image generation model using another Ollama model.
    """
    try:
        descriptor_str = ", ".join(descriptors)

        response = ollama.chat(
            model='llama3',
            messages=[
                {
                    'role': 'system',
                    'content': 'You are an expert at creating detailed and creative prompts for text-to-image models. Your task is to take a product type and a list of descriptors and generate an enhanced prompt that will result in a high-quality, coherent, and consistent product photo.',
                },
                {
                    'role': 'user',
                    'content': f"Enhance this prompt for a text-to-image model. Product Type: '{product_type}', Descriptors: '{descriptor_str}'.",
                },
            ],
        )

        enhanced_prompt = json.loads(response['message']['content'])['enhanced_prompt']
        return enhanced_prompt

    except Exception as e:
        print(f"An error occurred: {e}")
        return "Sorry, I had trouble enhancing your prompt. Please try again."

if __name__ == '__main__':
    # --- Mock Ollama for local testing ---
    USE_MOCK = True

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

    if USE_MOCK:
        ollama.chat = mock_ollama_chat_prompt_enhancement
    # --- End Mock ---

    # Example usage
    product_type = "T-shirt"
    descriptors = ["batman Arkham knight-themed", "purple coloured", "steam-punk-inspired"]
    enhanced_prompt = enhance_prompt(product_type, descriptors)
    print(f"Original Product Type: {product_type}")
    print(f"Original Descriptors: {descriptors}")
    print(f"Enhanced Prompt: {enhanced_prompt}")
