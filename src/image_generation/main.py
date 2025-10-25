import os
from PIL import Image, ImageDraw, ImageFont

# --- Mock SDXL-Turbo for local testing ---
USE_MOCK = True

def mock_generate_image(prompt: str, output_path: str):
    """
    Mocks the image generation process by creating a dummy image with the prompt text.
    """
    try:
        width, height = 512, 512
        img = Image.new('RGB', (width, height), color = (73, 109, 137))

        d = ImageDraw.Draw(img)

        # Use a basic font
        try:
            font = ImageFont.truetype("arial.ttf", 15)
        except IOError:
            font = ImageFont.load_default()

        d.text((10,10), prompt, fill=(255,255,0), font=font)

        img.save(output_path)
        print(f"Mock image saved to {output_path}")

    except Exception as e:
        print(f"An error occurred while creating the mock image: {e}")

if USE_MOCK:
    def generate_image(prompt: str, output_path: str = "output.png"):
        mock_generate_image(prompt, output_path)
else:
    # This is where the actual SDXL-Turbo implementation would go
    def generate_image(prompt: str, output_path: str = "output.png"):
        # Placeholder for real implementation
        print("This is where the actual SDXL-Turbo image generation would happen.")
        pass
# --- End Mock ---


if __name__ == '__main__':
    # Example usage
    enhanced_prompt = "A photorealistic image of a batman Arkham knight-themed, purple coloured, steam-punk-inspired T-shirt, with intricate details on the design. The T-shirt is displayed on a mannequin against a neutral background to emphasize the product."

    # Create an 'outputs' directory if it doesn't exist
    if not os.path.exists('outputs'):
        os.makedirs('outputs')

    output_path = "outputs/generated_image.png"

    generate_image(enhanced_prompt, output_path)
