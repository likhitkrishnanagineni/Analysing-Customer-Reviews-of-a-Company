# AI Custom Merch Generator

This project is an AI agent that generates custom merchandise products from user prompts.

## Modules

The project is divided into three main modules:

1.  **Feature Extraction:** Understands the user's prompt and extracts the product type and descriptors.
2.  **Prompt Enhancement:** Takes the extracted features and creates a more detailed and creative prompt for an image generation model.
3.  **Image Generation:** Uses the enhanced prompt to generate a product image.

## How to Run

1.  **Install Ollama:**
    Follow the instructions on the [Ollama website](https://ollama.com/download) to install and run Ollama.

2.  **Pull the `llama3` model:**
    ```bash
    ollama pull llama3
    ```

3.  **Run the application:**
    ```bash
    python3 src/app.py "Your product prompt here"
    ```

    For example:
    ```bash
    python3 src/app.py "A black t-shirt with a cool dragon design"
    ```

## Local Development (with mock services)

If you don't have Ollama installed, you can use the mock services for local development.

1.  Set `USE_MOCK = True` in `src/app.py`.
2.  Run the application:
    ```bash
    python3 src/app.py "Your product prompt here"
    ```
