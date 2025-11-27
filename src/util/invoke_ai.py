import ollama

def invoke_ai(system_message: str, user_message: str):
    try:
        # Call the model
        response = ollama.chat(
        model="llama3.2:3b",
         messages=[
        {
            "role": "system",
            "content": system_message
        },
        {
            "role": "user",
            "content": user_message
        }
    ]
    )

        evaluation_text = response["message"]["content"]
        return evaluation_text

    except Exception as e:
        print(f"Error generating summary: {e}")









