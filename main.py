from ddgs import DDGS
import wikipedia
from groq import Groq, BadRequestError
from dotenv import load_dotenv
import os

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

MODEL_CANDIDATES = [
    os.getenv("GROQ_MODEL", "").strip(),
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]


def create_chat_completion(prompt):
    tried = []
    for model in MODEL_CANDIDATES:
        if not model:
            continue
        try:
            return client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
            )
        except BadRequestError as e:
            message = str(e)
            tried.append(model)
            if "model_decommissioned" in message or "decommissioned" in message:
                continue
            raise

    raise RuntimeError(
        f"No available Groq model worked. Tried: {', '.join(tried) if tried else 'none'}"
    )

def search(query):
    try:
        wiki_result = wikipedia.summary(query, sentences=10)
    except wikipedia.exceptions.DisambiguationError as e:
        wiki_result = f"Disambiguation error: {e.options}"
    except wikipedia.exceptions.PageError as e:
        wiki_result = f"Page error: {e}"

    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=5))
    web_content = "\n".join([r['body'] for r in results])

    prompt = f"""User want to research {query}:\n\nWikipedia Summary:\n{wiki_result}\n\nWeb
     Content:\n{web_content} \n\nPlease provide a concise summary of the information found."""

    response = create_chat_completion(prompt)
    return response.choices[0].message.content

print(search(input("Enter your Research subject: ")))