import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from openai import OpenAI

# Ielādē API atslēgas
load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Inicializē klientus
hf_client = InferenceClient(token=HF_TOKEN)
openai_client = OpenAI(api_key=OPENAI_API_KEY)

# --- 1. solis: teksta apkopošana ---
def summarize_text(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    print("Apstrādāju tekstu ar HuggingFace modeli...")
    summary = hf_client.text_generation(
        model="facebook/bart-large-cnn",
        prompt=f"Summarize this text in Latvian:\n{text}",
        max_new_tokens=150
    )
    return summary

# --- 2. solis: atslēgvārdu ģenerēšana ---
def generate_keywords(text, n_keywords):
    prompt = f"Izveido {n_keywords} īsus atslēgvārdus, kas raksturo šo tekstu:\n\n{text}"
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content.strip()

# --- 3. solis: jautājumu ģenerēšana ---
def generate_quiz(text):
    prompt = (
        "Izveido 3 viktorīnas jautājumus par šo tekstu ar 4 atbilžu variantiem (A–D) "
        "un norādi pareizo atbildi. Teksts:\n\n" + text
    )
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content.strip()

# --- Galvenā programma ---
def main():
    try:
        file_path = "sample.txt"
        summary = summarize_text(file_path)
        print("\n📝 Kopsavilkums:")
        print(summary)

        n = int(input("\nCik atslēgvārdus ģenerēt? "))
        keywords = generate_keywords(summary, n)
        print("\n🔑 Atslēgvārdi:")
        print(keywords)

        quiz = generate_quiz(summary)
        print("\n❓ Viktorīnas jautājumi:")
        print(quiz)

    except Exception as e:
        print(f"Kļūda: {e}")

if __name__ == "__main__":
    main()
