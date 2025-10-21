import re
import unicodedata

WHITELIST = {"O2", "FiO2", "pH", "PEEP", "SDRA", "PaO2", "SpO2"}

def normalize_text(text, whitelist=WHITELIST):
    text = re.sub(r'<[^>]+>', ' ', text)
    text = unicodedata.normalize('NFKD', text)
    text = ''.join([c for c in text if not unicodedata.combining(c)])

    placeholders = {}
    for i, token in enumerate(whitelist):
        ph = f"__WL{i}__"
        placeholders[ph] = token
        text = re.sub(re.escape(token), ph, text, flags=re.IGNORECASE)

    text = text.lower()
    text = re.sub(r'[^a-zàâäéèêëîïôöùûüçA-Z0-9_\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    for ph, token in placeholders.items():
        text = text.replace(ph.lower(), token)
    return text
