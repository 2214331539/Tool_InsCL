import re
from collections import Counter

from .config import method_root
from .utils import iter_jsonl, utc_timestamp, write_json, write_jsonl


STOPWORDS = {
    "a", "an", "and", "api", "are", "as", "at", "be", "by", "can", "data", "description",
    "for", "from", "get", "gets", "given", "in", "information", "is", "it", "name", "of",
    "on", "or", "return", "returns", "service", "that", "the", "this", "to", "tool", "used",
    "using", "with", "your", "all", "one", "new", "list", "retrieve", "retrieves", "provide",
}

DOMAIN_RULES = {
    "weather": ({"weather", "forecast", "temperature", "humidity", "rain", "wind"}, "weather"),
    "finance": ({"stock", "market", "finance", "financial", "currency", "crypto", "investment"}, "finance"),
    "location": ({"map", "location", "route", "address", "geocode", "city", "country"}, "location"),
    "communication": ({"email", "mail", "message", "sms", "chat"}, "communication"),
    "calendar": ({"calendar", "meeting", "schedule", "appointment", "event"}, "calendar"),
    "database": ({"database", "sql", "table", "schema", "record"}, "database"),
    "document": ({"file", "document", "pdf", "excel", "spreadsheet", "csv"}, "document"),
    "media": ({"image", "video", "audio", "photo", "music", "speech"}, "media"),
    "translation": ({"translate", "translation", "language", "transcribe"}, "translation"),
    "search": ({"search", "web", "lookup", "find", "query"}, "search"),
    "ecommerce": ({"order", "product", "inventory", "cart", "shop", "purchase"}, "ecommerce"),
    "social": ({"social", "profile", "follower", "post", "comment", "hashtag"}, "social_media"),
    "health": ({"health", "medical", "medicine", "drug", "disease", "patient"}, "healthcare"),
    "travel": ({"travel", "flight", "hotel", "airport", "booking", "tourism"}, "travel"),
}

CANONICAL = {
    "images": "image", "photos": "image", "pictures": "image", "videos": "video",
    "documents": "document", "files": "file", "products": "product", "orders": "order",
    "locations": "location", "addresses": "address", "cities": "city", "countries": "country",
    "prices": "price", "reviews": "review", "users": "user", "accounts": "account",
    "messages": "message", "events": "event", "roles": "role", "categories": "category",
    "details": "detail", "statistics": "statistics", "stats": "statistics",
    "authentication": "auth", "authorization": "auth", "authenticate": "auth",
}


def words(text):
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(text or ""))
    value = re.sub(r"[^A-Za-z0-9]+", " ", value).lower()
    return [token for token in value.split() if len(token) >= 3 and token not in STOPWORDS]


def normalize_tag(tag):
    parts = words(tag)
    normalized = [CANONICAL.get(part, part) for part in parts]
    return "_".join(normalized[:4])


def deterministic_instruction_tags(row):
    metadata = " ".join(
        str(row.get(key, ""))
        for key in ("tool_name", "api_name", "tool_description", "api_description", "tool_category")
    )
    token_list = words(metadata)
    token_set = set(token_list)
    raw = []
    category = normalize_tag(row.get("tool_category", ""))
    if category:
        raw.append(f"domain_{category}")
    for keywords, canonical in DOMAIN_RULES.values():
        if token_set.intersection(keywords):
            raw.append(canonical)

    api_terms = words(row.get("api_name", ""))[:5]
    description_terms = words(
        f"{row.get('api_description', '')} {row.get('tool_description', '')}"
    )[:10]
    raw.extend(api_terms)
    raw.extend(description_terms)

    normalized, seen = [], set()
    for tag in raw:
        tag = normalize_tag(tag)
        if tag and tag not in STOPWORDS and tag not in seen:
            normalized.append(tag)
            seen.add(tag)
        if len(normalized) >= 10:
            break
    for fallback in ("tool_api_selection", "capability_matching", "tool_retrieval"):
        if len(normalized) >= 3:
            break
        normalized.append(fallback)
    return raw, normalized


def build_instruction_tags(inscl_root):
    root = method_root(inscl_root, "inscl")
    instructions = list(iter_jsonl(root / "instructions" / "tool_instructions.jsonl"))
    raw_rows, normalized_rows, mapping = [], [], {}
    frequency = Counter()
    for row in instructions:
        raw, normalized = deterministic_instruction_tags(row)
        raw_rows.append(
            {
                "instruction_id": row["instruction_id"],
                "positive_tool_id": row["positive_tool_id"],
                "raw_tags": raw,
                "tagger_backend": "deterministic_instruction_approximation",
            }
        )
        normalized_rows.append(
            {
                "instruction_id": row["instruction_id"],
                "positive_tool_id": row["positive_tool_id"],
                "tags": normalized,
                "tagger_backend": "deterministic_instruction_approximation",
            }
        )
        frequency.update(sorted(set(normalized)))
        for raw_tag in raw:
            canonical = normalize_tag(raw_tag)
            if canonical:
                mapping[raw_tag] = canonical
    write_jsonl(root / "tags" / "instruction_tags.jsonl", raw_rows)
    write_jsonl(root / "tags" / "normalized_tags.jsonl", normalized_rows)
    write_json(
        root / "tags" / "tag_cluster_map.json",
        {
            "created_at": utc_timestamp(),
            "method": "deterministic lexical canonicalization; no semantic DBSCAN model available",
            "formal_baseline_label": "InsCL-Tool with deterministic tag approximation",
            "local_model_audit": "Only base Meta-Llama-3-8B is available; no instruction-tuned tagger or Phrase-BERT cache was found.",
            "raw_to_canonical": mapping,
            "normalized_tag_frequency_by_unique_instruction": dict(frequency.most_common()),
        },
    )
    return normalized_rows
