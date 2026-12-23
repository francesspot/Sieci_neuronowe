"""Map Defense Tech sector labels and classify startup text into 7 canonical categories."""

from __future__ import annotations

import re
from dataclasses import dataclass

TECHNOLOGY_CATEGORIES: tuple[str, ...] = (
    "AI & Decision Support",
    "Autonomous Systems & Robotics",
    "Cybersecurity",
    "Aerospace & Space",
    "Sensors & Communications",
    "Defense Software",
    "Other Defense Tech",
)

SECTOR_TO_TECHNOLOGY: dict[str, str] = {
    "Autonomy & AI": "AI & Decision Support",
    "Drones": "Autonomous Systems & Robotics",
    "Counter-Drone": "Autonomous Systems & Robotics",
    "Ground Robotics": "Autonomous Systems & Robotics",
    "Maritime": "Autonomous Systems & Robotics",
    "Cyber": "Cybersecurity",
    "Space & ISR": "Aerospace & Space",
    "Hypersonics & Propulsion": "Aerospace & Space",
    "Sensors & Comms": "Sensors & Communications",
    "Electronic Warfare": "Sensors & Communications",
    "Training & Simulation": "Defense Software",
    "Advanced Manufacturing": "Other Defense Tech",
    "Advanced Materials": "Other Defense Tech",
    "Energy & Quantum": "Other Defense Tech",
    "Munitions": "Other Defense Tech",
}

# Explicit anti-keywords to prevent false positives (consumer, gaming, legal/health "defense", etc.)
EXCLUSION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("tower_defense_game", re.compile(r"\btower defense\b", re.IGNORECASE)),
    ("video_gaming", re.compile(r"\b(video game|mobile game|gaming|esports|mmorpg|rpg|arcade|fantasy sports)\b", re.IGNORECASE)),
    ("legal_defense", re.compile(r"\b(legal defense|criminal defense|defense attorney|defense lawyer|public defender)\b", re.IGNORECASE)),
    ("personal_self_defense", re.compile(r"\b(self[- ]defense|martial arts|karate|boxing|pepper spray)\b", re.IGNORECASE)),
    ("skincare_health_defense", re.compile(r"\b(skin defense|sun defense|immune defense|cosmetic|skincare|beauty|diet|weight loss)\b", re.IGNORECASE)),
    ("consumer_lifestyle", re.compile(r"\b(fashion|apparel|dating app|social network|jewelry|pet food|wedding)\b", re.IGNORECASE)),
)

# Stage 1: Defense / National Security / Dual-use Gate
# Generic AI, SaaS, or commercial IT does NOT pass without explicit defense/security/aerospace/cyber signals.
DEFENSE_GATE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("defense_military", re.compile(r"\b(defense tech|defence tech|defense|defence|military|armed forces|dod|pentagon|darpa|nato|army|navy|air force|marine corps|tactical|warfare|combat|battlefield|munition|munitions|ordnance|missile|missiles|ballistic|armor|armour|biodefense|cbrn|homeland security|national security|govtech|defense contractor)\b", re.IGNORECASE)),
    ("cybersecurity", re.compile(r"\b(cybersecurity|cyber security|cyber defense|cyber warfare|infosec|information security|network security|cloud security|endpoint security|threat intelligence|threat detection|intrusion detection|malware|ransomware|zero trust|penetration testing|vulnerability management|siem|devsecops|cryptography|encryption)\b", re.IGNORECASE)),
    ("aerospace_space", re.compile(r"\b(aerospace|spacecraft|satellite|satellites|orbital|launch vehicle|rocketry|propulsion|hypersonic|hypersonics|smallsat|cubesat|avionics|space situational|defense space)\b", re.IGNORECASE)),
    ("autonomous_uav", re.compile(r"\b(drone|drones|uav|uas|unmanned aerial|unmanned ground|unmanned surface|unmanned underwater|ugv|usv|uuv|counter-drone|counter-uas|c-uas|loitering munition|autonomous robotics)\b", re.IGNORECASE)),
    ("isr_sensors_ew", re.compile(r"\b(electronic warfare|radar|sonar|lidar|isr|surveillance|reconnaissance|geospatial intelligence|geoint|osint|sigint|signals intelligence|tactical communications|satcom|anti-jam|gps-denied|electro-optical|thermal imaging)\b", re.IGNORECASE)),
)

# Stage 2: Category keyword patterns (checked only after Stage 1 passes)
CATEGORY_PATTERNS: dict[str, tuple[tuple[str, re.Pattern[str]], ...]] = {
    "Cybersecurity": (
        ("cybersecurity", re.compile(r"\b(cybersecurity|cyber security|cyber defense|cyber warfare|infosec|information security|network security|cloud security|endpoint security|zero trust|siem|devsecops)\b", re.IGNORECASE)),
        ("threat_vuln", re.compile(r"\b(threat intelligence|threat detection|intrusion|malware|ransomware|penetration test|penetration testing|vulnerability|phishing|antivirus|firewall|cryptography|encryption|identity and access)\b", re.IGNORECASE)),
    ),
    "Autonomous Systems & Robotics": (
        ("uav_drone", re.compile(r"\b(drone|drones|uav|uas|unmanned|counter-drone|counter-uas|c-uas|quadcopter|loitering munition|swarm)\b", re.IGNORECASE)),
        ("robotics", re.compile(r"\b(robotics|robot|autonomous vehicle|autonomous system|ugv|usv|uuv)\b", re.IGNORECASE)),
    ),
    "Aerospace & Space": (
        ("space_sat", re.compile(r"\b(aerospace|spacecraft|satellite|satellites|orbital|orbit|launch vehicle|rocket|rocketry|smallsat|cubesat|space situational)\b", re.IGNORECASE)),
        ("flight_propulsion", re.compile(r"\b(hypersonic|hypersonics|propulsion|avionics|missile|missiles|aviation|aircraft)\b", re.IGNORECASE)),
    ),
    "Sensors & Communications": (
        ("sensors_isr", re.compile(r"\b(radar|sonar|lidar|sensor|sensors|electro-optical|infrared|thermal imaging|surveillance|reconnaissance|isr|sigint|signals intelligence)\b", re.IGNORECASE)),
        ("comms_ew", re.compile(r"\b(electronic warfare|tactical communications|satcom|radio frequency|telemetry|anti-jam|gps-denied|mesh network)\b", re.IGNORECASE)),
    ),
    "AI & Decision Support": (
        ("ai_ml", re.compile(r"\b(artificial intelligence|machine learning|deep learning|computer vision|neural network|predictive analytics|natural language|llm)\b", re.IGNORECASE)),
        ("c2_intel", re.compile(r"\b(decision support|command and control|c4isr|battlefield analytics|geospatial intelligence|geoint|osint|target recognition|intelligence analysis)\b", re.IGNORECASE)),
    ),
    "Defense Software": (
        ("def_software", re.compile(r"\b(defense software|mission planning|battle management|tactical software|simulation|training simulation|wargaming|digital twin|govtech|fedramp|cmmc|itar|procurement software|logistics software)\b", re.IGNORECASE)),
    ),
    "Other Defense Tech": (
        ("other_def", re.compile(r"\b(munition|munitions|ammunition|ordnance|armor|armour|ballistic|explosive|biodefense|cbrn|nuclear|naval|submarine|directed energy|quantum|advanced manufacturing|advanced materials|weapons|defense contractor|military|homeland security|national security)\b", re.IGNORECASE)),
    ),
}

# Deterministic tie-breaker priority when match counts are equal
CATEGORY_PRIORITY: tuple[str, ...] = (
    "Autonomous Systems & Robotics",
    "Cybersecurity",
    "Aerospace & Space",
    "Sensors & Communications",
    "AI & Decision Support",
    "Defense Software",
    "Other Defense Tech",
)


@dataclass(frozen=True)
class ClassificationResult:
    is_defense_tech: bool
    primary_technology: str | None
    technology_labels: str
    matched_keywords: str
    exclusion_reason: str | None


def map_sector(sector: str | float | None) -> str:
    """Map an explicit America Defense Tech sector label to one of 7 categories."""
    if sector is None or (isinstance(sector, float) and sector != sector):
        return "Other Defense Tech"
    key = str(sector).strip()
    return SECTOR_TO_TECHNOLOGY.get(key, "Other Defense Tech")


def classify_company_text(
    name: object = "",
    category: object = "",
    tags: object = "",
    description: object = "",
) -> ClassificationResult:
    """
    Two-stage rule-based Defense Tech classifier:
      1) Anti-keyword exclusion + Defense/Security/Dual-use gate.
      2) Multi-label matching across the 7 Defense Tech categories + deterministic primary label.
    """
    parts = [
        "" if p is None or (isinstance(p, float) and p != p) else str(p)
        for p in (name, category, tags, description)
    ]
    text = " | ".join(parts).strip()
    if not text:
        return ClassificationResult(False, None, "", "", "empty_text")

    for excl_name, excl_re in EXCLUSION_PATTERNS:
        if excl_re.search(text):
            return ClassificationResult(False, None, "", "", excl_name)

    gate_hits: list[str] = []
    for gate_name, gate_re in DEFENSE_GATE_PATTERNS:
        m = gate_re.findall(text)
        if m:
            gate_hits.extend(str(x).lower() for x in m[:3])

    if not gate_hits:
        return ClassificationResult(False, None, "", "", "no_defense_signal")

    cat_scores: dict[str, int] = {}
    matched_terms: list[str] = list(dict.fromkeys(gate_hits))

    for cat in CATEGORY_PRIORITY:
        patterns = CATEGORY_PATTERNS.get(cat, ())
        score = 0
        for _, pat in patterns:
            hits = pat.findall(text)
            if hits:
                score += len(hits)
                for h in hits[:3]:
                    term = str(h).lower()
                    if term not in matched_terms:
                        matched_terms.append(term)
        if score > 0:
            cat_scores[cat] = score

    if not cat_scores:
        cat_scores["Other Defense Tech"] = 1

    # Prefer specific 6 categories over Other Defense Tech if any specific category matched
    specific_scores = {k: v for k, v in cat_scores.items() if k != "Other Defense Tech"}
    pool = specific_scores if specific_scores else cat_scores
    best_score = max(pool.values())
    primary = next(c for c in CATEGORY_PRIORITY if pool.get(c) == best_score)
    labels_ordered = [c for c in CATEGORY_PRIORITY if c in cat_scores]

    return ClassificationResult(
        is_defense_tech=True,
        primary_technology=primary,
        technology_labels="|".join(labels_ordered),
        matched_keywords="|".join(matched_terms[:10]),
        exclusion_reason=None,
    )
