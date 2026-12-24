"""Bounded, offline feature extraction. Links are never requested or opened."""
from __future__ import annotations
import ipaddress
import re
from urllib.parse import urlsplit

MAX_EMAIL_CHARS = 20_000
URL_RE = re.compile(r"https?://[^\s<>\x22\x27]+|\bwww\.[^\s<>\x22\x27]+", re.I)
EMAIL_RE = re.compile(r"\b[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}\b", re.I)
KEYWORDS = {
    "Urgency terms": ("urgent", "immediately", "deadline", "expires", "suspended", "limited time", "within 24 hours", "final notice", "act now"),
    "Account / credential terms": ("verify", "password", "credentials", "sign in", "login", "authentication", "account", "reset", "security code"),
    "Financial / reward terms": ("payment", "refund", "invoice", "bank", "prize", "reward", "wire", "gift card", "transfer", "balance"),
    "Link / action terms": ("click", "link", "confirm", "update", "download", "open", "submit", "review"),
}
FEATURE_NAMES = ("URL count", "Plain HTTP URLs", "IP-address hosts", "URLs with userinfo",
                 "Long URLs (75+ chars)", "Punycode hostnames", "Hosts with many labels",
                 "Exclamation marks", "Uppercase words", *KEYWORDS.keys())

def bounded_text(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Email must be text.")
    if len(value) > MAX_EMAIL_CHARS:
        raise ValueError(f"Email must be at most {MAX_EMAIL_CHARS:,} characters.")
    return value

def extract_urls(text: str) -> list[str]:
    return [m.group(0).rstrip(".,;:!?)\x5d}") for m in URL_RE.finditer(bounded_text(text))]

def _url_parts(raw: str):
    try:
        bare_www = raw.lower().startswith("www.")
        p = urlsplit("https://" + raw if bare_www else raw)
        return ("unspecified" if bare_www else p.scheme.lower()), (p.hostname or "").lower(), p.username is not None or p.password is not None
    except ValueError:
        return "", "", False

def _ip_host(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False

def signals(text: str) -> dict[str, int]:
    text = bounded_text(text)
    urls = extract_urls(text)
    parts = [_url_parts(u) for u in urls]
    results = dict(zip(FEATURE_NAMES[:9], [
        len(urls), sum(p[0] == "http" for p in parts), sum(_ip_host(p[1]) for p in parts),
        sum(p[2] for p in parts), sum(len(u) >= 75 for u in urls),
        sum(any(label.startswith("xn--") for label in p[1].split(".")) for p in parts),
        sum(len(p[1].split(".")) >= 5 and not _ip_host(p[1]) for p in parts),
        text.count("!"), len(re.findall(r"\b[A-Z]{3,}\b", text)),
    ]))
    for name, words in KEYWORDS.items():
        results[name] = sum(len(re.findall(r"\b" + re.escape(word) + r"\b", text, re.I)) for word in words)
    return results

def normalize_text(text: str) -> str:
    """Remove explicit addresses from the text vocabulary, retain lexical URL signals separately."""
    text = bounded_text(text)
    text = URL_RE.sub(" URLTOKEN ", text)
    text = EMAIL_RE.sub(" EMAILTOKEN ", text)
    # Avoid learning numeric IDs, amounts or dates as unique dataset identifiers.
    return re.sub(r"\b\d+\b", " NUMTOKEN ", text)

def url_observations(text: str) -> list[dict]:
    """Report only sanitized host labels and structural characteristics, never active links."""
    rows = []
    for raw in extract_urls(text):
        scheme, host, userinfo = _url_parts(raw)
        # Hostnames are displayed inertly; replace dots to prevent accidental navigation.
        host_label = host.replace(".", "[.]")[:180] if host else "(unparsed host)"
        flags = []
        if scheme == "http": flags.append("Plain HTTP")
        if _ip_host(host): flags.append("IP-address host")
        if userinfo: flags.append("Userinfo present")
        if len(raw) >= 75: flags.append("Long URL")
        if any(x.startswith("xn--") for x in host.split(".")): flags.append("Punycode")
        if len(host.split(".")) >= 5 and not _ip_host(host): flags.append("Many host labels")
        rows.append({"Host (defanged)": host_label, "Scheme": scheme or "Unknown", "Observations": "; ".join(flags) or "No selected structural flags"})
    return rows

# Fixed generic vocabulary, selected independently of corpus labels; no names,
# domains, arbitrary identifiers or free-form email content are exported.
VOCABULARY = frozenset("""
a about above across after again against all almost along already also always an and another any are around as ask at away back be because been before being below between both but by can cannot could day did do does done down during each either else end enough even every few first for from further get give go going good got had has have having he her here hers him his how i if in into is it its just keep know last later least less let like long look made make many may me might more most much must my near need never new next no nor not now of off often on once one only or other our out over own part per please put rather really right same say see send sent set she should since so some soon still such take tell than that the their them then there these they thing this those through time to together too under until up upon us use very want was we well went were what when where which while who why will with within without would yes yet you your yours
account access activation active activity additional address adjust administration administrator agenda agreement alert allow alternative annual announcement application appointment approval approved archive article assessment attached attachment attendance audit authentication authorized automatic availability available award balance bank banking benefit bill billing bonus booking budget business calendar cancelled card career cash category certificate change charge check checkout claim client close closed code colleague collect collection committee communication company complete completed compliance confirm confirmation connect connection contact contract conversation copy corporate correction cost course credit customer data date deadline decision delivery department details device digital discount discuss discussion document documents download due education email employee employment enable encrypted ensure entry error event example expected expense expiration expired expires external feedback file files final finance financial folder follow form forwarded free funds general gift grant group guide help history holiday home hours identity important inbox incident information institution insurance internal international interview invitation invite invoice issue item job joined latest legal letter library license limit limited link loan local location locked login logon mail mailing manager meeting member membership message messages money monthly network news notice notification number office online open order organization outstanding overdue page paid password payment payroll pending personal phone policy portal position post practice premium presentation previous price priority privacy process processing project promotion proposal purchase receipt received recipient record records recovery reference refund registration regular release reminder remote renewal reply report request required requirement research reservation reset resource response result return review reward risk role room schedule scheduled school secure security selected sender service session settings shipping sign signature solution source staff statement status student submitted subscription success support suspended system task tax team technical telephone temporary terms test ticket transaction transfer travel trial trouble trusted university update updated upgrade urgent valid validate verification verify version visit warning website weekly welcome wire work workplace written
activate agreement appointment approve authenticator blocked browser bulletin call cancel capture certificate claim click confidential credential credentials confirm customer database decline delay deposit direct disconnect employee expire fraud fraudulent guarantee helper immediately inbox instructions interest invalid issue login logout mailbox malware notification password phishing pin prize protect protection recover refund register renew repair replacement requested restricted scam screening server settlement shared shipment software spam suspicious validated validation wallet winner winning withdraw
accounting administration advertising agriculture analysis analyst announcement answer application area article association average balance board book branch building buyer capital center channel chief city class close club commercial conference construction consultant consulting consumer content control coordinator country court daily dealer demand director division economy editor energy engineer engineering equipment error evidence executive export facility factory field fiscal floor focus foundation freight function government growth hospital hotel impact industry information institute instruction inventory investment journal language learning market marketing media medical member merger method model monitor national newspaper notice object offering operation operations operator option output partner performance plan planning plant platform portfolio practice press product production program property published rate regional regulation related rental representative research resources revenue sale sales science section sector series shift site social society strategy street study tax teaching technology telephone television training transportation university value vendor volume warehouse weather wholesale
""".split())

def feature_record(text: str) -> dict:
    """Preserve only sorted, bounded generic word counts and bounded numeric signals."""
    from collections import Counter
    token_counts = Counter(w for w in re.findall(r"[a-z]+", normalize_text(text).lower())
                           if w in VOCABULARY)
    bag = " ".join(word for word in sorted(token_counts) for _ in range(min(token_counts[word], 10)))
    return {"text": bag, **{name: min(value,10) for name,value in signals(text).items()}}
