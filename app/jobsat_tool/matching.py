"""Match a job title (and optionally its description) to the closest occupation profile.

The occupation list comes from the National Survey of College Graduates, so its categories are broader
than real job titles ("Computer programmers", "Other mid-level managers"). Plain word overlap misses most
everyday titles, so matching does three things: it stems words (engineer / engineers / engineering),
it expands common titles with the category wording they belong under (ALIASES), and it weighs the title
more than the description.
"""
import re

from sklearn.feature_extraction.text import TfidfVectorizer

from .scoring import occ

# everyday title (regex) -> wording from the occupation categories it should also match
ALIASES = [
    (r"software|developer|programmer|\bswe\b|coder|full.?stack|back.?end|front.?end|mobile app|devops|\bapp dev",
     "computer programmers web developers other computer and information science occupations"),
    (r"data scien|machine learning|\bml\b|\bai\b|artificial intelligence|research engineer",
     "computer and information research scientists statisticians operations research analysts"),
    (r"data analy|business analy|analytics|\bbi\b|reporting analy|quantitative",
     "operations research analysts statisticians computer system analysts financial specialists"),
    (r"data engineer|\betl\b|cloud|site reliability|\bsre\b|platform engineer|infrastructure",
     "database administrators computer network architects network and computer systems administrators"),
    (r"help ?desk|it support|tech support|technical support|desktop support",
     "computer support specialists"),
    (r"cyber|security analyst|infosec|penetration", "information security analysts"),
    (r"sysadmin|system admin|network (admin|engineer)|it admin", "network and computer systems administrators"),
    (r"\bit manager|engineering manager|technology manager|\bcto\b|director of engineering",
     "computer and information systems managers engineering managers"),
    (r"product manager|program manager|project manager|operations manager|general manager|\bdirector\b|"
     r"\bvp\b|vice president|\bceo\b|\bcoo\b|chief|executive|\bmanager\b",
     "top-executives other mid-level managers other management related occupations"),
    (r"consultant|buyer|procurement|purchasing|compliance|claims|underwriter|\bpmo\b|business operations",
     "other management related occupations"),
    (r"account(ant|ing)|auditor|financial analy|finance|\bcpa\b|controller|tax|treasury|investment|banker|actuar",
     "financial specialists accountants auditors"),
    (r"bookkeep|payroll|accounts (payable|receivable)", "bookkeeping accounting auditing clerks"),
    (r"\bhr\b|human resources|recruit|talent|people operations|training|labor relations",
     "personnel training and labor relations specialists"),
    (r"market|public relations|\bpr\b|copywrit|content|journalist|reporter|writer|editor|designer|\bux\b|\bui\b|"
     r"graphic|artist|photograph|video|animator|broadcast|communications?",
     "writers editors public relations specialists artists entertainers broadcasters"),
    (r"sales|account executive|business development|account manager|realtor|real estate|insurance agent|broker",
     "sales representatives services wholesale and manufacturing"),
    (r"retail|cashier|store associate|merchandis|shop", "retail sales workers"),
    (r"\bnurse\b|\brn\b|pharmacist|physical therap|occupational therap|speech|physician assistant|dietit|dietic|"
     r"nurse practitioner|respiratory",
     "registered nurses pharmacists dieticians therapists physician assistants nurse practitioners"),
    (r"doctor|physician|dentist|surgeon|optometrist|psychiatrist|veterinar|podiatrist|chiropract",
     "diagnosing treating practitioners physicians dentists"),
    (r"medical tech|lab tech|radiolog|x-?ray|sonograph|dental hygien|phlebotom|paramedic|emt|health information",
     "health technologists and technicians dental hygienists health record laboratory"),
    (r"health(care)? (admin|manager)|hospital admin|clinic manager", "medical and health services managers"),
    (r"psycholog|therapist|counsel", "psychologists counselors"),
    (r"math teacher|science teacher|computer science teacher|physics teacher|biology teacher|chemistry teacher",
     "teachers secondary computer math or sciences"),
    (r"high school|secondary school|middle school teacher", "teachers secondary other subjects"),
    (r"elementary|primary school|grade school", "teachers elementary and middle school"),
    (r"preschool|pre-k|kindergarten|daycare|child ?care", "teachers preschool and kindergarten"),
    (r"special ed|special needs", "teachers special education primary and secondary school"),
    (r"professor|lecturer|adjunct|faculty|postdoc|university instructor", "postsecondary teachers"),
    (r"principal|school admin|dean|superintendent|provost", "education and childcare administrators"),
    (r"tutor|instructor|coach|trainer", "other teachers and instructors"),
    (r"social work|case ?work|case manager|child welfare", "social workers"),
    (r"probation|parole|community (health|outreach)|program coordinator|nonprofit|non-profit",
     "miscellaneous community and social service specialists"),
    (r"clergy|pastor|priest|rabbi|imam|chaplain|minister", "clergy and other religious workers"),
    (r"lawyer|attorney|counsel|judge|legal", "lawyers judges and related workers"),
    (r"paralegal|legal assistant|legal secretary", "legal support workers paralegals legal assistants"),
    (r"librarian|archivist|curator|museum", "librarians archivists and curators"),
    (r"chef|cook|server|waiter|waitress|bartender|barista|restaurant|kitchen|baker",
     "food preparation and service occupations"),
    (r"police|officer|firefighter|security guard|detective|correctional|ranger",
     "protective services occupations"),
    (r"janitor|custodian|cleaner|hair ?stylist|barber|personal care|landscap|groundskeep|fitness|caregiver|home health",
     "other service occupations except health"),
    (r"electrician|plumber|carpenter|construction|contractor|roofer|welder|mason|laborer",
     "construction and extraction occupations"),
    (r"\bmechanics?\b|repair|installer|maintenance|hvac|\belectrical technician|\bindustrial technician",
     "installation maintenance and repair occupations electrical electronic industrial and mechanical technicians"),
    (r"driver|truck|pilot|delivery|logistics|warehouse|forklift|shipping|courier|dispatcher|supply chain",
     "transportation and material moving occupations"),
    (r"factory|assembler|machinist|manufacturing|production worker|operator|tailor|seamstress|woodwork",
     "production occupations assemblers metal workers"),
    (r"farm|rancher|fishing|forestry|agricultur|grower", "farming fishing and forestry occupations"),
    (r"receptionist|administrative|admin assistant|office|secretary|customer service|data entry|clerk",
     "secretaries administrative assistants receptionists other office and administrative support workers"),
    (r"architect(?! engineer)", "architects except naval"),
    (r"drafter|drafting|cad ", "drafting occupations including computer drafting"),
    (r"surveyor|cartograph|gis\b|mapping", "surveyors cartographers photogrammetrists surveying and mapping technicians"),
    (r"researcher|scientist|biolog|lab ", "biological scientists medical scientists physical scientists"),
    # subject words whose stems differ from the category wording (biology vs biological, psychology vs psychologists)
    (r"economi", "economists economics"),
    (r"psycholog", "psychologists psychology"),
    (r"sociolog", "sociologists sociology"),
    (r"politic", "political scientists political science"),
    (r"biolog|ecolog|zoolog|botan", "biological scientists biological sciences"),
    (r"chemi", "chemists chemistry"),
    (r"physic", "physicists physics"),
    (r"histor", "history historians"),
    (r"mathemat|\bmath\b|statistic", "mathematicians mathematical sciences statisticians"),
]
_COMPILED = [(re.compile(p, re.I), extra) for p, extra in ALIASES]

_SUFFIXES = [("ies", "y"), ("ing", ""), ("ers", ""), ("er", ""), ("s", "")]


def _stem(word: str) -> str:
    for suf, rep in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 4 and not word.endswith("ss"):
            return word[: -len(suf)] + rep
    return word


_STOP = {"and", "or", "of", "the", "a", "an", "for", "in", "to", "with", "other", "occupation", "occupations",
         "except", "including", "etc", "eg", "group", "mean", "senior", "junior", "lead", "associate", "ii", "iii"}


def _analyze(text: str) -> list[str]:
    return [t for t in (_stem(w) for w in re.findall(r"[a-z]+", text.lower())) if t not in _STOP and len(t) > 1]


def _expand(text: str) -> str:
    extra = [e for rx, e in _COMPILED if rx.search(text)]
    return (text + " " + " ".join(extra)).strip()


_corpus = (occ["title"].fillna("") + " " + occ["onet_title"].fillna("").str.replace("Group mean:", "", regex=False))
_vec = TfidfVectorizer(analyzer=_analyze, sublinear_tf=True).fit(_corpus)
_M = _vec.transform(_corpus)


def _sims(text: str):
    return (_M @ _vec.transform([_expand(text)]).T).toarray().ravel()


def all_occupations() -> list[tuple]:
    """[(profile_id, title), ...] for every occupation, sorted A-Z. Used for the browse/search dropdown."""
    return sorted(((pid, t) for pid, t in occ["title"].items()), key=lambda x: x[1].lower())


def match_listing(title: str, description: str = "", k: int = 5):
    """Best occupation matches for a listing. The title counts three times as much as the description.
    Returns [(profile_id, occupation title, similarity 0-1), ...], best first; empty if nothing overlaps."""
    s = _sims(title)
    if description and description.strip():
        s = 0.75 * s + 0.25 * _sims(description[:1500])
    idx = [i for i in s.argsort()[::-1][:k] if s[i] > 0]
    return [(occ.index[i], occ["title"].iloc[i], float(s[i])) for i in idx]


def top_matches(text: str, k: int = 3):
    """Same as match_listing for a single piece of text (kept for older callers)."""
    return match_listing(text, "", k)