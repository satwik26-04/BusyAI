"""Server-rendered pages (Jinja): home and project documentation.

Reviewer pages live in app.web.review, the live demo in app.web.demo.
"""

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app import __version__
from app.api.deps import SettingsDep
from app.web.scenarios import SCENARIOS

router = APIRouter(include_in_schema=False)
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")
templates.env.globals.update(version=__version__, zip=zip)

PIPELINE_STEPS = [
    ("Parse", "Free text into a typed RequestSpec; ask when a field is missing."),
    ("Plan", "Decide which documents and tools the request needs."),
    ("Retrieve", "Hybrid search over the knowledge base, with chunk ids for citation."),
    ("Call tools", "Currency, budget and vendor risk, in a bounded loop."),
    ("Draft", "Fill the Decision schema with cited reasons."),
    ("Verify", "Schema, citations, groundedness, numbers, abstain rule."),
    ("Route", "Clean drafts go on; risky or unverified ones pause."),
    ("Human review", "Approve, edit or reject, with an audit trail."),
    ("Finalize", "Return the JSON decision and store the run."),
]

MILESTONES = [
    "Skeleton",
    "Knowledge base",
    "Tools",
    "Agent graph",
    "Human approval",
    "Evals and deploy",
    "Hardening",
]
CURRENT_MILESTONE = 7


@router.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "home.html",
        {
            "version": __version__,
            "steps": PIPELINE_STEPS,
            "milestones": MILESTONES,
            "current_milestone": CURRENT_MILESTONE,
            "scenarios": SCENARIOS,
        },
    )


DOC_SECTIONS = [
    ("summary", "Summary"),
    ("problem", "Problem and goals"),
    ("try", "Try it"),
    ("architecture", "System architecture"),
    ("pipeline", "The agent pipeline"),
    ("knowledge", "Knowledge base and retrieval"),
    ("tools", "Tools"),
    ("models", "Model layer"),
    ("verification", "Verification"),
    ("routing", "Routing and human review"),
    ("security", "Security and hardening"),
    ("evaluation", "Evaluation"),
    ("observability", "Observability"),
    ("deployment", "Deployment and delivery"),
    ("performance", "Performance"),
    ("stack", "Technology stack"),
    ("api", "API overview"),
    ("limitations", "Limitations and future work"),
    ("layout", "Repository layout"),
]
# Measured results quoted on the documentation page (evals/ and scripts/ reproduce them).
DOC_FACTS = {"tests": "200+", "recall": "1.00", "mrr": "0.96"}


@router.get("/docs", response_class=HTMLResponse)
async def docs(request: Request, settings: SettingsDep) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "docs.html",
        {
            "toc": DOC_SECTIONS,
            "facts": DOC_FACTS,
            "scenarios": SCENARIOS,
            "open_until": settings.open_review_until if settings.review_is_open() else None,
        },
    )
