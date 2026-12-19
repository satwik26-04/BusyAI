"""Server-rendered pages (Jinja). The reviewer page joins these in milestone 5."""

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app import __version__

router = APIRouter(include_in_schema=False)
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")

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
CURRENT_MILESTONE = 4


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
        },
    )
