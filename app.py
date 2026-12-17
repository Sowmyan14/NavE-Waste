import hashlib
import io
import logging
import os
import re
import sys
import threading
import time
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

import pillow_heif
import streamlit as st

# iCloud can hide the .pth file of an editable install, and Python skips hidden .pth files.
# Adding the source folders here makes the app work either way.
ROOT = Path(__file__).resolve().parent
CLASSIFIER_SRC = str(ROOT / "electronics_classifier" / "src")
RAG_DIR = ROOT / "e-waste_disposal_rag"  # the folder name has a dash, so it cannot be imported as a package
for src in (str(ROOT), CLASSIFIER_SRC, str(RAG_DIR)):
    if src not in sys.path:
        sys.path.insert(0, src)

from electronics_classifier import ElectronicsClassificationPipeline
from electronics_classifier.cli import FAKE_SETS, InputError, load_image
from electronics_classifier.config import ConfigError
from ewaste_locator.find_recyclers import LocatorError, find_recyclers, normalize_zip
from ewaste_rag import config as rag_config
from ewaste_rag import rules as rag_rules
from ewaste_rag import store as rag_store
from ewaste_rag.api import Deps
from ewaste_rag.ollama_client import NullClient, OllamaClient, UnsafeHostError
from ewaste_rag.openrouter_client import MissingKeyError, OpenRouterClient
from ewaste_rag.profiles import ASSUMPTIONS, NOTICE_GENERATED
from navewaste.devices import BY_NAME, match_device
from navewaste.plan import (
    Detection,
    DisposalPlan,
    Escalation,
    Guidance,
    Site,
    Warning_,
    make_plan,
)

pillow_heif.register_heif_opener()  # lets Pillow (and so load_image) read iPhone HEIC photos

st.set_page_config(page_title="NavE-Waste", layout="wide")

WARNING_TEXT = {
    "CATEGORY_MISMATCH": "The two models disagree about this device. Please check the type.",
    "LOW_DETECTOR_CONFIDENCE": "Please check the type.",
    "VLM_PARSE_FAILED": "The device details could not be read.",
    "MODEL_UNVERIFIED": "A model name was suggested but could not be confirmed in the photo.",
    "SMALL_CROP": "The device is small in the photo. A closer photo may work better.",
}

def load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines from .env. Variables already set in the shell win."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


load_dotenv(ROOT / ".env")

USE_FAKES = os.environ.get("EC_USE_FAKES") == "1"
# EC_VLM=openrouter (needs OPENROUTER_KEY) sends both model steps to OpenRouter: the classifier's
# VLM step (brand/model/color) and the guidance model (the "why these steps matter" explanation and
# the label-to-category fallback). Detection (RAM++, Grounding DINO, SAM) always stays local, and
# the reviewed wipe checklist never comes from a model.
VLM_PROVIDER = os.environ.get("EC_VLM", "local").strip().lower()
if VLM_PROVIDER not in ("local", "openrouter"):
    raise SystemExit(f"EC_VLM must be 'local' or 'openrouter', not {VLM_PROVIDER!r}")
RAM_CHECKPOINT = Path(CLASSIFIER_SRC).parent / "checkpoints" / "ram_plus_swin_large_14m.pth"

# EWASTE_RAG_NO_MODEL=1 skips Ollama: the rules and reviewed content still work without it.
RAG_NO_MODEL = USE_FAKES or os.environ.get("EWASTE_RAG_NO_MODEL") == "1"
RAG_DB = RAG_DIR / rag_config.DEFAULT_DB

# Friendlier text for the answer values the RAG accepts. Keyed by (field, value), then by value.
ANSWER_TEXT = {
    "unknown": "Unsure",
    "ok": "No, it looks fine",
    "swollen_or_damaged": "Yes, swollen or damaged",
    "personal": "Personal",
    "work_school": "Work or school",
    "trade_in": "Trade it in",
    "not_tried": "Not tried yet",
    "not_done": "Not yet",
    "not_needed": "Nothing to keep",
    "high": "Yes, highly sensitive",
    ("intent.data_sensitivity", "personal"): "No, just personal data",
    ("intent.erase_result", "done"): "Yes, it worked",
    ("intent.erase_result", "failed"): "Yes, it failed",
}

DESTINATION_TEXT = {
    rag_rules.BATTERY: "battery handling",
    rag_rules.ADMIN: "your IT administrator",
    rag_rules.SHOP: "a device repair shop",
    rag_rules.SANITIZE: "a data sanitization service",
}


@st.cache_resource(show_spinner=False)
def get_classifier():
    """Load the models once and share them. The lock keeps it to one photo at a time."""
    # No preset: the built-in config is the Grounded-SAM + RAM++ pipeline. The old
    # vocabulary-prompted Grounding DINO pipeline is still available as presets=["baseline"].
    if USE_FAKES:
        sets = list(FAKE_SETS)
    else:
        # The config's checkpoint path is relative to the working directory, and Streamlit is
        # started from the repo root, so point at the file absolutely.
        sets = [f"pipeline.detector.params.ram_checkpoint={RAM_CHECKPOINT}"]
        if VLM_PROVIDER == "local":
            # The classifier talks to Ollama's OpenAI-compatible endpoint (/v1), so one
            # OLLAMA_URL setting covers both the classifier and the guidance step.
            ollama_url = os.environ.get("OLLAMA_URL", rag_config.OLLAMA_URL).rstrip("/")
            sets.append(f"pipeline.vlm.client.params.base_url={ollama_url}/v1")
    presets = ["openrouter"] if VLM_PROVIDER == "openrouter" and not USE_FAKES else []
    return ElectronicsClassificationPipeline(presets=presets, sets=sets), threading.Lock()


# Keyed on the photo, so a rerun during a slow classification waits for it instead of repeating it.
@st.cache_data(show_spinner=False, max_entries=8)
def classify(photo: bytes):
    """Return the annotated image, the detected items (most confident first) and the timings.

    The timings are measured here, inside the cache, so a cached rerun still shows how long the
    real run took instead of about zero.
    """
    image = load_image(io.BytesIO(photo))
    start = time.perf_counter()
    pipeline, lock = get_classifier()  # slow only the first time: it loads the models
    loaded = time.perf_counter()
    with lock:
        annotated, result = pipeline.run(image)
    done = time.perf_counter()
    items = [item.model_dump(by_alias=True) for item in result.items]
    items.sort(key=lambda item: item["detector_confidence"], reverse=True)
    return annotated, items, {"load_s": loaded - start, "run_s": done - loaded}


def classifier_label() -> str:
    if USE_FAKES:
        return "fake models"
    return "OpenRouter" if VLM_PROVIDER == "openrouter" else "local model"


def seconds(value: float) -> str:
    return f"{value:.1f} s"


def describe(item: dict) -> str:
    attrs = item["attributes"]
    known = [attrs[k] for k in ("color", "brand", "model") if attrs[k] != "unknown"]
    return " ".join([*known, attrs["category"]])


def plain_markdown(text: str) -> str:
    """Escape text that came from a model reading the photo, so it cannot act as Markdown."""
    return re.sub(r"([^A-Za-z0-9 ])", r"\\\1", text)


@st.cache_resource(show_spinner=False)
def get_rag():
    """Build the RAG database from its data/ folder once per server, and pick the model client.

    Returns (db_path, model, problem). Without a database the RAG still applies its escalation
    rules; it only loses the reviewed checklists and passages.
    """
    problem = None
    try:
        rag_store.build(RAG_DIR / rag_config.DEFAULT_DATA_DIR, RAG_DB, date.today())
        db_path = RAG_DB
    except (rag_store.BuildError, OSError) as exc:
        db_path, problem = None, f"The disposal guidance data could not be loaded: {exc}"
    try:
        if RAG_NO_MODEL:
            model = NullClient()
        elif VLM_PROVIDER == "openrouter":
            model = OpenRouterClient()
        else:
            model = OllamaClient(os.environ.get("OLLAMA_URL", rag_config.OLLAMA_URL))
    except (UnsafeHostError, MissingKeyError) as exc:
        model, problem = NullClient(), str(exc)
    return db_path, model, problem


def answer_text(field: str, value: str) -> str:
    return ANSWER_TEXT.get((field, value)) or ANSWER_TEXT.get(value) or value.replace("_", " ").capitalize()


def ask_situation(device: str | None, photo_id: str) -> dict:
    """The RAG's optional questions. Unanswered ones take the RAG's assumed value."""
    answers = {}
    category = BY_NAME[device].rag if device else None
    with st.expander("About your device (optional, makes the advice safer)"):
        for field, _assumed, prompt, allowed in ASSUMPTIONS:
            if field == "state.disk_encryption" and category != "computer":
                continue
            # Buttons instead of a dropdown. Clicking the selected button again clears it, so
            # "no selection" is read as "unknown" (Unsure), the same as the default.
            choice = st.segmented_control(
                prompt, ["unknown", *allowed],
                format_func=lambda value, field=field: answer_text(field, value),
                default="unknown",
                key=f"{field}-{photo_id}",
            )
            answers[field] = choice or "unknown"
    return answers


def source_name(url: str, titles: dict[str, str]) -> str:
    """The source's title, or its website name when the RAG did not list it."""
    return titles.get(url) or urlparse(url).netloc.removeprefix("www.") or url


def show_escalation(escalation: Escalation):
    """One red box: where to get help, why (when there is more than one reason) and the links."""
    where = DESTINATION_TEXT.get(escalation.destination, escalation.destination)
    parts = [f"**Get help from {where}.** {escalation.what_to_do}."]
    if escalation.reasons:
        parts.append("**Why**")
        parts.append("\n".join(
            f"- {reason.condition} → {DESTINATION_TEXT.get(reason.go_to, reason.go_to)}: "
            f"{reason.what_to_do}" for reason in escalation.reasons))
    if escalation.links:
        parts.append(" · ".join(f"[{link.title}]({link.url})" for link in escalation.links))
    st.error("\n\n".join(parts), icon=":material/warning:")


def show_steps(g: Guidance, titles: dict[str, str]):
    """The reviewed checklist, each step with its sources in small text underneath."""
    if g.checklist or g.maker_link:
        with st.container(border=True):
            st.markdown("##### :material/checklist: Before you let it go")
            lines = []
            for i, entry in enumerate(g.checklist, 1):
                text = entry.text
                if entry.emphasize:
                    text = f"**{text}** :orange-badge[Important]"
                if entry.source_urls:
                    label = "Source" if len(entry.source_urls) == 1 else "Sources"
                    links = " · ".join(f"[{source_name(url, titles)}]({url})" for url in entry.source_urls)
                    # A hard line break keeps the sources inside the list item, under its text.
                    text += f"  \n   :small[:gray[{label}: {links}]]"
                lines.append(f"{i}. {text}")
            if lines:
                st.markdown("\n".join(lines))
            if g.maker_link:
                st.link_button("Open the maker's official reset guide", g.maker_link,
                               icon=":material/open_in_new:", width="stretch")

    if g.explanation:
        st.markdown("**Why these steps matter**")
        for sentence in g.explanation:
            st.markdown(sentence.text)
        st.caption(NOTICE_GENERATED)


def show_cautions(warnings: list[Warning_], notices: list[str], assumed: list[str]):
    """Warnings and notices, kept apart from the steps so the steps stay easy to follow."""
    st.markdown("##### :material/report: Watch out for")
    for row in warnings:
        st.warning(f"**{row.condition}:** {row.go_to_text}", icon=":material/warning:")
    for notice in notices:
        st.info(notice, icon=":material/info:")
    if assumed:  # long and rarely needed, so folded away
        with st.expander(f"What we assumed ({len(assumed)})", icon=":material/help:"):
            st.caption("Answer the questions above to change these.")
            st.markdown("\n".join(f"- {line}" for line in assumed))


def show_guidance(plan: DisposalPlan):
    """Escalation first, then the steps beside the warnings, then all sources."""
    problems = plan.problems_from("guidance")
    for p in problems:
        if p.level == "notice":
            st.caption(p.message)
        elif p.level == "error":
            st.error(p.message)
    g = plan.guidance
    if g is None:
        return
    if g.status == "needs_info":
        unused = "; ".join(p.message for p in problems if p.level == "warning")
        st.warning(f"Some details could not be used: {unused}" if unused
                   else "More information is needed. Answer the questions above and try again.")

    # The escalation replaces doing it yourself, so it goes above both columns.
    if g.escalation:
        show_escalation(g.escalation)

    notices = [n for n in g.notices if n != NOTICE_GENERATED]  # shown under the explanation
    assumed = [f"{a.correct_it} *{answer_text(a.field, a.value)}*"
               for a in g.assumptions]

    has_steps = bool(g.checklist or g.maker_link or g.explanation)
    has_cautions = bool(g.warnings or notices or assumed)
    if has_steps and has_cautions:
        steps_area, cautions_area = st.columns([3, 2], gap="large")
    else:  # only one side has anything, so give it the full width
        steps_area = cautions_area = st.container()
    titles = {s.url: s.title for s in g.sources if s.url}
    if has_steps:
        with steps_area:
            show_steps(g, titles)
    if has_cautions:
        with cautions_area:
            show_cautions(g.warnings, notices, assumed)

    if g.sources:
        st.caption("All sources: " + " · ".join(
            f"[{s.title}]({s.url})" if s.url else s.title for s in g.sources))
    st.caption(g.disclaimer)


def plain(value) -> str:
    """A RAG code such as not_checked as words."""
    return "none" if value is None else str(value).replace("_", " ")


def step_texts(steps: list[dict] | None) -> str:
    return "; ".join(step["text"] for step in steps or [])


def show_outcome(field: str, outcome: dict):
    """What one answer to a follow-up question would change."""
    changes = [f"status: {plain(outcome['status'])}", f"{outcome['checklist_step_count']} steps"]
    if outcome["escalation"]:
        where = outcome["escalation"]["destination"]
        changes.append(f"get help from {DESTINATION_TEXT.get(where, where)}: {outcome['escalation']['what_to_do']}")
    if outcome["destination_may_change"]:
        changes.append("the destination may still change")
    for label, key in (("adds", "checklist_added"), ("removes", "checklist_removed"),
                       ("emphasizes", "checklist_emphasized")):
        if outcome[key]:
            changes.append(f"{label}: {step_texts(outcome[key])}")
    if outcome["maker_link_change"]:
        changes.append(f"maker link {outcome['maker_link_change']} {outcome['maker_link'] or ''}".strip())
    for label, key in (("new notice", "notices_added"), ("drops notice", "notices_removed")):
        changes += [f"{label}: {notice}" for notice in outcome[key]]
    for label, key in (("new warning", "scenarios_added"), ("drops warning", "scenarios_removed")):
        changes += [f"{label}: {row['condition']}" for row in outcome[key]]
    changes += [f"rule {row['order']} still needs: {', '.join(row['needs'])}" for row in outcome["still_to_check"]]
    st.markdown(f"**{answer_text(field, outcome['answer'])}**\n\n" + "\n".join(f"- {c}" for c in changes))


def show_report(response: dict):
    """The RAG response in full detail, including much of what the other tabs leave out."""
    errors = response["errors"]
    for e in errors:
        st.error(e["message"])
    for result in response["results"]:
        st.markdown(f"**Status:** {plain(result['status'])} · **Checklist used:** {plain(result['checklist_source'])}")
        for e in result["errors"]:
            st.warning(e["message"])

    # A request that failed as a whole has its rule rows at the top level.
    rows = response["next_steps"] + [row for r in response["results"] for row in r["next_steps"]]
    scenarios = [row for row in rows if row["kind"] == "scenario"]
    if scenarios:
        st.markdown("##### Situations to watch for")
        st.markdown("\n".join(f"- **{r['condition']}:** {r['go_to_text']}" for r in scenarios))

    for result in response["results"]:
        if result["checklist"]:
            st.markdown("##### Checklist")
            st.markdown("\n".join(
                f"{i}. {step['text']} (basis: {plain(step['basis'])}{', important' if step['emphasize'] else ''}) "
                + " ".join(f"[source]({url})" for url in step["source_urls"])
                for i, step in enumerate(result["checklist"], 1)))
        if result["maker_link"]:
            st.markdown(f"**Maker's reset guide:** {result['maker_link']}")
        if result["explanation"]:
            st.markdown("##### Explanation")
            st.markdown("\n".join(f"- {s['text']} (passages: {', '.join(s['passage_ids'])})"
                                  for s in result["explanation"]))
        if result["notices"]:
            st.markdown("##### Notices")
            st.markdown("\n".join(f"- {notice}" for notice in result["notices"]))
        if result["assumptions"]:
            st.markdown("##### Assumptions")
            st.markdown("\n".join(f"- {a['correct_it']} Assumed: *{answer_text(a['field'], a['value'])}*"
                                  for a in result["assumptions"]))
        if result["questions"]:
            st.markdown("##### Open questions, and what each answer would change")
            for question in result["questions"]:
                with st.expander(question["prompt"]):
                    for outcome in question["outcomes"]:
                        show_outcome(question["field"], outcome)
        if result["sources"]:
            st.markdown("##### Sources")
            st.markdown("\n".join(
                "- " + (f"[{s['title']}]({s['url']})" if s["url"] else s["title"])
                + f" · license: {s['license']} · checked {s['checked_on']}" for s in result["sources"]))

    st.caption(response["disclaimer"])


STATUS_BADGE = {
    "yes": ":green-badge[:material/check: Takes a {device}]",
    "unknown": ":orange-badge[:material/call: Call ahead to confirm]",
    "no": ":red-badge[:material/block: Does not take a {device}]",
}


def show_dropoff(d: Site, device: str):
    """One site's card, with a badge that says whether the site takes the device.

    ``height="stretch"`` makes the card as tall as the tallest card in its row.
    """
    with st.container(border=True, height="stretch"):
        st.markdown(f"**{d.name}**")
        st.markdown(STATUS_BADGE[d.device_status].format(device=device))
        st.write(f"{d.address} · {d.distance_mi} mi")
        contact = [d.phone, d.email, f"[Website]({d.url})" if d.url else ""]
        contact = [c for c in contact if c]
        if contact:
            st.markdown(" · ".join(contact))
        if d.accepted:
            st.caption(f"Confirmed to take: {', '.join(d.accepted)}")
        for note in d.notes:
            st.markdown(f"- {note}")
        if d.policy_url:
            checked = f" · checked {d.policy_checked}" if d.policy_checked else ""
            st.caption(f"[What they accept]({d.policy_url}){checked}")

st.title("NavE-Waste")
st.caption("Upload an image of your old device to get safe wipe steps and nearby drop-off sites")

upload_round = st.session_state.get("round", 0)

left, right = st.columns([1, 1], gap="large")
 
with left:
    st.subheader("1. Add a photo")
    source = st.radio("Input", ["Upload", "Camera"], horizontal=True, label_visibility="collapsed")
    if VLM_PROVIDER == "openrouter" and not USE_FAKES:
        st.caption("Your photo is sent to OpenRouter to identify the device.")
    if source == "Upload":
        file = st.file_uploader("Device photo", type=["jpg", "jpeg", "png", "heic"],
                                key=f"upload-{upload_round}")
    else:
        file = st.camera_input("Take a photo", key=f"camera-{upload_round}")
 
    photo = file.getvalue() if file else None
    image = None
    if photo:
        try:
            image = load_image(io.BytesIO(photo))
            st.image(image, width="stretch")
        except Exception as exc:  # whatever a damaged file raises, the page must stay up
            if not isinstance(exc, InputError):
                logging.exception("Unexpected error while reading the photo")
            st.error("This photo could not be read. Please use a JPG, PNG or HEIC.")
 
with right:
    st.subheader("2. Confirm the device")
    if image is None:
        st.info("Add a photo to get started.")
    else:
        if st.session_state.get("photo") != photo:
            st.session_state.photo = photo
            st.session_state.pop("plan", None)  # the old plan was for another photo

        # Widget keys include the photo, so a choice never carries over to the next photo.
        photo_id = hashlib.sha256(photo).hexdigest()[:12]
        classifier_error = None
        timing = None
        try:
            with st.spinner("Identifying device... this can take several minutes."):
                annotated, items, timing = classify(photo)
        except (ConfigError, ImportError, OSError) as exc:
            classifier_error = f"The classifier could not start: {exc}"
            st.error(classifier_error)
            annotated, items = None, []
        except Exception:  # a model can fail mid-run; the device can still be picked by hand
            logging.exception("Classification failed")
            classifier_error = "The device could not be identified. Pick it below."
            st.error(classifier_error)
            annotated, items = None, []
        else:
            if not items:
                st.warning("No device was found. Try a closer photo, or pick the device below.")

        if USE_FAKES:
            st.warning("EC_USE_FAKES is on: these results are fake.")

        item = None
        if items:
            item = items[0]
            if len(items) > 1:
                number = st.selectbox(
                    f"{len(items)} possible devices found. Which one is it?",
                    range(len(items)),
                    format_func=lambda i: f"{items[i]['id']}: {describe(items[i])}",
                    key=f"item-{photo_id}",
                )
                item = items[number]
            st.image(annotated, width="stretch")
            st.write(f"Detected: **{plain_markdown(describe(item))}**")
            for code in item["warnings"]:
                if code in WARNING_TEXT:
                    st.caption(WARNING_TEXT[code])

        if timing:
            text = f":material/timer: Image analyzed in {seconds(timing['run_s'])} ({classifier_label()})"
            if timing["load_s"] >= 1:  # only the first photo after a server start pays this
                text += f", plus {seconds(timing['load_s'])} to load the models"
            st.caption(text)

        match = match_device(item["attributes"]["category"]) if item else None
        detected = match.name if match else None
        device = st.selectbox(
            "Not right? Pick the correct device:" if detected else "Pick your device:",
            list(BY_NAME),
            index=list(BY_NAME).index(detected) if detected else None,
            placeholder="Choose a device",
            key=f"device-{photo_id}-{item['id'] if item else 'none'}",
        )

        item_id = item["id"] if item else "none"
        answers = ask_situation(device, f"{photo_id}-{item_id}")  # answers belong to one item

        st.header("Your location")
        zip_code = st.text_input("ZIP code", max_chars=5, placeholder="12345", key="zip")

        # What the plan was made from. If any of it changes, the plan no longer fits.
        inputs = (item_id, device, tuple(sorted(answers.items())), zip_code)
        if "plan" in st.session_state and st.session_state.get("plan_inputs") != inputs:
            st.session_state.pop("plan", None)
            st.info("Your answers changed. Click **Get disposal plan** to update the next steps.")

        if st.button("Get disposal plan", type="primary", disabled=not (zip_code and device)):
            st.session_state.pop("plan", None)  # do not keep showing the plan for another ZIP
            st.session_state.plan_inputs = inputs
            try:
                zip_code = normalize_zip(zip_code)
            except LocatorError as exc:
                st.error(str(exc))
            else:
                with st.spinner("Preparing your disposal plan..."):
                    start = time.perf_counter()
                    db_path, model, problem = get_rag()
                    detection = Detection(items, annotated, item["id"] if item else None,
                                          classifier_error)
                    # make_plan writes the wipe steps, then looks up drop-offs. Timing the
                    # lookup on its own lets the rest be reported as the wipe-step time.
                    lookup = {"s": 0.0}  # a dict, since this is module-level code (no nonlocal)

                    def timed_find(*args, **kwargs):
                        t = time.perf_counter()
                        try:
                            return find_recyclers(*args, **kwargs)
                        finally:
                            lookup["s"] += time.perf_counter() - t

                    st.session_state.plan = make_plan(
                        device, zip_code, image, detection, answers,
                        Deps(model=model, db_path=db_path, today=date.today()), setup_problem=problem,
                        find=timed_find)
                    total_s = time.perf_counter() - start
                    st.session_state.plan_timing = {"wipe_s": total_s - lookup["s"],
                                                    "dropoff_s": lookup["s"]}
        if not zip_code:
            st.caption("Enter a ZIP code to continue.")
 
plan = st.session_state.get("plan")
if plan and image is not None:
    st.divider()
    st.header(f"Next Steps")
    plan_timing = st.session_state.get("plan_timing")
    if plan_timing:
        st.caption(f":material/timer: Wipe steps written in {seconds(plan_timing['wipe_s'])} · "
                   f"drop-off sites found in {seconds(plan_timing['dropoff_s'])}")

    tab_wipe, tab_drop, tab_report = st.tabs(["Prepare your device", "Where to drop it off", "Full report"])

    with tab_wipe:
        show_guidance(plan)

    with tab_report:
        if plan.rag_response:
            show_report(plan.rag_response)
        else:
            st.info("The guidance step returned no response. See the first tab.")

    with tab_drop:
        if plan.guidance and plan.guidance.escalation:  # read this before going to any site below
            show_escalation(plan.guidance.escalation)
        for p in plan.problems_from("dropoffs"):
            st.error(p.message)
        dropoffs = plan.dropoffs
        if dropoffs:
            device = plan.device.name.lower()
            sites, confirmed = dropoffs.sites, dropoffs.confirmed_count
            area = f"within {dropoffs.radius_miles} miles of {dropoffs.zip_code}"
            if not sites:
                st.info(f"No NYC electronics drop-off sites were found {area}.")
            else:
                noun = "site" if len(sites) == 1 else "sites"
                if dropoffs.covered:
                    coverage = f"{confirmed} {'is' if confirmed == 1 else 'are'} confirmed to take a {device}."
                else:
                    coverage = f"The drop-off data does not say who takes this kind of device ({device}), so call ahead."
                st.write(f"{len(sites)} {noun} {area}, nearest first. {coverage}")
            # Every nearby site is listed; the badge on each card says whether it takes the device.
            # Two cards per row, nearest first (left to right, then down).
            # A horizontal container (not st.columns) so the cards in a row share one height.
            for i in range(0, len(sites), 2):
                pair = sites[i:i + 2]
                with st.container(horizontal=True, gap="medium"):
                    for d in pair:
                        show_dropoff(d, device)
                    if len(pair) == 1:  # keeps a lone last card at half width
                        with st.container(height="stretch"):
                            st.markdown("&nbsp;")  # an empty container is not drawn, so give it content
            if sites:
                st.caption("Drop-off site locations are from NYC Open Data. Contact details also come from "
                           "OpenStreetMap (© OpenStreetMap contributors) and the sites' own websites. "
                           "Accepted items are from each organization's own website and can change. "
                           "Distances are straight-line miles from the center of "
                           "the ZIP code. Verify hours before visiting.")
