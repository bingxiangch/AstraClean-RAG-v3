"""Playwright end-to-end test for the simplified three-page UI.

The test expects a backend and frontend to be running. It creates its own
correction cases through the real API so that rule discovery is deterministic;
all other actions go through the UI. No paid model is used: the backend should
be configured with the local_small profile.

Example:
    E2E_API_BASE=http://localhost:8012 \
    E2E_FRONTEND=http://localhost:3000 \
    python e2e/research_ui_test.py
"""

import itertools
import json
import os
import re
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

API_BASE = os.getenv("E2E_API_BASE", "http://localhost:8000")
FRONTEND = os.getenv("E2E_FRONTEND", "http://localhost:3000")
DATASET = os.getenv("E2E_DATASET", "e2e-demo")

CSV_PATH = Path("/tmp/astraclean_e2e/ui_demo.csv")
CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
CSV_PATH.write_text("id,state,name\n1,aa,alice\n2,bb,bob\n", encoding="utf-8")


def api(path, method="GET", payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        f"{API_BASE}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data else {},
    )
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())


# Deterministic CL cases for rule discovery. These are real stored cases, not
# fabricated model outputs; the UI later discovers and promotes a rule from them.
# A larger set keeps the hashed 70/30 split from producing too few validation
# cases by chance.
for first, second in itertools.product("abc", "abcdefghijkl"):
    dirty = f"{first}{second}"
    api(
        "/research/store/cases",
        "POST",
        {
            "dataset": DATASET,
            "column": "state",
            "dirty_value": dirty,
            "corrected_value": dirty.upper(),
        },
    )

console_errors = []
failed_responses = []
statuses = {}

with sync_playwright() as playwright:
    browser = playwright.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1700, "height": 1050})
    page.on("console", lambda message: console_errors.append(message.text) if message.type == "error" else None)
    page.on("response", lambda response: failed_responses.append((response.status, response.url)) if response.status >= 400 else None)
    page.goto(FRONTEND, wait_until="networkidle")
    assert page.get_by_text("Clean", exact=True).first.is_visible()

    # 1. Clean: retrieve evidence, propose a repair, accept one cell.
    page.get_by_text("Clean", exact=True).first.click()
    page.get_by_text("Clean", exact=True).first.wait_for(timeout=10000)
    page.locator('input[type="file"]').first.set_input_files(str(CSV_PATH))
    page.wait_for_timeout(700)
    page.get_by_label("Dataset").fill(DATASET)
    page.get_by_label("Rows to clean").fill("2")
    page.get_by_label("Instruction (optional)").fill("Use uppercase state codes.")
    page.locator('div[role="combobox"]').first.click()
    page.get_by_role("option", name="state", exact=True).click()
    with page.expect_response(lambda response: "/research/repair" in response.url) as repair_info:
        page.get_by_role("button", name="Run cleaning").click()
    statuses["repair"] = repair_info.value.status
    assert repair_info.value.status == 200
    page.get_by_text("Suggested repair").first.wait_for(timeout=30000)
    page.locator("tbody tr").first.click()
    page.get_by_text(re.compile("Domain rules \\(DKB\\)")).first.wait_for(timeout=10000)
    page.get_by_text("Mediation").first.wait_for(timeout=10000)
    statuses["mediation_visible"] = 200
    with page.expect_response(lambda response: "/research/feedback" in response.url) as feedback_info:
        page.get_by_role("button", name="Accept").first.click()
    statuses["clean_accept"] = feedback_info.value.status
    assert feedback_info.value.status == 200
    page.get_by_text("Accepted").first.wait_for(timeout=10000)
    stored_cases = api(f"/research/store/cases?dataset={DATASET}&include_covered=true")
    assert any(
        case["metadata"].get("instruction") == "Use uppercase state codes."
        for case in stored_cases
    ), "accepted case did not persist the per-run instruction"
    statuses["instruction_saved"] = 200

    with page.expect_response(lambda response: "/research/feedback" in response.url) as confirm_info:
        page.get_by_role("button", name="Confirm original").first.click()
    statuses["confirm_original"] = confirm_info.value.status
    assert confirm_info.value.status == 200
    page.get_by_text("Confirmed correct").first.wait_for(timeout=10000)

    # 2. Clean an uncovered column to create a real pending review.
    page.locator('div[role="combobox"]').first.click()
    page.get_by_role("option", name="name", exact=True).click()
    with page.expect_response(lambda response: "/research/repair" in response.url) as review_repair:
        page.get_by_role("button", name="Run cleaning").click()
    statuses["review_repair"] = review_repair.value.status
    assert review_repair.value.status == 200
    page.get_by_text(re.compile("Needs review|Unchanged")).first.wait_for(timeout=30000)

    # 3. Review: edit a pending repair; the final value becomes a CL case.
    page.get_by_text("Review", exact=True).first.click()
    page.get_by_text("Review Queue").first.wait_for(timeout=10000)
    review_row = page.locator("tbody tr").filter(has_text="alice").first
    review_row.wait_for(timeout=10000)
    review_row.get_by_role("button", name="Edit").click()
    review_dialog = page.get_by_role("dialog")
    review_dialog.get_by_label("Confirmed value").fill("Alice")
    with page.expect_response(lambda response: "/research/feedback" in response.url) as review_feedback:
        review_dialog.get_by_role("button", name="Confirm").click()
    statuses["review_edit"] = review_feedback.value.status
    assert review_feedback.value.status == 200

    # 4. Knowledge: confirm the CL case, discover a candidate, approve it into DKB.
    page.get_by_text("Knowledge", exact=True).first.click()
    page.get_by_role("tab", name=re.compile("Correction History")).wait_for(timeout=10000)
    page.get_by_role("tab", name=re.compile("Correction History")).click()
    page.get_by_text("Alice", exact=True).first.wait_for(timeout=10000)
    statuses["cl_visible"] = 200

    page.get_by_role("tab", name=re.compile("Learn Rules")).click()
    page.get_by_label("Dataset", exact=True).fill(DATASET)
    with page.expect_response(lambda response: "/research/evolution/discover" in response.url) as discover_info:
        page.get_by_role("button", name="Advanced: validated discovery").click()
    statuses["discover"] = discover_info.value.status
    assert discover_info.value.status == 200
    candidate_row = page.locator("tbody tr").filter(has_text="state").filter(has_text="Normalize").first
    candidate_row.wait_for(timeout=30000)
    with page.expect_response(lambda response: "/approve" in response.url) as approve_info:
        candidate_row.get_by_role("button", name="Approve").click()
    statuses["approve"] = approve_info.value.status
    assert approve_info.value.status == 200
    page.get_by_text("Normalize the column to upper case.").first.wait_for(timeout=10000)
    statuses["dkb_visible"] = 200

    # 5. Add a rule and a correction through the simplified forms.
    page.get_by_role("button", name="Add rule").click()
    rule_dialog = page.get_by_role("dialog")
    rule_dialog.get_by_label("Dataset").fill(DATASET)
    rule_dialog.get_by_label("Column").fill("city")
    rule_dialog.get_by_label("Rule description").fill("City names are title case.")
    with page.expect_response(lambda response: response.request.method == "POST" and "/research/store/rules" in response.url) as rule_create:
        rule_dialog.get_by_role("button", name="Add rule").click()
    statuses["add_rule"] = rule_create.value.status
    assert rule_create.value.status == 200
    page.get_by_text("City names are title case.").first.wait_for(timeout=10000)

    page.get_by_role("tab", name=re.compile("Correction History")).click()
    page.get_by_role("button", name="Add correction").click()
    case_dialog = page.get_by_role("dialog")
    case_dialog.get_by_label("Dataset").fill(DATASET)
    case_dialog.get_by_label("Column").fill("city")
    case_dialog.get_by_label("Original value").fill("new york")
    case_dialog.get_by_label("Corrected value").fill("New York")
    with page.expect_response(lambda response: response.request.method == "POST" and "/research/store/cases" in response.url) as case_create:
        case_dialog.get_by_role("button", name="Add correction").click()
    statuses["add_case"] = case_create.value.status
    assert case_create.value.status == 200
    page.get_by_text("new york").first.wait_for(timeout=10000)

    # 6. Clean again: the approved DKB rule is retrieved and reused.
    page.get_by_text("Clean", exact=True).first.click()
    page.locator('input[type="file"]').first.set_input_files(str(CSV_PATH))
    page.wait_for_timeout(700)
    page.get_by_label("Dataset").fill(DATASET)
    page.get_by_label("Rows to clean").fill("2")
    page.locator('div[role="combobox"]').first.click()
    page.get_by_role("option", name="state", exact=True).click()
    with page.expect_response(lambda response: "/research/repair" in response.url) as reuse_repair:
        page.get_by_role("button", name="Run cleaning").click()
    statuses["reuse_repair"] = reuse_repair.value.status
    assert reuse_repair.value.status == 200
    page.get_by_text("Suggested repair").first.wait_for(timeout=30000)
    page.locator("tbody tr").first.click()
    page.get_by_text("Normalize the column to upper case.").first.wait_for(timeout=10000)
    statuses["rule_reused"] = 200
    with page.expect_response(lambda response: "/research/feedback" in response.url) as reuse_feedback:
        page.get_by_role("button", name="Accept").first.click()
    statuses["reuse_accept"] = reuse_feedback.value.status
    assert reuse_feedback.value.status == 200

    with page.expect_download() as download_info:
        page.get_by_role("button", name="Download corrected CSV").click()
    download = download_info.value
    downloaded = Path(download.path()).read_text(encoding="utf-8")
    assert downloaded.startswith('"id","state","name"')
    assert len([line for line in downloaded.splitlines() if line.strip()]) == 3
    statuses["download"] = 200

    page.screenshot(path="/tmp/astraclean_e2e/final.png", full_page=True)
    print("STATUSES", statuses)
    print("FAILED_RESPONSES", failed_responses)
    print("CONSOLE_ERRORS", console_errors)
    assert not failed_responses, failed_responses
    assert not console_errors, console_errors
    browser.close()
